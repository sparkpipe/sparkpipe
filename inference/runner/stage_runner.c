#include <stdio.h>
#include "sparkpipe/spark_clock.h"
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include "sparkpipe/spark_head_screen.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_weightd_lease.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_manifest.h"
#include "sparkpipe/spark_weightd_lease_sets.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_tp_mesh_kernels.h"
#include "inference/runner/mesh_fast_kernels.h"
#include "sparkpipe/spark_tp_mesh_register.h"
#include "inference/kernels/sample.h"
#include "inference/kernels/stage_head.h"
#include "inference/kernels/weight_prefetch.h"
#include "runtime/launch.h"
#include "sparkpipe/spark_gpu.h"

#define STAGE_RUNNER_SAMPLE_THREADS 1024u
#define STAGE_RUNNER_DISTRIBUTION_HEAD_ROWS 4u
#define STAGE_RUNNER_DISTRIBUTION_HEAD_TILE 128u
#define STAGE_RUNNER_GRAPH_ROWS SPARK_STAGE_RUNNER_GRAPH_ROWS
#define STAGE_RUNNER_SPLIT_SUM_ROWS 256u
#define STAGE_RUNNER_SPLIT_SUM_MIN_DEGREE 4u
#define STAGE_RUNNER_GRAPH_VERIFY_LANES 16u
#define STAGE_RUNNER_GRAPH_KEYS (2u + STAGE_RUNNER_GRAPH_VERIFY_LANES)
#define STAGE_RUNNER_GRAPH_SLOTS (4u * STAGE_RUNNER_GRAPH_KEYS * STAGE_RUNNER_GRAPH_ROWS)
#define STAGE_RUNNER_GRAPH_MAX_ACTIVE_DEFAULT 32u
#define STAGE_RUNNER_GRAPH_MAX_BYTES_DEFAULT SKL2_ALLREDUCE_GRAPH_MAX_BYTES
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

typedef struct SparkStageRunnerState SparkStageRunnerState;

typedef struct StageRunnerLane
{
	SparkStageRunnerState *state;
	SparkGpuStream stream;
	SparkGpuEvent ready, landed, epoch_event[STAGE_RUNNER_LANE_EPOCH_EVENTS];
	SparkStageRunnerServices services;
	void *model, *frame;
	SparkStageRunnerStep step;
	uint32_t *row_begin, *context_length;
	uint32_t index, rounds, epoch, group_rounds, holding, finished, sum_flags;
	SparkStatus status;
} StageRunnerLane;

typedef struct StageRunnerLanes
{
	uint32_t created, worker_started, stop, failed, context_entries;
	int device;
	pthread_t worker;
	pthread_mutex_t lock;
	pthread_cond_t wake;
	uint64_t job, job_done, turn, waves, whole;
	SparkGpuEvent fork;
	uint32_t *host_stage;
	StageRunnerLane lane[SPARK_STAGE_RUNNER_LANES];
} StageRunnerLanes;

typedef struct StageRunnerRankSources { const uint16_t *rank[STAGE_RUNNER_GATHER_SOURCES_MAX]; } StageRunnerRankSources;
typedef char StageRunnerRankSourcesAbiCheck[(sizeof(StageRunnerRankSources) == 128u && __alignof__(StageRunnerRankSources) == 8u) ? 1 : -1];
typedef struct StageRunnerGpuAllocSpec { void **ptr; uint64_t bytes; } StageRunnerGpuAllocSpec;

static int StageRunnerGpuAllocList(const StageRunnerGpuAllocSpec *specs, uint32_t count)
{
	for ( uint32_t i = 0u; i < count; ++i )
		if ( specs[i].bytes != 0u && SparkGpuMalloc(specs[i].ptr, (size_t)specs[i].bytes) != SPARK_GPU_SUCCESS ) return 0;
	return 1;
}

static uint32_t StageRunnerGrid256(uint32_t n) { const uint64_t b = ((uint64_t)n + 255u) >> 8u; return b > 65535u ? 65535u : (uint32_t)b; }

static SparkStatus StageRunnerCombineGatherBf16(void *combine_context, void *destination_device, const void *const *source_devices,
	uint32_t source_count, uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *stream_handle)
{
	StageRunnerRankSources sources;
	const uint64_t elements_per_rank = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	if ( destination_device == 0 || source_devices == 0 || source_count == 0u || source_count > STAGE_RUNNER_GATHER_SOURCES_MAX || elements_per_rank == 0u || elements_per_rank > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(&sources, 0, sizeof(sources));
	for ( uint32_t r = 0u; r < source_count; ++r ) {
		if ( source_devices[r] == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		sources.rank[r] = (const uint16_t *)source_devices[r];
	}
	return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_runner_gather_stripes_bf16, 1, StageRunnerGrid256((uint32_t)elements_per_rank), source_count, 1u, 256u, stream_handle,
		SG_V(sources), SG_P(destination_device), SG_U32(source_count), SG_U32((uint32_t)elements_per_rank)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerCombineSumRanksF32(void *combine_context, void *destination_device, const void *const *source_devices,
	uint32_t source_count, uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *stream_handle)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	if ( destination_device == 0 || source_devices == 0 || source_count == 0u || source_count > STAGE_RUNNER_GATHER_SOURCES_MAX || elements == 0u || elements > UINT32_MAX )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t r = 0u; r < source_count; ++r ) if ( source_devices[r] == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return SparkTpLaunchSumRanksF32(stream_handle, destination_device, source_devices, source_count, (uint32_t)elements) == SPARK_GPU_SUCCESS ?
		SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerCombineBf16(void *combine_context, void *destination_device, const void *source_device,
	uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *stream_handle)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	if ( destination_device == 0 || source_device == 0 || elements == 0u || elements > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_pair_bf16, 0, StageRunnerGrid256((uint32_t)elements), 1u, 1u, 256u, stream_handle,
		SG_P(source_device), SG_P(destination_device), SG_U32((uint32_t)elements)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerCombineTp4Bf16(void *combine_context, void *destination_device, const void *const rank_devices[4], uint32_t tp_rank,
	uint32_t active_sequence_count, uint32_t hidden_dimension, SparkDeviceQueue *stream_handle)
{
	const uint64_t elements = (uint64_t)active_sequence_count * hidden_dimension;
	(void)combine_context;
	if ( destination_device == 0 || rank_devices == 0 || tp_rank >= 4u || elements == 0u || elements > UINT32_MAX ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t r = 0u; r < 4u; ++r ) if ( rank_devices[r] == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_runner_combine_tp4_tree_bf16, 1, StageRunnerGrid256((uint32_t)elements), 1u, 1u, 256u, stream_handle,
		SG_P(rank_devices[0]), SG_P(rank_devices[1]), SG_P(rank_devices[2]), SG_P(rank_devices[3]),
		SG_P(destination_device), SG_U32((uint32_t)elements)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerCombineU64Max(void *combine_context, uint64_t *destination_device, const uint64_t *source_device,
	uint32_t element_count, SparkDeviceQueue *stream_handle)
{
	(void)combine_context;
	if ( destination_device == 0 || source_device == 0 || element_count == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_combine_u64_max, 0, StageRunnerGrid256(element_count), 1u, 1u, 256u, stream_handle,
		SG_P(source_device), SG_P(destination_device), SG_U32(element_count)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

typedef struct SparkStageRunnerState
{
	const SparkStageRunnerModelInterface *model_interface;
	uint64_t memory_mark_available, sum_share_elements, lease_ns, lease_wait_ns, pass_pool_cap_bytes, mesh_mapping_bytes, switch_count, tp_next_ordinal;
	uint64_t timing_pair_sums, timing_plain_sums, stray_selections, stray_count, stray_bit_bytes, kv_page_bytes;
	void *model, *step_frame, *lease_address, *kv_pool_context, *mesh_mapping, *head_certified_scratch;
	const void *resident_base;
	SparkStageRunnerModelGeometry geometry;
	SparkStageRunnerServices services;
	SparkTpDeviceCollective device_collective;
	int device_collective_created;
	uint16_t *sum_share, *embed_table, *hidden, *head_normed, *head_hidden, *distribution_hidden, *distribution_normed;
	uint16_t *tap_slab_host, *tap_slab_device, *tap_chain_host, *tap_chain_device;
	const uint16_t *embed_weight, *head_norm_weight, *head_weight;
	uint8_t *head_certified_fp8_payload, *stray_head_bits, *stray_seen_bits;
	float *head_certified_fp8_scale_f32, *head_certified_fp8_norm_f32, *head_score, *head_candidate_score, *output_score, *output_score_host;
	float *distribution_logits, *distribution_gathered, *graph_score_out[STAGE_RUNNER_GRAPH_SLOTS];
	SparkWeightdLazyPack *lazy_pack;
	SparkWeightdLeaseSets *lease_sets;
	SparkWeightdExpertKey *lease_keys;
	SparkStageRunnerWeights weights;
	const char *rank_pack_path;
	SparkStatus (*kv_pool_hold)(void *context, uint32_t hold);
	SparkStatus streamed_failure;
	uint64_t *switch_tokens, *head_maxloc, *layer_host_ns;
	uint32_t *group_offset_host, *head_certified_candidates, *head_screened_count, *verify_kept, *verify_path_rows, *verify_path_begin;
	uint32_t *verify_kept_host, *verify_path_rows_host, *verify_path_begin_host, *route_fault_host, *route_fault;
	uint32_t *head_token, *head_candidate_token, *output_token, *output_token_host, *token_ids_host, *chain_step_device;
	uint32_t *distribution_rows_host, *distribution_positions_host, *positions, *token_ids_device, *deferred_tokens;
	uint32_t *context_length, *sequence_of_row, *recurrent_index, *distribution_rows, *distribution_positions;
	uint32_t *graph_token_out[STAGE_RUNNER_GRAPH_SLOTS];
	SparkRowSampling *distribution_rules_host, *distribution_rules;
	SparkSamplingLogprob *distribution_logprobs;
	const SparkStageRunnerDispatch *step_dispatch;
	SparkStageRunnerStep verify_step, graph_input[STAGE_RUNNER_GRAPH_SLOTS], keep_graph_input[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	LmWeightPrefetchPlan graph_prefetch[STAGE_RUNNER_GRAPH_SLOTS];
	SparkDeviceProgram *graph_program[STAGE_RUNNER_GRAPH_SLOTS], *keep_graph_program[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint64_t graph_last_use[STAGE_RUNNER_GRAPH_SLOTS], graph_bytes[STAGE_RUNNER_GRAPH_SLOTS];
	uint64_t keep_graph_last_use[STAGE_RUNNER_KEEP_GRAPH_SLOTS], keep_graph_bytes[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint8_t graph_disabled[STAGE_RUNNER_GRAPH_SLOTS], graph_verify[STAGE_RUNNER_GRAPH_SLOTS], keep_graph_disabled[STAGE_RUNNER_KEEP_GRAPH_SLOTS], keep_graph_noop[STAGE_RUNNER_KEEP_GRAPH_SLOTS];
	uint64_t graph_use_tick, graph_total_bytes, graph_max_bytes, graph_mem_floor_bytes, keep_graph_use_tick, keep_graph_total_bytes;
	uint64_t capture_ns, graph_launches, timing_steps, timing_graph_steps, timing_submit_ns, phase_ns[4], round_unmarked, timing_graph_ns;
	uint32_t device_collective_deferred, lease_ahead, lease_calls, lease_ahead_layers, resident, tp_rank, tp_degree, sum_flags;
	uint32_t wave_pair_sums, wave_plain_sums, tp_collective_failed, copy_failed, dispatch_queued, rows, logical_sequence_count, embed_gather;
	uint32_t head_capacity, head_scratch_capacity, vocab, vocab_slice_rows, output_vocab, head_output_rows, head_last_rows, head_tiles;
	uint32_t verify_path_capacity, verify_kept_capacity, verify_pending, chain_step_dirty, graph_launched, graph_distribution_count[STAGE_RUNNER_GRAPH_SLOTS];
	uint32_t deferred_capacity, deferred_count, deferred_first, deferred_slot, deferred_active, deferred_flags, stray_head_keys;
	uint32_t max_rows, max_context, multiprocessors, distribution_capacity, distribution_sub_rows, distribution_chunk_rows;
	uint32_t graph_active_count, graph_max_active, programs, keep_graph_active_count, tap_final_entry, tap_last_steps, tap_last_rows, tap_first_row;
	uint32_t phase_waves, mark_count, kv_attached, layer_events_created, layer_marks, layer_mark_last, layer_waves, round_marks, round_events_created;
	uint32_t round_layer[STAGE_RUNNER_ROUND_MARKS], timing_arrival_marked, sequence_capacity;
	SparkGpuStream stream;
	SparkDeviceQueue *queue;
	SparkStageRunnerTapPlan tap_plan;
	SparkGpuEvent *layer_event, round_event[2u * STAGE_RUNNER_ROUND_MARKS];
	double *layer_gpu_ms, *layer_enqueue_ms, *layer_lag_ms, *layer_round_ms, layer_span_ms[2];
	SparkTpDeviceCollectiveHardwareTiming timing_wait, timing_arrival_mark;
	StageRunnerLanes lanes;
} SparkStageRunnerState;

static SparkStatus StageRunnerAllocateDistribution(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration);
static SparkStatus StageRunnerSeedIndices(SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration);

static SparkStatus StageRunnerPrepareOutputs(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration)
{
	SparkStatus status = StageRunnerSeedIndices(state, configuration);
	if ( status == SPARK_STATUS_OK && (SparkGpuHostAlloc((void **)&state->route_fault_host, sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
		SparkGpuHostGetDevicePointer((void **)&state->route_fault, state->route_fault_host, 0u) != SPARK_GPU_SUCCESS) )
		status = SPARK_STATUS_CAPACITY_EXCEEDED;
	if ( status == SPARK_STATUS_OK ) *(volatile uint32_t *)state->route_fault_host = 0u;
	return status != SPARK_STATUS_OK ? status : StageRunnerAllocateDistribution(state, runner, configuration);
}

static uint64_t StageRunnerStrayBit(const SparkStageRunnerState *state, uint32_t layer, uint32_t expert)
{ return (uint64_t)layer * state->geometry.experts + (uint64_t)expert; }

static void SparkStageRunnerStrayAccount(SparkStageRunnerState *state, const SparkWeightdExpertKey *keys, uint32_t count)
{
	if ( state == 0 || state->stray_head_bits == 0 || keys == 0 ) return;
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( keys[i].layer >= state->geometry.total_layers || keys[i].expert >= state->geometry.experts ) continue;
		const uint64_t bit = StageRunnerStrayBit(state, keys[i].layer, keys[i].expert);
		const uint8_t mask = (uint8_t)(1u << (bit & 7u));
		state->stray_selections++;
		if ( (state->stray_head_bits[bit >> 3] & mask) == 0u ) { state->stray_count++; state->stray_seen_bits[bit >> 3] |= mask; }
	}
}

static SparkStatus SparkStageRunnerStrayLoad(SparkStageRunnerState *state, const char *path)
{
	FILE *input;
	uint32_t pair[2], loaded = 0u;
	if ( path == 0 || path[0] == '\0' ) return SPARK_STATUS_OK;
	if ( state->geometry.experts == 0u ) { fprintf(stderr, "sparkpipe_stage_runner: a stray working set needs a routed-expert model\n"); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	state->stray_bit_bytes = (StageRunnerStrayBit(state, state->geometry.total_layers, 0u) + 7u) / 8u;
	state->stray_head_bits = (uint8_t *)calloc(state->stray_bit_bytes, 1u);
	state->stray_seen_bits = (uint8_t *)calloc(state->stray_bit_bytes, 1u);
	input = state->stray_head_bits != 0 && state->stray_seen_bits != 0 ? fopen(path, "rb") : 0;
	if ( input == 0 ) { fprintf(stderr, "sparkpipe_stage_runner: stray working set %s cannot be loaded\n", path); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	while ( fread(pair, 1u, sizeof(pair), input) == sizeof(pair) )
	{
		if ( pair[0] >= state->geometry.total_layers || pair[1] >= state->geometry.experts ) continue;
		const uint64_t bit = StageRunnerStrayBit(state, pair[0], pair[1]);
		state->stray_head_bits[bit >> 3] |= (uint8_t)(1u << (bit & 7u));
		loaded++;
	}
	(void)fclose(input);
	state->stray_head_keys = loaded;
	fprintf(stderr, "sparkpipe_stage_runner: stray accounting armed head_keys=%u wset=%s\n", loaded, path);
	return SPARK_STATUS_OK;
}

static void SparkStageRunnerStrayReport(const SparkStageRunnerState *state)
{
	uint64_t unique = 0u;
	if ( state == 0 || state->stray_head_bits == 0 ) return;
	if ( state->stray_seen_bits != 0 )
		for ( uint32_t i = 0u; i < state->stray_bit_bytes; ++i )
			unique += (uint64_t)__builtin_popcount((unsigned)state->stray_seen_bits[i]);
	fprintf(stderr, "STAGE-STRAY-RECEIPT selections=%llu strays=%llu stray_rate=%.4f unique_stray_pairs=%llu head_keys=%u\n",
		(unsigned long long)state->stray_selections, (unsigned long long)state->stray_count,
		state->stray_selections != 0u ? (double)state->stray_count / (double)state->stray_selections : 0.0, (unsigned long long)unique, state->stray_head_keys);
}

static void StageRunnerEmbedCompletion(void *context, const SparkTpDeviceCollectiveCompletion *completion) { (void)context; (void)completion; }

static SparkGpuError StageRunnerCopy(void *destination, const void *source, uint64_t bytes, SparkGpuStream stream)
{
	const SparkGpuError error = SparkGpuMemcpyAsync(destination, source, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, stream);
	if ( error != SPARK_GPU_SUCCESS ) return error;
	return SparkGpuStreamSynchronize(stream);
}

static void StageRunnerSubmissionInit(SparkTpDeviceCollectiveSubmission *submission, uint32_t deferred, const SparkStageRunnerState *state,
	SparkGpuStream stream, uint32_t active, const void *local, void *full, uint64_t ordinal)
{
	memset(submission, 0, sizeof(*submission));
	submission->abi_version = SPARK_TP_DEVICE_COLLECTIVE_ABI_VERSION;
	submission->descriptor_bytes = sizeof(*submission);
	submission->active_sequence_count = active;
	submission->logical_sequence_count = state->logical_sequence_count;
	submission->flags = SPARK_TP_DEVICE_COLLECTIVE_SUBMISSION_STREAM_ORDERED_COMPLETION;
	submission->ordinal = ordinal;
	submission->local_device = local;
	submission->full_device = full;
	submission->cuda_stream = stream;
	submission->completion_function = deferred != 0u ? 0 : StageRunnerEmbedCompletion;
}

static SparkStatus StageRunnerEnqueueGuarded(SparkStageRunnerState *state, const SparkTpDeviceCollectiveSubmission *submission,
	uint32_t operation, uint32_t stage, uint32_t allow_wire, uint32_t allow_2d)
{
	const uint32_t prev_wire = SparkTpMeshFastSetWireCodecAllowed(allow_wire);
	const uint32_t prev_2d = SparkTpMeshFastSetTwoDAllowed(allow_2d);
	const SparkStatus status = stage == SPARK_STAGE_RUNNER_ROUND_FINISH ? SparkTpDeviceCollectiveFinish(&state->device_collective)
		: (stage == SPARK_STAGE_RUNNER_ROUND_BEGIN ? SparkTpDeviceCollectiveBegin(&state->device_collective, submission, operation)
			: SparkTpDeviceCollectiveEnqueue(&state->device_collective, submission, operation));
	(void)SparkTpMeshFastSetTwoDAllowed(prev_2d);
	(void)SparkTpMeshFastSetWireCodecAllowed(prev_wire);
	return status;
}

static SparkStatus StageRunnerMeshReady(SparkStageRunnerState *state, uint32_t rank, uint32_t timeout_milli)
{
	const uint64_t started = SparkMonotonicNs(), limit = (uint64_t)(timeout_milli != 0u ? timeout_milli : 300000u) * 1000000ull;
	const struct timespec pause = {0, 20000000};
	SparkStatus status;
	uint32_t waited = 0u;
	while ( (status = SparkTpDeviceCollectiveReady(&state->device_collective)) == SPARK_STATUS_BUSY )
	{
		if ( SparkMonotonicNs() - started > limit )
		{
			fprintf(stderr, "MESH-ATTACH-TIMEOUT rank=%u waited_ms=%llu: the local weightd's mesh did not become ready\n", rank,
				(unsigned long long)((SparkMonotonicNs() - started) / 1000000ull));
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		waited = 1u; (void)nanosleep(&pause, 0);
	}
	if ( status == SPARK_STATUS_OK && waited != 0u )
		fprintf(stderr, "MESH-READY rank=%u waited_ms=%llu\n", rank, (unsigned long long)((SparkMonotonicNs() - started) / 1000000ull));
	return status;
}

static SparkStatus StageRunnerVerifyCollectives(SparkStageRunnerState *state, SparkGpuStream stream)
{
	const SparkStatus status = state->device_collective_created != 0 ? SparkTpDeviceCollectiveVerifyDeferred(&state->device_collective, stream) : SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK ) fprintf(stderr, "sparkpipe_stage_runner: deferred collective rounds failed status=%d\n", (int)status);
	return status;
}

static SparkStatus StageRunnerTakeFailure(SparkStageRunnerState *state)
{
	SparkStatus status = SPARK_STATUS_OK;
	if ( state->copy_failed != 0u ) { fprintf(stderr, "sparkpipe_stage_runner: a stream-ordered copy failed\n"); status = SPARK_STATUS_IO_ERROR; }
	else if ( state->tp_collective_failed != 0u ) { fprintf(stderr, "sparkpipe_stage_runner: a tensor-parallel collective failed\n"); status = SPARK_STATUS_INTERNAL_ERROR; }
	state->copy_failed = 0u; state->tp_collective_failed = 0u;
	return status;
}

static uint32_t StageRunnerSumOperation(SparkStageRunnerState *state, uint32_t flags, uint32_t operation, uint32_t stage, uint32_t rows, uint32_t row_elements)
{
	const uint64_t elements = (uint64_t)rows * (row_elements != 0u ? row_elements : state->geometry.hidden);
	if ( SparkTpMeshFastWireCodec() != SPARK_TP_MESH_WIRE_CODEC_BF16 && elements >= SPARK_TP_MESH_WIRE_MIN_ELEMENTS ) return operation;
	return operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 && stage == SPARK_STAGE_RUNNER_ROUND_ALL &&
		(flags & (SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY)) == SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL &&
		SparkTpDeviceCollectiveSupportsPairAllReduce(&state->device_collective, rows, row_elements) != 0u ?
		SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16 : operation;
}

static void StageRunnerCountSum(SparkStageRunnerState *state, uint32_t operation)
{
	state->wave_pair_sums += operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_ALL_REDUCE_SUM_BF16 ? 1u : 0u;
	state->wave_plain_sums += operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 ? 1u : 0u;
}

static void StageRunnerSumReport(SparkStageRunnerState *state, uint32_t flags, uint32_t rows)
{
#ifdef DEBUG
	if ( (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u )
		fprintf(stderr, "TP-ROUND rank=%u rows=%u pair_allreduce=%u allreduce=%u\n", state->tp_rank, rows, state->wave_pair_sums, state->wave_plain_sums);
#else
	(void)flags; (void)rows;
#endif
	state->timing_pair_sums += state->wave_pair_sums; state->timing_plain_sums += state->wave_plain_sums;
	state->wave_pair_sums = 0u; state->wave_plain_sums = 0u;
}

static void StageRunnerSumSelection(SparkStageRunnerState *state, uint32_t max_rows)
{
	uint32_t rows = 1u;
	while ( rows <= max_rows && SparkTpDeviceCollectiveSupportsPairAllReduce(&state->device_collective, rows, 0u) == 0u ) ++rows;
	fprintf(stderr, "TP-SUM-SELECTION rank=%u degree=%u rule=prefill-not-verify pair_allreduce_from_rows=%u max_rows=%u\n",
		state->tp_rank, state->tp_degree, rows <= max_rows ? rows : 0u, max_rows);
}

static SparkStatus StageRunnerReduceBf16(SparkStageRunnerState *state, SparkGpuStream stream, const uint16_t *device_values, uint32_t rows)
{
	SparkTpDeviceCollectiveSubmission submission;
	if ( state->device_collective_created == 0 ) return state->tp_degree > 1u ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_OK;
	const uint32_t operation = StageRunnerSumOperation(state, state->sum_flags, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, SPARK_STAGE_RUNNER_ROUND_ALL, rows, 0u);
	const uint32_t allow_wire = (state->sum_flags & (SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY)) == SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL &&
		(state->logical_sequence_count == 1u ? state->rows >= 512u : state->logical_sequence_count > 8u) ? 3u : 0u;
	const uint32_t allow_2d = 0u;
	StageRunnerSubmissionInit(&submission, state->device_collective_deferred, state, stream, rows, device_values, (void *)device_values, state->tp_next_ordinal++);
	const SparkStatus status = StageRunnerEnqueueGuarded(state, &submission, operation, 0u, allow_wire, allow_2d);
	if ( status == SPARK_STATUS_OK ) StageRunnerCountSum(state, operation);
	return status;
}

static uint32_t StageRunnerSplitSum(const SparkStageRunnerState *state, uint32_t flags, uint32_t operation, uint32_t stage, uint32_t rows, uint32_t row_elements)
{
	const uint64_t elements = (uint64_t)rows * (row_elements != 0u ? row_elements : state->geometry.hidden);
	return operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16 && stage == SPARK_STAGE_RUNNER_ROUND_ALL && state->sum_share != 0 && state->device_collective_deferred != 0u &&
		(flags & (SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY)) == SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL &&
		rows >= STAGE_RUNNER_SPLIT_SUM_ROWS && rows % state->tp_degree == 0u && elements / state->tp_degree <= state->sum_share_elements &&
		SparkTpMeshScatterPipelined(elements, state->tp_degree, SPARK_WEIGHTD_MESH_HALF_PAYLOAD_BYTES) != 0u ? 1u : 0u;
}

static SparkStatus StageRunnerLoneRound(SparkStageRunnerState *state, SparkDeviceQueue *stream_void, uint32_t operation, uint32_t stage,
	uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	const uint64_t elements = (uint64_t)rows * (row_elements != 0u ? row_elements : state->geometry.hidden);
	const uint64_t element_bytes = operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64 ? sizeof(uint64_t) :
		operation == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_F32 ? sizeof(float) : sizeof(uint16_t);
	if ( stage == SPARK_STAGE_RUNNER_ROUND_FINISH || local == full || elements == 0u ) return SPARK_STATUS_OK;
	if ( local == 0 || full == 0 || SparkGpuMemcpyAsync(full, local, elements * element_bytes, SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream_void) != SPARK_GPU_SUCCESS )
	{ state->tp_collective_failed = 1u; SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerMeshRound(SparkStageRunnerState *state, uint32_t flags, SparkDeviceQueue *stream_void, uint32_t operation, uint32_t stage,
	uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	const uint32_t nw = (stage & SPARK_STAGE_RUNNER_ROUND_NO_WIRE) != 0u ? 1u : 0u;
	SparkTpDeviceCollectiveSubmission submission;
	SparkStatus status;
	stage &= ~SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	if ( state->device_collective_created == 0 && state->tp_degree == 1u ) return StageRunnerLoneRound(state, stream_void, operation, stage, rows, row_elements, local, full);
	if ( state->device_collective_created == 0 ) { state->tp_collective_failed = 1u; SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	operation = StageRunnerSumOperation(state, flags, operation, stage, rows, row_elements);
	if ( StageRunnerSplitSum(state, flags, operation, stage, rows, row_elements) != 0u )
	{
		status = StageRunnerMeshRound(state, flags, stream_void, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_REDUCE_SCATTER_SUM_BF16, stage, rows, row_elements, local, state->sum_share);
		if ( status == SPARK_STATUS_OK )
			status = StageRunnerMeshRound(state, flags, stream_void, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, stage, rows / state->tp_degree, row_elements, state->sum_share, full);
		return status;
	}
	const uint32_t allow_wire = nw == 0u && stage == SPARK_STAGE_RUNNER_ROUND_ALL &&
		(state->logical_sequence_count == 1u ? state->rows >= 512u : state->logical_sequence_count > 8u) &&
		(flags & (SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY)) == SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL ? 3u : 0u;
	const uint32_t allow_2d = 0u;
	if ( stage != SPARK_STAGE_RUNNER_ROUND_FINISH )
	{
		StageRunnerSubmissionInit(&submission, state->device_collective_deferred, state, stream_void, rows, local, full, state->tp_next_ordinal++);
		submission.row_elements = row_elements;
	}
	status = StageRunnerEnqueueGuarded(state, &submission, operation, stage, allow_wire, allow_2d);
	if ( status != SPARK_STATUS_OK ) state->tp_collective_failed = 1u;
	else if ( stage != SPARK_STAGE_RUNNER_ROUND_FINISH ) StageRunnerCountSum(state, operation);
	return status;
}

static SparkStatus StageRunnerMarkedRound(SparkStageRunnerState *state, uint32_t flags, SparkDeviceQueue *stream_void, uint32_t operation, uint32_t stage,
	uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	const uint32_t mark = state->layer_marks != 0u && state->round_marks < STAGE_RUNNER_ROUND_MARKS ? 1u : 0u;
	SparkStatus status;
	if ( state->layer_marks != 0u && mark == 0u ) state->round_unmarked++;
	if ( mark != 0u && SparkGpuEventRecord(state->round_event[2u * state->round_marks], stream_void) != SPARK_GPU_SUCCESS ) state->layer_marks = 0u;
	status = StageRunnerMeshRound(state, flags, stream_void, operation, stage, rows, row_elements, local, full);
	if ( mark != 0u && state->layer_marks != 0u )
	{
		if ( SparkGpuEventRecord(state->round_event[2u * state->round_marks + 1u], stream_void) != SPARK_GPU_SUCCESS ) state->layer_marks = 0u;
		else state->round_layer[state->round_marks++] = state->layer_mark_last + 1u;
	}
	return status;
}

static SparkStatus StageRunnerRoundService(void *context, SparkDeviceQueue *stream_void, uint32_t operation, uint32_t stage, uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return StageRunnerMarkedRound(state, state->sum_flags, stream_void, operation, stage, rows, row_elements, local, full);
}

static uint32_t StageRunnerPublishedService(void *context)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return state->device_collective_created != 0 ? SparkTpDeviceCollectivePublished(&state->device_collective) : 0u;
}

static void StageRunnerFailService(void *context, SparkStatus status)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	if ( status == SPARK_STATUS_IO_ERROR ) state->copy_failed = 1u;
	else state->tp_collective_failed = 1u;
}

static SparkStatus SparkStageRunnerReleaseLease(SparkStageRunnerState *state)
{
	if ( state->lease_sets == 0 ) return SPARK_STATUS_OK;
	const SparkStatus status = SparkWeightdLeaseSetsReleaseAll(state->lease_sets, state->lazy_pack != 0 ? state->lazy_pack->map : 0, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	if ( status == SPARK_STATUS_OK ) state->lease_address = 0;
	return status;
}

static SparkStatus StageRunnerLeaseTensorBase(SparkStageRunnerState *state, uint32_t layer, SparkWeightdExpertKey *keys, uint32_t *count)
{
	if ( state->geometry.lease_tensor_base == 0u || (*count != 0u && keys[0].expert == 0u) ) return SPARK_STATUS_OK;
	if ( *count >= state->geometry.experts + 1u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memmove(&keys[1], &keys[0], (size_t)*count * sizeof(keys[0]));
	keys[0].layer = layer; keys[0].expert = 0u; (*count)++;
	return SPARK_STATUS_OK;
}

static void StageRunnerLeaseTiming(SparkStageRunnerState *state, uint64_t started, uint64_t waited, uint32_t ahead)
{
	if ( state->layer_marks == 0u ) return;
	state->lease_ns += SparkMonotonicNs() - started; state->lease_wait_ns += waited; state->lease_calls++; state->lease_ahead_layers += ahead;
}

static SparkStatus StageRunnerExpertWeightsService(void *context, uint32_t layer, const uint32_t *group_row_offset_device, uint32_t routed_rows, const void **w1, const void **w2)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	SparkWeightdMap *map;
	SparkWeightdExpertKey *keys;
	uint64_t started;
	uint32_t count = 0u;
	SparkStatus status;
	if ( state == 0 || state->lazy_pack == 0 || state->lazy_pack->map == 0 || w1 == 0 || w2 == 0 || group_row_offset_device == 0 ||
		state->geometry.experts == 0u || layer >= state->geometry.total_layers ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	map = state->lazy_pack->map;
	if ( state->resident != 0u )
	{ *w1 = (const uint8_t *)state->resident_base + state->geometry.expert_w1_offset[layer]; *w2 = (const uint8_t *)state->resident_base + state->geometry.expert_w2_offset[layer]; return SPARK_STATUS_OK; }
	started = SparkMonotonicNs();
	if ( SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( (status = SparkStageRunnerReleaseLease(state)) != SPARK_STATUS_OK ) return status;
	if ( SparkGpuMemcpy(state->group_offset_host, group_row_offset_device, (state->geometry.experts + 1u) * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	keys = state->lease_keys;
	if ( (status = SparkWeightdRouteKeys(layer, state->group_offset_host, state->geometry.experts, routed_rows, keys, state->geometry.experts, &count)) != SPARK_STATUS_OK ||
		(status = StageRunnerLeaseTensorBase(state, layer, keys, &count)) != SPARK_STATUS_OK )
		return status;
	SparkStageRunnerStrayAccount(state, keys, count);
	if ( (status = SparkWeightdLeaseSetsAcquire(state->lease_sets, map, 0u, keys, count, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &state->lease_address)) != SPARK_STATUS_OK ) return status;
	*w1 = (const uint8_t *)state->lease_address + state->geometry.expert_w1_offset[layer];
	*w2 = (const uint8_t *)state->lease_address + state->geometry.expert_w2_offset[layer];
	StageRunnerLeaseTiming(state, started, 0u, 0u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerExpertWeightsAheadService(void *context, uint32_t layer, uint32_t routed_rows, const void **w1, const void **w2)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	SparkWeightdExpertKey *keys;
	uint64_t started, waited;
	uint32_t expert, set;
	SparkStatus status;
	if ( state == 0 || state->lazy_pack == 0 || state->lazy_pack->map == 0 || w1 == 0 || w2 == 0 || state->geometry.experts == 0u || layer >= state->geometry.total_layers )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( state->resident != 0u )
	{ *w1 = (const uint8_t *)state->resident_base + state->geometry.expert_w1_offset[layer]; *w2 = (const uint8_t *)state->resident_base + state->geometry.expert_w2_offset[layer]; return SPARK_STATUS_OK; }
	if ( state->lease_ahead == 0u || routed_rows < STAGE_RUNNER_LEASE_AHEAD_ROUTES * state->geometry.experts ) return SPARK_STATUS_PENDING;
	started = SparkMonotonicNs(); set = layer % STAGE_RUNNER_LEASE_SETS;
	if ( (status = SparkWeightdLeaseSetsRelease(state->lease_sets, state->lazy_pack->map, set, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS)) != SPARK_STATUS_OK ) return status;
	waited = SparkMonotonicNs() - started; keys = state->lease_keys;
	for ( expert = 0u; expert < state->geometry.experts; ++expert ) { keys[expert].layer = layer; keys[expert].expert = expert; }
	if ( (status = SparkWeightdLeaseSetsAcquire(state->lease_sets, state->lazy_pack->map, set, keys, state->geometry.experts, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &state->lease_address)) != SPARK_STATUS_OK ) return status;
	*w1 = (const uint8_t *)state->lease_address + state->geometry.expert_w1_offset[layer];
	*w2 = (const uint8_t *)state->lease_address + state->geometry.expert_w2_offset[layer];
	StageRunnerLeaseTiming(state, started, waited, 1u);
	return SPARK_STATUS_OK;
}

static void StageRunnerLayerMark(SparkStageRunnerState *state, uint32_t index)
{
	if ( state->layer_marks == 0u || index >= state->mark_count ) return;
	if ( SparkGpuEventRecord(state->layer_event[index], state->stream) != SPARK_GPU_SUCCESS ) { state->layer_marks = 0u; return; }
	state->layer_host_ns[index] = SparkMonotonicNs(); state->layer_mark_last = index;
}

static void StageRunnerLayerDoneService(void *context, uint32_t layer)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	if ( state != 0 && layer < state->geometry.total_layers ) StageRunnerLayerMark(state, layer + 1u);
	if ( state == 0 || state->resident != 0u || state->lease_sets == 0 ) return;
	for ( uint32_t set = 0u; set < STAGE_RUNNER_LEASE_SETS; ++set )
	{
		const SparkStatus status = SparkWeightdLeaseSetsRecord(state->lease_sets, state->lazy_pack->map, set);
		if ( status != SPARK_STATUS_OK ) fprintf(stderr,"sparkpipe_stage_runner: lease completion record failed set=%u status=%d (retained for recovery)\n",set,(int)status);
	}
}

static SparkStatus StageRunnerSeedIndices(SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	const uint32_t zero = 0u, one = 1u;
	if ( configuration->resident_sequence_capacity > configuration->max_active_sequence_count )
	{
		fprintf(stderr, "sparkpipe_stage_runner: resident_sequence_capacity %u exceeds the %u recurrent state slots\n",
			configuration->resident_sequence_capacity, configuration->max_active_sequence_count);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( StageRunnerCopy(state->positions, &zero, sizeof(uint32_t), state->stream) != SPARK_GPU_SUCCESS ||
		StageRunnerCopy(state->context_length, &one, sizeof(uint32_t), state->stream) != SPARK_GPU_SUCCESS ||
		StageRunnerCopy(state->sequence_of_row, &zero, sizeof(uint32_t), state->stream) != SPARK_GPU_SUCCESS ||
		StageRunnerCopy(state->recurrent_index, &zero, sizeof(uint32_t), state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerManifestCheck(const SparkWeightdManifest *manifest, void *context)
{
	SparkStageRunnerState *state = (SparkStageRunnerState *)context;
	return state->model_interface->manifest_check != 0 ? state->model_interface->manifest_check(state->model, manifest) : SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSlice(SparkStageRunnerState *state, uint64_t offset, uint64_t bytes, const uint16_t **out)
{
	const void *slice = 0;
	if ( bytes == 0u || SparkWeightdLazyPackSlice(state->lazy_pack, offset, bytes, &slice) != SPARK_STATUS_OK || slice == 0 ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	*out = (const uint16_t *)slice;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAttachRequest(const SparkStageRunnerState *state, SparkWeightdLazyAttachRequest *request)
{
	memset(request, 0, sizeof(*request));
	if ( strlen(state->weights.pack_sha256) != SPARK_STAGE_RUNNER_DIGEST_HEX || state->rank_pack_path == 0 ||
		strlen(state->rank_pack_path) >= sizeof(request->pack_path) || state->weights.socket_path == 0 || state->weights.socket_path[0] == '\0' || state->weights.read_only > 1u )
	{ fprintf(stderr, "sparkpipe_stage_runner: weightd attach needs the pack digest and the weightd socket\n"); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	memcpy(request->identity.pack_sha256, state->weights.pack_sha256, SPARK_STAGE_RUNNER_DIGEST_HEX);
	snprintf(request->identity.model, sizeof(request->identity.model), "%s", state->model_interface->weightd_model);
	snprintf(request->identity.revision, sizeof(request->identity.revision), "%s", state->model_interface->weightd_revision);
	request->identity.abi_version = SPARK_WEIGHTD_IPC_ABI_VERSION;
	request->identity.arena_bytes = state->geometry.pack_bytes;
	request->identity.topology = state->tp_degree;
	memcpy(request->pack_path, state->rank_pack_path, strlen(state->rank_pack_path) + 1u);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAttachPack(SparkStageRunnerState *state, uint64_t cap)
{
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyPackOptions options;
	SparkStatus status = StageRunnerAttachRequest(state, &request);
	if ( status != SPARK_STATUS_OK ) return status;
	memset(&options, 0, sizeof(options));
	options.expert_pool_cap_bytes = cap; options.timeout_nanoseconds = SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS;
	options.read_only = state->weights.read_only; options.manifest_check = StageRunnerManifestCheck; options.manifest_check_context = state;
	status = SparkWeightdLazyPackCreate(state->weights.socket_path, &request, &options, &state->lazy_pack);
	if ( status != SPARK_STATUS_OK ) fprintf(stderr, "sparkpipe_stage_runner: lazy startup failed status=%d (fail-closed, no eager fallback)\n", (int)status);
	return status;
}

static SparkStatus StageRunnerAttachWeights(SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	state->weights = configuration->weights; state->rank_pack_path = configuration->rank_pack_path;
	state->pass_pool_cap_bytes = configuration->streamed_prefill.expert_pool_cap_bytes;
	state->kv_pool_hold = configuration->kv_pool_hold; state->kv_pool_context = configuration->kv_pool_context;
	if ( state->pass_pool_cap_bytes != 0u && state->weights.expert_pool_cap_bytes != 0u )
	{
		fprintf(stderr, "sparkpipe_stage_runner: a lane that switches to a %llu-byte expert pool for its streamed prefills starts with the whole arena, not a %llu-byte cap\n",
			(unsigned long long)state->pass_pool_cap_bytes, (unsigned long long)state->weights.expert_pool_cap_bytes);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return StageRunnerAttachPack(state, state->weights.expert_pool_cap_bytes);
}

static SparkStatus StageRunnerCreateCollective(SparkStageRunnerState *state, const SparkStageRunnerConfiguration *configuration)
{
	SparkTpDeviceCollectiveConfig device_config;
	SparkStatus status;
	if ( configuration->device_collective == 0 ) return configuration->tp_degree > 1u ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
	if ( configuration->device_collective->local_hidden_dimension != state->geometry.hidden )
	{
		fprintf(stderr, "sparkpipe_stage_runner: device collective width %u != model hidden %u\n", configuration->device_collective->local_hidden_dimension, state->geometry.hidden);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	device_config = *configuration->device_collective;
	if ( device_config.backend_kind == SPARK_TP_DEVICE_COLLECTIVE_BACKEND_HIDDEN_TRANSPORT )
	{
		device_config.combine_bf16_function = StageRunnerCombineBf16; device_config.combine_tp4_bf16_function = StageRunnerCombineTp4Bf16;
		device_config.combine_u64_max_function = StageRunnerCombineU64Max; device_config.combine_gather_bf16_function = StageRunnerCombineGatherBf16;
		device_config.combine_fused_bf16_function = StageRunnerCombineSumRanksF32; device_config.combine_context = state;
	}
	if ( (status = SparkTpDeviceCollectiveCreate(&device_config, &state->device_collective)) != SPARK_STATUS_OK ) return status;
	SparkTpMeshFastLaunchersInstall();
	state->device_collective_created = 1;
	state->device_collective_deferred = device_config.wait_mode == SPARK_TP_DEVICE_COLLECTIVE_WAIT_HARDWARE ? 1u : 0u;
	if ( state->lazy_pack != 0 && state->lazy_pack->attached.mesh_send_buffer_addr != 0 )
		status = SparkTpDeviceCollectivePrepareReceiveBf16(&state->device_collective, (void *)(uintptr_t)state->lazy_pack->attached.mesh_send_buffer_addr, 0u,0u,0u,0u);
	if ( (status == SPARK_STATUS_OK || status == SPARK_STATUS_BUSY) && state->device_collective_deferred != 0u )
		status = StageRunnerMeshReady(state, device_config.tp_rank, device_config.connect_timeout_milli);
	if ( status == SPARK_STATUS_OK && state->tp_degree >= STAGE_RUNNER_SPLIT_SUM_MIN_DEGREE )
	{
		state->sum_share_elements = (uint64_t)device_config.max_active_sequence_count * state->geometry.hidden / state->tp_degree;
		if ( state->sum_share_elements != 0u && SparkGpuMalloc((void **)&state->sum_share, (size_t)state->sum_share_elements * sizeof(uint16_t)) != SPARK_GPU_SUCCESS )
		{ state->sum_share = 0; state->sum_share_elements = 0u; status = SPARK_STATUS_CAPACITY_EXCEEDED; }
	}
	if ( status == SPARK_STATUS_OK ) StageRunnerSumSelection(state, device_config.max_active_sequence_count);
	return status;
}

static SparkStatus StageRunnerSliceHead(SparkStageRunnerState *state, const SparkStageRunner *runner)
{
	if ( runner->owns_embedding != 0u && StageRunnerSlice(state, state->geometry.embed_offset, state->geometry.embed_bytes, &state->embed_weight) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( runner->owns_final_head == 0u ) return SPARK_STATUS_OK;
	if ( (state->geometry.head_prenormed == 0u && StageRunnerSlice(state, state->geometry.head_norm_offset, state->geometry.head_norm_bytes, &state->head_norm_weight) != SPARK_STATUS_OK) ||
		StageRunnerSlice(state, state->geometry.head_offset, state->geometry.head_bytes, &state->head_weight) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateHead(SparkStageRunnerState *state, const SparkStageRunner *runner)
{
	const uint64_t shard_rows = state->vocab_slice_rows, dim = state->geometry.hidden;
	const uint64_t scratch_rows = state->head_capacity < 64u ? state->head_capacity : 64u;
	if ( StageRunnerSliceHead(state, runner) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	if ( runner->owns_final_head == 0u ) return SPARK_STATUS_OK;
	state->head_scratch_capacity = (uint32_t)scratch_rows; if ( (dim % 256u) != 0u ) return SPARK_STATUS_OK;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->head_certified_fp8_payload, shard_rows * dim },
		{ (void **)&state->head_certified_fp8_scale_f32, shard_rows * (dim / 32u) * sizeof(float) },
		{ (void **)&state->head_certified_fp8_norm_f32, shard_rows * (dim / 32u) * sizeof(float) },
		{ &state->head_certified_scratch, SparkHeadCertifiedFp8ScratchBytes(shard_rows,dim) * scratch_rows },
		{ (void **)&state->head_certified_candidates, SparkHeadCertifiedFp8CandidateBytes(shard_rows) * scratch_rows },
		{ (void **)&state->head_screened_count, sizeof(uint32_t) * scratch_rows }
	};
	if ( !StageRunnerGpuAllocList(specs, 6u) )
	{ fprintf(stderr, "sparkpipe_stage_runner: certified head buffers for %llu rows do not fit\n", (unsigned long long)shard_rows); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( SparkLmHostLaunchHeadCertifiedFp8Quantize(0,state->head_weight,state->head_certified_fp8_payload,state->head_certified_fp8_scale_f32,
			state->head_certified_fp8_norm_f32,(uint32_t)shard_rows,(uint32_t)dim) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS )
	{ fprintf(stderr, "sparkpipe_stage_runner: certified head quantize failed rows=%llu\n", (unsigned long long)shard_rows); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateBuffers(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration)
{
	const uint64_t rows = configuration->max_input_row_count, hidden = state->geometry.hidden, head_rows = state->head_capacity;
	const uint64_t input_width = state->geometry.input_width > hidden ? state->geometry.input_width : hidden;
	SparkStatus status;
	state->head_tiles = (state->vocab_slice_rows + LM_STAGE_HEAD_TILE - 1u) / LM_STAGE_HEAD_TILE;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->hidden, rows * input_width * sizeof(uint16_t) },
		{ (void **)&state->head_normed, head_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->head_maxloc, head_rows * sizeof(uint64_t) },
		{ (void **)&state->head_candidate_token, head_rows * state->head_tiles * sizeof(*state->head_candidate_token) },
		{ (void **)&state->head_candidate_score, head_rows * state->head_tiles * sizeof(*state->head_candidate_score) },
		{ (void **)&state->output_token, rows * sizeof(*state->output_token) },
		{ (void **)&state->output_score, rows * sizeof(*state->output_score) },
		{ (void **)&state->head_hidden, head_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->head_token, head_rows * sizeof(*state->head_token) },
		{ (void **)&state->head_score, head_rows * sizeof(*state->head_score) },
		{ (void **)&state->positions, sizeof(*state->positions) },
		{ (void **)&state->token_ids_device, rows * sizeof(*state->token_ids_device) },
		{ (void **)&state->context_length, sizeof(*state->context_length) },
		{ (void **)&state->sequence_of_row, sizeof(*state->sequence_of_row) },
		{ (void **)&state->recurrent_index, sizeof(*state->recurrent_index) }
	};
	if ( !StageRunnerGpuAllocList(specs, 15u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( (status = StageRunnerPrepareOutputs(state, runner, configuration)) != SPARK_STATUS_OK ) return status;
	const uint64_t seqs = configuration->max_active_sequence_count, token_host_words = rows + seqs + (seqs + 1u) + rows;
	if ( SparkGpuHostAlloc((void **)&state->output_token_host, rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->output_score_host, rows * sizeof(float), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->token_ids_host, token_host_words * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS ||
		SparkGpuMalloc((void **)&state->chain_step_device, sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuMemset(state->chain_step_device, 0, sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->verify_kept_host = state->token_ids_host + rows; state->verify_path_begin_host = state->verify_kept_host + seqs;
	state->verify_path_rows_host = state->verify_path_begin_host + seqs + 1u; state->chain_step_dirty = 0u;
	state->mark_count = state->geometry.total_layers + 1u;
	state->layer_event = (SparkGpuEvent *)calloc(state->mark_count, sizeof(SparkGpuEvent));
	state->layer_host_ns = (uint64_t *)calloc(state->mark_count, sizeof(uint64_t));
	state->layer_gpu_ms = (double *)calloc(state->mark_count, sizeof(double));
	state->layer_enqueue_ms = (double *)calloc(state->mark_count, sizeof(double));
	state->layer_lag_ms = (double *)calloc(state->mark_count, sizeof(double));
	state->layer_round_ms = (double *)calloc(state->mark_count, sizeof(double));
	if ( state->layer_event == 0 || state->layer_host_ns == 0 || state->layer_gpu_ms == 0 || state->layer_enqueue_ms == 0 || state->layer_lag_ms == 0 || state->layer_round_ms == 0 )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerLeaseRecord(void *context, SparkWeightdMap *map, uint64_t identifier)
{ return SparkWeightdMapRecordCompletion(map, identifier, ((SparkStageRunnerState *)context)->stream); }

static SparkStatus StageRunnerLeaseAheadGate(SparkStageRunnerState *state)
{
	const uint32_t routes = STAGE_RUNNER_LEASE_AHEAD_ROUTES * state->geometry.experts;
	uint64_t widest, pool_chunks;
	const SparkStatus status = SparkWeightdLeaseSetsFit(&state->lazy_pack->manifest, &state->lazy_pack->attached, state->geometry.total_layers, STAGE_RUNNER_LEASE_SETS, &widest, &pool_chunks);
	if ( status != SPARK_STATUS_OK ) return status;
	state->lease_ahead = widest <= pool_chunks ? 1u : 0u;
	if ( pool_chunks == UINT64_MAX )
		fprintf(stderr, "STAGE-LEASE-AHEAD on: a wave with at least %u routes leases each layer's experts before its router; two layers hold %llu chunks of a whole-arena pool\n", routes, (unsigned long long)widest);
	else
		fprintf(stderr, "STAGE-LEASE-AHEAD %s: a wave with at least %u routes %s; two layers hold %llu chunks, the pool %llu\n",
			state->lease_ahead != 0u ? "on" : "off", routes,
			state->lease_ahead != 0u ? "leases each layer's experts before its router" : "leases routed experts after the router because two whole layers do not fit the pool",
			(unsigned long long)widest, (unsigned long long)pool_chunks);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerCreateLeases(SparkStageRunnerState *state)
{
	SparkStatus status;
	if ( state->geometry.experts == 0u ) return SPARK_STATUS_OK;
	if ( state->geometry.expert_w1_offset == 0 || state->geometry.expert_w2_offset == 0 || state->lazy_pack == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( (status = SparkWeightdLeaseSetsCreate(STAGE_RUNNER_LEASE_SETS, state->geometry.experts + 1u, StageRunnerLeaseRecord, state, &state->lease_sets)) != SPARK_STATUS_OK ) return status;
	state->lease_keys = (SparkWeightdExpertKey *)calloc(state->geometry.experts + 1u, sizeof(SparkWeightdExpertKey));
	state->group_offset_host = (uint32_t *)malloc((state->geometry.experts + 1u) * sizeof(uint32_t));
	if ( state->lease_keys == 0 || state->group_offset_host == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return StageRunnerLeaseAheadGate(state);
}

static SparkStatus StageRunnerCreateLanes(SparkStageRunnerState *state);
static void StageRunnerDestroyLanes(SparkStageRunnerState *state);
static void StageRunnerRowStateService(void *context, uint32_t layer, uint32_t phase) { (void)context; (void)layer; (void)phase; }

static uint64_t StageRunnerMemInfo(uint64_t *total_out)
{
	FILE *file = fopen("/proc/meminfo", "r");
	char line[128];
	unsigned long long avail_kib = 0ull, total_kib = 0ull;
	if ( total_out != 0 ) *total_out = 0u;
	if ( file == 0 ) return 0u;
	while ( fgets(line, sizeof(line), file) != 0 )
	{
		if ( avail_kib == 0ull ) (void)sscanf(line, "MemAvailable: %llu kB", &avail_kib);
		if ( total_out != 0 && total_kib == 0ull ) (void)sscanf(line, "MemTotal: %llu kB", &total_kib);
		if ( avail_kib != 0ull && (total_out == 0 || total_kib != 0ull) ) break;
	}
	fclose(file);
	if ( total_out != 0 ) *total_out = (uint64_t)total_kib * 1024u;
	return (uint64_t)avail_kib * 1024u;
}

static void StageRunnerMemoryMark(SparkStageRunnerState *state, const char *phase, uint32_t rows)
{
	const uint64_t available = StageRunnerMemInfo(0);
	size_t device_free = 0u, device_total = 0u;
	if ( available == 0u ) return;
	if ( SparkGpuMemGetInfo(&device_free, &device_total) != SPARK_GPU_SUCCESS ) { (void)SparkGpuGetLastError(); device_free = 0u; }
	fprintf(stderr, "STAGE-MEMORY rank=%u phase=%s rows=%u mem_available=%llu used_since_last=%lld cuda_free=%llu active_graphs=%u graph_bytes=%llu keep_graphs=%u keep_graph_bytes=%llu\n",
		state->tp_rank, phase, rows, (unsigned long long)available, state->memory_mark_available == 0u ? 0ll : (long long)state->memory_mark_available - (long long)available,
		(unsigned long long)device_free, state->graph_active_count, (unsigned long long)state->graph_total_bytes, state->keep_graph_active_count, (unsigned long long)state->keep_graph_total_bytes);
	state->memory_mark_available = available;
}

static SparkStatus StageRunnerStartupMark(SparkStageRunnerState *state, const char *phase)
{
	char what[96];
	StageRunnerMemoryMark(state, phase, 0u);
	snprintf(what, sizeof(what), "rank %u startup after %s", state->tp_rank, phase);
	const SparkStatus status = SparkWeightdNodeMemoryAdmit(SPARK_WEIGHTD_MEMINFO_PATH, 0u, what, state->model_interface->weightd_model);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAdoptQueue(SparkStageRunnerState *state)
{
	SparkStatus status = SparkDeviceInitialize(0);
	const SparkDeviceProperties *properties;
	if ( status == SPARK_STATUS_DUPLICATE ) status = SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceQueueAdopt(&state->queue, (void *)state->stream, "stage runner");
	if ( status != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: the device API cannot adopt the execution stream: %s %s\n", SparkDeviceLastError()->operation, SparkDeviceLastError()->text); return status; }
	properties = SparkDeviceGetProperties();
	state->programs = strcmp(properties->backend, "metal") != 0 ? 1u : 0u;
	if ( state->programs != 0u && (properties->properties & SPARK_DEVICE_PROPERTY_PROGRAMS) == 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: fatal: the %s device backend runs no programs, so decode steps would launch eagerly, which only the metal backend does by choice\n", properties->backend); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	return SPARK_STATUS_OK;
}

static uint64_t StageRunnerEnvU64(const char *name, uint64_t fallback, uint64_t cap)
{
	const char *text = getenv(name);
	char *end = 0;
	if ( text == 0 || text[0] == '\0' ) return fallback;
	errno = 0;
	const unsigned long long parsed = strtoull(text, &end, 10);
	if ( errno != 0 || end == text || *end != '\0' ) return fallback;
	return (uint64_t)parsed > cap ? cap : (uint64_t)parsed;
}

static uint32_t StageRunnerGraphMaxActive(void) { return (uint32_t)StageRunnerEnvU64("SPARK_STAGE_RUNNER_MAX_GRAPHS", STAGE_RUNNER_GRAPH_MAX_ACTIVE_DEFAULT, STAGE_RUNNER_GRAPH_SLOTS); }

SparkStatus SparkStageRunnerInitialize(SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration, const SparkStageRunnerModelInterface *model)
{
	SparkStageRunnerState *state;
	SparkStageRunnerModelOpen request;
	SparkStatus status;
	uint64_t mem_total = 0u;
	if ( runner == 0 || configuration == 0 || model == 0 || model->abi_version != SPARK_STAGE_RUNNER_MODEL_ABI_VERSION ||
		model->open == 0 || model->bind == 0 || model->close == 0 || model->step == 0 || model->weightd_model == 0 || model->weightd_revision == 0 ||
		configuration->abi_version != SPARK_STAGE_RUNNER_ABI_VERSION || configuration->stage_count == 0u || configuration->stage_index >= configuration->stage_count ||
		configuration->rank_pack_path == 0 || configuration->max_active_sequence_count == 0u || configuration->max_input_row_count == 0u ||
		(configuration->tp_degree > 1u && configuration->device_collective == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memset(runner, 0, sizeof(*runner));
	if ( (state = (SparkStageRunnerState *)calloc(1u, sizeof(*state))) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->tap_final_entry = UINT32_MAX;
	(void)StageRunnerMemInfo(&mem_total);
	state->graph_max_active = StageRunnerGraphMaxActive();
	state->graph_max_bytes = StageRunnerEnvU64("SPARK_STAGE_RUNNER_MAX_GRAPH_BYTES", STAGE_RUNNER_GRAPH_MAX_BYTES_DEFAULT, UINT64_MAX);
	state->graph_mem_floor_bytes = StageRunnerEnvU64("SPARK_STAGE_RUNNER_GRAPH_MEM_FLOOR_BYTES", mem_total / STAGE_RUNNER_GRAPH_MEM_FLOOR_DIV, UINT64_MAX);
	runner->abi_version = SPARK_STAGE_RUNNER_ABI_VERSION; runner->descriptor_bytes = SPARK_STAGE_RUNNER_BYTES;
	runner->flags = (configuration->flags & ~SPARK_STAGE_RUNNER_FLAG_OWN_PACK) | SparkStageRunnerImplementationFlags();
	runner->stage_index = configuration->stage_index; runner->stage_count = configuration->stage_count;
	runner->tp_degree = configuration->tp_degree; runner->tp_rank = configuration->tp_rank;
	runner->owns_embedding = configuration->stage_index == 0u ? 1u : 0u;
	runner->owns_final_head = configuration->stage_index + 1u == configuration->stage_count ? 1u : 0u;
	runner->private_state = state; runner->stats.abi_version = SPARK_STAGE_RUNNER_ABI_VERSION;
	runner->stats.descriptor_bytes = (uint32_t)sizeof(SparkStageRunnerStats);
	state->model_interface = model; state->tp_rank = configuration->tp_rank; state->tp_degree = configuration->tp_degree;
	state->stream = (SparkGpuStream)configuration->execution_stream; state->max_rows = configuration->max_input_row_count;
	state->head_capacity = configuration->head_row_capacity != 0u && configuration->head_row_capacity < state->max_rows ? configuration->head_row_capacity : state->max_rows;
	state->max_context = configuration->resident_sequence_capacity; state->multiprocessors = configuration->multiprocessors;
	state->sequence_capacity = configuration->max_active_sequence_count;
	state->services.context = state; state->services.round = StageRunnerRoundService; state->services.published = StageRunnerPublishedService;
	state->services.fail = StageRunnerFailService; state->services.expert_weights = StageRunnerExpertWeightsService;
	state->services.expert_weights_ahead = StageRunnerExpertWeightsAheadService; state->services.layer_done = StageRunnerLayerDoneService;
	state->services.row_state = StageRunnerRowStateService;
	request.configuration = configuration; request.services = &state->services; request.stream = configuration->execution_stream;
	status = StageRunnerStartupMark(state, "begin");
	if ( status == SPARK_STATUS_OK ) status = model->open(&request, &state->model, &state->geometry);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "model_open");
	if ( status == SPARK_STATUS_OK && (state->geometry.hidden == 0u || state->geometry.vocab == 0u || state->geometry.total_layers == 0u || state->geometry.hidden % 8u != 0u) )
		status = SPARK_STATUS_INVALID_ARGUMENT;
	if ( status == SPARK_STATUS_OK && model->layer != 0 )
	{
		if ( model->begin == 0 || model->end == 0 || model->frame_bytes == 0u || (model->wave == 0) != (model->wave_end == 0) || state->geometry.layer_count == 0u )
			status = SPARK_STATUS_INVALID_ARGUMENT;
		else if ( (state->step_frame = calloc(1u, model->frame_bytes)) == 0 ) status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if ( status == SPARK_STATUS_OK ) status = SparkStageRunnerStrayLoad(state, configuration->stray_working_set_path);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerAttachWeights(state, configuration);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "weights_attached");
	if ( status == SPARK_STATUS_OK && (status = model->bind(state->model, state->lazy_pack, &state->geometry)) != SPARK_STATUS_OK )
		fprintf(stderr, "sparkpipe_stage_runner: %s weight bind failed status=%d\n", model->tag, (int)status);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "model_bound");
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateLeases(state);
	if ( status == SPARK_STATUS_OK )
	{
		state->vocab = state->geometry.vocab;
		state->vocab_slice_rows = state->geometry.head_rows != 0u ? state->geometry.head_rows : state->geometry.embed_rows != 0u ? state->geometry.embed_rows : state->vocab;
		if ( (runner->owns_embedding != 0u && (state->geometry.embed_rows == 0u || state->geometry.embed_rows > state->vocab)) ||
			(runner->owns_final_head != 0u && (state->geometry.head_rows == 0u || state->geometry.head_rows > state->vocab)) ||
			(state->geometry.embed_rows != 0u && state->geometry.head_rows != 0u && state->geometry.embed_rows != state->geometry.head_rows) )
		{ fprintf(stderr, "sparkpipe_stage_runner: vocab shard rows embed=%u head=%u vocab=%u do not agree\n", state->geometry.embed_rows, state->geometry.head_rows, state->vocab); status = SPARK_STATUS_PARSE_ERROR; }
		else if ( state->geometry.embed_alias_count != 0u && (state->geometry.embed_alias_first >= state->vocab ||
			state->geometry.embed_alias_count > state->vocab - state->geometry.embed_alias_first || state->geometry.embed_alias_row >= state->vocab ||
			state->geometry.embed_alias_row - state->geometry.embed_alias_first < state->geometry.embed_alias_count) )
		{ fprintf(stderr, "sparkpipe_stage_runner: embedding alias of %u ids from %u onto row %u does not fit vocab %u\n", state->geometry.embed_alias_count, state->geometry.embed_alias_first, state->geometry.embed_alias_row, state->vocab); status = SPARK_STATUS_PARSE_ERROR; }
		else if ( configuration->output_vocabulary == 0u || configuration->output_vocabulary > state->vocab ||
			(runner->owns_final_head != 0u && configuration->output_vocabulary <= state->tp_rank * state->vocab_slice_rows) )
		{ fprintf(stderr, "sparkpipe_stage_runner: output vocabulary %u must be nonzero, within the model vocabulary %u and reach rank %u's head rows from %u\n", configuration->output_vocabulary, state->vocab, state->tp_rank, state->tp_rank * state->vocab_slice_rows); status = SPARK_STATUS_INVALID_ARGUMENT; }
		else if ( state->geometry.embed_gather != 0u && runner->owns_embedding != 0u && state->tp_degree > 1u && (uint64_t)state->geometry.embed_rows * state->tp_degree != state->vocab )
		{ fprintf(stderr, "sparkpipe_stage_runner: gathering the embedding needs %u even shards of the %u-row vocabulary, not %u rows a rank\n", state->tp_degree, state->vocab, state->geometry.embed_rows); status = SPARK_STATUS_PARSE_ERROR; }
		else
		{
			state->output_vocab = configuration->output_vocabulary;
			state->head_output_rows = state->output_vocab - state->tp_rank * state->vocab_slice_rows < state->vocab_slice_rows ? state->output_vocab - state->tp_rank * state->vocab_slice_rows : state->vocab_slice_rows;
			state->embed_gather = state->geometry.embed_gather != 0u && runner->owns_embedding != 0u && state->tp_degree > 1u ? 1u : 0u;
		}
	}
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateCollective(state, configuration);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "collective");
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateHead(state, runner);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "head");
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateBuffers(state, runner, configuration);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerStartupMark(state, "buffers");
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateLanes(state);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerAdoptQueue(state);
	if ( status != SPARK_STATUS_OK ) { SparkStageRunnerDestroy(runner); SPARK_FAIL(status); }
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerAllocateDistribution(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerConfiguration *configuration)
{
	const uint64_t rows = state->head_capacity, slice = state->vocab_slice_rows, hidden = state->geometry.hidden, gather_rows = configuration->max_input_row_count;
	state->distribution_capacity = 0u;
	if ( runner->owns_final_head == 0u || state->head_weight == 0 ) return SPARK_STATUS_OK;
	if ( slice == 0u || (uint64_t)state->vocab > slice * runner->tp_degree )
	{ fprintf(stderr, "sparkpipe_stage_runner: distribution refused: vocab %u exceeds %u ranks of %llu head rows\n", state->vocab, runner->tp_degree, (unsigned long long)slice); SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR); }
	state->distribution_sub_rows = 1u;
	state->distribution_chunk_rows = (uint32_t)(rows < 32u ? rows : 32u);
	if ( runner->tp_degree > 1u && state->device_collective_created != 0 )
	{
		const uint32_t elements = 2u * (uint32_t)slice;
		uint32_t sub_rows;
		for ( sub_rows = 1u; sub_rows <= elements && (elements % sub_rows != 0u || elements / sub_rows > hidden); ++sub_rows ) ;
		state->distribution_sub_rows = sub_rows;
		state->distribution_chunk_rows = sub_rows <= elements ? (uint32_t)(gather_rows / sub_rows < state->distribution_chunk_rows ? gather_rows / sub_rows : state->distribution_chunk_rows) : 0u;
		if ( state->distribution_chunk_rows == 0u )
		{ fprintf(stderr, "sparkpipe_stage_runner: distribution refused: a %llu-token logit row needs %u collective rows and %llu are configured\n", (unsigned long long)slice, sub_rows, (unsigned long long)rows); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	}
	const uint64_t full = runner->tp_degree > 1u ? (uint64_t)runner->tp_degree * state->distribution_chunk_rows * slice : 0u;
	const StageRunnerGpuAllocSpec specs[] = {
		{ (void **)&state->distribution_rows, rows * sizeof(uint32_t) },
		{ (void **)&state->distribution_positions, rows * sizeof(uint32_t) },
		{ (void **)&state->distribution_rules, rows * sizeof(SparkRowSampling) },
		{ (void **)&state->distribution_logprobs, rows * SPARK_SAMPLING_MAX_LOGPROBS * sizeof(SparkSamplingLogprob) },
		{ (void **)&state->distribution_hidden, (uint64_t)state->distribution_chunk_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->distribution_normed, (uint64_t)state->distribution_chunk_rows * hidden * sizeof(uint16_t) },
		{ (void **)&state->distribution_logits, (uint64_t)state->distribution_chunk_rows * slice * sizeof(float) },
		{ (void **)&state->distribution_gathered, full * sizeof(float) }
	};
	if ( !StageRunnerGpuAllocList(specs, 8u) ||
		SparkGpuHostAlloc((void **)&state->distribution_rows_host, rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->distribution_positions_host, rows * sizeof(uint32_t), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->distribution_rules_host, rows * sizeof(SparkRowSampling), SPARK_GPU_HOST_ALLOC_DEFAULT) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	state->distribution_capacity = (uint32_t)rows;
	if ( state->model_interface->keep_rows != 0 )
	{
		const StageRunnerGpuAllocSpec vspecs[] = {
			{ (void **)&state->verify_kept, (uint64_t)configuration->max_active_sequence_count * sizeof(uint32_t) },
			{ (void **)&state->verify_path_rows, (uint64_t)configuration->max_input_row_count * sizeof(uint32_t) },
			{ (void **)&state->verify_path_begin, ((uint64_t)configuration->max_active_sequence_count + 1u) * sizeof(uint32_t) }
		};
		if ( !StageRunnerGpuAllocList(vspecs, 3u) ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->verify_kept_capacity = configuration->max_active_sequence_count; state->verify_path_capacity = configuration->max_input_row_count;
	}
	return SPARK_STATUS_OK;
}

static uint32_t StageRunnerRowSeen(uint64_t *seen, uint32_t words, uint32_t row)
{
	const uint32_t word = row >> 6;
	const uint64_t bit = UINT64_C(1) << (row & 63u);
	if ( word >= words ) return 2u;
	if ( (seen[word] & bit) != 0u ) return 1u;
	seen[word] |= bit;
	return 0u;
}

static SparkStatus StageRunnerValidateDistribution(const SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	uint64_t seen[64];
	uint32_t logprobs = 0u;
	const uint32_t words = (dispatch->row_count + 63u) >> 6;
	if ( dispatch->distribution_count == 0u ) return SPARK_STATUS_OK;
	if ( runner->owns_final_head == 0u || state->distribution_capacity == 0u || dispatch->distribution_count > dispatch->row_count ||
		dispatch->distribution_count > state->distribution_capacity || dispatch->distribution_rows == 0 || dispatch->distribution_positions == 0 || dispatch->distribution_rules == 0 )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( words <= 64u ) memset(seen, 0, (size_t)words * sizeof(uint64_t));
	for ( uint32_t entry = 0u; entry < dispatch->distribution_count; ++entry )
	{
		const uint32_t row = dispatch->distribution_rows[entry];
		if ( row >= dispatch->row_count || SparkSamplingRuleValid(&dispatch->distribution_rules[entry]) == 0u ||
			SparkSamplingRuleNeedsDistribution(&dispatch->distribution_rules[entry]) == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( words <= 64u )
		{
			if ( StageRunnerRowSeen(seen, words, row) != 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		else
			for ( uint32_t other = 0u; other < entry; ++other )
				if ( dispatch->distribution_rows[other] == row ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		logprobs |= dispatch->distribution_rules[entry].logprobs;
	}
	return logprobs != 0u && dispatch->distribution_logprobs == 0 ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSampleDistribution(SparkStageRunnerState *state, const float *logits, uint64_t shard_stride, uint32_t row_stride,
	uint32_t shard_tokens, uint32_t first, uint32_t rows, SparkGpuStream stream)
{
	LmSampleVocab vocab;
	LmSampleRows sample;
	vocab.logits = logits; vocab.shard_stride = shard_stride; vocab.row_stride = row_stride; vocab.shard_tokens = shard_tokens; vocab.vocabulary = state->output_vocab;
	sample.rules = state->distribution_rules + first; sample.positions = state->distribution_positions + first; sample.source_rows = state->distribution_rows + first;
	sample.greedy_tokens = state->output_token; sample.logprob_rows = 0; sample.token_out = state->output_token; sample.logit_out = 0;
	sample.logprobs_out = state->distribution_logprobs + (uint64_t)first * SPARK_SAMPLING_MAX_LOGPROBS; sample.rows = rows;
	return LmSampleRowsLaunchPtr(&vocab, &sample, STAGE_RUNNER_SAMPLE_THREADS, stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerDistributionUpload(SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, SparkGpuStream stream)
{
	const uint32_t count = dispatch->distribution_count;
	if ( count == 0u ) return SPARK_STATUS_OK;
	memcpy(state->distribution_rows_host, dispatch->distribution_rows, (size_t)count * sizeof(uint32_t));
	memcpy(state->distribution_positions_host, dispatch->distribution_positions, (size_t)count * sizeof(uint32_t));
	memcpy(state->distribution_rules_host, dispatch->distribution_rules, (size_t)count * sizeof(SparkRowSampling));
	if ( SparkGpuMemcpyAsync(state->distribution_rows, state->distribution_rows_host, (uint64_t)count * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(state->distribution_positions, state->distribution_positions_host, (uint64_t)count * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(state->distribution_rules, state->distribution_rules_host, (uint64_t)count * sizeof(SparkRowSampling), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerDistribution(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch, SparkGpuStream stream)
{
	const uint32_t count = dispatch->distribution_count, slice = state->vocab_slice_rows, tp = runner->tp_degree, hidden = state->geometry.hidden;
	SparkStatus status = SPARK_STATUS_OK;
	for ( uint32_t first = 0u, rows; status == SPARK_STATUS_OK && first < count; first += rows )
	{
		rows = count - first < state->distribution_chunk_rows ? count - first : state->distribution_chunk_rows;
		if ( LmStageRowsGather(state->distribution_rows + first, state->hidden, state->distribution_hidden, rows, hidden, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		const SparkGpuError norm_err = state->geometry.head_prenormed != 0u ? SPARK_GPU_SUCCESS :
			LmStageRmsNormDispatch(state->geometry.head_norm_f32, state->geometry.head_norm_round_first, rows, stream,
				state->distribution_hidden, state->head_norm_weight, state->distribution_normed, hidden, state->geometry.rms_epsilon);
		if ( norm_err != SPARK_GPU_SUCCESS ||
			LmStageHeadLogitsRows(rows, slice, stream, state->geometry.head_prenormed != 0u ? state->distribution_hidden : state->distribution_normed,
				state->head_weight, state->distribution_logits, hidden, slice) != SPARK_GPU_SUCCESS ||
			SparkGpuPeekAtLastError() != SPARK_GPU_SUCCESS ||
			LmStageSoftcap(state->distribution_logits, (uint64_t)rows * slice, state->geometry.logit_softcap, state->geometry.logit_scale, stream) != LM_LAUNCH_OK ||
			(state->model_interface->post_logits != 0 && state->model_interface->post_logits(state->model, state->distribution_logits, (uint64_t)rows * slice, stream) != SPARK_STATUS_OK) )
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( tp == 1u )
			status = StageRunnerSampleDistribution(state, state->distribution_logits, (uint64_t)rows * slice, slice, slice, first, rows, stream);
		else if ( state->device_collective_created != 0 )
		{
			SparkTpDeviceCollectiveSubmission submission;
			StageRunnerSubmissionInit(&submission, state->device_collective_deferred, state, stream, rows * state->distribution_sub_rows, state->distribution_logits, state->distribution_gathered, state->tp_next_ordinal++);
			submission.row_elements = 2u * slice / state->distribution_sub_rows;
			status = StageRunnerEnqueueGuarded(state, &submission, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 0u, 0u, 0u);
			if ( status == SPARK_STATUS_OK )
				status = StageRunnerSampleDistribution(state, state->distribution_gathered, (uint64_t)rows * slice, slice, slice, first, rows, stream);
		}
		else status = SPARK_STATUS_INTERNAL_ERROR;
	}
	return status;
}

static SparkStatus StageRunnerCheckResident(SparkStageRunnerState *state)
{
	const void *pool = 0;
	uint32_t resident = 0u;
	SparkStatus status;
	if ( state->lazy_pack == 0 || state->lazy_pack->map == 0 || state->resident != 0u ) return SPARK_STATUS_OK;
	status = SparkWeightdMapResident(state->lazy_pack->map, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &resident);
	if ( status == SPARK_STATUS_OK && resident != 0u ) status = SparkWeightdMapPool(state->lazy_pack->map, &pool);
	if ( status != SPARK_STATUS_OK || resident == 0u ) return status;
	if ( SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( (status = SparkStageRunnerReleaseLease(state)) != SPARK_STATUS_OK ) return status;
	state->resident_base = pool; state->resident = 1u;
	fprintf(stderr, "STAGE-RESIDENT every expert group is present in a fixed pool: per-layer expert leases are off\n");
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerChainBegin(SparkStageRunnerState *state, uint64_t request_id)
{
	SparkStatus status = StageRunnerVerifyCollectives(state, state->stream);
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 )
		status = SparkTpDeviceCollectiveChainKeyQueue(&state->device_collective, request_id, (void *)state->stream);
	return status;
}

static SparkStatus StageRunnerChainEnd(SparkStageRunnerState *state, SparkGpuStream stream)
{
	SparkStatus status = StageRunnerVerifyCollectives(state, stream);
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 )
		status = SparkTpDeviceCollectiveEndChain(&state->device_collective, stream);
	return status;
}

static void StageRunnerPhases(SparkStageRunnerState *state, uint32_t rank, const uint64_t *marks)
{
	for ( uint32_t p = 0u; p < 4u; ++p ) state->phase_ns[p] += marks[p + 1u] - marks[p];
	if ( ++state->phase_waves < 16u ) return;
	const double d = state->phase_waves * 1e6;
	fprintf(stderr, "STAGE-SUBMIT-PHASES rank=%u waves=%u setup_ms=%.1f enqueue_ms=%.1f outputs_ms=%.1f chain_end_ms=%.1f\n",
		rank, state->phase_waves, state->phase_ns[0] / d, state->phase_ns[1] / d, state->phase_ns[2] / d, state->phase_ns[3] / d);
	memset(state->phase_ns, 0, sizeof(state->phase_ns)); state->phase_waves = 0u;
}

#ifdef DEBUG
static uint32_t StageRunnerLayerMarksBegin(SparkStageRunnerState *state)
{
	state->layer_marks = 0u;
	for ( ; state->layer_events_created < state->mark_count; ++state->layer_events_created )
		if ( SparkGpuEventCreate(&state->layer_event[state->layer_events_created]) != SPARK_GPU_SUCCESS ) return 0u;
	for ( ; state->round_events_created < 2u * STAGE_RUNNER_ROUND_MARKS; ++state->round_events_created )
		if ( SparkGpuEventCreate(&state->round_event[state->round_events_created]) != SPARK_GPU_SUCCESS ) return 0u;
	state->round_marks = 0u; state->layer_marks = 1u; state->layer_mark_last = 0u;
	memset(state->layer_host_ns, 0, (size_t)state->mark_count * sizeof(uint64_t));
	StageRunnerLayerMark(state, 0u);
	return state->layer_marks;
}
#endif

static void StageRunnerLayerMarksEnd(SparkStageRunnerState *state, uint32_t rank)
{
	const uint32_t last = state->layer_mark_last;
	uint32_t index, order, top[4] = {0u, 0u, 0u, 0u}, starved = 0u;
	float gpu, since;
	state->layer_marks = 0u;
	if ( last == 0u || SparkGpuEventSynchronize(state->layer_event[last]) != SPARK_GPU_SUCCESS ) return;
	for ( index = 1u; index <= last; ++index )
	{
		if ( state->layer_host_ns[index] == 0u || SparkGpuEventElapsedTime(&gpu, state->layer_event[index - 1u], state->layer_event[index]) != SPARK_GPU_SUCCESS ||
			SparkGpuEventElapsedTime(&since, state->layer_event[0], state->layer_event[index]) != SPARK_GPU_SUCCESS ) return;
		state->layer_gpu_ms[index] += gpu;
		state->layer_enqueue_ms[index] += (double)(state->layer_host_ns[index] - state->layer_host_ns[index - 1u]) / 1e6;
		state->layer_lag_ms[index] += since - (double)(state->layer_host_ns[index] - state->layer_host_ns[0]) / 1e6;
	}
	for ( index = 0u; index < state->round_marks; ++index )
		if ( SparkGpuEventElapsedTime(&gpu, state->round_event[2u * index], state->round_event[2u * index + 1u]) == SPARK_GPU_SUCCESS && state->round_layer[index] < state->mark_count )
			state->layer_round_ms[state->round_layer[index]] += gpu;
	state->round_marks = 0u; state->layer_span_ms[0] += since;
	state->layer_span_ms[1] += (double)(state->layer_host_ns[last] - state->layer_host_ns[0]) / 1e6;
	if ( ++state->layer_waves < 16u ) return;
	for ( index = 1u; index <= last; ++index )
	{
		for ( order = 0u; order < 4u; ++order )
			if ( top[order] == 0u || state->layer_gpu_ms[index] > state->layer_gpu_ms[top[order]] )
			{ memmove(top + order + 1u, top + order, (3u - order) * sizeof(top[0])); top[order] = index; break; }
		if ( starved == 0u || state->layer_lag_ms[index] < state->layer_lag_ms[starved] ) starved = index;
	}
	fprintf(stderr, "STAGE-LAYER-MARKS rank=%u waves=%u layers=%u gpu_span_ms=%.1f host_span_ms=%.1f lease_ms=%.1f lease_wait_ms=%.1f leases=%u ahead_layers=%u starved=%u:%.1f top",
		rank, state->layer_waves, last, state->layer_span_ms[0] / state->layer_waves, state->layer_span_ms[1] / state->layer_waves,
		(double)state->lease_ns / 1e6 / state->layer_waves, (double)state->lease_wait_ns / 1e6 / state->layer_waves,
		state->lease_calls / state->layer_waves, state->lease_ahead_layers / state->layer_waves, starved - 1u, state->layer_lag_ms[starved] / state->layer_waves);
	for ( order = 0u; order < 4u && top[order] != 0u; ++order )
		fprintf(stderr, " %u:%.1f/%.1f/%.1f", top[order] - 1u, state->layer_gpu_ms[top[order]] / state->layer_waves,
			state->layer_enqueue_ms[top[order]] / state->layer_waves, state->layer_lag_ms[top[order]] / state->layer_waves);
	fprintf(stderr, "\nSTAGE-LAYER-GPU rank=%u ms", rank);
	for ( index = 1u; index <= last; ++index ) fprintf(stderr, "%c%.0f", index == 1u ? '=' : ',', state->layer_gpu_ms[index] / state->layer_waves);
	fprintf(stderr, "\nSTAGE-LAYER-LAG rank=%u ms", rank);
	for ( index = 1u; index <= last; ++index ) fprintf(stderr, "%c%.0f", index == 1u ? '=' : ',', state->layer_lag_ms[index] / state->layer_waves);
	fprintf(stderr, "\nSTAGE-LAYER-ROUND rank=%u unmarked=%llu ms", rank, (unsigned long long)state->round_unmarked);
	for ( index = 1u; index <= last; ++index ) fprintf(stderr, "%c%.1f", index == 1u ? '=' : ',', state->layer_round_ms[index] / state->layer_waves);
	fprintf(stderr, "\n");
	const size_t mb = (size_t)state->mark_count * sizeof(double);
	memset(state->layer_round_ms, 0, mb); memset(state->layer_gpu_ms, 0, mb); memset(state->layer_enqueue_ms, 0, mb); memset(state->layer_lag_ms, 0, mb);
	memset(state->layer_span_ms, 0, sizeof(state->layer_span_ms)); state->round_unmarked = 0u; state->layer_waves = 0u;
}

static SparkStatus StageRunnerGatherEmbedding(SparkStageRunnerState *state, SparkGpuStream stream)
{
	const uint64_t bytes = (uint64_t)state->vocab * state->geometry.hidden * sizeof(uint16_t);
	if ( state->embed_table == 0 && SparkGpuMalloc((void **)&state->embed_table, bytes) != SPARK_GPU_SUCCESS )
	{ state->embed_table = 0; fprintf(stderr, "sparkpipe_stage_runner: %llu bytes for the gathered embedding table could not be allocated\n", (unsigned long long)bytes); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	const SparkStatus status = StageRunnerMarkedRound(state, 0u, stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_ALL,
		state->geometry.embed_rows, state->geometry.hidden, state->embed_weight, state->embed_table);
	if ( status == SPARK_STATUS_OK ) state->embed_gather = 2u;
	return status;
}

static SparkStatus StageRunnerEmbed(SparkStageRunnerState *state, const SparkStageRunner *runner, uint32_t rows, SparkGpuStream stream)
{
	if ( state->embed_gather == 2u )
		return LmStageEmbeddingWhole(state->embed_table, state->token_ids_device, state->hidden, rows, state->geometry.hidden, state->vocab,
			state->geometry.embed_alias_first, state->geometry.embed_alias_count, state->geometry.embed_alias_row, stream) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	const int32_t launched = state->geometry.embed_alias_count != 0u
		? LmStageEmbeddingAlias(state->embed_weight, state->token_ids_device, state->hidden, rows, state->geometry.hidden, runner->tp_rank * state->vocab_slice_rows,
			state->vocab_slice_rows, state->geometry.embed_alias_first, state->geometry.embed_alias_count, state->geometry.embed_alias_row, stream)
		: LmStageEmbedding(state->embed_weight, state->token_ids_device, state->hidden, rows, state->geometry.hidden, runner->tp_rank * state->vocab_slice_rows, state->vocab_slice_rows, stream);
	if ( launched != LM_LAUNCH_OK || StageRunnerReduceBf16(state, stream, state->hidden, rows) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerHeadRows(SparkStageRunnerState *state, const uint16_t *hidden, uint32_t *token, float *score, uint32_t rows, SparkGpuStream stream)
{
	SparkTpDeviceCollectiveSubmission submission;
	LmStageHeadRows head;
	LmStageHeadCertified certified;
	head.hidden_bf16 = hidden; head.normed_bf16 = state->geometry.head_prenormed != 0u ? (uint16_t *)hidden : state->head_normed;
	head.norm_weight = state->head_norm_weight; head.head_weight = state->head_weight; head.hidden = state->geometry.hidden;
	head.epsilon = state->geometry.rms_epsilon; head.norm_f32 = state->geometry.head_norm_f32; head.norm_round_first = state->geometry.head_norm_round_first;
	head.prenormed = state->geometry.head_prenormed; head.vocab_slice_rows = state->head_output_rows; head.rank_offset = state->tp_rank * state->vocab_slice_rows;
	head.candidate_score = state->head_candidate_score; head.candidate_token = state->head_candidate_token; head.output_token = token; head.output_score = score;
	certified.payload = state->head_certified_fp8_payload; certified.scale = state->head_certified_fp8_scale_f32; certified.norm = state->head_certified_fp8_norm_f32;
	certified.scratch = state->head_certified_scratch; certified.candidates = state->head_certified_candidates; certified.screened = state->head_screened_count;
	const uint32_t chunk_cap = state->head_scratch_capacity != 0u ? state->head_scratch_capacity : rows;
	for ( uint32_t first = 0u; first < rows; )
	{
		const uint32_t chunk = rows - first < chunk_cap ? rows - first : chunk_cap;
		head.hidden_bf16 = hidden + (uint64_t)first * head.hidden;
		head.normed_bf16 = state->geometry.head_prenormed != 0u ? (uint16_t *)head.hidden_bf16 : state->head_normed;
		head.output_token = token + first; head.output_score = score + first;
		const int32_t status = state->head_certified_fp8_payload != 0 ? LmStageHeadCertifiedSlicePtr(&head, &certified, chunk, stream) : LmStageHeadSlicePtr(&head, chunk, stream);
		if ( status != LM_LAUNCH_OK ) { fprintf(stderr, "sparkpipe_stage_runner: final head launch failed %d\n", status); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
		first += chunk;
	}
	if ( state->device_collective_created == 0 )
	{
		if ( LmStageSoftcap(score, rows, state->geometry.logit_softcap, state->geometry.logit_scale, stream) != LM_LAUNCH_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		return state->model_interface->post_logits != 0 ? state->model_interface->post_logits(state->model, score, rows, stream) : SPARK_STATUS_OK;
	}
	if ( LmStageMaxlocPack(score, token, state->head_maxloc, rows, stream) != LM_LAUNCH_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: head maxloc pack failed\n"); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	StageRunnerSubmissionInit(&submission, state->device_collective_deferred, state, stream, rows, state->head_maxloc, state->head_maxloc, state->tp_next_ordinal++);
	if ( SparkTpDeviceCollectiveEnqueue(&state->device_collective, &submission, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_MAX_U64) != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: head argmax collective enqueue failed\n"); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( LmStageMaxlocUnpack(state->head_maxloc, token, score, rows, stream) != LM_LAUNCH_OK ||
		LmStageSoftcap(score, rows, state->geometry.logit_softcap, state->geometry.logit_scale, stream) != LM_LAUNCH_OK ||
		(state->model_interface->post_logits != 0 && state->model_interface->post_logits(state->model, score, rows, stream) != SPARK_STATUS_OK) )
	{ fprintf(stderr, "sparkpipe_stage_runner: head maxloc unpack failed\n"); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerHeadArgmax(SparkStageRunnerState *state, const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	const uint32_t rows = in->rows, sequences = in->sequences;
	if ( state->head_last_rows == 0u || sequences >= rows || in->sequence_row_begin == 0 || in->sequence_row_indices == 0 )
		return StageRunnerHeadRows(state, state->hidden, state->output_token, state->output_score, rows, stream);
	if ( LmStageLastRowsGather(in->sequence_row_begin, in->sequence_row_indices, state->hidden, state->head_hidden, sequences, state->geometry.hidden, stream) != LM_LAUNCH_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	const SparkStatus status = StageRunnerHeadRows(state, state->head_hidden, state->head_token, state->head_score, sequences, stream);
	if ( status != SPARK_STATUS_OK ) return status;
	return LmStageLastRowsScatter(in->sequence_row_begin, in->sequence_row_indices, state->head_token, state->head_score,
		state->output_token, state->output_score, sequences, stream) == LM_LAUNCH_OK ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
}

static SparkStatus StageRunnerLaneExpertWeights(void *c, uint32_t l, const uint32_t *g, uint32_t r, const void **w1, const void **w2)
{ return StageRunnerExpertWeightsService(((StageRunnerLane *)c)->state, l, g, r, w1, w2); }
static SparkStatus StageRunnerLaneExpertWeightsAhead(void *c, uint32_t l, uint32_t r, const void **w1, const void **w2)
{ return StageRunnerExpertWeightsAheadService(((StageRunnerLane *)c)->state, l, r, w1, w2); }
static uint32_t StageRunnerLanePublished(void *c) { return StageRunnerPublishedService(((StageRunnerLane *)c)->state); }
static void StageRunnerLaneLayerDone(void *c, uint32_t l) { StageRunnerLane *lane = (StageRunnerLane *)c; if ( lane->index == 0u ) StageRunnerLayerDoneService(lane->state, l); }

static void StageRunnerLaneFail(void *context, SparkStatus status)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	StageRunnerLanes *lanes = &lane->state->lanes;
	pthread_mutex_lock(&lanes->lock);
	StageRunnerFailService(lane->state, status); lanes->failed = 1u; pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
}

static SparkStatus StageRunnerLaneFollow(StageRunnerLanes *lanes, StageRunnerLane *lane, const StageRunnerLane *leader)
{
	while ( lanes->failed == 0u && leader->finished == 0u && leader->epoch < lane->epoch ) pthread_cond_wait(&lanes->wake, &lanes->lock);
	if ( lanes->failed != 0u ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	return SparkGpuStreamWaitEvent(lane->stream, leader->epoch < lane->epoch ? leader->ready :
		leader->epoch_event[lane->epoch % STAGE_RUNNER_LANE_EPOCH_EVENTS], 0u) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static uint32_t StageRunnerLaneTurn(const StageRunnerLane *lane, const StageRunnerLane *other)
{
	if ( lane->holding != 0u ) return 1u;
	if ( other->holding != 0u ) return 0u;
	if ( other->finished != 0u || other->epoch > lane->epoch ) return 1u;
	if ( other->epoch < lane->epoch ) return 0u;
	return other->group_rounds > lane->group_rounds || (other->group_rounds == lane->group_rounds && lane->index == 0u) ? 1u : 0u;
}

static void StageRunnerLaneRowState(void *context, uint32_t layer, uint32_t phase)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	StageRunnerLanes *lanes = &lane->state->lanes;
	SparkStatus status = SPARK_STATUS_OK;
	(void)layer;
	if ( (lane->index == 0u) != (phase == SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN) ) return;
	pthread_mutex_lock(&lanes->lock);
	lane->epoch++; lane->group_rounds = 0u;
	if ( lane->index == 0u && SparkGpuEventRecord(lane->epoch_event[lane->epoch % STAGE_RUNNER_LANE_EPOCH_EVENTS], lane->stream) != SPARK_GPU_SUCCESS ) status = SPARK_STATUS_IO_ERROR;
	pthread_cond_broadcast(&lanes->wake);
	if ( status == SPARK_STATUS_OK && lane->index != 0u ) status = StageRunnerLaneFollow(lanes, lane, &lanes->lane[0]);
	if ( status != SPARK_STATUS_OK ) { StageRunnerFailService(lane->state, status); lanes->failed = 1u; pthread_cond_broadcast(&lanes->wake); }
	pthread_mutex_unlock(&lanes->lock);
}

static SparkStatus StageRunnerLaneRound(void *context, SparkDeviceQueue *stream_void, uint32_t operation, uint32_t stage,
	uint32_t rows, uint32_t row_elements, const void *local, void *full)
{
	StageRunnerLane *lane = (StageRunnerLane *)context;
	SparkStageRunnerState *state = lane->state;
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *other = &lanes->lane[lane->index ^ 1u];
	const uint32_t sb = stage & ~SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	SparkStatus status = SPARK_STATUS_OK;
	if ( (SparkGpuStream)stream_void != lane->stream || (sb == SPARK_STAGE_RUNNER_ROUND_FINISH) != (lane->holding != 0u) )
	{
		fprintf(stderr, "sparkpipe_stage_runner: lane %u refused a stage %u round (holding %u) on its stream %s\n", lane->index, sb,
			lane->holding, (SparkGpuStream)stream_void == lane->stream ? "yes" : "no");
		status = SPARK_STATUS_UNSUPPORTED;
	}
	pthread_mutex_lock(&lanes->lock);
	while ( status == SPARK_STATUS_OK && lanes->failed == 0u && StageRunnerLaneTurn(lane, other) == 0u ) pthread_cond_wait(&lanes->wake, &lanes->lock);
	if ( lanes->failed != 0u ) status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status == SPARK_STATUS_OK && sb != SPARK_STAGE_RUNNER_ROUND_FINISH && (SparkGpuEventRecord(lane->ready, lane->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamWaitEvent(state->stream, lane->ready, 0u) != SPARK_GPU_SUCCESS) ) status = SPARK_STATUS_IO_ERROR;
	if ( status == SPARK_STATUS_OK ) status = StageRunnerMarkedRound(state, lane->sum_flags, state->stream, operation, stage, rows, row_elements, local, full);
	lane->holding = status == SPARK_STATUS_OK && sb == SPARK_STAGE_RUNNER_ROUND_BEGIN ? 1u : 0u;
	if ( status == SPARK_STATUS_OK && lane->holding == 0u && (SparkGpuEventRecord(lane->landed, state->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamWaitEvent(lane->stream, lane->landed, 0u) != SPARK_GPU_SUCCESS) ) status = SPARK_STATUS_IO_ERROR;
	if ( lane->holding == 0u ) { lane->rounds++; lane->group_rounds++; }
	if ( status != SPARK_STATUS_OK ) lanes->failed = 1u;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
	return status;
}

static SparkStatus StageRunnerModelRun(SparkStageRunnerState *state, void *model, void *frame, const SparkStageRunnerStep *in, SparkGpuStream stream)
{
	const SparkStageRunnerModelInterface *table = state->model_interface;
	const uint32_t layers = state->geometry.layer_count;
	uint32_t more = 1u;
	SparkStatus status;
	if ( table->layer == 0 ) return table->step(model, in, stream);
	if ( (status = table->begin(model, in, frame, stream)) != SPARK_STATUS_OK ) return status;
	do
	{
		if ( table->wave != 0 ) { status = table->wave(model, frame, stream, &more); if ( status != SPARK_STATUS_OK || more == 0u ) break; }
		for ( uint32_t layer = 0u; layer < layers && status == SPARK_STATUS_OK; ++layer ) status = table->layer(model, frame, layer, stream);
		if ( status == SPARK_STATUS_OK && table->wave_end != 0 ) status = table->wave_end(model, frame, stream);
	} while ( status == SPARK_STATUS_OK && table->wave != 0 );
	return table->end(model, frame, status, stream);
}

static void StageRunnerLaneRun(StageRunnerLanes *lanes, StageRunnerLane *lane)
{
	SparkStatus status = StageRunnerModelRun(lane->state, lane->model, lane->frame, &lane->step, lane->stream);
	pthread_mutex_lock(&lanes->lock);
	if ( status == SPARK_STATUS_OK && SparkGpuEventRecord(lane->ready, lane->stream) != SPARK_GPU_SUCCESS ) status = SPARK_STATUS_IO_ERROR;
	lane->status = status; lane->finished = 1u;
	if ( status != SPARK_STATUS_OK ) lanes->failed = 1u;
	pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
}

static void *StageRunnerLaneWorker(void *argument)
{
	StageRunnerLanes *lanes = (StageRunnerLanes *)argument;
	uint64_t seen = 0u;
	(void)SparkGpuSetDevice(lanes->device);
	pthread_mutex_lock(&lanes->lock);
	for ( ;; )
	{
		while ( lanes->stop == 0u && lanes->job == seen ) pthread_cond_wait(&lanes->wake, &lanes->lock);
		if ( lanes->stop != 0u ) break;
		seen = lanes->job;
		pthread_mutex_unlock(&lanes->lock);
		StageRunnerLaneRun(lanes, &lanes->lane[1]);
		pthread_mutex_lock(&lanes->lock);
		lanes->job_done = seen; pthread_cond_broadcast(&lanes->wake);
	}
	pthread_mutex_unlock(&lanes->lock);
	return 0;
}

static void StageRunnerDestroyLanes(SparkStageRunnerState *state)
{
	StageRunnerLanes *lanes = &state->lanes;
	if ( lanes->created == 0u ) return;
	if ( lanes->worker_started != 0u )
	{
		pthread_mutex_lock(&lanes->lock); lanes->stop = 1u; pthread_cond_broadcast(&lanes->wake); pthread_mutex_unlock(&lanes->lock);
		(void)pthread_join(lanes->worker, 0); lanes->worker_started = 0u;
	}
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
	{
		StageRunnerLane *lane = &lanes->lane[i];
		if ( lane->stream != 0 ) (void)SparkGpuStreamDestroy(lane->stream);
		if ( lane->ready != 0 ) (void)SparkGpuEventDestroy(lane->ready);
		if ( lane->landed != 0 ) (void)SparkGpuEventDestroy(lane->landed);
		for ( uint32_t e = 0u; e < STAGE_RUNNER_LANE_EPOCH_EVENTS; ++e ) if ( lane->epoch_event[e] != 0 ) (void)SparkGpuEventDestroy(lane->epoch_event[e]);
		SparkGpuFree(lane->row_begin); SparkGpuFree(lane->context_length); free(lane->frame); lane->frame = 0;
	}
	if ( lanes->fork != 0 ) (void)SparkGpuEventDestroy(lanes->fork);
	if ( lanes->host_stage != 0 ) (void)SparkGpuFreeHost(lanes->host_stage);
	pthread_cond_destroy(&lanes->wake); pthread_mutex_destroy(&lanes->lock); memset(lanes, 0, sizeof(*lanes));
}

static SparkStatus StageRunnerCreateLanes(SparkStageRunnerState *state)
{
	StageRunnerLanes *lanes = &state->lanes;
	int least = 0, greatest = 0;
	if ( state->model_interface->lane == 0 || state->device_collective_created == 0 || state->device_collective_deferred == 0u ) return SPARK_STATUS_OK;
	if ( pthread_mutex_init(&lanes->lock, 0) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( pthread_cond_init(&lanes->wake, 0) != 0 ) { pthread_mutex_destroy(&lanes->lock); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	lanes->created = 1u; lanes->context_entries = state->sequence_capacity;
	if ( SparkGpuGetDevice(&lanes->device) != SPARK_GPU_SUCCESS || SparkGpuEventCreateWithFlags(&lanes->fork, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
		SparkGpuMallocHost((void **)&lanes->host_stage, 8u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
		SparkGpuDeviceGetStreamPriorityRange(&least, &greatest) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
	{
		StageRunnerLane *lane = &lanes->lane[i];
		lane->state = state; lane->index = i; lane->services.context = lane; lane->services.round = StageRunnerLaneRound;
		lane->services.published = StageRunnerLanePublished; lane->services.fail = StageRunnerLaneFail;
		lane->services.expert_weights = StageRunnerLaneExpertWeights; lane->services.expert_weights_ahead = StageRunnerLaneExpertWeightsAhead;
		lane->services.layer_done = StageRunnerLaneLayerDone; lane->services.row_state = StageRunnerLaneRowState;
		if ( state->model_interface->layer != 0 && (lane->frame = calloc(1u, state->model_interface->frame_bytes)) == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		if ( SparkGpuStreamCreateWithPriority(&lane->stream, SPARK_GPU_STREAM_NON_BLOCKING, i != 0u ? least : greatest + 1 < least ? greatest + 1 : greatest) != SPARK_GPU_SUCCESS ||
			SparkGpuEventCreateWithFlags(&lane->ready, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
			SparkGpuEventCreateWithFlags(&lane->landed, SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&lane->row_begin, 2u * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ||
			SparkGpuMalloc((void **)&lane->context_length, (uint64_t)lanes->context_entries * sizeof(uint32_t)) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		for ( uint32_t e = 0u; e < STAGE_RUNNER_LANE_EPOCH_EVENTS; ++e )
			if ( SparkGpuEventCreateWithFlags(&lane->epoch_event[e], SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( pthread_create(&lanes->worker, 0, StageRunnerLaneWorker, lanes) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	lanes->worker_started = 1u;
	return SPARK_STATUS_OK;
}

static uint32_t StageRunnerLanesSplit(const SparkStageRunnerState *state, const SparkStageRunnerStep *in)
{
	const uint32_t first = in->rows / 2u / STAGE_RUNNER_LANE_ALIGN * STAGE_RUNNER_LANE_ALIGN;
	const uint32_t floor = state->model_interface->chunk_rows > STAGE_RUNNER_LANE_MIN_ROWS ? state->model_interface->chunk_rows : STAGE_RUNNER_LANE_MIN_ROWS;
	if ( state->lanes.created == 0u || in->sequences != 1u || in->last_rows_only == 0u || in->host_positions == 0 || in->host_sequence_of_row == 0 ||
		(state->resident == 0u && state->geometry.experts != 0u) || first < floor || in->rows - first < floor || in->host_sequence_of_row[0] >= state->lanes.context_entries )
		return 0u;
	for ( uint32_t i = 1u; i < in->rows; ++i )
		if ( in->host_positions[i] != in->host_positions[0] + i || in->host_sequence_of_row[i] != in->host_sequence_of_row[0] ) return 0u;
	return first;
}

static SparkStatus StageRunnerLanesStep(SparkStageRunnerState *state, const SparkStageRunnerStep *in, uint32_t first, uint32_t flags, SparkGpuStream stream)
{
	StageRunnerLanes *lanes = &state->lanes;
	StageRunnerLane *a = &lanes->lane[0], *b = &lanes->lane[1];
	const uint32_t slot = in->host_sequence_of_row[0], second = in->rows - first;
	const uint64_t offset = (uint64_t)first * state->geometry.hidden;
	SparkStatus status = SPARK_STATUS_OK;
	lanes->host_stage[0] = 0u; lanes->host_stage[1] = first; lanes->host_stage[2] = 0u; lanes->host_stage[3] = second;
	lanes->host_stage[4] = in->host_positions[first - 1u] + 1u;
	if ( SparkGpuMemcpyAsync(a->row_begin, lanes->host_stage, 2u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(b->row_begin, lanes->host_stage + 2u, 2u * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(a->context_length, in->context_length, (uint64_t)lanes->context_entries * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemcpyAsync(a->context_length + slot, lanes->host_stage + 4u, sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuEventRecord(lanes->fork, stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamWaitEvent(a->stream, lanes->fork, 0u) != SPARK_GPU_SUCCESS || SparkGpuStreamWaitEvent(b->stream, lanes->fork, 0u) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	a->sum_flags = b->sum_flags = flags;
	a->step = *in; a->step.rows = first; a->step.context_length = a->context_length; a->step.sequence_row_begin = a->row_begin;
	a->step.gather_context = in->gather_context != 0u ? lanes->host_stage[4] : 0u;
	b->step = *in; b->step.rows = second; b->step.dispatch_row_offset = in->dispatch_row_offset + first; b->step.hidden_bf16 = in->hidden_bf16 + offset;
	b->step.positions = in->positions + first; b->step.sequence_of_row = in->sequence_of_row + first; b->step.sequence_row_begin = b->row_begin;
	b->step.token_ids = in->token_ids != 0 ? in->token_ids + first : 0; b->step.host_positions = in->host_positions + first;
	b->step.host_sequence_of_row = in->host_sequence_of_row + first;
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES && status == SPARK_STATUS_OK; ++i )
		status = state->model_interface->lane(state->model, i, &lanes->lane[i].step, &lanes->lane[i].services, &lanes->lane[i].model);
	if ( status == SPARK_STATUS_UNSUPPORTED ) { lanes->whole++; return StageRunnerModelRun(state, state->model, state->step_frame, in, stream); }
	if ( status != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_stage_runner: %s lane setup failed status=%d\n", state->model_interface->tag, (int)status); return status; }
	pthread_mutex_lock(&lanes->lock);
	lanes->turn = 0u; lanes->failed = 0u;
	for ( uint32_t i = 0u; i < SPARK_STAGE_RUNNER_LANES; ++i )
	{ lanes->lane[i].rounds = lanes->lane[i].epoch = lanes->lane[i].group_rounds = lanes->lane[i].holding = lanes->lane[i].finished = 0u; lanes->lane[i].status = SPARK_STATUS_OK; }
	lanes->job++; pthread_cond_broadcast(&lanes->wake);
	pthread_mutex_unlock(&lanes->lock);
	StageRunnerLaneRun(lanes, a);
	pthread_mutex_lock(&lanes->lock);
	while ( lanes->job_done != lanes->job ) pthread_cond_wait(&lanes->wake, &lanes->lock);
	pthread_mutex_unlock(&lanes->lock);
	status = a->status != SPARK_STATUS_OK ? a->status : b->status;
	if ( status == SPARK_STATUS_OK && (a->epoch != b->epoch || a->epoch == 0u) )
	{ fprintf(stderr, "sparkpipe_stage_runner: %s lanes fenced %u and %u row-state phases; a lane step must fence each layer's row state once\n", state->model_interface->tag, a->epoch, b->epoch); status = SPARK_STATUS_INTERNAL_ERROR; }
	if ( status == SPARK_STATUS_OK && (SparkGpuStreamWaitEvent(stream, a->ready, 0u) != SPARK_GPU_SUCCESS || SparkGpuStreamWaitEvent(stream, b->ready, 0u) != SPARK_GPU_SUCCESS) ) status = SPARK_STATUS_IO_ERROR;
	if ( status == SPARK_STATUS_OK && lanes->waves++ == 0u )
		fprintf(stderr, "STAGE-LANES rank=%u lanes=%u rows=%u split=%u+%u rounds=%u+%u fences=%u whole=%llu\n", state->tp_rank, SPARK_STAGE_RUNNER_LANES, in->rows, first, second, a->rounds, b->rounds, a->epoch, (unsigned long long)lanes->whole);
	return status;
}

static uint32_t StageRunnerStepSampled(const SparkStageRunnerState *state)
{ return state->step_dispatch != 0 && state->step_dispatch->distribution_count != 0u ? 1u : 0u; }

static SparkStatus StageRunnerStepRun(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	SparkStatus status = runner->owns_embedding != 0u ? StageRunnerEmbed(state, runner, in->rows, stream) : SPARK_STATUS_OK;
	if ( status != SPARK_STATUS_OK ) return status;
	const uint32_t first = StageRunnerLanesSplit(state, in);
	status = first != 0u ? StageRunnerLanesStep(state, in, first, flags, stream) : StageRunnerModelRun(state, state->model, state->step_frame, in, stream);
	if ( status != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_stage_runner: %s step failed status=%d\n", state->model_interface->tag, (int)status); return status; }
	if ( state->tap_slab_device != 0 && state->tap_final_entry != UINT32_MAX &&
		ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_tap_copy_bf16, 0, (state->geometry.hidden + 255u) / 256u, in->rows, 1u, 256u, stream,
			SG_P(in->hidden_bf16), SG_P(state->tap_slab_device + (uint64_t)state->tap_final_entry * (state->geometry.tap_width != 0u ? state->geometry.tap_width : state->geometry.hidden)),
			SG_U32(in->rows), SG_U32(state->geometry.hidden), SG_U64(state->tap_plan.row_stride_elements)) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( runner->owns_final_head != 0u && state->head_weight != 0 )
	{
		const SparkStageRunnerDispatch *dispatch = state->step_dispatch;
		status = StageRunnerHeadArgmax(state, in, stream);
		if ( status == SPARK_STATUS_OK && dispatch != 0 && dispatch->distribution_count != 0u ) status = StageRunnerDistribution(state, runner, dispatch, stream);
		if ( status != SPARK_STATUS_OK || dispatch == 0 ) return status;
		return ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_store_outputs_u32_f32, 0, (in->rows + 255u) / 256u, 1u, 1u, 256u, stream,
			SG_P(dispatch->output_token_ids), SG_P(dispatch->output_scores), SG_P(state->output_token), SG_P(state->output_score),
			SG_P(state->chain_step_device), SG_U32(in->rows)) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerStepBody(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	state->sum_flags = flags;
	const SparkStatus status = StageRunnerStepRun(state, runner, in, flags, stream);
	state->sum_flags = 0u;
	return status;
}

static uint32_t StageRunnerGraphSlotKey(const SparkStageRunnerStep *in)
{
	if ( in->graph_key == 0u ) return 0u;
	if ( in->rows > in->sequences )
	{
		if ( in->sequences > 1u && in->tree == 0u && (in->graph_key == 2u || in->commit == 0u) )
			return 2u + (in->sequences <= STAGE_RUNNER_GRAPH_VERIFY_LANES ? in->sequences : STAGE_RUNNER_GRAPH_VERIFY_LANES);
		if ( in->sequences == 1u && (in->graph_key == 2u || in->commit == 0u) ) return in->tree != 0u ? 3u : 2u;
	}
	return in->graph_key;
}

static uint32_t StageRunnerGraphSlot(uint32_t key, uint32_t rows, uint32_t sampled, uint32_t last_rows)
{ return (((last_rows != 0u ? 2u : 0u) + (sampled != 0u ? 1u : 0u)) * STAGE_RUNNER_GRAPH_KEYS + key - 1u) * STAGE_RUNNER_GRAPH_ROWS + rows - 1u; }

static uint32_t StageRunnerGraphCollectiveReady(const SparkStageRunnerState *state)
{ return state->device_collective_created != 0 ? (state->device_collective_deferred != 0u ? 1u : 0u) : (state->tp_degree == 1u ? 1u : 0u); }

static uint32_t StageRunnerGraphEligible(const SparkStageRunnerState *state, const SparkStageRunner *runner, uint32_t key, uint32_t rows, uint32_t sequences, uint32_t commit, uint32_t tree, uint32_t last_rows_only)
{
	const uint32_t verify_key = (key == 2u && state->model_interface->graph_key != 0) || (key == 1u && commit == 0u) ? 1u : 0u;
	const uint32_t shape = (key == 1u && rows == sequences) || (verify_key != 0u && rows > sequences && (sequences == 1u || (sequences > 1u && tree == 0u))) ? 1u : 0u;
	return last_rows_only == 0u && state->programs != 0u && state->graph_max_active != 0u && (state->resident != 0u || state->geometry.experts == 0u) && StageRunnerGraphCollectiveReady(state) != 0u &&
		runner->owns_embedding != 0u && runner->owns_final_head != 0u && state->head_weight != 0 && shape != 0u && rows <= STAGE_RUNNER_GRAPH_ROWS ? 1u : 0u;
}

static void StageRunnerGraphIdentity(const SparkStageRunnerStep *in, uint32_t ignores_gather, SparkStageRunnerStep *identity)
{
	memcpy(identity, in, sizeof(*identity));
	identity->host_positions = 0; identity->host_sequence_of_row = 0; identity->host_slots = 0; identity->host_parent_rows = 0;
	if ( in->graph_key == 2u || in->commit == 0u || ignores_gather != 0u ) { identity->gather_context = 0u; identity->gather_sequence = 0u; }
}

static void StageRunnerTapFree(SparkStageRunnerState *state)
{
	if ( state->tap_slab_host != 0 ) (void)SparkGpuFreeHost(state->tap_slab_host);
	if ( state->tap_chain_host != 0 ) (void)SparkGpuFreeHost(state->tap_chain_host);
	state->tap_slab_host = 0; state->tap_slab_device = 0; state->tap_chain_host = 0; state->tap_chain_device = 0;
	memset(&state->tap_plan, 0, sizeof(state->tap_plan)); state->tap_final_entry = UINT32_MAX;
}

static void StageRunnerDropProgramSlot(SparkDeviceQueue *queue, SparkDeviceProgram **prog, uint32_t *active, uint64_t *total_bytes,
	uint64_t *slot_bytes, uint64_t *last_use, uint32_t slot, const char *tag)
{
	if ( *prog == 0 ) return;
	if ( (queue != 0 && SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER) != SPARK_STATUS_OK) || SparkDeviceProgramDestroy(*prog) != SPARK_STATUS_OK )
	{ fprintf(stderr, "%s slot=%u %s: fatal, a decode program is still in use\n", tag, slot, SparkDeviceLastError()->text); abort(); }
	*prog = 0;
	if ( *active != 0u ) (*active)--;
	*total_bytes = *total_bytes >= *slot_bytes ? *total_bytes - *slot_bytes : 0u;
	*slot_bytes = 0u; *last_use = 0u;
}

static void StageRunnerProgramDrop(SparkStageRunnerState *state, uint32_t slot)
{ StageRunnerDropProgramSlot(state->queue, &state->graph_program[slot], &state->graph_active_count, &state->graph_total_bytes, &state->graph_bytes[slot], &state->graph_last_use[slot], slot, "STAGE-PROGRAM-DESTROY-FAILED"); }

static void StageRunnerKeepProgramDrop(SparkStageRunnerState *state, uint32_t slot)
{ StageRunnerDropProgramSlot(state->queue, &state->keep_graph_program[slot], &state->keep_graph_active_count, &state->keep_graph_total_bytes, &state->keep_graph_bytes[slot], &state->keep_graph_last_use[slot], slot, "STAGE-KEEP-PROGRAM-DESTROY-FAILED"); }

static void StageRunnerGraphDrop(SparkStageRunnerState *state)
{
	for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i ) { StageRunnerProgramDrop(state, i); state->graph_disabled[i] = 0u; }
	for ( uint32_t i = 0u; i < STAGE_RUNNER_KEEP_GRAPH_SLOTS; ++i ) { StageRunnerKeepProgramDrop(state, i); state->keep_graph_disabled[i] = 0u; state->keep_graph_noop[i] = 0u; }
}

static LmWeightPrefetchPlan *StageRunnerGraphPrefetch(SparkStageRunnerState *state, uint32_t slot)
{
	LmWeightPrefetchPlan *plan = &state->graph_prefetch[slot];
	if ( plan->device != 0 ) return plan;
	plan->host = (LmWeightPrefetchGroup *)calloc(LM_WEIGHT_PREFETCH_GROUPS, sizeof(LmWeightPrefetchGroup));
	if ( plan->host == 0 || SparkGpuMalloc((void **)&plan->device, (size_t)LM_WEIGHT_PREFETCH_GROUPS * sizeof(LmWeightPrefetchGroup)) != SPARK_GPU_SUCCESS )
	{ free(plan->host); memset(plan, 0, sizeof(*plan)); return 0; }
	plan->capacity = LM_WEIGHT_PREFETCH_GROUPS;
	return plan;
}

static void StageRunnerGraphPrefetchDrop(SparkStageRunnerState *state, uint32_t slot)
{
	LmWeightPrefetchPlan *plan = &state->graph_prefetch[slot];
	if ( plan->device != 0 ) (void)SparkGpuFree(plan->device);
	free(plan->host); memset(plan, 0, sizeof(*plan));
}

static void StageRunnerGraphPrefetchFree(SparkStageRunnerState *state)
{ for ( uint32_t i = 0u; i < STAGE_RUNNER_GRAPH_SLOTS; ++i ) StageRunnerGraphPrefetchDrop(state, i); }

static uint32_t StageRunnerFindLruVictim(SparkDeviceProgram *const *programs, const uint64_t *last_use, uint32_t count, uint32_t keep_slot)
{
	uint32_t victim = count;
	uint64_t oldest = UINT64_MAX;
	for ( uint32_t i = 0u; i < count; ++i )
		if ( i != keep_slot && programs[i] != 0 && last_use[i] < oldest ) { oldest = last_use[i]; victim = i; }
	return victim;
}

static uint32_t StageRunnerGraphMemPressure(const SparkStageRunnerState *state)
{
	const uint64_t total = state->graph_total_bytes + state->keep_graph_total_bytes;
	if ( state->graph_max_bytes != 0u && total >= state->graph_max_bytes ) return 1u;
	if ( state->graph_mem_floor_bytes != 0u ) { const uint64_t avail = StageRunnerMemInfo(0); if ( avail != 0u && avail < state->graph_mem_floor_bytes ) return 1u; }
	return 0u;
}

static void StageRunnerGraphEvictLru(SparkStageRunnerState *state, uint32_t keep_slot)
{
	while ( state->graph_max_active != 0u && (state->graph_active_count >= state->graph_max_active || (state->graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u)) )
	{
		const uint32_t victim = StageRunnerFindLruVictim(state->graph_program, state->graph_last_use, STAGE_RUNNER_GRAPH_SLOTS, keep_slot);
		if ( victim >= STAGE_RUNNER_GRAPH_SLOTS ) break;
		fprintf(stderr, "STAGE-GRAPH-EVICT victim=%u active=%u max=%u bytes=%llu total_bytes=%llu\n", victim, state->graph_active_count, state->graph_max_active,
			(unsigned long long)state->graph_bytes[victim], (unsigned long long)(state->graph_total_bytes + state->keep_graph_total_bytes));
		StageRunnerProgramDrop(state, victim); StageRunnerGraphPrefetchDrop(state, victim);
	}
	while ( state->keep_graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u )
	{
		const uint32_t victim = StageRunnerFindLruVictim(state->keep_graph_program, state->keep_graph_last_use, STAGE_RUNNER_KEEP_GRAPH_SLOTS, STAGE_RUNNER_KEEP_GRAPH_SLOTS);
		if ( victim >= STAGE_RUNNER_KEEP_GRAPH_SLOTS ) break;
		StageRunnerKeepProgramDrop(state, victim);
	}
}

static uint64_t StageRunnerGraphEstimateBytes(uint64_t avail_before, uint32_t nodes)
{
	const uint64_t avail_after = StageRunnerMemInfo(0), est = (uint64_t)nodes * SKL2_ALLREDUCE_GRAPH_BYTES_NODE_FLOOR;
	const uint64_t delta = avail_before > avail_after ? avail_before - avail_after : 0u;
	return delta > est ? delta : est;
}

static void StageRunnerGraphCapture(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	const uint64_t started = SparkMonotonicNs();
	const uint32_t rows = in->rows, slot_key = StageRunnerGraphSlotKey(in);
	const uint32_t slot = StageRunnerGraphSlot(slot_key, in->rows, StageRunnerStepSampled(state), in->last_rows_only);
	SparkDeviceProgram *program = 0;
	SparkDeviceProgramInfo info;
	StageRunnerGraphEvictLru(state, slot);
	const uint64_t avail_before = StageRunnerMemInfo(0);
	LmWeightPrefetchPlan *prefetch = StageRunnerGraphPrefetch(state, slot);
	if ( state->device_collective_created != 0 ) SparkTpMeshFastHybridPreMap(stream);
	SparkStatus status = prefetch == 0 ? SPARK_STATUS_CAPACITY_EXCEEDED :
		state->device_collective_created != 0 ? SparkTpDeviceCollectiveArmCapture(&state->device_collective) : SPARK_STATUS_OK;
	memset(&info, 0, sizeof(info));
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceProgramRecord(state->queue, "stage runner decode step");
	if ( status == SPARK_STATUS_OK )
	{
		LmWeightPrefetchArm(prefetch, stream);
		status = StageRunnerStepBody(state, runner, in, flags, stream);
		const SparkStatus finished = SparkDeviceProgramFinish(state->queue, &program);
		if ( status == SPARK_STATUS_OK ) status = finished;
		if ( LmWeightPrefetchDisarm(prefetch, status == SPARK_STATUS_OK ? 1u : 0u) != SPARK_GPU_SUCCESS && status == SPARK_STATUS_OK ) status = SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	if ( state->device_collective_created != 0 ) (void)SparkTpDeviceCollectiveDisarmCapture(&state->device_collective);
	if ( status == SPARK_STATUS_OK && program != 0 ) status = SparkDeviceProgramGetInfo(program, &info);
	if ( status != SPARK_STATUS_OK || program == 0 || prefetch == 0 || prefetch->dropped != 0u )
	{
		const uint32_t dropped = prefetch != 0 ? prefetch->dropped : 0u;
		if ( program != 0 ) (void)SparkDeviceProgramDestroy(program);
		StageRunnerGraphPrefetchDrop(state, slot); state->graph_disabled[slot] = 1u;
		fprintf(stderr, "STAGE-PROGRAM-RECORD-FALLBACK key=%u rows=%u slot=%u status=%d device=%s prefetch_dropped=%u active_graphs=%u/%u\n",
			slot_key, rows, slot, (int)status, SparkDeviceLastError()->text, dropped, state->graph_active_count, state->graph_max_active);
		return;
	}
	const uint64_t gb = StageRunnerGraphEstimateBytes(avail_before, info.nodes);
	state->graph_program[slot] = program; state->graph_active_count++; state->graph_last_use[slot] = ++state->graph_use_tick;
	state->graph_bytes[slot] = gb; state->graph_total_bytes += gb;
	StageRunnerMemoryMark(state, "graph", rows);
	StageRunnerGraphIdentity(in, state->geometry.graph_ignores_gather, &state->graph_input[slot]);
	state->graph_verify[slot] = (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
	state->graph_token_out[slot] = state->step_dispatch->output_token_ids; state->graph_score_out[slot] = state->step_dispatch->output_scores;
	state->graph_distribution_count[slot] = state->step_dispatch->distribution_count; state->capture_ns += SparkMonotonicNs() - started;
	uint64_t prefetch_bytes = 0u;
	for ( uint32_t g = 0u; g < prefetch->groups; ++g ) prefetch_bytes += prefetch->host[g].total;
	fprintf(stderr, "STAGE-GRAPH-CAPTURE key=%u rows=%u nodes=%u kernels=%u capture_ms=%.1f prefetch_groups=%u prefetch_mib=%.1f prefetch_dropped=%u active_graphs=%u/%u graph_bytes=%llu graph_total_bytes=%llu\n",
		slot_key, rows, info.nodes, info.kernels, (double)(SparkMonotonicNs() - started) / 1e6, prefetch->groups, (double)prefetch_bytes / 1048576.0,
		prefetch->dropped, state->graph_active_count, state->graph_max_active, (unsigned long long)gb, (unsigned long long)state->graph_total_bytes);
}

static SparkStatus StageRunnerGraphLaunch(SparkStageRunnerState *state, SparkDeviceProgram *program, SparkGpuStream stream)
{
	SparkStatus status = state->device_collective_created != 0 ? SparkTpDeviceCollectiveGraphPreLaunch(&state->device_collective, stream) : SPARK_STATUS_OK;
	if ( status == SPARK_STATUS_OK && state->device_collective_created != 0 ) status = SparkTpDeviceCollectiveGraphCancelSeed(&state->device_collective, stream);
	const uint64_t started = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = SparkDeviceProgramRun(program, state->queue, 0, 0u);
	state->timing_graph_ns += SparkMonotonicNs() - started; state->timing_graph_steps++;
	if ( status != SPARK_STATUS_OK ) { fprintf(stderr, "STAGE-GRAPH-LAUNCH-FAILED status=%d %s\n", (int)status, SparkDeviceLastError()->text); return status; }
	state->graph_launched = 1u; state->graph_launches++;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerGraphSettleBegin(SparkStageRunnerState *state, SparkGpuStream stream)
{ return state->graph_launched != 0u && state->device_collective_created != 0 ? SparkTpDeviceCollectiveGraphSettleBegin(&state->device_collective, (void *)stream) : SPARK_STATUS_OK; }

static SparkStatus StageRunnerGraphSettleFinish(SparkStageRunnerState *state)
{
	uint64_t collective_error = 0ull;
	if ( state->graph_launched == 0u ) return SPARK_STATUS_OK;
	state->graph_launched = 0u;
	if ( state->device_collective_created == 0 ) return SPARK_STATUS_OK;
	SparkStatus status = SparkTpDeviceCollectiveGraphSettleFinish(&state->device_collective, &collective_error);
	if ( status == SPARK_STATUS_OK && collective_error != 0ull ) status = SPARK_STATUS_IO_ERROR;
	if ( status != SPARK_STATUS_OK ) { fprintf(stderr, "STAGE-GRAPH-FAILED status=%d collective_error=%llu\n", (int)status, (unsigned long long)collective_error); SPARK_FAIL(status); }
	return SPARK_STATUS_OK;
}

static void StageRunnerTiming(SparkStageRunnerState *state, uint32_t rank, uint64_t submit_ns, uint32_t steps_run)
{
	SparkTpDeviceCollectiveHardwareTiming step;
	state->timing_submit_ns += submit_ns; state->timing_steps += steps_run;
	if ( state->device_collective_created != 0 && SparkTpDeviceCollectiveHardwareStats(&state->device_collective, &step) == SPARK_STATUS_OK )
	{
		state->timing_wait.source_wait_ns += step.source_wait_ns; state->timing_wait.peer_wait_ns += step.peer_wait_ns;
		state->timing_wait.copy_ns += step.copy_ns; state->timing_wait.combine_ns += step.combine_ns;
		if ( state->timing_arrival_marked == 0u ) { state->timing_arrival_mark = step; state->timing_arrival_marked = 1u; }
		state->timing_wait.first_arrival_ns = step.first_arrival_ns;
		memcpy(state->timing_wait.peer_arrival_ns, step.peer_arrival_ns, sizeof(step.peer_arrival_ns));
	}
	if ( state->timing_steps < 64u ) return;
	const uint64_t steps = state->timing_steps;
	if ( state->timing_arrival_marked != 0u )
	{
		char arrivals[16u * 12u];
		size_t used = 0u;
		arrivals[0] = '\0';
		for ( uint32_t peer = 0u; peer < 16u && used < sizeof(arrivals); ++peer )
			used += (size_t)snprintf(arrivals + used, sizeof(arrivals) - used, "%s%llu", peer != 0u ? "," : "",
				(unsigned long long)((state->timing_wait.peer_arrival_ns[peer] - state->timing_arrival_mark.peer_arrival_ns[peer]) / steps / 1000u));
		fprintf(stderr, "STAGE-STEP-ARRIVAL rank=%u steps=%llu first_us=%llu peer_us=%s\n", rank, (unsigned long long)steps,
			(unsigned long long)((state->timing_wait.first_arrival_ns - state->timing_arrival_mark.first_arrival_ns) / steps / 1000u), arrivals);
		state->timing_arrival_mark.first_arrival_ns = state->timing_wait.first_arrival_ns;
		memcpy(state->timing_arrival_mark.peer_arrival_ns, state->timing_wait.peer_arrival_ns, sizeof(state->timing_wait.peer_arrival_ns));
	}
	fprintf(stderr, "STAGE-STEP-TIMING rank=%u steps=%llu graph_steps=%llu pair_allreduce=%llu allreduce=%llu submit_us=%llu graph_us=%llu source_wait_us=%llu peer_wait_us=%llu copy_us=%llu combine_us=%llu\n",
		rank, (unsigned long long)steps, (unsigned long long)state->timing_graph_steps, (unsigned long long)state->timing_pair_sums, (unsigned long long)state->timing_plain_sums,
		(unsigned long long)(state->timing_submit_ns / steps / 1000u), (unsigned long long)(state->timing_graph_steps != 0u ? state->timing_graph_ns / state->timing_graph_steps / 1000u : 0u),
		(unsigned long long)(state->timing_wait.source_wait_ns / steps / 1000u), (unsigned long long)(state->timing_wait.peer_wait_ns / steps / 1000u),
		(unsigned long long)(state->timing_wait.copy_ns / steps / 1000u), (unsigned long long)(state->timing_wait.combine_ns / steps / 1000u));
	if ( state->model_interface->report != 0 ) state->model_interface->report(state->model, rank);
	state->timing_steps = state->timing_graph_steps = state->timing_pair_sums = state->timing_plain_sums = state->timing_submit_ns = state->timing_graph_ns = 0u;
	state->timing_wait.source_wait_ns = state->timing_wait.peer_wait_ns = state->timing_wait.copy_ns = state->timing_wait.combine_ns = 0u;
}

static SparkStatus StageRunnerStep(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerStep *in, uint32_t flags, SparkGpuStream stream)
{
	const uint32_t rows = in->rows, slot_key = StageRunnerGraphSlotKey(in);
	const SparkStageRunnerDispatch *dispatch = state->step_dispatch;
	SparkStageRunnerStep identity;
	if ( state->embed_gather == 1u ) { const SparkStatus g = StageRunnerGatherEmbedding(state, stream); if ( g != SPARK_STATUS_OK ) return g; }
	if ( slot_key != 0u && slot_key <= STAGE_RUNNER_GRAPH_KEYS && dispatch != 0 && StageRunnerGraphEligible(state, runner, in->graph_key, rows, in->sequences, in->commit, in->tree, in->last_rows_only) != 0u )
	{
		const uint32_t slot = StageRunnerGraphSlot(slot_key, rows, StageRunnerStepSampled(state), in->last_rows_only);
		if ( state->graph_disabled[slot] == 0u )
		{
			const uint8_t verify = (flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 1u : 0u;
			StageRunnerGraphIdentity(in, state->geometry.graph_ignores_gather, &identity);
			if ( state->graph_program[slot] != 0 && (memcmp(&state->graph_input[slot], &identity, sizeof(identity)) != 0 ||
				state->graph_verify[slot] != verify ||
				state->graph_token_out[slot] != dispatch->output_token_ids || state->graph_score_out[slot] != dispatch->output_scores ||
				state->graph_distribution_count[slot] != dispatch->distribution_count) )
				StageRunnerProgramDrop(state, slot);
			if ( state->graph_program[slot] == 0 ) StageRunnerGraphCapture(state, runner, in, flags, stream);
			if ( state->graph_program[slot] != 0 ) { state->graph_last_use[slot] = ++state->graph_use_tick; return StageRunnerGraphLaunch(state, state->graph_program[slot], stream); }
		}
	}
	if ( in->graph_key != 0u && state->resident == 0u && state->geometry.experts != 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: fatal: decode step key=%u rows=%u before every expert group is resident; it would run eager at about 6x the cost, so warm the pack before serving\n", in->graph_key, rows); abort(); }
	if ( in->graph_key > 1u ) { SparkStageRunnerStep eager = *in; eager.graph_key = 0u; return StageRunnerStepBody(state, runner, &eager, flags, stream); }
	return StageRunnerStepBody(state, runner, in, flags, stream);
}

static SparkStatus StageRunnerStepOutputs(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerDispatch *current, SparkGpuStream stream, uint32_t rows)
{
	if ( (runner->owns_final_head != 0u && state->head_weight != 0) || current->hidden_output_bf16 == 0 ) return SPARK_STATUS_OK;
	const SparkStatus exchange_status = StageRunnerVerifyCollectives(state, stream);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	if ( StageRunnerCopy(current->hidden_output_bf16, state->hidden, (uint64_t)rows * state->geometry.hidden * sizeof(uint16_t), stream) != SPARK_GPU_SUCCESS ) state->copy_failed = 1u;
	if ( current->sideband_output == 0 ) return SPARK_STATUS_OK;
	if ( state->model_interface->sideband == 0 || current->sideband_output_bytes < (uint64_t)rows * state->geometry.sideband_bytes_per_row ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->sideband(state->model, 1u, state->hidden, current->sideband_output, (uint64_t)rows * state->geometry.sideband_bytes_per_row, rows, stream);
}

static SparkStatus StageRunnerStageInput(SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t rows, SparkGpuStream stream)
{
	const uint64_t bytes = (uint64_t)rows * (state->geometry.input_width != 0u ? state->geometry.input_width : state->geometry.hidden) * sizeof(uint16_t);
	if ( dispatch->hidden_input_bf16 == 0 || (dispatch->hidden_input_bytes != 0u && dispatch->hidden_input_bytes < bytes) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( StageRunnerCopy(state->hidden, dispatch->hidden_input_bf16, bytes, stream) != SPARK_GPU_SUCCESS ) state->copy_failed = 1u;
	if ( state->model_interface->sideband == 0 ) return dispatch->sideband_input == 0 ? SPARK_STATUS_OK : SPARK_STATUS_INVALID_ARGUMENT;
	if ( dispatch->sideband_input != 0 && dispatch->sideband_input_bytes < (uint64_t)rows * state->geometry.sideband_bytes_per_row ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->sideband(state->model, 0u, state->hidden, (void *)dispatch->sideband_input, dispatch->sideband_input != 0 ? (uint64_t)rows * state->geometry.sideband_bytes_per_row : 0u, rows, stream);
}

static SparkStatus StageRunnerDefer(SparkStageRunner *runner, SparkStageRunnerState *state, const SparkStageRunnerDispatch *dispatch, uint32_t rows)
{
	if ( state->model_interface->streamed_prefill == 0 || runner->owns_embedding == 0u || dispatch->token_ids == 0 || dispatch->host_positions == 0 ||
		dispatch->host_sequence_of_row == 0 || dispatch->active_sequence_count != 1u || (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) == 0u ||
		(dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u || dispatch->chain_steps > 1u )
	{ fprintf(stderr, "sparkpipe_stage_runner: deferred prefill refused: the model has no streamed prefill or the wave is not one sequence's prefill (flags=0x%x sequences=%u)\n", dispatch->flags, dispatch->active_sequence_count); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	if ( state->deferred_active == 0u ) { state->deferred_active = 1u; state->deferred_flags = dispatch->flags; state->deferred_first = dispatch->host_positions[0]; state->deferred_count = 0u; state->deferred_slot = dispatch->host_sequence_of_row[0]; }
	if ( dispatch->host_sequence_of_row[0] != state->deferred_slot )
	{ fprintf(stderr, "sparkpipe_stage_runner: deferred prefill refused: slot %u arrived while slot %u holds %u deferred tokens\n", dispatch->host_sequence_of_row[0], state->deferred_slot, state->deferred_count); return SPARK_STATUS_BUSY; }
	if ( (uint64_t)state->deferred_count + rows > state->deferred_capacity )
	{
		uint64_t capacity = state->deferred_capacity != 0u ? state->deferred_capacity : 65536u;
		while ( capacity < (uint64_t)state->deferred_count + rows ) capacity *= 2u;
		uint32_t *grown = capacity <= UINT32_MAX ? (uint32_t *)realloc(state->deferred_tokens, (size_t)capacity * sizeof(uint32_t)) : 0;
		if ( grown == 0 ) { fprintf(stderr, "sparkpipe_stage_runner: deferred prefill refused: %u + %u tokens do not fit in host memory\n", state->deferred_count, rows); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
		state->deferred_tokens = grown; state->deferred_capacity = (uint32_t)capacity;
	}
	for ( uint32_t row = 0u; row < rows; ++row )
		if ( dispatch->host_positions[row] != state->deferred_first + state->deferred_count + row || dispatch->host_sequence_of_row[row] != state->deferred_slot )
		{ fprintf(stderr, "sparkpipe_stage_runner: deferred prefill refused: row %u is position %u, the deferred run continues at %u\n", row, dispatch->host_positions[row], state->deferred_first + state->deferred_count + row); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	memcpy(state->deferred_tokens + state->deferred_count, dispatch->token_ids, (size_t)rows * sizeof(uint32_t));
	state->deferred_count += rows;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerDropLeases(SparkStageRunnerState *state)
{
	if ( state->lease_sets != 0 )
	{
		SparkStatus status = SparkStageRunnerReleaseLease(state);
		if ( status == SPARK_STATUS_OK ) status = SparkWeightdLeaseSetsDestroy(state->lease_sets);
		if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
		state->lease_sets = 0;
	}
	free(state->lease_keys); free(state->group_offset_host); state->lease_keys = 0; state->group_offset_host = 0;
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerReclaimPack(SparkStageRunnerState *state)
{
	char digest[SPARK_STAGE_RUNNER_DIGEST_HEX + 1u];
	SparkWeightdReclaimResult result;
	SparkWeightdClient *client = 0;
	SparkStatus status = SparkWeightdClientConnect(state->weights.socket_path, &client, 0);
	memcpy(digest, state->weights.pack_sha256, sizeof(digest)); digest[SPARK_STAGE_RUNNER_DIGEST_HEX] = '\0';
	memset(&result, 0, sizeof(result));
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdClientReclaimPack(client, digest, &result, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	if ( client != 0 ) SparkWeightdClientClose(client);
	if ( status == SPARK_STATUS_OK && result.status != SPARK_STATUS_OK ) status = result.status;
	if ( status == SPARK_STATUS_OK && result.busy_arena_count != 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: weightd reclaimed %u arenas of the lane's pack and %u stay busy; a pool switch needs the lane's own arena cold\n", result.reclaimed_arena_count, result.busy_arena_count); status = SPARK_STATUS_BUSY; }
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerWarmPack(SparkStageRunnerState *state)
{
	const SparkWeightdManifest *manifest = &state->lazy_pack->manifest;
	SparkWeightdExpertKey keys[SPARK_WEIGHTD_LEASE_GROUPS_MAX];
	SparkWeightdLazyAttachRequest request;
	SparkWeightdLazyAttachResult attached;
	SparkWeightdWorkingSetResult result;
	SparkWeightdClient *client = 0;
	SparkStatus status = StageRunnerAttachRequest(state, &request);
	request.expert_pool_bytes = state->lazy_pack->pool.request_bytes;
	memset(&attached, 0, sizeof(attached)); attached.pool_fd = -1;
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdClientConnect(state->weights.socket_path, &client, 0);
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdClientAttachLazyShared(client, &request, &attached, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	if ( status == SPARK_STATUS_OK && attached.status != SPARK_STATUS_OK ) status = attached.status;
	for ( uint32_t first = 0u, index, count; status == SPARK_STATUS_OK && first < manifest->group_count; first = index )
	{
		for ( index = first, count = 0u; index < manifest->group_count && count < SPARK_WEIGHTD_LEASE_GROUPS_MAX && manifest->groups[index].layer == manifest->groups[first].layer; index++, count++ )
		{ keys[count].layer = manifest->groups[index].layer; keys[count].expert = manifest->groups[index].expert; }
		memset(&result, 0, sizeof(result));
		status = SparkWeightdClientAcquire(client, attached.arena_generation, keys, count, &result, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		if ( status == SPARK_STATUS_OK && result.status == SPARK_STATUS_OK ) status = SparkWeightdClientRelease(client, attached.arena_generation, result.lease_identifier, &result, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
		if ( status == SPARK_STATUS_OK && result.status != SPARK_STATUS_OK ) status = result.status;
	}
	if ( attached.pool_fd >= 0 ) (void)close(attached.pool_fd);
	if ( attached.mesh_mapping != 0 ) (void)munmap(attached.mesh_mapping, (size_t)attached.mesh_send_buffer_bytes);
	if ( client != 0 ) SparkWeightdClientClose(client);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSwitchRendezvous(SparkStageRunnerState *state, const char *mode)
{
	const uint64_t began = SparkMonotonicNs(), row_bytes = STAGE_RUNNER_SWITCH_TOKEN_WORDS * sizeof(uint64_t);
	uint64_t token[STAGE_RUNNER_SWITCH_TOKEN_WORDS], gathered[SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE * STAGE_RUNNER_SWITCH_TOKEN_WORDS];
	uint32_t previous = 0u, restored = 0u, late = UINT32_MAX;
	SparkStatus status;
	if ( state->device_collective_created == 0 || state->tp_degree <= 1u ) return SPARK_STATUS_OK;
	if ( state->tp_degree > SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( state->switch_tokens == 0 && SparkGpuMalloc((void **)&state->switch_tokens, (size_t)(row_bytes * (1u + state->tp_degree))) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memset(token, 0, sizeof(token)); token[0] = ++state->switch_count; token[1] = state->tp_rank;
	if ( SparkGpuMemcpyAsync(state->switch_tokens, token, (size_t)row_bytes, SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuMemsetAsync(state->switch_tokens + STAGE_RUNNER_SWITCH_TOKEN_WORDS, 0, (size_t)(row_bytes * state->tp_degree), state->stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( (status = SparkTpDeviceCollectiveSetOperationTimeout(&state->device_collective, STAGE_RUNNER_SWITCH_RENDEZVOUS_MILLI, &previous)) != SPARK_STATUS_OK ) SPARK_FAIL(status);
	status = StageRunnerMeshRound(state, 0u, state->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_ALL, 1u,
		(uint32_t)(row_bytes / sizeof(uint16_t)), state->switch_tokens, state->switch_tokens + STAGE_RUNNER_SWITCH_TOKEN_WORDS);
	if ( status == SPARK_STATUS_OK && (SparkGpuMemcpyAsync(gathered, state->switch_tokens + STAGE_RUNNER_SWITCH_TOKEN_WORDS, (size_t)(row_bytes * state->tp_degree), SPARK_GPU_COPY_DEVICE_TO_HOST, state->stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS) ) status = SPARK_STATUS_IO_ERROR;
	if ( SparkTpDeviceCollectiveSetOperationTimeout(&state->device_collective, previous, &restored) != SPARK_STATUS_OK && status == SPARK_STATUS_OK ) status = SPARK_STATUS_INTERNAL_ERROR;
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	for ( uint32_t rank = 0u; rank < state->tp_degree && late == UINT32_MAX; rank++ )
		if ( gathered[rank * STAGE_RUNNER_SWITCH_TOKEN_WORDS] != token[0] || gathered[rank * STAGE_RUNNER_SWITCH_TOKEN_WORDS + 1u] != rank ) late = rank;
	if ( late != UINT32_MAX )
	{ fprintf(stderr, "sparkpipe_stage_runner: rank %u did not reach weight switch %llu within %u s, so the ranks cannot start their next collective work together\n", late, (unsigned long long)token[0], STAGE_RUNNER_SWITCH_RENDEZVOUS_MILLI / 1000u); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
	fprintf(stderr, "STAGE-WEIGHTS %s rendezvous %llu waited %.1f s\n", mode, (unsigned long long)token[0], (double)(SparkMonotonicNs() - began) / 1e9);
	return SPARK_STATUS_OK;
}

static SparkStatus StageRunnerSwitchWeights(SparkStageRunnerState *state, const SparkStageRunner *runner, uint64_t cap)
{
	const uint64_t began = SparkMonotonicNs();
	uint64_t synced, dropped, unmapped, released, detached, reclaimed, attached, warmed;
	SparkStatus status;
	if ( state->lazy_pack == 0 || SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS || SparkGpuDeviceSynchronize() != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	synced = SparkMonotonicNs(); StageRunnerGraphDrop(state);
	status = StageRunnerDropLeases(state);
	if ( status == SPARK_STATUS_OK && state->mesh_mapping == 0 ) status = SparkWeightdLazyPackTakeMeshMapping(state->lazy_pack, &state->mesh_mapping, &state->mesh_mapping_bytes);
	dropped = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdLazyPackUnmap(state->lazy_pack);
	unmapped = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdLazyPackDetach(state->lazy_pack, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS);
	released = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = SparkWeightdLazyPackDestroy(state->lazy_pack);
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	state->lazy_pack = 0; state->resident = 0u; state->resident_base = 0; detached = SparkMonotonicNs();
	status = StageRunnerReclaimPack(state); reclaimed = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = StageRunnerAttachPack(state, cap);
	attached = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK && cap == 0u ) status = StageRunnerWarmPack(state);
	warmed = SparkMonotonicNs();
	if ( status == SPARK_STATUS_OK ) status = StageRunnerSliceHead(state, runner);
	if ( status == SPARK_STATUS_OK && state->model_interface->rebind != 0 ) status = state->model_interface->rebind(state->model, state->lazy_pack);
	if ( status == SPARK_STATUS_OK ) status = StageRunnerCreateLeases(state);
	if ( status == SPARK_STATUS_OK && cap == 0u && (status = StageRunnerCheckResident(state)) == SPARK_STATUS_OK && state->resident == 0u && state->geometry.experts != 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: the whole arena is attached and warmed but weightd does not report every expert group present\n"); status = SPARK_STATUS_VALIDATION_FAILED; }
	if ( status != SPARK_STATUS_OK ) SPARK_FAIL(status);
	fprintf(stderr, "STAGE-WEIGHTS %s in %.1f s: sync %.1f, leases %.1f, unmap %.1f, detach %.1f, destroy %.1f, reclaim %.1f, attach %.1f, warm %.1f, bind %.1f\n",
		cap != 0u ? "pass pool" : "whole arena", (double)(SparkMonotonicNs() - began) / 1e9, (double)(synced - began) / 1e9,
		(double)(dropped - synced) / 1e9, (double)(unmapped - dropped) / 1e9, (double)(released - unmapped) / 1e9, (double)(detached - released) / 1e9,
		(double)(reclaimed - detached) / 1e9, (double)(attached - reclaimed) / 1e9, (double)(warmed - attached) / 1e9, (double)(SparkMonotonicNs() - warmed) / 1e9);
	return StageRunnerSwitchRendezvous(state, cap != 0u ? "pass pool" : "whole arena");
}

static SparkStatus StageRunnerRunDeferred(SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	SparkStageRunnerStreamedPrefill request;
	SparkStatus status = SPARK_STATUS_OK;
	uint32_t held = 0u;
	if ( state->deferred_active == 0u ) return SPARK_STATUS_OK;
	if ( dispatch->host_positions == 0 || dispatch->host_sequence_of_row == 0 || dispatch->host_sequence_of_row[0] != state->deferred_slot ||
		dispatch->host_positions[0] != state->deferred_first + state->deferred_count )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: slot %u holds %u deferred prefill tokens from position %u and this wave does not continue it\n", state->deferred_slot, state->deferred_count, state->deferred_first); return SPARK_STATUS_BUSY; }
	memset(&request, 0, sizeof(request));
	request.sequence_id = dispatch->sequence_id; request.first_position = state->deferred_first; request.token_count = state->deferred_count;
	request.token_ids = state->deferred_tokens; request.sequence_slot = state->deferred_slot; request.state_target = state->deferred_slot;
	request.multiprocessors = state->multiprocessors; request.route_fault = state->route_fault;
	state->sum_flags = state->deferred_flags;
	if ( state->pass_pool_cap_bytes != 0u && state->kv_pool_hold != 0 ) { status = state->kv_pool_hold(state->kv_pool_context, 1u); held = status == SPARK_STATUS_OK ? 1u : 0u; }
	if ( status == SPARK_STATUS_OK && state->pass_pool_cap_bytes != 0u ) status = StageRunnerSwitchWeights(state, runner, state->pass_pool_cap_bytes);
	if ( status == SPARK_STATUS_OK ) status = state->model_interface->streamed_prefill(state->model, &request, &state->services);
	if ( status == SPARK_STATUS_OK && state->pass_pool_cap_bytes != 0u ) status = StageRunnerSwitchWeights(state, runner, state->weights.expert_pool_cap_bytes);
	if ( held != 0u ) { const SparkStatus rel = state->kv_pool_hold(state->kv_pool_context, 0u); if ( status == SPARK_STATUS_OK ) status = rel; }
	state->sum_flags = 0u; StageRunnerSumReport(state, state->deferred_flags, state->deferred_count);
	state->deferred_active = 0u; state->deferred_count = 0u;
	if ( status != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: streamed prefill of %u tokens for sequence %llu failed status=%d; the request fails, no wave fallback\n", request.token_count, (unsigned long long)request.sequence_id, (int)status); state->streamed_failure = status; }
	return status;
}

static void StageRunnerModelStep(const SparkStageRunnerState *state, const SparkStageRunner *runner, const SparkStageRunnerDispatch *d, uint32_t rows, SparkStageRunnerStep *in)
{
	memset(in, 0, sizeof(*in));
	in->hidden_bf16 = state->hidden; in->positions = d->positions; in->context_length = d->context_length; in->sequence_of_row = d->sequence_of_row;
	in->sequence_row_begin = d->sequence_row_begin; in->sequence_row_indices = d->sequence_row_indices; in->recurrent_index = d->recurrent_index;
	in->route_fault = state->route_fault;
	in->gather_context = (d->flags & (SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY)) != 0u && d->active_sequence_count == 1u ? d->gather_context : 0u;
	in->gather_sequence = in->gather_context != 0u ? d->gather_sequence : 0u;
	in->rows = rows; in->sequences = d->active_sequence_count; in->commit = (d->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ? 0u : 1u;
	uint32_t ctx = state->max_context;
	if ( state->geometry.sparse_context_threshold != 0u && state->geometry.sparse_context_threshold < state->max_context && d->host_positions != 0 && rows != 0u ) {
		uint64_t mp = 0u, cs = d->chain_steps > 1u ? d->chain_steps : 1u;
		for ( uint32_t r = 0u; r < rows; ++r ) { if ( (uint64_t)d->host_positions[r] + cs > mp ) mp = (uint64_t)d->host_positions[r] + cs; if ( d->tree != 0u && d->host_slots != 0 && (uint64_t)d->host_slots[r] + 1u > mp ) mp = (uint64_t)d->host_slots[r] + 1u; }
		if ( mp <= state->geometry.sparse_context_threshold ) ctx = state->geometry.sparse_context_threshold; }
	in->context = ctx; in->multiprocessors = state->multiprocessors; in->last_rows_only = state->head_last_rows;
	in->every_row_hidden = runner->owns_final_head == 0u || state->tap_final_entry != UINT32_MAX ? 1u : 0u;
	in->token_ids = state->token_ids_device; in->host_positions = d->host_positions; in->host_sequence_of_row = d->host_sequence_of_row;
	in->host_state_target = d->host_state_target; in->tree = d->tree; in->slots = d->tree != 0u ? d->slots : d->positions;
	in->fork_positions = d->fork_positions; in->slot_offsets = d->slot_offsets; in->parent_rows = d->parent_rows;
	in->state_loads = d->state_loads; in->state_saves = d->state_saves;
	in->host_slots = d->tree != 0u ? d->host_slots : d->host_positions; in->host_parent_rows = d->host_parent_rows;
	in->graph_key = state->model_interface->graph_key != 0 ? state->model_interface->graph_key(state->model, in) : 1u;
}

static void StageRunnerFireCompletion(const SparkStageRunnerDispatch *dispatch, const uint32_t *tokens, uint32_t rows)
{
	SparkModelDriverCompletion completion;
	if ( dispatch->completion_function == 0 ) return;
	memset(&completion, 0, sizeof(completion));
	completion.request_id = dispatch->request_id; completion.sequence_id = dispatch->sequence_id; completion.sequence_position = dispatch->sequence_position;
	completion.accepted_token_count = rows; completion.token_count = rows; completion.tokens_per_sequence = 1u; completion.status = SPARK_STATUS_OK;
	if ( tokens != 0 )
		for ( uint32_t i = 0u; i < rows && i < SPARK_MODEL_DRIVER_COMPLETION_TOKEN_CAPACITY; ++i ) completion.token_ids[i] = tokens[i];
	dispatch->completion_function(dispatch->completion_context, &completion);
}

static SparkStatus StageRunnerSubmitBody(SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	SparkStageRunnerState *state;
	SparkStageRunnerStep in;
	SparkGpuStream stream;
	uint32_t rows, steps;
	SparkStatus exchange_status;
	const uint64_t submit_started = SparkMonotonicNs();
	uint64_t phase_marks[5];
	if ( runner == 0 || dispatch == 0 || runner->private_state == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	state = (SparkStageRunnerState *)runner->private_state;
	if ( state->streamed_failure != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: a streamed prefill failed status=%d and its collective rounds may still be queued on this lane's stream; the lane must restart\n", (int)state->streamed_failure); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	state->capture_ns = 0u; rows = dispatch->row_count; steps = dispatch->chain_steps > 1u ? dispatch->chain_steps : 1u;
	if ( state->tap_slab_device != 0 && steps > 1u && (steps > SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS || rows > state->sequence_capacity) )
	{ fprintf(stderr, "sparkpipe_stage_runner: decode chain refused: steps=%u rows=%u exceed the tap chain area (%u steps x %u rows)\n", steps, rows, SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS, state->sequence_capacity); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	state->tap_last_steps = steps; state->tap_last_rows = rows; state->tap_first_row = 0u;
	if ( steps > 1u && (runner->owns_embedding == 0u || runner->owns_final_head == 0u || state->head_weight == 0 || rows != dispatch->active_sequence_count ||
		(uint64_t)rows * steps > state->max_rows || dispatch->positions == 0 || dispatch->context_length == 0) )
	{ fprintf(stderr, "sparkpipe_stage_runner: decode chain refused: steps=%u rows=%u lanes=%u distributions=%u\n", steps, rows, dispatch->active_sequence_count, dispatch->distribution_count); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( rows == 0u || rows > state->max_rows || dispatch->active_sequence_count == 0u || dispatch->active_sequence_count > rows || (runner->owns_embedding != 0u && dispatch->token_ids == 0) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint32_t head_need = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u && dispatch->active_sequence_count < rows ? dispatch->active_sequence_count : rows;
	if ( runner->owns_final_head != 0u && head_need > state->head_capacity )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: the final head would run on %u rows and holds %u\n", head_need, state->head_capacity); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( (dispatch->flags & ~SPARK_STAGE_RUNNER_DISPATCH_KNOWN_FLAGS) != 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: unknown dispatch flags 0x%x\n", dispatch->flags); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( runner->owns_final_head != 0u && runner->tp_degree > 1u && state->device_collective_created == 0 )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: %u ranks share a head without a device collective\n", runner->tp_degree); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_DEFER) != 0u )
	{
		if ( (exchange_status = StageRunnerDefer(runner, state, dispatch, rows)) != SPARK_STATUS_OK ) return exchange_status;
		runner->stats.submitted_count++; runner->stats.completed_count++;
		StageRunnerFireCompletion(dispatch, 0, rows);
		return SPARK_STATUS_OK;
	}
	state->verify_pending = 0u;
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u &&
		(steps != 1u || (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u || runner->owns_embedding == 0u || runner->owns_final_head == 0u ||
		 state->head_weight == 0 || SparkStageRunnerVerifyCapable(runner) == 0u || (state->model_interface->keep_rows != 0 && dispatch->active_sequence_count > state->verify_kept_capacity)) )
	{ fprintf(stderr, "sparkpipe_stage_runner: verify refused: steps=%u flags=0x%x head=%u recurrent_bytes=%llu keep_rows=%u\n", steps, dispatch->flags, runner->owns_final_head, (unsigned long long)state->geometry.recurrent_bytes, state->model_interface->keep_rows != 0 ? 1u : 0u); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	if ( dispatch->tree != 0u && ((dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) == 0u || dispatch->active_sequence_count != 1u || SparkStageRunnerTreeVerifyCapable(runner) == 0u ||
		 dispatch->slots == 0 || dispatch->fork_positions == 0 || dispatch->slot_offsets == 0 || dispatch->parent_rows == 0 ||
		 dispatch->state_loads == 0 || dispatch->state_saves == 0 || dispatch->host_slots == 0 || dispatch->host_parent_rows == 0) )
	{ fprintf(stderr, "sparkpipe_stage_runner: tree verify refused: flags=0x%x lanes=%u tree_verify=%u\n", dispatch->flags, dispatch->active_sequence_count, state->geometry.tree_verify); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	if ( state->geometry.kv_layer_count != 0u && state->kv_attached == 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: submit refused: the KV binding pool is not attached\n"); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( (exchange_status = StageRunnerValidateDistribution(state, runner, dispatch)) != SPARK_STATUS_OK ) return exchange_status;
	stream = state->stream;
	if ( (exchange_status = StageRunnerCheckResident(state)) != SPARK_STATUS_OK ) return exchange_status;
	if ( state->deferred_active != 0u )
	{
		state->logical_sequence_count = dispatch->active_sequence_count;
		exchange_status = StageRunnerChainBegin(state, dispatch->request_id);
		if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerRunDeferred(state, runner, dispatch);
		if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerTakeFailure(state);
		if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerChainEnd(state, stream);
		if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	}
	if ( (exchange_status = StageRunnerChainBegin(state, dispatch->request_id)) != SPARK_STATUS_OK ) return exchange_status;
	state->dispatch_queued = 1u; state->rows = rows;
	state->head_last_rows = (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL) != 0u ? 1u : 0u;
	state->logical_sequence_count = dispatch->active_sequence_count;
	if ( runner->owns_embedding != 0u )
	{
		memcpy(state->token_ids_host, dispatch->token_ids, (size_t)rows * sizeof(uint32_t));
		if ( SparkGpuMemcpyAsync(state->token_ids_device, state->token_ids_host, (uint64_t)rows * sizeof(*state->token_ids_device), SPARK_GPU_COPY_HOST_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	else if ( (exchange_status = StageRunnerStageInput(state, dispatch, rows, stream)) != SPARK_STATUS_OK ) return exchange_status;
	StageRunnerModelStep(state, runner, dispatch, rows, &in);
	if ( steps > 1u && in.graph_key == 0u )
	{ fprintf(stderr, "sparkpipe_stage_runner: decode chain refused: steps=%u and the model reads host row metadata for this step, which a chain step does not advance\n", steps); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	phase_marks[0] = submit_started; state->wave_pair_sums = 0u; state->wave_plain_sums = 0u;
#ifdef DEBUG
	if ( steps == 1u && rows > STAGE_RUNNER_WIDE_ROWS ) (void)StageRunnerLayerMarksBegin(state);
#endif
	phase_marks[1] = SparkMonotonicNs(); state->step_dispatch = dispatch; state->graph_launched = 0u;
	if ( state->chain_step_dirty != 0u )
	{
		if ( SparkGpuMemsetAsync(state->chain_step_device, 0, sizeof(uint32_t), stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		state->chain_step_dirty = 0u;
	}
	if ( steps > 1u ) state->chain_step_dirty = 1u;
	if ( (exchange_status = StageRunnerDistributionUpload(state, dispatch, stream)) != SPARK_STATUS_OK ) return exchange_status;
	for ( uint32_t step = 0u; step < steps; ++step )
	{
		if ( step != 0u )
		{
			in.host_positions = 0; in.host_sequence_of_row = 0;
			if ( state->model_interface->graph_key != 0 && state->model_interface->graph_key(state->model, &in) != in.graph_key )
			{ fprintf(stderr, "sparkpipe_stage_runner: decode chain refused at step %u: the model's graph key depends on host row metadata\n", step); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
			if ( ALLREDUCE_SKL2_LAUNCH(ALLREDUCESKL2_stage_chain_advance_u32, 0, (rows + 255u) / 256u, 1u, 1u, 256u, stream,
					SG_P(state->token_ids_device), SG_P(state->output_token), SG_P(dispatch->positions), SG_P(dispatch->context_length),
					SG_P(dispatch->sequence_of_row), SG_U32(rows), SG_P(state->chain_step_device), SG_P(state->distribution_positions),
					SG_U32(dispatch->distribution_count)) != SPARK_GPU_SUCCESS )
				SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		exchange_status = StageRunnerStep(state, runner, &in, dispatch->flags, stream);
		if ( exchange_status == SPARK_STATUS_OK && state->tap_slab_device != 0 && steps > 1u &&
			SparkGpuMemcpyAsync(state->tap_chain_device + (uint64_t)step * rows * state->tap_plan.row_stride_elements, state->tap_slab_device,
				(uint64_t)rows * state->tap_plan.row_stride_elements * sizeof(uint16_t), SPARK_GPU_COPY_DEVICE_TO_DEVICE, stream) != SPARK_GPU_SUCCESS )
			exchange_status = SPARK_STATUS_IO_ERROR;
		phase_marks[2] = SparkMonotonicNs();
		if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerStepOutputs(state, runner, dispatch, stream, rows);
		phase_marks[3] = SparkMonotonicNs();
		if ( state->layer_marks != 0u && exchange_status == SPARK_STATUS_OK ) StageRunnerLayerMarksEnd(state, runner->tp_rank);
		state->layer_marks = 0u;
		if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	}
	if ( runner->owns_final_head != 0u && state->head_weight != 0 &&
		((dispatch->completion_function != 0 &&
			(SparkGpuMemcpyAsync(state->output_token_host, state->output_token, (uint64_t)rows * sizeof(uint32_t), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(state->output_score_host, state->output_score, (uint64_t)rows * sizeof(float), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS)) ||
		(dispatch->distribution_logprobs != 0 && SparkGpuMemcpyAsync(dispatch->distribution_logprobs, state->distribution_logprobs,
			(uint64_t)dispatch->distribution_count * SPARK_SAMPLING_MAX_LOGPROBS * sizeof(SparkSamplingLogprob), SPARK_GPU_COPY_DEVICE_TO_HOST, stream) != SPARK_GPU_SUCCESS)) )
		state->copy_failed = 1u;
	if ( (exchange_status = StageRunnerGraphSettleBegin(state, stream)) != SPARK_STATUS_OK ) return exchange_status;
	if ( SparkGpuStreamSynchronize(stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	state->dispatch_queued = 0u; StageRunnerSumReport(state, dispatch->flags, rows);
	exchange_status = StageRunnerGraphSettleFinish(state);
	if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerVerifyCollectives(state, stream);
	if ( exchange_status == SPARK_STATUS_OK ) exchange_status = StageRunnerTakeFailure(state);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	StageRunnerTiming(state, runner->tp_rank, SparkMonotonicNs() - submit_started, steps);
	exchange_status = StageRunnerChainEnd(state, stream);
	phase_marks[4] = SparkMonotonicNs();
	if ( exchange_status == SPARK_STATUS_OK && rows > STAGE_RUNNER_WIDE_ROWS ) StageRunnerPhases(state, runner->tp_rank, phase_marks);
	if ( exchange_status != SPARK_STATUS_OK ) return exchange_status;
	if ( (dispatch->flags & SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY) != 0u ) { state->verify_step = in; state->verify_pending = 1u; }
	runner->stats.submitted_count++; runner->stats.completed_count++;
	if ( dispatch->completion_function != 0 )
	{
		if ( runner->owns_final_head == 0u ) memset(state->output_token_host, 0, (uint64_t)rows * sizeof(*state->output_token_host));
		StageRunnerFireCompletion(dispatch, state->output_token_host, rows);
	}
	return SPARK_STATUS_OK;
}

static void StageRunnerSettleDispatch(SparkStageRunnerState *state)
{
	uint32_t failed = SparkGpuStreamSynchronize(state->stream) != SPARK_GPU_SUCCESS ? 1u : 0u;
	for ( uint32_t lane = 0u; state->lanes.created != 0u && lane < SPARK_STAGE_RUNNER_LANES; ++lane )
		failed |= SparkGpuStreamSynchronize(state->lanes.lane[lane].stream) != SPARK_GPU_SUCCESS ? 1u : 0u;
	state->dispatch_queued = 0u;
	if ( failed != 0u ) fprintf(stderr, "sparkpipe_stage_runner: a failed dispatch's queued copies and kernels did not complete; the lane's device state is lost\n");
}

SparkStatus SparkStageRunnerSubmit(SparkStageRunner *runner, const SparkStageRunnerDispatch *dispatch)
{
	const SparkStatus status = StageRunnerSubmitBody(runner, dispatch);
	SparkStageRunnerState *state = runner != 0 ? (SparkStageRunnerState *)runner->private_state : 0;
	if ( status != SPARK_STATUS_OK && state != 0 )
	{
		if ( state->dispatch_queued != 0u || state->graph_launched != 0u ) StageRunnerSettleDispatch(state);
		state->graph_launched = 0u;
		if ( state->device_collective_created != 0 )
		{
			if ( SparkTpDeviceCollectiveEndChain(&state->device_collective, state->stream) == SPARK_STATUS_BUSY )
			{ StageRunnerSettleDispatch(state); (void)SparkTpDeviceCollectiveEndChain(&state->device_collective, state->stream); }
			(void)SparkTpDeviceCollectiveVerifyDeferred(&state->device_collective, state->stream);
		}
	}
	return status;
}

SparkStatus SparkStageRunnerResetSlots(SparkStageRunner *runner, const uint32_t *slots, uint32_t count)
{
	if ( runner == 0 || runner->private_state == 0 || (count != 0u && slots == 0) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->streamed_failure != SPARK_STATUS_OK )
	{ fprintf(stderr, "sparkpipe_stage_runner: reset refused: a streamed prefill failed status=%d and its collective rounds may still be queued on this lane's stream; a reset cannot clear them, so the lane exits and must restart\n", (int)state->streamed_failure); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	if ( count != 0u && state->model_interface->reset_slot == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t i = 0u; i < count; ++i )
	{
		if ( state->deferred_active != 0u && slots[i] == state->deferred_slot ) { state->deferred_active = 0u; state->deferred_count = 0u; }
		const SparkStatus status = state->model_interface->reset_slot(state->model, slots[i], state->stream);
		if ( status != SPARK_STATUS_OK ) return status;
	}
	return SparkGpuStreamSynchronize(state->stream) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

SparkStatus SparkStageRunnerGetStats(const SparkStageRunner *runner, SparkStageRunnerStats *stats_out)
{
	if ( runner == 0 || stats_out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*stats_out = runner->stats;
	stats_out->lane_fatal = runner->private_state != 0 && ((const SparkStageRunnerState *)runner->private_state)->streamed_failure != SPARK_STATUS_OK ? 1u : 0u;
	return SPARK_STATUS_OK;
}

uint32_t SparkStageRunnerKvLayerCount(const SparkStageRunner *r) { return r != 0 && r->private_state != 0 ? ((const SparkStageRunnerState *)r->private_state)->geometry.kv_layer_count : 0u; }

SparkStatus SparkStageRunnerAttachKv(SparkStageRunner *runner, const SparkStageRunnerKv *kv)
{
	if ( runner == 0 || runner->private_state == 0 || kv == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->model_interface->attach_kv == 0 || kv->layer_count != state->geometry.kv_layer_count || kv->layer_page_bytes != state->geometry.kv_layer_page_bytes ||
		kv->second_layer_count != state->geometry.kv_second_layer_count ||
		(kv->second_layer_count != 0u && (kv->second_pool == 0 || kv->second_layer_page_bytes != state->geometry.kv_second_layer_page_bytes)) )
	{ fprintf(stderr, "sparkpipe_stage_runner: KV attach refused: binding has %u layers of %llu-byte pages, the slice needs %u of %llu\n", kv->layer_count, (unsigned long long)kv->layer_page_bytes, state->geometry.kv_layer_count, (unsigned long long)state->geometry.kv_layer_page_bytes); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
	const SparkKvShard want = state->geometry.kv_shard;
	const uint32_t sharded = want.degree > 1u ? 1u : 0u;
	if ( sharded != (kv->context_shard.degree > 1u ? 1u : 0u) || (sharded != 0u && (kv->context_shard.degree != want.degree || kv->context_shard.rank != want.rank || kv->context_shard.grain != want.grain)) )
	{ fprintf(stderr, "sparkpipe_stage_runner: KV attach refused: binding splits context %u/%u grain %u, the slice needs %u/%u grain %u\n", kv->context_shard.rank, kv->context_shard.degree, kv->context_shard.grain, sharded != 0u ? want.rank : 0u, sharded != 0u ? want.degree : 1u, sharded != 0u ? want.grain : 0u); SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED); }
	StageRunnerGraphDrop(state);
	const SparkStatus status = state->model_interface->attach_kv(state->model, kv);
	if ( status == SPARK_STATUS_OK ) { state->kv_attached = 1u; StageRunnerMemoryMark(state, "kv_attached", 0u); }
	return status;
}

uint64_t SparkStageRunnerRecurrentBytes(const SparkStageRunner *r) { return r != 0 && r->private_state != 0 ? ((const SparkStageRunnerState *)r->private_state)->geometry.recurrent_bytes : 0u; }

SparkStatus SparkStageRunnerSetTaps(SparkStageRunner *runner, const SparkStageRunnerTapEntry *entries, uint32_t entry_count, uint32_t capture)
{
	SparkStageRunnerTapPlan plan;
	uint32_t model_entries = 0u, final_entry = UINT32_MAX;
	if ( runner == 0 || runner->private_state == 0 || entries == 0 || entry_count == 0u || entry_count > SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->tap_plan.entry_count != 0u ) { fprintf(stderr, "sparkpipe_stage_runner: taps refused: a tap plan is already set\n"); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	for ( uint32_t i = 0u; i < entry_count; ++i )
	{
		for ( uint32_t o = 0u; o < i; ++o ) if ( entries[o].form == entries[i].form && entries[o].layer == entries[i].layer ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		if ( entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_FINAL ) final_entry = i;
		else if ( entries[i].form == SPARK_STAGE_RUNNER_TAP_FORM_OUTPUT && entries[i].layer < state->geometry.total_layers ) model_entries++;
		else SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if ( model_entries != 0u && state->model_interface->tap_plan == 0 ) { fprintf(stderr, "sparkpipe_stage_runner: taps refused: %s exports no layer outputs\n", state->model_interface->tag); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	const uint32_t tap_w = state->geometry.tap_width != 0u ? state->geometry.tap_width : state->geometry.hidden;
	const uint64_t stride = (uint64_t)entry_count * tap_w, slab_bytes = (uint64_t)state->max_rows * stride * sizeof(uint16_t);
	const uint64_t chain_bytes = (uint64_t)SPARK_STAGE_RUNNER_TAP_CHAIN_STEPS * state->sequence_capacity * stride * sizeof(uint16_t);
	if ( capture != 0u && (SparkGpuHostAlloc((void **)&state->tap_slab_host, slab_bytes, SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
		SparkGpuHostGetDevicePointer((void **)&state->tap_slab_device, state->tap_slab_host, 0) != SPARK_GPU_SUCCESS ||
		SparkGpuHostAlloc((void **)&state->tap_chain_host, chain_bytes, SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ||
		SparkGpuHostGetDevicePointer((void **)&state->tap_chain_device, state->tap_chain_host, 0) != SPARK_GPU_SUCCESS) )
	{ fprintf(stderr, "sparkpipe_stage_runner: taps refused: %llu + %llu bytes of mapped host memory are not available\n", (unsigned long long)slab_bytes, (unsigned long long)chain_bytes); StageRunnerTapFree(state); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	memset(&plan, 0, sizeof(plan));
	plan.entry_count = entry_count; memcpy(plan.entries, entries, (size_t)entry_count * sizeof(entries[0]));
	plan.capture = capture != 0u ? 1u : 0u; plan.row_capacity = state->max_rows; plan.slab = state->tap_slab_device;
	plan.row_stride_elements = stride; plan.first_row = &state->tap_first_row;
	if ( model_entries != 0u )
	{
		const SparkStatus status = state->model_interface->tap_plan(state->model, &plan);
		if ( status != SPARK_STATUS_OK ) { fprintf(stderr, "sparkpipe_stage_runner: taps refused by %s status=%d\n", state->model_interface->tag, (int)status); StageRunnerTapFree(state); return status; }
	}
	state->tap_plan = plan; state->tap_final_entry = final_entry; StageRunnerGraphDrop(state);
	fprintf(stderr, "sparkpipe_stage_runner: taps entries=%u capture=%u row_bytes=%llu slab_bytes=%llu chain_bytes=%llu\n", entry_count, plan.capture,
		(unsigned long long)(stride * sizeof(uint16_t)), (unsigned long long)(capture != 0u ? slab_bytes : 0u), (unsigned long long)(capture != 0u ? chain_bytes : 0u));
	return SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerTapShape(const SparkStageRunner *r, uint32_t *hidden, uint32_t *total_layers)
{
	if ( r == 0 || r->private_state == 0 || hidden == 0 || total_layers == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	*hidden = s->geometry.tap_width != 0u ? s->geometry.tap_width : s->geometry.hidden; *total_layers = s->geometry.total_layers;
	return SPARK_STATUS_OK;
}

uint32_t SparkStageRunnerTapFirstRow(const SparkStageRunner *r) { return r != 0 && r->private_state != 0 ? ((const SparkStageRunnerState *)r->private_state)->tap_first_row : 0u; }

const uint16_t *SparkStageRunnerTapRows(const SparkStageRunner *r, uint32_t step, uint32_t rows, uint64_t *row_stride_elements)
{
	if ( r == 0 || r->private_state == 0 ) return 0;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	if ( s->tap_slab_host == 0 || rows != s->tap_last_rows || step >= s->tap_last_steps ) return 0;
	if ( row_stride_elements != 0 ) *row_stride_elements = s->tap_plan.row_stride_elements;
	return s->tap_last_steps == 1u ? s->tap_slab_host : s->tap_chain_host + (uint64_t)step * rows * s->tap_plan.row_stride_elements;
}

uint64_t SparkStageRunnerTakeCaptureNs(SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 ) return 0u;
	SparkStageRunnerState *s = (SparkStageRunnerState *)r->private_state;
	const uint64_t ns = s->capture_ns; s->capture_ns = 0u; return ns;
}

uint32_t SparkStageRunnerVerifyCapable(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 ) return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->geometry.recurrent_bytes == 0u || s->model_interface->keep_rows != 0 ? 1u : 0u;
}

uint32_t SparkStageRunnerTreeVerifyCapable(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 || SparkStageRunnerVerifyCapable(r) == 0u ) return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->geometry.tree_verify != 0u && s->model_interface->keep_rows != 0 && s->verify_path_rows != 0 ? 1u : 0u;
}

uint32_t SparkStageRunnerTreeSlotGrain(const SparkStageRunner *r)
{
	if ( SparkStageRunnerTreeVerifyCapable(r) == 0u ) return 0u;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->geometry.tree_slot_grain != 0u ? s->geometry.tree_slot_grain : s->geometry.kv_shard.grain * s->geometry.kv_shard.degree;
}

static void StageRunnerKeepGraphEvictLru(SparkStageRunnerState *state, uint32_t keep_slot)
{
	while ( state->keep_graph_active_count >= STAGE_RUNNER_KEEP_GRAPH_MAX_ACTIVE || (state->keep_graph_active_count > 1u && StageRunnerGraphMemPressure(state) != 0u) )
	{
		const uint32_t victim = StageRunnerFindLruVictim(state->keep_graph_program, state->keep_graph_last_use, STAGE_RUNNER_KEEP_GRAPH_SLOTS, keep_slot);
		if ( victim >= STAGE_RUNNER_KEEP_GRAPH_SLOTS ) break;
		StageRunnerKeepProgramDrop(state, victim);
	}
}

static SparkStatus StageRunnerKeepRun(SparkStageRunnerState *state, const SparkStageRunnerStep *keep_step,
	const uint32_t *kept, const uint32_t *path_rows, const uint32_t *path_begin, uint32_t sequences)
{
	const uint32_t slot_key = StageRunnerGraphSlotKey(keep_step);
	const uint32_t eligible = state->programs != 0u && state->graph_max_active != 0u && state->queue != 0 &&
		slot_key != 0u && slot_key <= STAGE_RUNNER_GRAPH_KEYS && keep_step->rows != 0u && keep_step->rows <= STAGE_RUNNER_GRAPH_ROWS ? 1u : 0u;
	const uint32_t slot = eligible != 0u ? (slot_key - 1u) * STAGE_RUNNER_GRAPH_ROWS + keep_step->rows - 1u : 0u;
	SparkStageRunnerStep identity;
	const uint32_t *kept_src = kept, *path_rows_src = path_rows, *path_begin_src = path_begin;
	if ( eligible != 0u )
	{
		StageRunnerGraphIdentity(keep_step, 1u, &identity);
		if ( state->keep_graph_noop[slot] != 0u && memcmp(&state->keep_graph_input[slot], &identity, sizeof(identity)) == 0 ) return SPARK_STATUS_OK;
	}
	if ( state->verify_kept_host != 0 ) { memcpy(state->verify_kept_host, kept, (size_t)sequences * sizeof(uint32_t)); kept_src = state->verify_kept_host; }
	if ( SparkGpuMemcpyAsync(state->verify_kept, kept_src, (uint64_t)sequences * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	if ( path_rows != 0 )
	{
		const uint32_t path_count = path_begin[sequences];
		if ( state->verify_path_rows_host != 0 && state->verify_path_begin_host != 0 )
		{
			memcpy(state->verify_path_rows_host, path_rows, (size_t)path_count * sizeof(uint32_t));
			memcpy(state->verify_path_begin_host, path_begin, ((size_t)sequences + 1u) * sizeof(uint32_t));
			path_rows_src = state->verify_path_rows_host; path_begin_src = state->verify_path_begin_host;
		}
		if ( SparkGpuMemcpyAsync(state->verify_path_rows, path_rows_src, (uint64_t)path_count * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS ||
			SparkGpuMemcpyAsync(state->verify_path_begin, path_begin_src, ((uint64_t)sequences + 1u) * sizeof(uint32_t), SPARK_GPU_COPY_HOST_TO_DEVICE, state->stream) != SPARK_GPU_SUCCESS )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( eligible != 0u && state->keep_graph_disabled[slot] == 0u )
	{
		if ( state->keep_graph_program[slot] != 0 && memcmp(&state->keep_graph_input[slot], &identity, sizeof(identity)) != 0 ) StageRunnerKeepProgramDrop(state, slot);
		if ( state->keep_graph_program[slot] == 0 )
		{
			SparkDeviceProgram *program = 0;
			SparkDeviceProgramInfo info;
			StageRunnerKeepGraphEvictLru(state, slot);
			const uint64_t avail_before = StageRunnerMemInfo(0);
			memset(&info, 0, sizeof(info));
			SparkStatus status = SparkDeviceProgramRecord(state->queue, "stage runner keep rows");
			if ( status == SPARK_STATUS_OK )
			{
				status = state->model_interface->keep_rows(state->model, keep_step, state->verify_kept, state->stream);
				const SparkStatus finished = SparkDeviceProgramFinish(state->queue, &program);
				if ( status != SPARK_STATUS_OK ) { if ( program != 0 ) (void)SparkDeviceProgramDestroy(program); return status; }
				status = finished;
			}
			if ( status == SPARK_STATUS_OK && program != 0 ) status = SparkDeviceProgramGetInfo(program, &info);
			if ( status == SPARK_STATUS_OK && program != 0 )
			{
				if ( info.nodes == 0u ) { (void)SparkDeviceProgramDestroy(program); state->keep_graph_noop[slot] = 1u; state->keep_graph_input[slot] = identity; return SPARK_STATUS_OK; }
				const uint64_t kb = StageRunnerGraphEstimateBytes(avail_before, info.nodes);
				state->keep_graph_program[slot] = program; state->keep_graph_active_count++; state->keep_graph_bytes[slot] = kb;
				state->keep_graph_total_bytes += kb; state->keep_graph_input[slot] = identity; state->keep_graph_last_use[slot] = ++state->keep_graph_use_tick;
				return SparkDeviceProgramRun(program, state->queue, 0, 0u);
			}
			if ( program != 0 ) (void)SparkDeviceProgramDestroy(program);
			state->keep_graph_disabled[slot] = 1u;
		}
		else { state->keep_graph_last_use[slot] = ++state->keep_graph_use_tick; return SparkDeviceProgramRun(state->keep_graph_program[slot], state->queue, 0, 0u); }
	}
	return state->model_interface->keep_rows(state->model, keep_step, state->verify_kept, state->stream);
}

SparkStatus SparkStageRunnerKeepPath(SparkStageRunner *runner, const uint32_t *path_rows, const uint32_t *path_begin, const uint32_t *kept, uint32_t sequences)
{
	SparkStageRunnerStep keep_step;
	if ( runner == 0 || runner->private_state == 0 || path_rows == 0 || path_begin == 0 || kept == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->verify_pending == 0u || sequences != state->verify_step.sequences || state->model_interface->keep_rows == 0 || state->verify_path_rows == 0 ||
		sequences > state->verify_kept_capacity || path_begin[sequences] > state->verify_path_capacity || path_begin[sequences] > state->verify_step.rows )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t s = 0u; s < sequences; s++ )
	{
		if ( path_begin[s + 1u] < path_begin[s] || kept[s] != path_begin[s + 1u] - path_begin[s] || kept[s] == 0u ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		for ( uint32_t i = path_begin[s]; i < path_begin[s + 1u]; i++ )
			if ( path_rows[i] >= state->verify_step.rows || (i > path_begin[s] && state->verify_step.host_parent_rows != 0 && state->verify_step.host_parent_rows[path_rows[i]] != path_rows[i - 1u]) )
				SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	state->verify_pending = 0u; keep_step = state->verify_step;
	keep_step.sequence_row_indices = state->verify_path_rows; keep_step.sequence_row_begin = state->verify_path_begin;
	return StageRunnerKeepRun(state, &keep_step, kept, path_rows, path_begin, sequences);
}

SparkStatus SparkStageRunnerKeepRows(SparkStageRunner *runner, const uint32_t *kept, uint32_t sequences)
{
	if ( runner == 0 || runner->private_state == 0 || kept == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->verify_pending == 0u || sequences != state->verify_step.sequences ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	state->verify_pending = 0u;
	if ( state->model_interface->keep_rows == 0 ) return state->geometry.recurrent_bytes == 0u ? SPARK_STATUS_OK : SPARK_STATUS_UNSUPPORTED;
	if ( sequences > state->verify_kept_capacity ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return StageRunnerKeepRun(state, &state->verify_step, kept, 0, 0, sequences);
}

SparkStatus SparkStageRunnerCheck(SparkStageRunner *runner)
{
	if ( runner == 0 || runner->private_state == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->streamed_failure != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( state->route_fault_host != 0 && *(volatile uint32_t *)state->route_fault_host != 0u )
	{ *(volatile uint32_t *)state->route_fault_host = 0u; fprintf(stderr, "sparkpipe_stage_runner: step failed: a router row held fewer finite scores than the experts it routes to\n"); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	return state->model_interface->check != 0 ? state->model_interface->check(state->model) : SPARK_STATUS_OK;
}

SparkStatus SparkStageRunnerRecurrentCopy(SparkStageRunner *runner, uint32_t to_buffer, uint32_t slot, void *buffer, uint64_t bytes, SparkDeviceQueue *queue)
{
	if ( runner == 0 || runner->private_state == 0 || buffer == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	if ( state->model_interface->recurrent_copy == 0 || bytes != state->geometry.recurrent_bytes || (queue != 0 && queue != state->queue) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	return state->model_interface->recurrent_copy(state->model, to_buffer, slot, buffer, bytes, queue != 0 ? (void *)state->stream : 0);
}

SparkStatus SparkStageRunnerPackIdentity(const SparkStageRunner *runner, uint8_t *digest, uint32_t digest_bytes)
{
	if ( runner == 0 || runner->private_state == 0 || digest == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const SparkStageRunnerState *state = (const SparkStageRunnerState *)runner->private_state;
	if ( state->lazy_pack == 0 || digest_bytes != sizeof(state->lazy_pack->pack_sha256) ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	memcpy(digest, state->lazy_pack->pack_sha256, digest_bytes);
	return SPARK_STATUS_OK;
}

const void *SparkStageRunnerProbeBuffers(const SparkStageRunner *r)
{
	if ( r == 0 || r->private_state == 0 ) return 0;
	const SparkStageRunnerState *s = (const SparkStageRunnerState *)r->private_state;
	return s->model_interface->probe_buffers != 0 ? s->model_interface->probe_buffers(s->model) : 0;
}

void *SparkStageRunnerModel(const SparkStageRunner *r) { return r != 0 && r->private_state != 0 ? ((const SparkStageRunnerState *)r->private_state)->model : 0; }
SparkDeviceQueue *SparkStageRunnerQueue(const SparkStageRunner *r) { return r != 0 && r->private_state != 0 ? ((const SparkStageRunnerState *)r->private_state)->queue : 0; }
uint32_t SparkStageRunnerImplementationFlags(void) { return 0u; }

void SparkStageRunnerDestroy(SparkStageRunner *runner)
{
	if ( runner == 0 || runner->private_state == 0 ) return;
	SparkStageRunnerState *state = (SparkStageRunnerState *)runner->private_state;
	StageRunnerGraphDrop(state);
	if ( state->queue != 0 ) (void)SparkDeviceQueueDestroy(state->queue);
	state->queue = 0; StageRunnerDestroyLanes(state); StageRunnerGraphPrefetchFree(state); StageRunnerTapFree(state); SparkStageRunnerStrayReport(state);
	free(state->deferred_tokens); free(state->step_frame); free(state->stray_head_bits); free(state->stray_seen_bits);
	state->stray_head_bits = 0; state->stray_seen_bits = 0;
	if ( state->device_collective_created != 0 )
	{
		SparkTpDeviceCollectiveDestroy(&state->device_collective);
		if ( state->device_collective.implementation != 0 ) return;
		if ( state->sum_share != 0 ) (void)SparkGpuFree(state->sum_share);
		state->sum_share = 0; state->sum_share_elements = 0u; state->device_collective_created = 0;
	}
	if ( state->lease_sets != 0 && (SparkStageRunnerReleaseLease(state) != SPARK_STATUS_OK || SparkWeightdLeaseSetsDestroy(state->lease_sets) != SPARK_STATUS_OK) ) return;
	state->lease_sets = 0;
	if ( state->lazy_pack != 0 ) { if ( SparkWeightdLazyPackDestroy(state->lazy_pack) != SPARK_STATUS_OK ) return; state->lazy_pack = 0; }
	if ( state->mesh_mapping != 0 && munmap(state->mesh_mapping, (size_t)state->mesh_mapping_bytes) == 0 ) state->mesh_mapping = 0;
	if ( state->switch_tokens != 0 && SparkGpuFree(state->switch_tokens) == SPARK_GPU_SUCCESS ) state->switch_tokens = 0;
	if ( state->model != 0 ) state->model_interface->close(state->model);
	state->model = 0;
	while ( state->layer_events_created != 0u ) (void)SparkGpuEventDestroy(state->layer_event[--state->layer_events_created]);
	while ( state->round_events_created != 0u ) (void)SparkGpuEventDestroy(state->round_event[--state->round_events_created]);
	void *host_frees[] = { state->layer_event, state->layer_host_ns, state->layer_round_ms, state->layer_gpu_ms, state->layer_enqueue_ms,
		state->layer_lag_ms, state->lease_keys, state->group_offset_host };
	for ( uint32_t i = 0u; i < 8u; ++i ) free(host_frees[i]);
	void *pinned_frees[] = { state->route_fault_host, state->output_token_host, state->output_score_host, state->token_ids_host,
		state->distribution_rows_host, state->distribution_positions_host, state->distribution_rules_host };
	for ( uint32_t i = 0u; i < 7u; ++i ) (void)SparkGpuFreeHost(pinned_frees[i]);
	void *gpu_frees[] = { state->distribution_rows, state->distribution_positions, state->distribution_rules, state->distribution_logprobs,
		state->distribution_hidden, state->distribution_normed, state->distribution_logits, state->distribution_gathered,
		state->verify_kept, state->verify_path_rows, state->verify_path_begin, state->chain_step_device,
		state->head_certified_fp8_payload, state->head_certified_fp8_scale_f32, state->head_certified_fp8_norm_f32,
		state->head_certified_scratch, state->head_certified_candidates, state->head_screened_count,
		state->hidden, state->head_normed, state->embed_table, state->head_maxloc, state->head_hidden, state->head_token, state->head_score,
		state->head_candidate_token, state->head_candidate_score, state->output_token, state->output_score,
		state->positions, state->token_ids_device, state->context_length, state->sequence_of_row, state->recurrent_index };
	for ( uint32_t i = 0u; i < sizeof(gpu_frees) / sizeof(gpu_frees[0]); ++i ) (void)SparkGpuFree(gpu_frees[i]);
	free(state);
	runner->private_state = 0;
}
