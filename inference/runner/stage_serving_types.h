#ifndef SPARKPIPE_STAGE_SERVING_TYPES_H
#define SPARKPIPE_STAGE_SERVING_TYPES_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "sparkpipe/spark_admission.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_serving_cache_admission.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_speculation_tree_frame.h"
#include "sparkpipe/spark_stage_kv_binding.h"
#include "sparkpipe/spark_stage_module_claims.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_serving_adapter.h"
#include "sparkpipe/spark_tap_stream.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"

#ifdef MSG_NOSIGNAL
#define STAGE_SERVING_TAP_SEND_FLAGS MSG_NOSIGNAL
#else
#define STAGE_SERVING_TAP_SEND_FLAGS 0
#endif
#define STAGE_SERVING_TAP_BUFFER_BYTES (8u << 20)
#define STAGE_SERVING_TAP_CONNECT_MS 3000
#define STAGE_SERVING_TAP_RECONNECT_MS 50
#define STAGE_SERVING_TAP_RETRY_NS 5000000000ull
#define STAGE_SERVING_TAP_SEND_TIMEOUT_MS 200
#define STAGE_SERVING_TAP_SEND_BUFFER_BYTES (64 << 20)
#define STAGE_SERVING_TAP_STREAM_ROWS 2048u
#define STAGE_SERVING_VERIFY_BUCKETS 4u
#define STAGE_SERVING_PROGRAM_ID 1u
#define STAGE_SERVING_BUFFERS 30u
#define STAGE_SERVING_SMALL_ROWS 64u
#define STAGE_SERVING_SMALL_LANES SPARK_STAGE_SERVING_MAX_LANES
#define STAGE_SERVING_SMALL_POS_OFF 0u
#define STAGE_SERVING_SMALL_CTX_OFF (STAGE_SERVING_SMALL_POS_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_STATE_OFF (STAGE_SERVING_SMALL_CTX_OFF + STAGE_SERVING_SMALL_LANES)
#define STAGE_SERVING_SMALL_RUNS_OFF (STAGE_SERVING_SMALL_STATE_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_SEQSLOT_OFF (STAGE_SERVING_SMALL_RUNS_OFF + STAGE_SERVING_SMALL_ROWS + 16u)
#define STAGE_SERVING_SMALL_ORDER_OFF (STAGE_SERVING_SMALL_SEQSLOT_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_BASE_WORDS (STAGE_SERVING_SMALL_ORDER_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_SLOTS_OFF STAGE_SERVING_SMALL_BASE_WORDS
#define STAGE_SERVING_SMALL_FORK_OFF (STAGE_SERVING_SMALL_SLOTS_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_OFFSET_OFF (STAGE_SERVING_SMALL_FORK_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_PARENT_OFF (STAGE_SERVING_SMALL_OFFSET_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_LOADS_OFF (STAGE_SERVING_SMALL_PARENT_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_SAVES_OFF (STAGE_SERVING_SMALL_LOADS_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_TOTAL_WORDS (STAGE_SERVING_SMALL_SAVES_OFF + STAGE_SERVING_SMALL_ROWS)

typedef struct SparkStageServingState {
	const SparkStageServingModel *model;
	uint32_t implementation_flags;
	uint32_t saves_held;
	uint32_t streamed_failed;
	uint32_t max_rows;
	uint32_t max_shared_rows;
	uint32_t small_frame;
	uint32_t keep_pending;
	uint32_t tree_frame;
	uint32_t publish_completed;
	SparkStageRunner runner;
	SparkStageRunnerConfiguration runner_config;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
	char *pack_path;
	char *stray_working_set_path;
	char *weightd_socket_path;
	char *streamed_partner_pack;
	char *streamed_fabric_device;
	char *streamed_pair_device;
	char *tap_file;
	char *tap_stream;
	uint64_t state_memory_bytes;
	uint64_t wave_host_ns[5];
	uint64_t chain_host_ns[5];
	uint64_t chain_host_steps;
	uint64_t publish_host_ns;
	uint64_t publish_host_lanes;
	uint64_t verify_host_ns[STAGE_SERVING_VERIFY_BUCKETS][6];
	uint64_t verify_host_rows[STAGE_SERVING_VERIFY_BUCKETS];
	uint64_t lane_contexts[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t row_sequence_ids[SPARK_STAGE_SERVING_MAX_ROWS];
	uint64_t row_positions[SPARK_STAGE_SERVING_MAX_ROWS];
	uint64_t tap_file_max_bytes;
	uint64_t tap_retry_ns;
	uint64_t tap_written;
	uint64_t tap_serial;
	uint64_t tap_fingerprint;
	SparkTpDeviceCollectiveConfig device_config;
	SparkWeightdClient *lane_client;
	int32_t device_collective_present;
	int32_t tap_socket;
	uint32_t wave_host_count;
	uint32_t chain_host_count;
	uint32_t verify_host_count[STAGE_SERVING_VERIFY_BUCKETS];
	uint32_t publish_host_count;
	SparkDeviceBuffer positions_host;
	SparkDeviceBuffer context_host;
	SparkDeviceBuffer state_host;
	SparkDeviceBuffer positions_device;
	SparkDeviceBuffer context_device;
	SparkDeviceBuffer state_device;
	SparkDeviceBuffer runs_host;
	SparkDeviceBuffer runs_device;
	SparkDeviceBuffer seqslot_host;
	SparkDeviceBuffer target_host;
	SparkDeviceBuffer seqslot_device;
	SparkDeviceBuffer order_host;
	SparkDeviceBuffer order_device;
	SparkDeviceBuffer slots_host;
	SparkDeviceBuffer slots_device;
	SparkDeviceBuffer fork_host;
	SparkDeviceBuffer fork_device;
	SparkDeviceBuffer offset_host;
	SparkDeviceBuffer offset_device;
	SparkDeviceBuffer parent_host;
	SparkDeviceBuffer parent_device;
	SparkDeviceBuffer loads_host;
	SparkDeviceBuffer loads_device;
	SparkDeviceBuffer saves_host;
	SparkDeviceBuffer saves_device;
	SparkDeviceBuffer small_meta_host;
	SparkDeviceBuffer small_meta_device;
	SparkDeviceBuffer output_tokens;
	SparkDeviceBuffer output_scores;
	SparkDeviceBuffer tokens_host;
	uint32_t path_begin[SPARK_STAGE_SERVING_MAX_LANES + 1u];
	uint32_t path_rows[SPARK_STAGE_SERVING_MAX_ROWS];
	uint32_t row_slots[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkStageKvBinding kv;
	SparkModelDriverCacheLane cache_lanes[SPARK_STAGE_SERVING_MAX_LANES];
	SparkModelDriverCacheLane prefetch_lanes[SPARK_STAGE_SERVING_MAX_LANES];
	atomic_uint lane_states[SPARK_STAGE_SERVING_MAX_LANES];
	atomic_ullong reset_generation;
	SparkModelDriverCompletion publish_completion;
	uint32_t distribution_rows[SPARK_STAGE_SERVING_MAX_ROWS];
	uint32_t distribution_positions[SPARK_STAGE_SERVING_MAX_ROWS];
	uint32_t distribution_lanes[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkRowSampling distribution_rules[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkStageRunnerTapEntry tap_entries[SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES];
	uint32_t tap_count;
	uint32_t tap_rank;
	uint32_t tap_window;
	uint32_t tap_stream_down;
	uint32_t tap_full;
	uint32_t tap_thread_live;
	uint32_t tap_thread_stop;
	uint32_t tap_async_failed;
	FILE *tap_out;
	uint8_t *tap_buffer;
	uint8_t *tap_async_buf;
	size_t tap_buffered;
	size_t tap_cap;
	size_t tap_async_cap;
	size_t tap_async_bytes;
	pthread_t tap_thread;
	pthread_mutex_t tap_lock;
	pthread_cond_t tap_cond;
	SparkTapStreamHello tap_hello;
} SparkStageServingState;

typedef struct SparkStageServingBuffer {
	SparkDeviceBuffer *buffer;
	SparkDeviceSpace space;
	uint64_t bytes;
} SparkStageServingBuffer;

typedef struct SparkStageServingContinuity {
	SparkStageServingState *state;
	uint32_t rows;
	uint32_t active;
	const uint32_t *row_slots;
	const uint64_t *row_sequence_ids;
	const uint64_t *row_positions;
	uint8_t *bound;
	uint64_t *sequence_ids;
	uint64_t *next_positions;
} SparkStageServingContinuity;

static const SparkStageServingModel *StageServingBoundModel;
static SparkModelServingAdapterDescriptor StageServingDescriptor;

static void *stage_serving_alloc_zero(size_t count, size_t elem_bytes)
{
	return calloc(count, elem_bytes);
}

static char *stage_serving_alloc_dup(const char *src)
{
	return strdup(src);
}

static void stage_serving_free_ptr(void *ptr)
{
	free(ptr);
}

static uint32_t *StageServingWords(const SparkDeviceBuffer *b)
{
	return (uint32_t *)b->host;
}

static void *StageServingAddress(const SparkDeviceBuffer *b)
{
	return (void *)(uintptr_t)b->device;
}

static uint32_t *StageServingSmallHost(const SparkStageServingState *s, uint32_t off)
{
	return StageServingWords(&s->small_meta_host) + off;
}

static const uint32_t *StageServingSmallDevice(const SparkStageServingState *s, uint32_t off)
{
	const uint64_t addr = s->small_meta_device.device + (uint64_t)off * sizeof(uint32_t);
	return (const uint32_t *)(uintptr_t)addr;
}

static uint32_t *StageServingMetaWords(const SparkStageServingState *s, uint32_t off, const SparkDeviceBuffer *b)
{
	return s->small_frame != 0u ? StageServingSmallHost(s, off) : StageServingWords(b);
}

static uint32_t *StageServingPosHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_POS_OFF, &s->positions_host);
}

static uint32_t *StageServingContextHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_CTX_OFF, &s->context_host);
}

static uint32_t *StageServingStateHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_STATE_OFF, &s->state_host);
}

static uint32_t *StageServingRunsHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_RUNS_OFF, &s->runs_host);
}

static uint32_t *StageServingSeqslotHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_SEQSLOT_OFF, &s->seqslot_host);
}

static uint32_t *StageServingOrderHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_ORDER_OFF, &s->order_host);
}

static uint32_t *StageServingSlotsHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_SLOTS_OFF, &s->slots_host);
}

static uint32_t *StageServingParentHost(const SparkStageServingState *s)
{
	return StageServingMetaWords(s, STAGE_SERVING_SMALL_PARENT_OFF, &s->parent_host);
}

static const uint32_t *StageServingMetaDev(const SparkStageServingState *s, uint32_t off, const SparkDeviceBuffer *b)
{
	return s->small_frame != 0u ? StageServingSmallDevice(s, off) : (const uint32_t *)StageServingAddress(b);
}

static uint32_t StageServingOwnPack(uint32_t runner_flags)
{
	return (runner_flags & SPARK_STAGE_RUNNER_FLAG_OWN_PACK) != 0u ? 1u : 0u;
}

typedef struct StageServingInputCopy {
	SparkDeviceBuffer *device;
	SparkDeviceBuffer *host;
	uint64_t bytes;
} StageServingInputCopy;

static SparkStatus StageServingDeviceWait(const SparkStageServingState *state,
	SparkDeviceQueue *queue, const char *site)
{
	const SparkDeviceError *error;
	if ( SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER) == SPARK_STATUS_OK )
		return SPARK_STATUS_OK;
	error = SparkDeviceLastError();
	fprintf(stderr, "%s adapter: %s device wait failed: %s %s code=%" PRId32 ": %s\n",
		state->model->module_tag, site, error->operation, error->owner,
		(int32_t)error->backend_code, error->text);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus StageServingFlushKeep(SparkStageServingState *state, const char *site)
{
	SparkStatus status;
	if ( state->keep_pending == 0u )
		return SPARK_STATUS_OK;
	state->keep_pending = 0u;
	status = StageServingDeviceWait(state, SparkStageRunnerQueue(&state->runner), site);
	if ( status == SPARK_STATUS_OK )
		status = SparkStageRunnerCheck(&state->runner);
	return status;
}

#endif
