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
#define STAGE_SERVING_SMALL_SEQSLOT_OFF (STAGE_SERVING_SMALL_RUNS_OFF + SPARK_STAGE_SERVING_MAX_LANES + 1u)
#define STAGE_SERVING_SMALL_ORDER_OFF (STAGE_SERVING_SMALL_SEQSLOT_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_BASE_WORDS (STAGE_SERVING_SMALL_ORDER_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_SLOTS_OFF STAGE_SERVING_SMALL_BASE_WORDS
#define STAGE_SERVING_SMALL_FORK_OFF (STAGE_SERVING_SMALL_SLOTS_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_OFFSET_OFF (STAGE_SERVING_SMALL_FORK_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_PARENT_OFF (STAGE_SERVING_SMALL_OFFSET_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_LOADS_OFF (STAGE_SERVING_SMALL_PARENT_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_SAVES_OFF (STAGE_SERVING_SMALL_LOADS_OFF + STAGE_SERVING_SMALL_ROWS)
#define STAGE_SERVING_SMALL_TOTAL_WORDS (STAGE_SERVING_SMALL_SAVES_OFF + STAGE_SERVING_SMALL_ROWS)

_Static_assert(SPARK_STAGE_SERVING_MAX_LANES + 1u <= STAGE_SERVING_SMALL_SEQSLOT_OFF - STAGE_SERVING_SMALL_RUNS_OFF,
	"runs buffer capacity");

typedef struct SparkStageServingState {
	const SparkStageServingModel *model;
	uint32_t implementation_flags, saves_held, streamed_failed, max_rows, max_shared_rows;
	uint32_t small_frame, keep_pending, tree_frame, publish_completed;
	uint32_t wave_host_count, chain_host_count, publish_host_count;
	uint32_t verify_host_count[STAGE_SERVING_VERIFY_BUCKETS];
	uint32_t tap_count, tap_rank, tap_window, tap_stream_down, tap_full;
	uint32_t tap_thread_live, tap_thread_stop, tap_async_failed;
	SparkStageRunner runner;
	SparkStageRunnerConfiguration runner_config;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
	char *pack_path, *stray_working_set_path, *weightd_socket_path;
	char *streamed_partner_pack, *streamed_fabric_device, *streamed_pair_device;
	char *tap_file, *tap_stream;
	uint64_t state_memory_bytes, chain_host_steps, publish_host_ns, publish_host_lanes;
	uint64_t tap_file_max_bytes, tap_retry_ns, tap_written, tap_serial, tap_fingerprint;
	uint64_t wave_host_ns[5], chain_host_ns[5];
	uint64_t verify_host_ns[STAGE_SERVING_VERIFY_BUCKETS][6];
	uint64_t verify_host_rows[STAGE_SERVING_VERIFY_BUCKETS];
	uint64_t lane_contexts[SPARK_STAGE_SERVING_MAX_LANES];
	uint64_t row_sequence_ids[SPARK_STAGE_SERVING_MAX_ROWS], row_positions[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkTpDeviceCollectiveConfig device_config;
	SparkWeightdClient *lane_client;
	int32_t device_collective_present, tap_socket;
	SparkDeviceBuffer positions_host, context_host, state_host, positions_device, context_device, state_device;
	SparkDeviceBuffer runs_host, runs_device, seqslot_host, target_host, seqslot_device, order_host, order_device;
	SparkDeviceBuffer slots_host, slots_device, fork_host, fork_device, offset_host, offset_device;
	SparkDeviceBuffer parent_host, parent_device, loads_host, loads_device, saves_host, saves_device;
	SparkDeviceBuffer small_meta_host, small_meta_device, output_tokens, output_scores, tokens_host;
	uint32_t path_begin[SPARK_STAGE_SERVING_MAX_LANES + 1u];
	uint32_t path_rows[SPARK_STAGE_SERVING_MAX_ROWS], row_slots[SPARK_STAGE_SERVING_MAX_ROWS];
	uint32_t tap_tokens[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkStageKvBinding kv;
	SparkModelDriverCacheLane cache_lanes[SPARK_STAGE_SERVING_MAX_LANES];
	SparkModelDriverCacheLane prefetch_lanes[SPARK_STAGE_SERVING_MAX_LANES];
	atomic_uint lane_states[SPARK_STAGE_SERVING_MAX_LANES];
	atomic_ullong reset_generation;
	SparkModelDriverCompletion publish_completion;
	uint32_t distribution_rows[SPARK_STAGE_SERVING_MAX_ROWS], distribution_positions[SPARK_STAGE_SERVING_MAX_ROWS];
	uint32_t distribution_lanes[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkRowSampling distribution_rules[SPARK_STAGE_SERVING_MAX_ROWS];
	SparkStageRunnerTapEntry tap_entries[SPARK_STAGE_RUNNER_TAP_MAX_ENTRIES];
	FILE *tap_out;
	uint8_t *tap_buffer, *tap_async_buf;
	size_t tap_buffered, tap_cap, tap_async_cap, tap_async_bytes;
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
	uint32_t rows, active;
	const uint32_t *row_slots;
	const uint64_t *row_sequence_ids, *row_positions;
	uint8_t *bound;
	uint64_t *sequence_ids, *next_positions;
} SparkStageServingContinuity;

typedef struct StageServingInputCopy {
	SparkDeviceBuffer *device, *host;
	uint64_t bytes;
} StageServingInputCopy;

static const SparkStageServingModel *StageServingBoundModel;
static SparkModelServingAdapterDescriptor StageServingDescriptor;

static uint32_t StageServingResidentCap(const SparkStageServingState *s)
{
	return s->runner_config.resident_sequence_capacity
		? s->runner_config.resident_sequence_capacity
		: s->runner_config.max_active_sequence_count;
}

static void ServingLog(const SparkStageServingState *s, const char *msg)
{
	fprintf(stderr, "%s adapter: %s\n", s->model->module_tag, msg);
}

#define StageServingWords(b) ((uint32_t *)(b)->host)
#define StageServingAddress(b) ((void *)(uintptr_t)(b)->device)
#define StageServingOwnPack(fl) (((fl) & SPARK_STAGE_RUNNER_FLAG_OWN_PACK) ? 1u : 0u)

static uint32_t *StageServingMetaWords(const SparkStageServingState *s, uint32_t off, const SparkDeviceBuffer *b)
{
	return s->small_frame ? StageServingWords(&s->small_meta_host) + off : StageServingWords(b);
}

static const uint32_t *StageServingMetaDev(const SparkStageServingState *s, uint32_t off, const SparkDeviceBuffer *b)
{
	if (!s->small_frame)
		return StageServingAddress(b);
	return (const uint32_t *)(uintptr_t)(s->small_meta_device.device + (uint64_t)off * 4u);
}

#define StageServingPosHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_POS_OFF, &(s)->positions_host)
#define StageServingContextHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_CTX_OFF, &(s)->context_host)
#define StageServingStateHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_STATE_OFF, &(s)->state_host)
#define StageServingRunsHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_RUNS_OFF, &(s)->runs_host)
#define StageServingSeqslotHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_SEQSLOT_OFF, &(s)->seqslot_host)
#define StageServingOrderHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_ORDER_OFF, &(s)->order_host)
#define StageServingSlotsHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_SLOTS_OFF, &(s)->slots_host)
#define StageServingParentHost(s) StageServingMetaWords((s), STAGE_SERVING_SMALL_PARENT_OFF, &(s)->parent_host)

static SparkStatus StageServingDeviceWait(const SparkStageServingState *s, SparkDeviceQueue *q, const char *site)
{
	if (!SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER))
		return SPARK_STATUS_OK;
	const SparkDeviceError *e = SparkDeviceLastError();
	fprintf(stderr, "%s adapter: %s wait failed: %s %s %" PRId32 ": %s\n",
		s->model->module_tag, site, e->operation, e->owner, (int32_t)e->backend_code, e->text);
	SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static SparkStatus StageServingFlushKeep(SparkStageServingState *s, const char *site)
{
	if (!s->keep_pending)
		return SPARK_STATUS_OK;
	s->keep_pending = 0u;
	SparkStatus st = StageServingDeviceWait(s, SparkStageRunnerQueue(&s->runner), site);
	return !st ? SparkStageRunnerCheck(&s->runner) : st;
}

#endif
