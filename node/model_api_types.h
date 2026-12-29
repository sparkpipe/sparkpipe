#ifndef MODEL_API_TYPES_H
#define MODEL_API_TYPES_H

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "spark_filesystem.h"
#include "sparkpipe/spark_chat_template.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_model_batch_engine.h"
#include "sparkpipe/spark_model_resident_deployment.h"
#include "sparkpipe/spark_quant_arm.h"
#include "sparkpipe/spark_sampling.h"
#include "sparkpipe/spark_sha256.h"
#include "sparkpipe/spark_tokenizer_sidecar.h"
#include "sparkpipe/spark_tp_chain_ordinal.h"

#define API_MAX_BODY (16u * 1024u * 1024u)
#define API_MAX_HEADER (64u * 1024u)
#define API_MAX_PROMPT_TOKENS (1048576u)
#define API_MAX_STOP_TOKENS 16
#define API_MAX_OUTPUT_TOKENS (131072u)
#define API_TOKEN_TEXT_BYTES 12u
#define API_MAX_INFLIGHT 16u
#define API_MAX_CONNECTIONS 256u
#define API_IO_TIMEOUT_SECONDS 30
#define API_WAIT_SLICE_MS 10u
#define API_STREAM_BATCH_TOKENS 64u
#define API_UTF8_MAX_SEQUENCE 4u
#define API_STREAM_EVENT_END "}\n\n"
#define API_WAIT_DONE 0u
#define API_WAIT_TOKENS 1u
#define API_WAIT_ADMISSION 2u
#define API_BUSY_RETRY_MS 5
#define API_SEQUENCE_SAVE_MS 60000u
#define API_HEALTH_REFRESH_MS 1000u
#define API_STOP_DRAIN_MS 10000u
#define API_STOP_BOUND_SECONDS 15u
#define API_CACHE_STATE_WAIT_MS 5000u
#define API_CACHE_STATE_SLICE_MS 50u
#define API_CACHE_STATE_GRACE_MS 1000u
#define API_PROBE_IDLE 0u
#define API_PROBE_ASKED 1u
#define API_PROBE_WAITING 2u
#define API_PROBE_DONE 3u
#define API_PROBE_ABANDONED 4u
#define API_CACHE_JSON_BYTES 320u
#define API_USAGE_JSON_BYTES (160u + API_CACHE_JSON_BYTES)
#define API_WORKSPACE_POOL_SIZE 4u
#define API_WORKSPACE_POOL_MAX_SYMBOLS (1024u * 1024u)
#define API_ACCEPT_BACKOFF_MS 50u
#define API_MAX_TOOLS 64u
#define API_MAX_TOOL_PARAMS 32u
#define API_TOOL_NAME_BYTES 256u
#define API_PARAM_NAME_BYTES 256u
#define API_PTYPE_STR 1u
#define API_PTYPE_INT 2u
#define API_PTYPE_NUM 4u
#define API_PTYPE_BOOL 8u
#define API_PTYPE_ARR 16u
#define API_PTYPE_OBJ 32u

typedef struct ApiToolParamSpec {
	char name[API_PARAM_NAME_BYTES];
	uint32_t type_mask;
} ApiToolParamSpec;

typedef struct ApiToolFuncSpec {
	char name[API_TOOL_NAME_BYTES];
	uint32_t param_count;
	ApiToolParamSpec params[API_MAX_TOOL_PARAMS];
} ApiToolFuncSpec;

typedef struct ApiToolSchema {
	uint32_t parse_enabled, func_count;
	ApiToolFuncSpec funcs[API_MAX_TOOLS];
} ApiToolSchema;

typedef struct ApiOptions {
	uint32_t stream;
	uint32_t priority;
	uint32_t deadline_ms;
	uint32_t seeded;
	uint32_t top_k;
	uint32_t logprobs;
	uint32_t drafts_disabled;
	uint32_t explicit_cache_points;
	uint32_t cache_point_count;
	uint32_t cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS];
	uint32_t cache_point_min_advance;
	float temperature;
	float top_p;
	uint64_t seed;
} ApiOptions;

typedef struct ApiRequest {
	uint64_t id;
	uint64_t started_ms;
	uint64_t *token_ready_ns;
	uint64_t accepted_ns;
	uint64_t first_dispatch_ns;
	uint64_t restore_wait_ns;
	uint64_t background_wait_ns;
	uint64_t deadline_ms;
	uint64_t seed;
	uint32_t *prompt_tokens;
	uint32_t prompt_count;
	uint32_t max_tokens;
	uint32_t *output_token_ids;
	uint32_t cancel_pending;
	uint32_t *stop_tokens;
	uint32_t stale_prefix_recompute_count;
	uint32_t cached_prompt_token_count;
	uint32_t matched_prompt_token_count;
	uint32_t engine_completed;
	uint32_t served_counted;
	uint32_t stop_token_count;
	uint32_t priority;
	uint32_t stream;
	uint32_t deadline_expired;
	uint32_t engine_latched;
	uint32_t top_k;
	uint32_t logprob_count;
	uint32_t drafts_disabled;
	uint32_t cache_point_count;
	uint32_t cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS];
	uint32_t cache_point_min_advance;
	uint32_t tool_parse_enabled;
	uint32_t tool_called;
	ApiToolSchema *tool_schema;
	char *tokens_json;
	size_t tokens_json_capacity;
	volatile uint32_t tokens_json_len;
	volatile uint32_t output_token_count;
	volatile uint32_t published_token_count;
	volatile uint32_t status;
	volatile int32_t done;
	volatile int32_t submitted;
	volatile int32_t inflight;
	volatile int32_t orphaned;
	float temperature;
	float top_p;
	SparkModelBatchRequestHandle handle;
	SparkSamplingLogprob *logprobs;
	pthread_mutex_t mutex;
	pthread_cond_t cond;
	struct ApiRequest *next;
} ApiRequest;

typedef struct ApiState {
	SparkModelBatchEngine *engine;
	pthread_mutex_t queue_mutex;
	int32_t wake_fds[2];
	ApiRequest *queue_head;
	ApiRequest *queue_tail;
	volatile int32_t running;
	volatile int32_t ready;
	uint64_t next_id;
	uint64_t served;
	uint64_t seq_saved_ms;
	const char *runtime_root;
	const char *prefix_index_path;
	uint32_t context_limit;
	uint32_t health_rank_count;
	uint32_t health_connected_rank_count;
	uint32_t health_missing_rank;
	uint32_t health_degraded_rank;
	uint32_t health_write_alert_rank;
	volatile uint32_t bringup_status;
	uint64_t health_kv_capacity_tokens;
	uint64_t health_kv_capacity_max_tokens;
	uint64_t last_activity_ms;
	uint64_t bringup_started_ms;
	uint32_t health_failed_status;
	uint32_t health_live_requests;
	uint32_t prefix_checkpoint_interval;
	uint32_t batching_events;
	volatile uint32_t bringup_attempts;
	const char *volatile bringup_phase;
} ApiState;

static ApiState S;
static SparkTokenizerSidecar Sidecar;
static int32_t HaveSidecar;
static int32_t HaveQuantArm;
static uint32_t ApiOutputVocabulary;
static uint32_t TextPromptPrefixCount;
static uint32_t ChatStopTokenCount;
static SparkQuantArm QuantArm;
static const SparkModelResidentChatTemplate *ChatTemplate;
static uint32_t TextPromptPrefix[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_TEXT_PROMPT_PREFIX_COUNT];
static uint32_t ChatStopTokens[SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS];
static char ApiBootTag[32];
static char ApiBootId[48];
static char ApiBinarySha256[SPARK_SHA256_HEX_BYTES];

typedef struct ApiCacheProbe {
	pthread_mutex_t mutex;
	pthread_cond_t cond;
	uint32_t stage;
	uint32_t status;
	uint32_t *tokens;
	uint32_t token_count;
	uint32_t by_identity;
	uint64_t deadline_ms;
	SparkModelServingCacheIdentity identity;
	SparkModelBatchCacheState state;
} ApiCacheProbe;

static ApiCacheProbe Probe = {
	.mutex = PTHREAD_MUTEX_INITIALIZER,
	.cond = PTHREAD_COND_INITIALIZER,
};
static volatile uint32_t ApiSessionsAccepted;
static uint32_t ApiActiveConnections;
static volatile sig_atomic_t api_stop_requested;
static volatile sig_atomic_t api_worker_started;

static inline int32_t api_pool_slot_claim(uint32_t *mask, uint32_t count)
{
	uint32_t cur = __atomic_load_n(mask, __ATOMIC_RELAXED);
	uint32_t full = count >= 32u ? UINT32_MAX : ((1u << count) - 1u);
	while (cur != full) {
		uint32_t bit = (uint32_t)__builtin_ctz(~cur);
		if (bit >= count)
			break;
		if (__atomic_compare_exchange_n(mask, &cur, cur | (1u << bit),
				0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
			return (int32_t)bit;
	}
	return -1;
}

static inline void api_pool_slot_release(uint32_t *mask, int32_t slot)
{
	if (slot >= 0)
		__atomic_fetch_and(mask, ~(1u << (uint32_t)slot), __ATOMIC_RELEASE);
}

#endif
