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
#include <sys/mman.h>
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
#define API_WORKSPACE_POOL_SIZE API_MAX_CONNECTIONS
#define API_WORKSPACE_POOL_MAX_SYMBOLS (1024u * 1024u)
#define API_ACCEPT_BACKOFF_MS 50u
#define API_MAX_TOOLS 64u
#define API_MAX_TOOL_PARAMS 32u
#define API_TOOL_NAME_BYTES 96u
#define API_PARAM_NAME_BYTES 64u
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
	uint32_t stream, priority;
	uint32_t deadline_ms, seeded;
	uint32_t top_k, logprobs;
	uint32_t drafts_disabled, explicit_cache_points;
	uint32_t cache_point_count, cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS];
	uint32_t cache_point_min_advance;
	float temperature, top_p;
	uint64_t seed;
} ApiOptions;

typedef struct ApiRequest {
	uint64_t id, started_ms;
	uint64_t *token_ready_ns;
	uint64_t accepted_ns, first_dispatch_ns;
	uint64_t restore_wait_ns, background_wait_ns;
	uint64_t deadline_ms, seed;
	uint32_t *prompt_tokens;
	uint32_t prompt_count, max_tokens;
	uint32_t *output_token_ids;
	uint32_t cancel_pending;
	uint32_t *stop_tokens;
	uint32_t stale_prefix_recompute_count, cached_prompt_token_count;
	uint32_t matched_prompt_token_count, engine_completed;
	uint32_t served_counted, stop_token_count;
	uint32_t priority, stream;
	uint32_t deadline_expired, engine_latched;
	uint32_t top_k, logprob_count;
	uint32_t drafts_disabled, cache_point_count;
	uint32_t cache_points[SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS], cache_point_min_advance;
	uint32_t tool_parse_enabled, tool_called;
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
	float temperature, top_p;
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
	uint64_t next_id, served;
	uint64_t seq_saved_ms;
	const char *runtime_root;
	const char *prefix_index_path;
	uint32_t context_limit, health_rank_count;
	uint32_t health_connected_rank_count, health_missing_rank;
	uint32_t health_degraded_rank, health_write_alert_rank;
	volatile uint32_t bringup_status;
	uint64_t health_kv_capacity_tokens, health_kv_capacity_max_tokens;
	uint64_t last_activity_ms, bringup_started_ms;
	uint32_t health_failed_status, health_live_requests;
	uint32_t prefix_checkpoint_interval, batching_events;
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
	uint32_t stage, status;
	uint32_t *tokens;
	uint32_t token_count, by_identity;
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

#define API_POOL_SLOTS API_MAX_CONNECTIONS

typedef struct ApiSlabPool {
	uint8_t *base;
	size_t stride;
	uint32_t slots;
	uint64_t busy[4];
} ApiSlabPool;
_Static_assert(API_POOL_SLOTS <= 256u, "ApiSlabPool busy[4] capacity");

static inline int32_t api_slab_pool_init(ApiSlabPool *pool)
{
	int32_t flags = MAP_PRIVATE | MAP_ANONYMOUS;
	void *mem;
	if (pool->base)
		return 1;
#ifdef MAP_NORESERVE
	flags |= MAP_NORESERVE;
#endif
	pool->stride = (pool->stride + 63u) & ~(size_t)63u;
	mem = mmap(0, pool->stride * pool->slots, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (mem == MAP_FAILED)
		return 0;
	pool->base = mem;
	return 1;
}

static inline void *api_pool_slot_ptr(const ApiSlabPool *pool, int32_t slot)
{
	return pool->base + slot * pool->stride;
}

static inline int32_t api_slab_word_claim(uint64_t *word, uint32_t limit)
{
	uint64_t cur = __atomic_load_n(word, __ATOMIC_RELAXED);
	uint64_t full = limit >= 64u ? UINT64_MAX : ((UINT64_C(1) << limit) - 1u);
	while ((cur & full) != full) {
		uint32_t bit = __builtin_ctzll(~cur);
		if (bit >= limit)
			break;
		if (__atomic_compare_exchange_n(word, &cur, cur | (UINT64_C(1) << bit),
				0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
			return bit;
	}
	return -1;
}

static inline int32_t api_pool_slot_claim(ApiSlabPool *pool)
{
	uint32_t w, words = (pool->slots + 63u) / 64u;
	if (!pool->base)
		return -1;
	for (w = 0u; w < words; ++w) {
		uint32_t rem = pool->slots - w * 64u;
		int32_t bit = api_slab_word_claim(&pool->busy[w], rem > 64u ? 64u : rem);
		if (bit >= 0)
			return (w * 64u) + bit;
	}
	return -1;
}

static inline void api_pool_slot_release(ApiSlabPool *pool, int32_t slot)
{
	uint32_t u = slot;
	if (slot >= 0 && u < pool->slots)
		__atomic_fetch_and(&pool->busy[u / 64u], ~(UINT64_C(1) << (u % 64u)), __ATOMIC_RELEASE);
}

static inline int32_t api_pool_ptr_release(ApiSlabPool *pool, const void *ptr)
{
	uintptr_t base = (uintptr_t)pool->base, p = (uintptr_t)ptr;
	if (!ptr || !base)
		return 0;
	if (p < base || p - base >= pool->stride * pool->slots)
		return 0;
	api_pool_slot_release(pool, ((p - base) / pool->stride));
	return 1;
}

#endif
