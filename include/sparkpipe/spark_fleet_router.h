#ifndef SPARKPIPE_SPARK_FLEET_ROUTER_H
#define SPARKPIPE_SPARK_FLEET_ROUTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "runtime/arena.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_status.h"

#define SPARK_FR_COMPACT_KV_MAX_BPT 32768u
#define SPARK_FR_GT48K_TOKENS 49152u
#define SPARK_FR_HEAVY_PREFILL_TOKENS 4096u
#define SPARK_FR_DEFAULT_PORT 8933u
#define SPARK_FR_DEFAULT_BREAKER_WATTS 120000u
#define SPARK_FR_DEFAULT_BASE_WATTS 16730u
#define SPARK_FR_POOL_ACTIVATE_WATTS 3500u
#define SPARK_FR_MAX_POOLS 16u
#define SPARK_FR_MAX_MODELS 64u
#define SPARK_FR_MAX_ALIASES 8u
#define SPARK_FR_MAX_SLICES 64u
#define SPARK_FR_MAX_CONNS 64u
#define SPARK_FR_CONFIG_MAX_BYTES 524288u
#define SPARK_FR_JSON_MAX_TOKENS 32768u
#define SPARK_FR_SMALL_SLAB_BYTES 65536u
#define SPARK_FR_JUMBO_SLAB_BYTES 1048576u

typedef enum SparkFleetKvPolicy {
    SPARK_FLEET_KV_LOCAL_SOFT_AFFINITY = 0,
    SPARK_FLEET_KV_GLOBAL_COMPACT = 1
} SparkFleetKvPolicy;

typedef enum SparkFleetRejectCode {
    SPARK_FR_REJECT_NONE = 0,
    SPARK_FR_REJECT_UNKNOWN_MODEL = 1,
    SPARK_FR_REJECT_CONTEXT_EXCEEDED = 2,
    SPARK_FR_REJECT_NO_ACTIVE_SLICE = 3,
    SPARK_FR_REJECT_BREAKER_LIMIT = 4,
    SPARK_FR_REJECT_GT48K_UNQUALIFIED = 5
} SparkFleetRejectCode;

typedef struct SparkFleetPool {
    char id[32];
    char lease_id[48];
    char lease_owner[32];
    uint32_t sparks;
    uint32_t excluded;
    uint32_t exclude_heavy_prefill;
    uint32_t leased;
    uint32_t active_load;
    uint32_t power_watts;
} SparkFleetPool;

typedef struct SparkFleetModel {
    char id[64];
    char upstream_model[64];
    char aliases[SPARK_FR_MAX_ALIASES][64];
    char last_resident_pool[32];
    uint32_t alias_count;
    uint32_t tp;
    uint32_t context_window;
    uint32_t max_output_tokens;
    uint32_t kv_bytes_per_token;
    uint32_t policy_explicit;
    uint32_t global_kv_enabled;
    SparkFleetKvPolicy kv_policy;
    uint32_t max_replicas;
    uint32_t nvme_pool_mask;
} SparkFleetModel;

typedef struct SparkFleetSlice {
    char slice_id[64];
    char pool_id[32];
    char model_id[64];
    char upstream_host[64];
    uint32_t upstream_port;
    uint32_t tp;
    uint32_t rank_start;
    uint32_t rank_end;
    uint32_t static_pinned;
    uint32_t active;
    uint32_t healthy;
    uint32_t exclude_heavy_prefill;
    uint32_t gt48k_native_ready;
    uint32_t inflight;
    uint32_t max_inflight;
    uint32_t kv_used_tokens;
    uint32_t kv_cap_tokens;
} SparkFleetSlice;

typedef struct SparkFleetRouteReq {
    char model_name[64];
    uint64_t prefix_hash;
    uint32_t prompt_tokens;
    uint32_t priority_bg;
} SparkFleetRouteReq;

typedef struct SparkFleetRouteOut {
    int32_t model_index;
    int32_t slice_index;
    int32_t reload_pool_index;
    uint32_t is_gt48k;
    SparkFleetRejectCode reject_code;
} SparkFleetRouteOut;

typedef enum SparkFleetConnPhase {
    SPARK_FR_CONN_FREE = 0,
    SPARK_FR_CONN_READ_REQ = 1,
    SPARK_FR_CONN_CONNECT_UP = 2,
    SPARK_FR_CONN_SEND_UP = 3,
    SPARK_FR_CONN_RELAY_RESP = 4,
    SPARK_FR_CONN_SEND_LOCAL = 5
} SparkFleetConnPhase;

typedef struct SparkFleetConn {
    SparkFleetConnPhase phase;
    int32_t client_fd;
    int32_t upstream_fd;
    int32_t model_index;
    int32_t slice_index;
    uint64_t tried_mask;
    size_t resp_base;
    uint32_t is_gt48k;
    uint32_t counted_req;
    uint32_t headers_forwarded;
    uint64_t prefix_hash;
    uint32_t prompt_tokens;
    size_t req_len;
    size_t req_header_end;
    size_t content_length;
    size_t up_sent;
    size_t resp_len;
    size_t resp_sent;
    char method[8];
    char path[128];
    char auth_header[128];
    SparkArenaAllocation slab;
} SparkFleetConn;

typedef struct SparkFleetRouter {
    char fleet_name[32];
    char default_model[64];
    char admin_token[128];
    int32_t listen_fd;
    uint32_t bind_port;
    uint32_t tp16_max_inflight;
    uint32_t breaker_limit_watts;
    uint32_t breaker_watts_est;
    uint32_t pool_count;
    uint32_t model_count;
    uint32_t slice_count;
    uint64_t rr_cursor;
    uint64_t total_requests;
    uint64_t gt48k_requests_routed;
    uint64_t gt48k_slow_fallbacks;
    uint64_t compact_global_kv_hits;
    uint64_t soft_affinity_reloads;
    uint64_t heavy_prefill_bypasses;
    SparkFleetPool pools[SPARK_FR_MAX_POOLS];
    SparkFleetModel models[SPARK_FR_MAX_MODELS];
    SparkFleetSlice slices[SPARK_FR_MAX_SLICES];
    SparkFleetConn conns[SPARK_FR_MAX_CONNS];
    SparkArena arena;
    char *config_buf;
    SparkJsonToken *json_tokens;
} SparkFleetRouter;

SparkStatus SparkFleetRouterInit(SparkFleetRouter *rt);
void SparkFleetRouterDestroy(SparkFleetRouter *rt);

#endif
