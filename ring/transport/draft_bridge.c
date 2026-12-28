#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_error_site.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#define DB_HOST_BYTES 256u
#define DB_PORT_TEXT_BYTES 8u
#define DB_MAX_ADDRS 4u
#define DB_MAGIC "DFT3"
#define DB_MAGIC_BYTES 4u
#define DB_NS_PER_MS UINT64_C(1000000)
#define DB_DISCONNECTED_FD (-1)
#define DB_RX_BUF_BYTES 65536u
#define DB_SOCKBUF_BYTES (2 * 1024 * 1024)

#define DB_PHASE_IDLE 0u
#define DB_PHASE_CONNECT 1u
#define DB_PHASE_SEND 2u
#define DB_PHASE_HEADER 3u
#define DB_PHASE_BODY 4u
#define DB_PHASE_FAILED 5u

typedef struct {
    uint64_t sequence_id;
    uint64_t generation;
    size_t node_capacity;
} DbInflight;

struct SparkDraftBridge {
    char host[DB_HOST_BYTES];
    char target_model[SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES];
    uint8_t *request_buffer;
    uint8_t *response_buffer;
    uint8_t *rx_buffer;
    uint64_t request_buffer_bytes;
    uint64_t response_buffer_bytes;
    uint64_t rx_head;
    uint64_t rx_tail;
    uint32_t port;
    uint32_t tap_row_bytes;
    uint32_t max_committed_tokens;
    uint32_t max_tap_rows;
    uint32_t max_nodes;
    uint32_t connect_timeout_ms;
    uint32_t io_timeout_ms;
    int32_t socket_fd;
    struct sockaddr_in addrs[DB_MAX_ADDRS];
    uint32_t addr_count;
    uint32_t addr_idx;
    uint64_t deadline_ns;
    uint64_t request_bytes;
    uint64_t request_sent;
    uint64_t first_unsent_bytes;
    uint64_t response_bytes;
    uint64_t response_expected;
    DbInflight inflight[SPARK_DRAFT_BRIDGE_MAX_PIPELINE];
    uint32_t inflight_head;
    uint32_t inflight_count;
    uint32_t sent_any;
    uint32_t node_count;
    uint32_t server_status;
    uint32_t stale;
    uint32_t phase;
    uint32_t batch_cork;
};

static void db_put_u32_le(uint8_t *dst, uint32_t val) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    memcpy(dst, &val, sizeof(val));
#else
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24u) & 0xFFu);
#endif
}

static void db_put_u64_le(uint8_t *dst, uint64_t val) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    memcpy(dst, &val, sizeof(val));
#else
    for (uint32_t shift = 0u; shift < 64u; shift += 8u) {
        dst[shift / 8u] = (uint8_t)((val >> shift) & 0xFFu);
    }
#endif
}

static uint32_t db_get_u32_le(const uint8_t *src) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint32_t val;
    memcpy(&val, src, sizeof(val));
    return val;
#else
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8u) |
        ((uint32_t)src[2] << 16u) | ((uint32_t)src[3] << 24u);
#endif
}

static uint64_t db_get_u64_le(const uint8_t *src) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t val;
    memcpy(&val, src, sizeof(val));
    return val;
#else
    uint64_t val = 0u;
    for (uint32_t shift = 0u; shift < 64u; shift += 8u) {
        val |= (uint64_t)src[shift / 8u] << shift;
    }
    return val;
#endif
}

static float db_get_f32_le(const uint8_t *src) {
    uint32_t bits = db_get_u32_le(src);
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

static void db_drop_conn(SparkDraftBridge *b) {
    if (b->socket_fd != DB_DISCONNECTED_FD) {
        (void)close(b->socket_fd);
        b->socket_fd = DB_DISCONNECTED_FD;
    }
    b->rx_head = 0u;
    b->rx_tail = 0u;
    b->addr_idx = 0u;
}

static void db_reset_pipe(SparkDraftBridge *b) {
    b->inflight_head = 0u;
    b->inflight_count = 0u;
    b->request_bytes = 0u;
    b->request_sent = 0u;
    b->first_unsent_bytes = 0u;
    b->response_bytes = 0u;
    b->response_expected = 0u;
    b->sent_any = 0u;
    b->batch_cork = 0u;
    b->phase = DB_PHASE_IDLE;
}

static SparkStatus db_fail_io(SparkDraftBridge *b) {
    db_drop_conn(b);
    db_reset_pipe(b);
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static uint64_t db_deadline(uint32_t timeout_ms) {
    return SparkMonotonicNs() + (uint64_t)timeout_ms * DB_NS_PER_MS;
}

static void db_quick_ack(int32_t fd) {
#ifdef TCP_QUICKACK
    int32_t enabled = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &enabled, (socklen_t)sizeof(enabled));
#else
    (void)fd;
#endif
}

static SparkStatus db_config_sock(int32_t fd) {
    int32_t enabled = 1;
    int32_t buf_bytes = DB_SOCKBUF_BYTES;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, (socklen_t)sizeof(enabled)) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    db_quick_ack(fd);
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_bytes, (socklen_t)sizeof(buf_bytes));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes, (socklen_t)sizeof(buf_bytes));
#ifdef SO_NOSIGPIPE
    enabled = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, (socklen_t)sizeof(enabled)) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
#endif
    return SPARK_STATUS_OK;
}

static void db_on_connected(SparkDraftBridge *b) {
    b->addr_idx = 0u;
    b->phase = DB_PHASE_SEND;
    b->deadline_ns = db_deadline(b->io_timeout_ms);
}

static SparkStatus db_resolve_host(SparkDraftBridge *b) {
    struct sockaddr_in sin;
    struct addrinfo hints, *list = 0;
    char port_text[DB_PORT_TEXT_BYTES];
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)b->port);
    if (inet_pton(AF_INET, b->host, &sin.sin_addr) == 1) {
        b->addrs[0] = sin;
        b->addr_count = 1u;
        return SPARK_STATUS_OK;
    }
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    (void)snprintf(port_text, sizeof(port_text), "%" PRIu32, b->port);
    if (getaddrinfo(b->host, port_text, &hints, &list) != 0) return SPARK_STATUS_OK;
    for (const struct addrinfo *cur = list; cur != 0 && b->addr_count < DB_MAX_ADDRS; cur = cur->ai_next) {
        if (cur->ai_family == AF_INET && cur->ai_addrlen == (socklen_t)sizeof(sin)) {
            memcpy(&b->addrs[b->addr_count++], cur->ai_addr, sizeof(sin));
        }
    }
    freeaddrinfo(list);
    return SPARK_STATUS_OK;
}

static SparkStatus db_connect_next(SparkDraftBridge *b) {
    while (b->addr_idx < b->addr_count) {
        const struct sockaddr_in *addr = &b->addrs[b->addr_idx++];
        int32_t fd = (int32_t)socket(AF_INET, SOCK_STREAM, 0);
        int32_t flags;
        if (fd < 0) continue;
        flags = (int32_t)fcntl(fd, F_GETFL, 0);
        if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 ||
            db_config_sock(fd) != SPARK_STATUS_OK) {
            (void)close(fd);
            continue;
        }
        if (connect(fd, (const struct sockaddr *)addr, (socklen_t)sizeof(*addr)) == 0) {
            b->socket_fd = fd;
            db_on_connected(b);
            return SPARK_STATUS_OK;
        }
        if (errno == EINPROGRESS || errno == EINTR) {
            b->socket_fd = fd;
            b->phase = DB_PHASE_CONNECT;
            b->deadline_ns = db_deadline(b->connect_timeout_ms);
            return SPARK_STATUS_OK;
        }
        (void)close(fd);
    }
    return db_fail_io(b);
}

static SparkStatus db_connect(SparkDraftBridge *b) {
    b->addr_idx = 0u;
    return db_connect_next(b);
}

static SparkStatus db_await_connect(SparkDraftBridge *b) {
    struct pollfd pfd;
    int32_t rc;
    int32_t sock_err = 0;
    socklen_t err_len = (socklen_t)sizeof(sock_err);
    memset(&pfd, 0, sizeof(pfd));
    pfd.fd = b->socket_fd;
    pfd.events = POLLOUT;
    do {
        rc = (int32_t)poll(&pfd, 1u, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc == 0 && SparkMonotonicNs() < b->deadline_ns) return SPARK_STATUS_PENDING;
    if (rc > 0 && getsockopt(b->socket_fd, SOL_SOCKET, SO_ERROR, &sock_err, &err_len) == 0 &&
        sock_err == 0) {
        db_on_connected(b);
        return SPARK_STATUS_OK;
    }
    (void)close(b->socket_fd);
    b->socket_fd = DB_DISCONNECTED_FD;
    return db_connect_next(b);
}

static SparkStatus db_blocked(SparkDraftBridge *b) {
    if (SparkMonotonicNs() < b->deadline_ns) return SPARK_STATUS_PENDING;
    return db_fail_io(b);
}

static SparkStatus db_send(SparkDraftBridge *b) {
    while (b->request_sent < b->request_bytes) {
        ssize_t put = SparkIoSend(b->socket_fd, b->request_buffer + b->request_sent,
            (size_t)(b->request_bytes - b->request_sent));
        if (put < 0 && errno == EINTR) continue;
        if (put < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return db_blocked(b);
        if (put <= 0) return db_fail_io(b);
        b->request_sent += (uint64_t)put;
        b->first_unsent_bytes = (uint64_t)put >= b->first_unsent_bytes
            ? 0u : b->first_unsent_bytes - (uint64_t)put;
        b->sent_any = 1u;
    }
    b->request_bytes = 0u;
    b->request_sent = 0u;
    b->first_unsent_bytes = 0u;
    if (b->phase == DB_PHASE_SEND) {
        b->phase = DB_PHASE_HEADER;
        b->response_bytes = 0u;
        b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
    }
    return SPARK_STATUS_OK;
}

static void db_drain_rx(SparkDraftBridge *b, uint64_t need) {
    uint64_t avail = b->rx_tail - b->rx_head;
    uint64_t take = avail < need ? avail : need;
    memcpy(b->response_buffer + b->response_bytes, b->rx_buffer + b->rx_head, (size_t)take);
    b->response_bytes += take;
    b->rx_head += take;
    if (b->rx_head == b->rx_tail) {
        b->rx_head = 0u;
        b->rx_tail = 0u;
    }
}

static ssize_t db_recv_chunk(SparkDraftBridge *b, uint64_t need) {
    const bool direct = need >= DB_RX_BUF_BYTES || b->rx_buffer == 0;
    uint8_t *dst = direct ? b->response_buffer + b->response_bytes : b->rx_buffer;
    const size_t cap = direct ? (size_t)need : DB_RX_BUF_BYTES;
    ssize_t got;
    do {
        got = recv(b->socket_fd, dst, cap, 0);
    } while (got < 0 && errno == EINTR);
    if (got > 0) {
        if (direct) b->response_bytes += (uint64_t)got;
        else b->rx_tail = (uint64_t)got;
    }
    return got;
}

static SparkStatus db_receive(SparkDraftBridge *b) {
    uint32_t ack = 0u;
    while (b->response_bytes < b->response_expected) {
        const uint64_t need = b->response_expected - b->response_bytes;
        if (b->rx_tail > b->rx_head) {
            db_drain_rx(b, need);
            continue;
        }
        b->rx_head = 0u;
        b->rx_tail = 0u;
        const ssize_t got = db_recv_chunk(b, need);
        if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (ack != 0u) db_quick_ack(b->socket_fd);
            return db_blocked(b);
        }
        if (got <= 0) return db_fail_io(b);
        ack = 1u;
    }
    if (ack != 0u) db_quick_ack(b->socket_fd);
    return SPARK_STATUS_OK;
}

static SparkStatus db_read_header(SparkDraftBridge *b) {
    const DbInflight *head = &b->inflight[b->inflight_head];
    const uint8_t *r = b->response_buffer + DB_MAGIC_BYTES;
    uint64_t resp_seq;
    uint64_t resp_gen;
    if (memcmp(b->response_buffer, DB_MAGIC, DB_MAGIC_BYTES) != 0) return db_fail_io(b);
    b->server_status = db_get_u32_le(r);
    r += sizeof(uint32_t);
    b->node_count = db_get_u32_le(r);
    r += sizeof(uint32_t);
    resp_seq = db_get_u64_le(r);
    r += sizeof(uint64_t);
    resp_gen = db_get_u64_le(r);
    if (b->node_count > head->node_capacity) {
        db_drop_conn(b);
        db_reset_pipe(b);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    b->stale = (resp_seq != head->sequence_id || resp_gen != head->generation) ? 1u : 0u;
    b->phase = DB_PHASE_BODY;
    b->response_expected = (uint64_t)SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
        (uint64_t)b->node_count * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
        (uint64_t)SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
    return SPARK_STATUS_OK;
}

static SparkStatus db_advance_recv(SparkDraftBridge *b) {
    SparkStatus status;
    if (b->request_sent < b->request_bytes) {
        status = db_send(b);
        if (status != SPARK_STATUS_OK && status != SPARK_STATUS_PENDING) return status;
    }
    if (b->phase == DB_PHASE_HEADER) {
        status = db_receive(b);
        if (status == SPARK_STATUS_OK) return db_read_header(b);
        return status;
    }
    return db_receive(b);
}

static SparkStatus db_advance(SparkDraftBridge *b) {
    SparkStatus status = SPARK_STATUS_OK;
    while (status == SPARK_STATUS_OK) {
        if (b->phase == DB_PHASE_CONNECT) {
            status = db_await_connect(b);
        } else if (b->phase == DB_PHASE_SEND) {
            status = db_send(b);
            if (status == SPARK_STATUS_PENDING && b->inflight_count > 1u &&
                b->sent_any != 0u && b->first_unsent_bytes == 0u) {
                b->phase = DB_PHASE_HEADER;
                b->response_bytes = 0u;
                b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
                status = SPARK_STATUS_OK;
            }
        } else {
            const bool in_body = b->phase == DB_PHASE_BODY;
            status = db_advance_recv(b);
            if (in_body && status == SPARK_STATUS_OK) return SPARK_STATUS_OK;
        }
    }
    return status;
}

static bool db_cfg_limits_ok(const SparkDraftBridgeConfig *c) {
    uint64_t tok_bytes;
    uint64_t avail;
    if (c->max_committed_tokens == 0u || c->max_nodes == 0u ||
        c->max_nodes > SPARK_DRAFT_BRIDGE_MAX_TREE_NODES) {
        return false;
    }
    if (c->connect_timeout_ms == 0u || c->io_timeout_ms == 0u) return false;
    if ((c->tap_row_bytes == 0u) != (c->max_tap_rows == 0u)) return false;
    const uint64_t max_one = SIZE_MAX / SPARK_DRAFT_BRIDGE_MAX_PIPELINE;
    tok_bytes = (uint64_t)c->max_committed_tokens * sizeof(uint32_t);
    if (tok_bytes > max_one - SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES) return false;
    if (c->max_tap_rows == 0u) return true;
    avail = max_one - SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES - tok_bytes;
    return c->tap_row_bytes <= avail / c->max_tap_rows;
}

SparkStatus SparkDraftBridgeValidateConfig(const SparkDraftBridgeConfig *config) {
    if (config == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (config->abi_version != SPARK_DRAFT_BRIDGE_ABI_VERSION ||
        config->descriptor_bytes != SPARK_DRAFT_BRIDGE_CONFIG_BYTES) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (config->host == 0 || config->host[0] == '\0' || strlen(config->host) >= DB_HOST_BYTES) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (config->port == 0u || config->port > SPARK_DRAFT_BRIDGE_MAX_PORT) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (config->target_model[0] == '\0' ||
        memchr(config->target_model, '\0', SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES) == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (!db_cfg_limits_ok(config)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static void db_destroy_state(SparkDraftBridge *bridge) {
    db_drop_conn(bridge);
    free(bridge->request_buffer);
    free(bridge->response_buffer);
    free(bridge->rx_buffer);
    free(bridge);
}

static SparkDraftBridge *db_create_state(const SparkDraftBridgeConfig *config) {
    SparkDraftBridge *b = (SparkDraftBridge *)calloc(1u, sizeof(*b));
    if (b == 0) return 0;
    const uint64_t one_req = (uint64_t)SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES +
        (uint64_t)config->max_committed_tokens * sizeof(uint32_t) +
        (uint64_t)config->max_tap_rows * config->tap_row_bytes;
    const uint64_t req_bytes = (uint64_t)SPARK_DRAFT_BRIDGE_MAX_PIPELINE * one_req;
    const uint64_t resp_bytes = (uint64_t)SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
        (uint64_t)config->max_nodes * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
        (uint64_t)SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
    b->socket_fd = DB_DISCONNECTED_FD;
    b->request_buffer = (uint8_t *)malloc((size_t)req_bytes);
    b->response_buffer = (uint8_t *)malloc((size_t)resp_bytes);
    b->rx_buffer = (uint8_t *)malloc(DB_RX_BUF_BYTES);
    if (b->request_buffer == 0 || b->response_buffer == 0 || b->rx_buffer == 0) {
        db_destroy_state(b);
        return 0;
    }
    b->request_buffer_bytes = req_bytes;
    b->response_buffer_bytes = resp_bytes;
    return b;
}

SparkStatus SparkDraftBridgeInitialize(const SparkDraftBridgeConfig *config,
    SparkDraftBridge **bridge_out) {
    if (bridge_out == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *bridge_out = 0;
    const SparkStatus status = SparkDraftBridgeValidateConfig(config);
    if (status != SPARK_STATUS_OK) return status;
    SparkDraftBridge *b = db_create_state(config);
    if (b == 0) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    memcpy(b->host, config->host, strlen(config->host) + 1u);
    memcpy(b->target_model, config->target_model, SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES);
    b->port = config->port;
    b->tap_row_bytes = config->tap_row_bytes;
    b->max_committed_tokens = config->max_committed_tokens;
    b->max_tap_rows = config->max_tap_rows;
    b->max_nodes = config->max_nodes;
    b->connect_timeout_ms = config->connect_timeout_ms;
    b->io_timeout_ms = config->io_timeout_ms;
    (void)db_resolve_host(b);
    *bridge_out = b;
    return SPARK_STATUS_OK;
}

void SparkDraftBridgeDestroy(SparkDraftBridge *bridge) {
    if (bridge != 0) db_destroy_state(bridge);
}

static SparkStatus db_reserve_req(SparkDraftBridge *b, uint64_t msg_bytes) {
    if (b->request_sent == b->request_bytes) {
        b->request_sent = 0u;
        b->request_bytes = 0u;
    }
    const uint64_t pending = b->request_bytes - b->request_sent;
    if (b->request_sent != 0u && msg_bytes > b->request_buffer_bytes - b->request_bytes) {
        memmove(b->request_buffer, b->request_buffer + b->request_sent, (size_t)pending);
        b->request_bytes = pending;
        b->request_sent = 0u;
    }
    if (b->request_bytes + msg_bytes > b->request_buffer_bytes) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    return SPARK_STATUS_OK;
}

static void db_encode_header(uint8_t *cur, const SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    const uint64_t seed = r->sampling != 0 ? r->sampling->seed : 0u;
    const float inv_temp = r->sampling != 0 ? r->sampling->inverse_temperature : 0.0f;
    const float nucleus = r->sampling != 0 ? r->sampling->nucleus : 0.0f;
    uint32_t bits;
    memcpy(cur, DB_MAGIC, DB_MAGIC_BYTES);
    cur += DB_MAGIC_BYTES;
    db_put_u32_le(cur, SPARK_DRAFT_BRIDGE_PROTOCOL_VERSION);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->speculator_mask);
    cur += sizeof(uint32_t);
    memcpy(cur, b->target_model, SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES);
    cur += SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES;
    db_put_u64_le(cur, r->sequence_id);
    cur += sizeof(uint64_t);
    db_put_u64_le(cur, r->generation);
    cur += sizeof(uint64_t);
    db_put_u64_le(cur, r->position);
    cur += sizeof(uint64_t);
    db_put_u32_le(cur, r->anchor_token_id);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->committed_token_count);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->tap_row_count);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->depth);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->time_budget_ms);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->max_depth);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->node_capacity);
    cur += sizeof(uint32_t);
    db_put_u64_le(cur, seed);
    cur += sizeof(uint64_t);
    memcpy(&bits, &inv_temp, sizeof(bits));
    db_put_u32_le(cur, bits);
    cur += sizeof(uint32_t);
    memcpy(&bits, &nucleus, sizeof(bits));
    db_put_u32_le(cur, bits);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, r->sampling != 0 ? r->sampling->top_k : 0u);
    cur += sizeof(uint32_t);
    db_put_u32_le(cur, 0u);
}

static uint32_t db_push_inflight(SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    uint32_t tail = (b->inflight_head + b->inflight_count) % SPARK_DRAFT_BRIDGE_MAX_PIPELINE;
    b->inflight[tail].sequence_id = r->sequence_id;
    b->inflight[tail].generation = r->generation;
    b->inflight[tail].node_capacity = r->node_capacity;
    b->inflight_count++;
    return b->inflight_count;
}

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
static SparkStatus db_stash_partial(SparkDraftBridge *b, const struct iovec *iov, uint32_t nseg,
    uint64_t written, uint64_t remaining) {
    uint8_t *dst;
    b->request_bytes = 0u;
    b->request_sent = 0u;
    if (db_reserve_req(b, remaining) != SPARK_STATUS_OK) return db_fail_io(b);
    dst = b->request_buffer;
    for (uint32_t seg = 0u; seg < nseg; ++seg) {
        const uint64_t seg_len = (uint64_t)iov[seg].iov_len;
        if (written >= seg_len) {
            written -= seg_len;
            continue;
        }
        memcpy(dst, (const uint8_t *)iov[seg].iov_base + written, (size_t)(seg_len - written));
        dst += seg_len - written;
        written = 0u;
    }
    b->request_bytes = remaining;
    return db_blocked(b);
}

static SparkStatus db_send_direct(SparkDraftBridge *b, const uint8_t *hdr, const SparkDraftTreeReq *r,
    uint64_t tok_bytes, uint64_t tap_bytes) {
    struct iovec iov[3];
    struct msghdr msg;
    uint64_t msg_bytes = (uint64_t)SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + tok_bytes + tap_bytes;
    ssize_t put;
#ifdef MSG_NOSIGNAL
    const int32_t send_flags = MSG_NOSIGNAL;
#else
    const int32_t send_flags = 0;
#endif
    iov[0].iov_base = (void *)hdr;
    iov[0].iov_len = SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES;
    iov[1].iov_base = (void *)r->committed_token_ids;
    iov[1].iov_len = (size_t)tok_bytes;
    iov[2].iov_base = (void *)r->tap_rows;
    iov[2].iov_len = (size_t)tap_bytes;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = tap_bytes != 0u ? 3 : 2;
    do {
        put = sendmsg(b->socket_fd, &msg, send_flags);
    } while (put < 0 && errno == EINTR);
    if (put == (ssize_t)msg_bytes) {
        b->request_bytes = 0u;
        b->request_sent = 0u;
        b->first_unsent_bytes = 0u;
        b->sent_any = 1u;
        if (b->phase == DB_PHASE_SEND) {
            b->phase = DB_PHASE_HEADER;
            b->response_bytes = 0u;
            b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
        }
        return SPARK_STATUS_OK;
    }
    if (put == 0 || (put < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return db_fail_io(b);
    if (put > 0) b->sent_any = 1u;
    if (b->inflight_count == 1u) {
        b->first_unsent_bytes = msg_bytes - (put > 0 ? (uint64_t)put : 0u);
    }
    return db_stash_partial(b, iov, tap_bytes != 0u ? 3u : 2u,
        put > 0 ? (uint64_t)put : 0u, msg_bytes - (put > 0 ? (uint64_t)put : 0u));
}
#endif

static bool db_req_counts_ok(const SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    if (b == 0 || r == 0 || r->committed_token_ids == 0) return false;
    if (r->committed_token_count == 0u || r->node_capacity == 0u || r->speculator_mask == 0u) return false;
    if ((uint64_t)r->committed_token_count != r->position + 1u) return false;
    if (r->committed_token_count > b->max_committed_tokens) return false;
    if (r->tap_row_count > b->max_tap_rows || r->node_capacity > b->max_nodes) return false;
    return r->tap_row_count == 0u || (b->tap_row_bytes != 0u && r->tap_rows != 0);
}

static bool db_req_depths_ok(const SparkDraftTreeReq *r) {
    if (r->depth == 0u || r->depth > SPARK_DRAFT_BRIDGE_MAX_DEPTH) return false;
    if (r->max_depth == 0u || r->max_depth > SPARK_DRAFT_BRIDGE_MAX_TREE_DEPTH) return false;
    if (r->time_budget_ms > SPARK_DRAFT_BRIDGE_MAX_TIME_BUDGET_MS) return false;
    if (r->committed_token_ids[r->position] != r->anchor_token_id) return false;
    return r->sampling == 0 || SparkSamplingRuleValid(r->sampling) != 0u;
}

static SparkStatus db_validate_submit(const SparkDraftBridge *b, const SparkDraftTreeReq *r,
    uint32_t max_inflight) {
    if (!db_req_counts_ok(b, r) || !db_req_depths_ok(r)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (b->phase == DB_PHASE_FAILED) {
        SPARK_FAIL(max_inflight == 1u ? SPARK_STATUS_BUSY : SPARK_STATUS_IO_ERROR);
    }
    if (b->inflight_count >= max_inflight) SPARK_FAIL(SPARK_STATUS_BUSY);
    return SPARK_STATUS_OK;
}

static void db_init_first_queued(SparkDraftBridge *b) {
    b->response_bytes = 0u;
    b->response_expected = 0u;
    b->first_unsent_bytes = 0u;
    b->node_count = 0u;
    b->server_status = 0u;
    b->stale = 0u;
    b->sent_any = 0u;
}

static SparkStatus db_finish_submit_send(SparkDraftBridge *b, SparkStatus status, uint32_t queued) {
    if (status == SPARK_STATUS_OK || status == SPARK_STATUS_PENDING) return SPARK_STATUS_OK;
    if (b->batch_cork != 0u) {
        b->inflight_count = queued;
        b->phase = DB_PHASE_FAILED;
        return SPARK_STATUS_OK;
    }
    if (queued > 1u) {
        b->inflight_count = queued - 1u;
        b->phase = DB_PHASE_FAILED;
    }
    return status;
}

static SparkStatus db_kick_buffered(SparkDraftBridge *b, uint32_t queued, uint64_t msg_bytes) {
    SparkStatus status = SPARK_STATUS_OK;
    if (queued == 1u) {
        db_init_first_queued(b);
        b->first_unsent_bytes = msg_bytes;
        if (b->socket_fd == DB_DISCONNECTED_FD) {
            status = db_connect(b);
        } else {
            b->phase = DB_PHASE_SEND;
            b->deadline_ns = db_deadline(b->io_timeout_ms);
        }
        if (status == SPARK_STATUS_OK && b->phase == DB_PHASE_SEND && b->batch_cork == 0u) {
            status = db_send(b);
        }
    } else if (b->phase != DB_PHASE_CONNECT && b->batch_cork == 0u) {
        status = db_send(b);
    }
    return db_finish_submit_send(b, status, queued);
}

SparkStatus SparkDraftBridgeSubmit(SparkDraftBridge *b, const SparkDraftTreeReq *r, uint32_t max_inflight) {
    SparkStatus status = db_validate_submit(b, r, max_inflight);
    uint64_t tok_bytes;
    uint64_t tap_bytes;
    uint64_t msg_bytes;
    uint8_t *cur;
    uint32_t queued;
    if (status != SPARK_STATUS_OK) return status;
    tok_bytes = (uint64_t)r->committed_token_count * sizeof(uint32_t);
    tap_bytes = (uint64_t)r->tap_row_count * b->tap_row_bytes;
    msg_bytes = (uint64_t)SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + tok_bytes + tap_bytes;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (b->batch_cork == 0u && b->request_sent == b->request_bytes &&
        b->socket_fd != DB_DISCONNECTED_FD && b->phase != DB_PHASE_CONNECT) {
        uint8_t hdr[SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES];
        db_encode_header(hdr, b, r);
        queued = db_push_inflight(b, r);
        if (queued == 1u) {
            db_init_first_queued(b);
            b->phase = DB_PHASE_SEND;
            b->deadline_ns = db_deadline(b->io_timeout_ms);
        }
        status = db_send_direct(b, hdr, r, tok_bytes, tap_bytes);
        return db_finish_submit_send(b, status, queued);
    }
#endif
    status = db_reserve_req(b, msg_bytes);
    if (status != SPARK_STATUS_OK) return status;
    cur = b->request_buffer + b->request_bytes;
    db_encode_header(cur, b, r);
    cur += SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    memcpy(cur, r->committed_token_ids, (size_t)tok_bytes);
    cur += tok_bytes;
#else
    for (uint32_t i = 0u; i < r->committed_token_count; ++i) {
        db_put_u32_le(cur, r->committed_token_ids[i]);
        cur += sizeof(uint32_t);
    }
#endif
    if (tap_bytes != 0u) {
        memcpy(cur, r->tap_rows, (size_t)tap_bytes);
        cur += tap_bytes;
    }
    b->request_bytes = (uint64_t)(cur - b->request_buffer);
    queued = db_push_inflight(b, r);
    return db_kick_buffered(b, queued, msg_bytes);
}

void SparkDraftBridgeBeginBatch(SparkDraftBridge *bridge) {
    if (bridge != 0) bridge->batch_cork = 1u;
}

SparkStatus SparkDraftBridgeFlushBatch(SparkDraftBridge *bridge) {
    uint32_t queued;
    SparkStatus status;
    if (bridge == 0) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    queued = bridge->inflight_count;
    bridge->batch_cork = 0u;
    if (bridge->phase == DB_PHASE_FAILED || queued == 0u) return SPARK_STATUS_OK;
    if (bridge->phase == DB_PHASE_CONNECT || bridge->request_sent >= bridge->request_bytes) {
        return SPARK_STATUS_OK;
    }
    status = db_send(bridge);
    if (status != SPARK_STATUS_OK && status != SPARK_STATUS_PENDING) {
        bridge->inflight_count = queued;
        bridge->phase = DB_PHASE_FAILED;
    }
    return SPARK_STATUS_OK;
}

static bool db_node_valid(const SparkDraftBridgeNode *nodes, uint32_t idx) {
    const SparkDraftBridgeNode *n = &nodes[idx];
    if (!isfinite(n->score) || n->depth > SPARK_DRAFT_BRIDGE_MAX_TREE_DEPTH) return false;
    if (n->parent_index == SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX) return n->depth == 0u;
    return n->parent_index < idx && n->depth == nodes[n->parent_index].depth + 1u;
}

static SparkStatus db_decode_reply(const SparkDraftBridge *b, SparkDraftBridgeNode *nodes_out,
    uint32_t *node_count_out, SparkDraftBridgeProposalInfo *info_out) {
    const uint8_t *r = b->response_buffer + SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
        (uint64_t)b->node_count * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES;
    info_out->server_status = b->server_status;
    for (uint32_t s = 0u; s < SPARK_DRAFT_BRIDGE_DRAFTER_STAGE_COUNT; ++s) {
        info_out->drafter_us[s] = db_get_u32_le(r);
        r += sizeof(uint32_t);
    }
    info_out->graft_us = db_get_u32_le(r);
    r += sizeof(uint32_t);
    info_out->expansions = db_get_u32_le(r);
    r += sizeof(uint32_t);
    info_out->elapsed_us = db_get_u32_le(r);
    if (b->server_status != SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK) {
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    for (uint32_t i = 0u; i < b->node_count; ++i) {
        const uint8_t *rec = b->response_buffer + SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
            (uint64_t)i * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES;
        nodes_out[i].token_id = db_get_u32_le(rec);
        rec += sizeof(uint32_t);
        nodes_out[i].parent_index = db_get_u32_le(rec);
        rec += sizeof(uint32_t);
        nodes_out[i].depth = db_get_u32_le(rec);
        rec += sizeof(uint32_t);
        nodes_out[i].source_bit = db_get_u32_le(rec);
        rec += sizeof(uint32_t);
        nodes_out[i].score = db_get_f32_le(rec);
        if (!db_node_valid(nodes_out, i)) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    *node_count_out = b->node_count;
    return SPARK_STATUS_OK;
}

static void db_finish_inflight(SparkDraftBridge *b) {
    b->inflight_head = (b->inflight_head + 1u) % SPARK_DRAFT_BRIDGE_MAX_PIPELINE;
    b->inflight_count--;
    b->response_bytes = 0u;
    if (b->inflight_count != 0u) {
        b->phase = DB_PHASE_HEADER;
        b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
        b->deadline_ns = db_deadline(b->io_timeout_ms);
    } else {
        b->phase = DB_PHASE_IDLE;
        b->response_expected = 0u;
        b->sent_any = 0u;
    }
}

SparkStatus SparkDraftBridgeReply(SparkDraftBridge *bridge, SparkDraftBridgeNode *nodes_out,
    uint32_t *node_count_out, SparkDraftBridgeProposalInfo *info_out) {
    uint32_t queued;
    SparkStatus status;
    if (bridge == 0 || nodes_out == 0 || node_count_out == 0 || info_out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (bridge->phase == DB_PHASE_IDLE || bridge->inflight_count == 0u) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    *node_count_out = 0u;
    memset(info_out, 0, sizeof(*info_out));
    if (bridge->phase == DB_PHASE_FAILED) {
        if (--bridge->inflight_count == 0u) db_reset_pipe(bridge);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    queued = bridge->inflight_count;
    bridge->batch_cork = 0u;
    status = db_advance(bridge);
    if (status != SPARK_STATUS_OK) {
        if (status != SPARK_STATUS_PENDING && queued > 1u) {
            bridge->inflight_count = queued - 1u;
            bridge->phase = DB_PHASE_FAILED;
        }
        return status;
    }
    db_finish_inflight(bridge);
    if (bridge->stale != 0u) {
        if (bridge->inflight_count != 0u) {
            db_drop_conn(bridge);
            db_reset_pipe(bridge);
        }
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    return db_decode_reply(bridge, nodes_out, node_count_out, info_out);
}

void SparkDraftBridgeCancel(SparkDraftBridge *bridge) {
    if (bridge == 0 || bridge->phase == DB_PHASE_IDLE) return;
    if (bridge->phase != DB_PHASE_SEND || bridge->sent_any != 0u) db_drop_conn(bridge);
    db_reset_pipe(bridge);
}

static uint32_t db_poll_events(const SparkDraftBridge *b) {
    if (b->phase == DB_PHASE_CONNECT) return SPARK_DRAFT_BRIDGE_POLL_WRITE;
    if (b->phase == DB_PHASE_SEND) {
        const uint32_t rd = (b->inflight_count > 1u && b->sent_any != 0u &&
            b->first_unsent_bytes == 0u) ? SPARK_DRAFT_BRIDGE_POLL_READ : 0u;
        return SPARK_DRAFT_BRIDGE_POLL_WRITE | rd;
    }
    const uint32_t wr = b->request_sent < b->request_bytes ? SPARK_DRAFT_BRIDGE_POLL_WRITE : 0u;
    return SPARK_DRAFT_BRIDGE_POLL_READ | wr;
}

uint32_t SparkDraftBridgePoll(const SparkDraftBridge *b, int32_t *fd_out, uint32_t *ev_out,
    uint64_t *dl_out) {
    if (fd_out != 0) *fd_out = DB_DISCONNECTED_FD;
    if (ev_out != 0) *ev_out = 0u;
    if (dl_out != 0) *dl_out = 0u;
    if (b == 0 || b->phase == DB_PHASE_IDLE || b->inflight_count == 0u) return 0u;
    if (b->phase == DB_PHASE_FAILED) {
        if (dl_out != 0) *dl_out = 1u;
        return 1u;
    }
    if (fd_out != 0) *fd_out = b->socket_fd;
    if (ev_out != 0) *ev_out = db_poll_events(b);
    if (dl_out != 0) *dl_out = b->deadline_ns;
    return 1u;
}
