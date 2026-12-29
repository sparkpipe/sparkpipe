#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_draft_bridge.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_error_site.h"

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
    uint64_t sequence_id, generation;
    size_t node_capacity;
} DbInflight;

struct SparkDraftBridge {
    char host[DB_HOST_BYTES];
    char target_model[SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES];
    uint8_t *request_buffer, *response_buffer, *rx_buffer;
    uint64_t request_buffer_bytes, response_buffer_bytes, rx_head, rx_tail;
    uint32_t port, tap_row_bytes, max_committed_tokens, max_tap_rows, max_nodes;
    uint32_t connect_timeout_ms, io_timeout_ms;
    int32_t socket_fd;
    struct sockaddr_storage addrs[DB_MAX_ADDRS];
    socklen_t addr_lens[DB_MAX_ADDRS];
    uint32_t addr_count, addr_idx;
    uint64_t deadline_ns, request_bytes, request_sent, first_unsent_bytes;
    uint64_t response_bytes, response_expected;
    DbInflight inflight[SPARK_DRAFT_BRIDGE_MAX_PIPELINE];
    uint32_t inflight_head, inflight_count, sent_any, node_count;
    uint32_t server_status, stale, phase, batch_cork;
};

static void db_put_word(uint8_t **p, uint32_t v) {
    uint8_t *d = *p;
    d[0] = (uint8_t)v;
    d[1] = (uint8_t)(v >> 8u);
    d[2] = (uint8_t)(v >> 16u);
    d[3] = (uint8_t)(v >> 24u);
    *p = d + 4u;
}

static void db_put_quad(uint8_t **p, uint64_t v) {
    db_put_word(p, (uint32_t)v);
    db_put_word(p, (uint32_t)(v >> 32u));
}

static void db_put_float(uint8_t **p, float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    db_put_word(p, bits);
}

static uint32_t db_get_word(const uint8_t **p) {
    const uint8_t *s = *p;
    *p = s + 4u;
    return (uint32_t)s[0] | ((uint32_t)s[1] << 8u) | ((uint32_t)s[2] << 16u) | ((uint32_t)s[3] << 24u);
}

static uint64_t db_get_quad(const uint8_t **p) {
    uint64_t lo = db_get_word(p);
    return lo | ((uint64_t)db_get_word(p) << 32u);
}

static float db_get_float(const uint8_t **p) {
    uint32_t bits = db_get_word(p);
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static void db_drop_conn(SparkDraftBridge *b) {
    if (b->socket_fd != DB_DISCONNECTED_FD) {
        close(b->socket_fd);
        b->socket_fd = DB_DISCONNECTED_FD;
    }
    b->rx_head = b->rx_tail = 0u;
    b->addr_idx = 0u;
}

static void db_reset_pipe(SparkDraftBridge *b) {
    b->inflight_head = b->inflight_count = b->sent_any = b->batch_cork = b->phase = 0u;
    b->request_bytes = b->request_sent = b->first_unsent_bytes = 0u;
    b->response_bytes = b->response_expected = 0u;
}

static SparkStatus db_fail_io(SparkDraftBridge *b) {
    db_drop_conn(b);
    db_reset_pipe(b);
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static uint64_t db_deadline(uint32_t ms) {
    return SparkMonotonicNs() + (uint64_t)ms * DB_NS_PER_MS;
}

static void db_enter_header(SparkDraftBridge *b) {
    b->phase = DB_PHASE_HEADER;
    b->response_bytes = 0u;
    b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
}

static void db_quick_ack(int32_t fd) {
#ifdef TCP_QUICKACK
    int32_t on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &on, (socklen_t)sizeof(on));
#else
    (void)fd;
#endif
}

static SparkStatus db_config_sock(int32_t fd) {
    int32_t on = 1, buf = DB_SOCKBUF_BYTES;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, (socklen_t)sizeof(on)) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    db_quick_ack(fd);
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, (socklen_t)sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, (socklen_t)sizeof(buf));
#ifdef SO_NOSIGPIPE
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, (socklen_t)sizeof(on)) != 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
#endif
    return SPARK_STATUS_OK;
}

static void db_on_connected(SparkDraftBridge *b) {
    b->addr_idx = 0u;
    b->phase = DB_PHASE_SEND;
    b->deadline_ns = db_deadline(b->io_timeout_ms);
}

static void db_resolve_host(SparkDraftBridge *b) {
    struct addrinfo hints, *list = 0;
    char port_text[DB_PORT_TEXT_BYTES];
    b->addr_count = b->addr_idx = 0u;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_text, sizeof(port_text), "%" PRIu32, b->port);
    if (getaddrinfo(b->host, port_text, &hints, &list) != 0) return;
    for (const struct addrinfo *cur = list; cur && b->addr_count < DB_MAX_ADDRS; cur = cur->ai_next) {
        const bool fam_ok = cur->ai_family == AF_INET || cur->ai_family == AF_INET6;
        if (fam_ok && cur->ai_addrlen > 0u && cur->ai_addrlen <= sizeof(b->addrs[0])) {
            memcpy(&b->addrs[b->addr_count], cur->ai_addr, cur->ai_addrlen);
            b->addr_lens[b->addr_count++] = cur->ai_addrlen;
        }
    }
    freeaddrinfo(list);
}

static SparkStatus db_await_connect(SparkDraftBridge *b);

static SparkStatus db_connect_next(SparkDraftBridge *b) {
    if (!b->addr_count) db_resolve_host(b);
    while (b->addr_idx < b->addr_count) {
        const uint32_t idx = b->addr_idx++;
        const struct sockaddr *addr = (const struct sockaddr *)&b->addrs[idx];
        int32_t fd = socket(addr->sa_family, SOCK_STREAM, 0), flags;
        if (fd < 0) continue;
        flags = fcntl(fd, F_GETFL, 0);
        if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 ||
            db_config_sock(fd) != SPARK_STATUS_OK) {
            close(fd);
            continue;
        }
        if (connect(fd, addr, b->addr_lens[idx]) == 0) {
            b->socket_fd = fd;
            db_on_connected(b);
            return SPARK_STATUS_OK;
        }
        if (errno == EINPROGRESS || errno == EINTR) {
            b->socket_fd = fd;
            b->phase = DB_PHASE_CONNECT;
            b->deadline_ns = db_deadline(b->connect_timeout_ms);
            const SparkStatus st = db_await_connect(b);
            return st == SPARK_STATUS_PENDING ? SPARK_STATUS_OK : st;
        }
        close(fd);
    }
    return db_fail_io(b);
}

static SparkStatus db_await_connect(SparkDraftBridge *b) {
    struct pollfd pfd = {b->socket_fd, POLLOUT, 0};
    int32_t rc, sock_err = 0;
    socklen_t err_len = (socklen_t)sizeof(sock_err);
    do {
        rc = poll(&pfd, 1u, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc == 0 && SparkMonotonicNs() < b->deadline_ns) return SPARK_STATUS_PENDING;
    if (rc > 0 && getsockopt(b->socket_fd, SOL_SOCKET, SO_ERROR, &sock_err, &err_len) == 0 && !sock_err) {
        db_on_connected(b);
        return SPARK_STATUS_OK;
    }
    close(b->socket_fd);
    b->socket_fd = DB_DISCONNECTED_FD;
    return db_connect_next(b);
}

static SparkStatus db_blocked(SparkDraftBridge *b) {
    return SparkMonotonicNs() < b->deadline_ns ? SPARK_STATUS_PENDING : db_fail_io(b);
}

static SparkStatus db_send(SparkDraftBridge *b) {
    while (b->request_sent < b->request_bytes) {
        ssize_t put = SparkIoSend(b->socket_fd, b->request_buffer + b->request_sent,
            (size_t)(b->request_bytes - b->request_sent));
        if (put < 0 && errno == EINTR) continue;
        if (put < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return db_blocked(b);
        if (put <= 0) return db_fail_io(b);
        const uint64_t n = (uint64_t)put;
        b->request_sent += n;
        b->first_unsent_bytes = n >= b->first_unsent_bytes ? 0u : b->first_unsent_bytes - n;
        b->sent_any = 1u;
    }
    b->request_bytes = b->request_sent = b->first_unsent_bytes = 0u;
    if (b->phase == DB_PHASE_SEND) db_enter_header(b);
    return SPARK_STATUS_OK;
}

static void db_drain_rx(SparkDraftBridge *b, uint64_t need) {
    uint64_t avail = b->rx_tail - b->rx_head;
    uint64_t take = avail < need ? avail : need;
    memcpy(b->response_buffer + b->response_bytes, b->rx_buffer + b->rx_head, (size_t)take);
    b->response_bytes += take;
    b->rx_head += take;
    if (b->rx_head == b->rx_tail) b->rx_head = b->rx_tail = 0u;
}

static ssize_t db_recv_chunk(SparkDraftBridge *b, uint64_t need) {
    const bool direct = need >= DB_RX_BUF_BYTES || !b->rx_buffer;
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
        b->rx_head = b->rx_tail = 0u;
        const ssize_t got = db_recv_chunk(b, need);
        if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (ack) db_quick_ack(b->socket_fd);
            return db_blocked(b);
        }
        if (got <= 0) return db_fail_io(b);
        ack = 1u;
    }
    if (ack) db_quick_ack(b->socket_fd);
    return SPARK_STATUS_OK;
}

static SparkStatus db_read_header(SparkDraftBridge *b) {
    const DbInflight *head = &b->inflight[b->inflight_head];
    const uint8_t *r = b->response_buffer + DB_MAGIC_BYTES;
    if (memcmp(b->response_buffer, DB_MAGIC, DB_MAGIC_BYTES) != 0) return db_fail_io(b);
    b->server_status = db_get_word(&r);
    b->node_count = db_get_word(&r);
    const uint64_t resp_seq = db_get_quad(&r), resp_gen = db_get_quad(&r);
    if (b->node_count > head->node_capacity) {
        db_drop_conn(b);
        db_reset_pipe(b);
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    b->stale = resp_seq != head->sequence_id || resp_gen != head->generation;
    b->phase = DB_PHASE_BODY;
    b->response_expected = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
        (uint64_t)b->node_count * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
        SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
    return SPARK_STATUS_OK;
}

static SparkStatus db_advance_recv(SparkDraftBridge *b) {
    SparkStatus st;
    if (b->request_sent < b->request_bytes) {
        st = db_send(b);
        if (st != SPARK_STATUS_OK && st != SPARK_STATUS_PENDING) return st;
    }
    if (b->phase == DB_PHASE_HEADER) {
        st = db_receive(b);
        if (st != SPARK_STATUS_OK) return st;
        st = db_read_header(b);
        if (st != SPARK_STATUS_OK) return st;
    }
    return db_receive(b);
}

static SparkStatus db_advance_send(SparkDraftBridge *b) {
    if (b->socket_fd == DB_DISCONNECTED_FD) {
        b->addr_idx = 0u;
        return db_connect_next(b);
    }
    const SparkStatus st = db_send(b);
    const bool can_read = b->inflight_count > 1u && b->sent_any && !b->first_unsent_bytes;
    if (st == SPARK_STATUS_PENDING && can_read) {
        db_enter_header(b);
        return SPARK_STATUS_OK;
    }
    return st;
}

static SparkStatus db_advance(SparkDraftBridge *b) {
    SparkStatus st = SPARK_STATUS_OK;
    while (st == SPARK_STATUS_OK) {
        if (b->phase == DB_PHASE_CONNECT) {
            st = db_await_connect(b);
        } else if (b->phase == DB_PHASE_SEND) {
            st = db_advance_send(b);
        } else {
            st = db_advance_recv(b);
            if (st == SPARK_STATUS_OK && b->phase == DB_PHASE_BODY &&
                b->response_bytes == b->response_expected) return SPARK_STATUS_OK;
        }
    }
    return st;
}

static bool db_cfg_limits_ok(const SparkDraftBridgeConfig *c) {
    const uint64_t max_one = SIZE_MAX / SPARK_DRAFT_BRIDGE_MAX_PIPELINE;
    const uint64_t tok_bytes = (uint64_t)c->max_committed_tokens * sizeof(uint32_t);
    if (!c->max_committed_tokens || !c->max_nodes || c->max_nodes > SPARK_DRAFT_BRIDGE_MAX_TREE_NODES)
        return false;
    if (!c->connect_timeout_ms || !c->io_timeout_ms ||
        (!c->tap_row_bytes) != (!c->max_tap_rows) ||
        tok_bytes > max_one - SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES) return false;
    if (!c->max_tap_rows) return true;
    return c->tap_row_bytes <= (max_one - SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES - tok_bytes) / c->max_tap_rows;
}

static bool db_cfg_endpoint_ok(const SparkDraftBridgeConfig *c) {
    if (!c->host || !c->host[0] || strlen(c->host) >= DB_HOST_BYTES) return false;
    if (!c->port || c->port > SPARK_DRAFT_BRIDGE_MAX_PORT || !c->target_model[0]) return false;
    return memchr(c->target_model, '\0', SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES) != 0;
}

SparkStatus SparkDraftBridgeValidateConfig(const SparkDraftBridgeConfig *c) {
    if (!c) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (c->abi_version != SPARK_DRAFT_BRIDGE_ABI_VERSION || c->descriptor_bytes != SPARK_DRAFT_BRIDGE_CONFIG_BYTES)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (!db_cfg_endpoint_ok(c) || !db_cfg_limits_ok(c)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static void db_destroy_state(SparkDraftBridge *b) {
    db_drop_conn(b);
    free(b->request_buffer);
    free(b->response_buffer);
    free(b->rx_buffer);
    free(b);
}

static SparkDraftBridge *db_create_state(const SparkDraftBridgeConfig *c) {
    SparkDraftBridge *b = (SparkDraftBridge *)calloc(1u, sizeof(*b));
    if (!b) return 0;
    const uint64_t one_req = SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES +
        (uint64_t)c->max_committed_tokens * sizeof(uint32_t) + (uint64_t)c->max_tap_rows * c->tap_row_bytes;
    b->socket_fd = DB_DISCONNECTED_FD;
    b->request_buffer_bytes = SPARK_DRAFT_BRIDGE_MAX_PIPELINE * one_req;
    b->response_buffer_bytes = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
        (uint64_t)c->max_nodes * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES + SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
    b->request_buffer = (uint8_t *)calloc(1u, (size_t)b->request_buffer_bytes);
    b->response_buffer = (uint8_t *)calloc(1u, (size_t)b->response_buffer_bytes);
    b->rx_buffer = (uint8_t *)calloc(1u, DB_RX_BUF_BYTES);
    if (!b->request_buffer || !b->response_buffer || !b->rx_buffer) {
        db_destroy_state(b);
        return 0;
    }
    return b;
}

void SparkDraftBridgeDestroy(SparkDraftBridge *b) {
    if (b) db_destroy_state(b);
}

SparkStatus SparkDraftBridgeInitialize(const SparkDraftBridgeConfig *c, SparkDraftBridge **out) {
    if (!out) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    *out = 0;
    const SparkStatus st = SparkDraftBridgeValidateConfig(c);
    if (st != SPARK_STATUS_OK) return st;
    SparkDraftBridge *b = db_create_state(c);
    if (!b) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    memcpy(b->host, c->host, strlen(c->host) + 1u);
    memcpy(b->target_model, c->target_model, SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES);
    b->port = c->port;
    b->tap_row_bytes = c->tap_row_bytes;
    b->max_committed_tokens = c->max_committed_tokens;
    b->max_tap_rows = c->max_tap_rows;
    b->max_nodes = c->max_nodes;
    b->connect_timeout_ms = c->connect_timeout_ms;
    b->io_timeout_ms = c->io_timeout_ms;
    db_resolve_host(b);
    *out = b;
    return SPARK_STATUS_OK;
}

static SparkStatus db_reserve_req(SparkDraftBridge *b, uint64_t msg_bytes) {
    if (b->request_sent == b->request_bytes) b->request_sent = b->request_bytes = 0u;
    const uint64_t pending = b->request_bytes - b->request_sent;
    if (b->request_sent && msg_bytes > b->request_buffer_bytes - b->request_bytes) {
        memmove(b->request_buffer, b->request_buffer + b->request_sent, (size_t)pending);
        b->request_bytes = pending;
        b->request_sent = 0u;
    }
    if (b->request_bytes + msg_bytes > b->request_buffer_bytes) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    return SPARK_STATUS_OK;
}

static void db_encode_header(uint8_t *cur, const SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    memcpy(cur, DB_MAGIC, DB_MAGIC_BYTES);
    cur += DB_MAGIC_BYTES;
    db_put_word(&cur, SPARK_DRAFT_BRIDGE_PROTOCOL_VERSION);
    db_put_word(&cur, r->speculator_mask);
    memcpy(cur, b->target_model, SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES);
    cur += SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES;
    db_put_quad(&cur, r->sequence_id);
    db_put_quad(&cur, r->generation);
    db_put_quad(&cur, r->position);
    db_put_word(&cur, r->anchor_token_id);
    db_put_word(&cur, r->committed_token_count);
    db_put_word(&cur, r->tap_row_count);
    db_put_word(&cur, r->depth);
    db_put_word(&cur, r->time_budget_ms);
    db_put_word(&cur, r->max_depth);
    db_put_word(&cur, r->node_capacity);
    db_put_quad(&cur, r->sampling ? r->sampling->seed : 0u);
    db_put_float(&cur, r->sampling ? r->sampling->inverse_temperature : 0.0f);
    db_put_float(&cur, r->sampling ? r->sampling->nucleus : 0.0f);
    db_put_word(&cur, r->sampling ? r->sampling->top_k : 0u);
    db_put_word(&cur, 0u);
}

static uint32_t db_push_inflight(SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    DbInflight *slot = &b->inflight[(b->inflight_head + b->inflight_count) % SPARK_DRAFT_BRIDGE_MAX_PIPELINE];
    slot->sequence_id = r->sequence_id;
    slot->generation = r->generation;
    slot->node_capacity = r->node_capacity;
    return ++b->inflight_count;
}

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
static SparkStatus db_stash_partial(SparkDraftBridge *b, const struct iovec *iov, uint32_t nseg,
    uint64_t off, uint64_t rem) {
    b->request_bytes = b->request_sent = 0u;
    if (db_reserve_req(b, rem) != SPARK_STATUS_OK) return db_fail_io(b);
    uint8_t *dst = b->request_buffer;
    for (uint32_t i = 0u; i < nseg; ++i) {
        const uint64_t len = (uint64_t)iov[i].iov_len;
        if (off >= len) {
            off -= len;
            continue;
        }
        memcpy(dst, (const uint8_t *)iov[i].iov_base + off, (size_t)(len - off));
        dst += len - off;
        off = 0u;
    }
    b->request_bytes = rem;
    return db_blocked(b);
}

static SparkStatus db_finish_direct_full(SparkDraftBridge *b) {
    b->request_bytes = b->request_sent = b->first_unsent_bytes = 0u;
    b->sent_any = 1u;
    if (b->phase == DB_PHASE_SEND) db_enter_header(b);
    return SPARK_STATUS_OK;
}

static SparkStatus db_send_direct(SparkDraftBridge *b, const uint8_t *hdr, const SparkDraftTreeReq *r,
    uint64_t tok_bytes, uint64_t tap_bytes) {
    struct iovec iov[3] = {
        {(void *)hdr, SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES},
        {(void *)r->committed_token_ids, (size_t)tok_bytes},
        {(void *)r->tap_rows, (size_t)tap_bytes}
    };
    const uint64_t msg_bytes = SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + tok_bytes + tap_bytes;
    const uint32_t nseg = tap_bytes ? 3u : 2u;
    struct msghdr msg;
    ssize_t put;
#ifdef MSG_NOSIGNAL
    const int32_t flags = MSG_NOSIGNAL;
#else
    const int32_t flags = 0;
#endif
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = nseg;
    do {
        put = sendmsg(b->socket_fd, &msg, flags);
    } while (put < 0 && errno == EINTR);
    if (put == (ssize_t)msg_bytes) return db_finish_direct_full(b);
    if (put == 0 || (put < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return db_fail_io(b);
    const uint64_t sent = put > 0 ? (uint64_t)put : 0u;
    if (sent) b->sent_any = 1u;
    if (b->inflight_count == 1u) b->first_unsent_bytes = msg_bytes - sent;
    return db_stash_partial(b, iov, nseg, sent, msg_bytes - sent);
}
#endif

static bool db_req_counts_ok(const SparkDraftBridge *b, const SparkDraftTreeReq *r) {
    if (!b || !r || !r->committed_token_ids) return false;
    if (!r->committed_token_count || !r->node_capacity || !r->speculator_mask) return false;
    if ((uint64_t)r->committed_token_count != r->position + 1u ||
        r->committed_token_count > b->max_committed_tokens) return false;
    if (r->tap_row_count > b->max_tap_rows || r->node_capacity > b->max_nodes) return false;
    return !r->tap_row_count || (b->tap_row_bytes && r->tap_rows);
}

static bool db_req_depths_ok(const SparkDraftTreeReq *r) {
    if (!r->depth || r->depth > SPARK_DRAFT_BRIDGE_MAX_DEPTH ||
        !r->max_depth || r->max_depth > SPARK_DRAFT_BRIDGE_MAX_TREE_DEPTH) return false;
    if (r->time_budget_ms > SPARK_DRAFT_BRIDGE_MAX_TIME_BUDGET_MS ||
        r->committed_token_ids[r->position] != r->anchor_token_id) return false;
    return !r->sampling || SparkSamplingRuleValid(r->sampling);
}

static SparkStatus db_validate_submit(const SparkDraftBridge *b, const SparkDraftTreeReq *r, uint32_t lim) {
    if (!db_req_counts_ok(b, r) || !db_req_depths_ok(r)) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (b->phase == DB_PHASE_FAILED) SPARK_FAIL(lim == 1u ? SPARK_STATUS_BUSY : SPARK_STATUS_IO_ERROR);
    if (b->inflight_count >= lim) SPARK_FAIL(SPARK_STATUS_BUSY);
    return SPARK_STATUS_OK;
}

static void db_init_first_queued(SparkDraftBridge *b) {
    b->response_bytes = b->response_expected = b->first_unsent_bytes = 0u;
    b->node_count = b->server_status = b->stale = b->sent_any = 0u;
}

static SparkStatus db_finish_submit_send(SparkDraftBridge *b, SparkStatus st, uint32_t queued) {
    if (st == SPARK_STATUS_OK || st == SPARK_STATUS_PENDING) return SPARK_STATUS_OK;
    if (queued > 1u) {
        b->inflight_count = queued - 1u;
        b->phase = DB_PHASE_FAILED;
    }
    return st;
}

static SparkStatus db_start_io(SparkDraftBridge *b) {
    if (b->socket_fd == DB_DISCONNECTED_FD) {
        b->addr_idx = 0u;
        const SparkStatus st = db_connect_next(b);
        if (st != SPARK_STATUS_OK || b->phase != DB_PHASE_SEND) return st;
    }
    return b->phase == DB_PHASE_SEND ? db_send(b) : SPARK_STATUS_OK;
}

static SparkStatus db_kick_buffered(SparkDraftBridge *b, uint32_t queued, uint64_t msg_bytes) {
    if (queued == 1u) {
        db_init_first_queued(b);
        b->first_unsent_bytes = msg_bytes;
        b->phase = DB_PHASE_SEND;
        b->deadline_ns = db_deadline(b->io_timeout_ms);
    }
    if (b->batch_cork || b->phase == DB_PHASE_CONNECT) return SPARK_STATUS_OK;
    return db_finish_submit_send(b, db_start_io(b), queued);
}

SparkStatus SparkDraftBridgeSubmit(SparkDraftBridge *b, const SparkDraftTreeReq *r, uint32_t lim) {
    SparkStatus st = db_validate_submit(b, r, lim);
    if (st != SPARK_STATUS_OK) return st;
    const uint64_t tok_bytes = (uint64_t)r->committed_token_count * sizeof(uint32_t);
    const uint64_t tap_bytes = (uint64_t)r->tap_row_count * b->tap_row_bytes;
    const uint64_t msg_bytes = SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES + tok_bytes + tap_bytes;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (!b->batch_cork && b->request_sent == b->request_bytes &&
        b->socket_fd != DB_DISCONNECTED_FD && b->phase != DB_PHASE_CONNECT) {
        uint8_t hdr[SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES];
        db_encode_header(hdr, b, r);
        const uint32_t queued = db_push_inflight(b, r);
        if (queued == 1u) {
            db_init_first_queued(b);
            b->phase = DB_PHASE_SEND;
            b->deadline_ns = db_deadline(b->io_timeout_ms);
        }
        return db_finish_submit_send(b, db_send_direct(b, hdr, r, tok_bytes, tap_bytes), queued);
    }
#endif
    st = db_reserve_req(b, msg_bytes);
    if (st != SPARK_STATUS_OK) return st;
    uint8_t *cur = b->request_buffer + b->request_bytes;
    db_encode_header(cur, b, r);
    cur += SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES;
    for (uint32_t i = 0u; i < r->committed_token_count; ++i) db_put_word(&cur, r->committed_token_ids[i]);
    if (tap_bytes) {
        memcpy(cur, r->tap_rows, (size_t)tap_bytes);
        cur += tap_bytes;
    }
    b->request_bytes = (uint64_t)(cur - b->request_buffer);
    return db_kick_buffered(b, db_push_inflight(b, r), msg_bytes);
}

void SparkDraftBridgeBeginBatch(SparkDraftBridge *b) {
    if (b) b->batch_cork = 1u;
}

SparkStatus SparkDraftBridgeFlushBatch(SparkDraftBridge *b) {
    if (!b) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    const uint32_t queued = b->inflight_count;
    b->batch_cork = 0u;
    if (b->phase == DB_PHASE_FAILED || !queued || b->phase == DB_PHASE_CONNECT)
        return SPARK_STATUS_OK;
    if (b->socket_fd != DB_DISCONNECTED_FD && b->request_sent >= b->request_bytes)
        return SPARK_STATUS_OK;
    const SparkStatus st = db_start_io(b);
    if (st != SPARK_STATUS_OK && st != SPARK_STATUS_PENDING) {
        b->inflight_count = queued;
        b->phase = DB_PHASE_FAILED;
    }
    return SPARK_STATUS_OK;
}

static bool db_node_valid(const SparkDraftBridgeNode *nodes, uint32_t idx) {
    const SparkDraftBridgeNode *n = &nodes[idx];
    if (!isfinite(n->score) || n->depth > SPARK_DRAFT_BRIDGE_MAX_TREE_DEPTH) return false;
    if (n->parent_index == SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX) return !n->depth;
    return n->parent_index < idx && n->depth == nodes[n->parent_index].depth + 1u;
}

static SparkStatus db_decode_reply(const SparkDraftBridge *b, SparkDraftBridgeNode *nodes_out,
    uint32_t *count_out, SparkDraftBridgeProposalInfo *info) {
    const uint8_t *base = b->response_buffer + SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES;
    const uint8_t *r = base + (uint64_t)b->node_count * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES;
    info->server_status = b->server_status;
    for (uint32_t s = 0u; s < SPARK_DRAFT_BRIDGE_DRAFTER_STAGE_COUNT; ++s) info->drafter_us[s] = db_get_word(&r);
    info->graft_us = db_get_word(&r);
    info->expansions = db_get_word(&r);
    info->elapsed_us = db_get_word(&r);
    if (b->server_status != SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    for (uint32_t i = 0u; i < b->node_count; ++i) {
        const uint8_t *rec = base + (uint64_t)i * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES;
        nodes_out[i].token_id = db_get_word(&rec);
        nodes_out[i].parent_index = db_get_word(&rec);
        nodes_out[i].depth = db_get_word(&rec);
        nodes_out[i].source_bit = db_get_word(&rec);
        nodes_out[i].score = db_get_float(&rec);
        if (!db_node_valid(nodes_out, i)) SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    *count_out = b->node_count;
    return SPARK_STATUS_OK;
}

static void db_finish_inflight(SparkDraftBridge *b) {
    b->inflight_head = (b->inflight_head + 1u) % SPARK_DRAFT_BRIDGE_MAX_PIPELINE;
    if (--b->inflight_count) {
        db_enter_header(b);
        b->deadline_ns = db_deadline(b->io_timeout_ms);
    } else {
        b->response_bytes = b->response_expected = 0u;
        b->phase = b->sent_any = 0u;
    }
}

SparkStatus SparkDraftBridgeReply(SparkDraftBridge *b, SparkDraftBridgeNode *nodes_out,
    uint32_t *count_out, SparkDraftBridgeProposalInfo *info) {
    if (!b || !nodes_out || !count_out || !info) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (b->phase == DB_PHASE_IDLE || !b->inflight_count) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    *count_out = 0u;
    memset(info, 0, sizeof(*info));
    if (b->phase == DB_PHASE_FAILED) {
        if (!--b->inflight_count) db_reset_pipe(b);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    const uint32_t queued = b->inflight_count;
    b->batch_cork = 0u;
    const SparkStatus st = db_advance(b);
    if (st != SPARK_STATUS_OK) {
        if (st != SPARK_STATUS_PENDING && queued > 1u) {
            b->inflight_count = queued - 1u;
            b->phase = DB_PHASE_FAILED;
        }
        return st;
    }
    db_finish_inflight(b);
    if (b->stale) {
        if (b->inflight_count) {
            db_drop_conn(b);
            db_reset_pipe(b);
        }
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    return db_decode_reply(b, nodes_out, count_out, info);
}

void SparkDraftBridgeCancel(SparkDraftBridge *b) {
    if (!b || b->phase == DB_PHASE_IDLE) return;
    if (b->phase != DB_PHASE_SEND || b->sent_any) db_drop_conn(b);
    db_reset_pipe(b);
}

static uint32_t db_poll_events(const SparkDraftBridge *b) {
    if (b->phase == DB_PHASE_CONNECT) return SPARK_DRAFT_BRIDGE_POLL_WRITE;
    if (b->phase == DB_PHASE_SEND) {
        const uint32_t rd = (b->inflight_count > 1u && b->sent_any &&
            !b->first_unsent_bytes) ? SPARK_DRAFT_BRIDGE_POLL_READ : 0u;
        return SPARK_DRAFT_BRIDGE_POLL_WRITE | rd;
    }
    return SPARK_DRAFT_BRIDGE_POLL_READ | (b->request_sent < b->request_bytes ? SPARK_DRAFT_BRIDGE_POLL_WRITE : 0u);
}

uint32_t SparkDraftBridgePoll(const SparkDraftBridge *b, int32_t *fd_out, uint32_t *ev_out, uint64_t *dl_out) {
    if (fd_out) *fd_out = DB_DISCONNECTED_FD;
    if (ev_out) *ev_out = 0u;
    if (dl_out) *dl_out = 0u;
    if (!b || b->phase == DB_PHASE_IDLE || !b->inflight_count) return 0u;
    if (b->phase == DB_PHASE_FAILED) {
        if (dl_out) *dl_out = 1u;
        return 1u;
    }
    if (fd_out) *fd_out = b->socket_fd;
    if (ev_out) *ev_out = db_poll_events(b);
    if (dl_out) *dl_out = b->deadline_ns;
    return 1u;
}
