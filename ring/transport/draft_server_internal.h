#pragma once

#include "sparkpipe/spark_draft_server.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_io.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
	"the DFT3 wire format is little-endian and committed tokens are read in place");

#define DRAFT_SERVER_MAGIC "DFT3"
#define DRAFT_SERVER_MAGIC_BYTES 4u
#define DRAFT_SERVER_NS_PER_MS UINT64_C(1000000)
#define DRAFT_SERVER_CLOSED (-1)
#define DRAFT_SERVER_RX_BUFFER_BYTES (512u * 1024u)
#define DRAFT_SERVER_SOCKBUF_BYTES (2 * 1024 * 1024)
#define DRAFT_SERVER_AUTH_PEEK_BYTES 44u

#define DRAFT_SERVER_PHASE_IDLE 0u
#define DRAFT_SERVER_PHASE_HEADER 1u
#define DRAFT_SERVER_PHASE_BODY 2u
#define DRAFT_SERVER_PHASE_ANSWER 3u
#define DRAFT_SERVER_PHASE_SEND 4u

struct SparkDraftServer {
	char target_model[SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES];
	uint32_t port;
	uint32_t tap_row_bytes;
	uint32_t max_committed_tokens;
	uint32_t max_tap_rows;
	uint32_t max_nodes;
	uint32_t io_timeout_ms;
	int32_t listen_fd;
	int32_t socket_fd;
	int32_t probe_fd;
	uint32_t phase;
	uint32_t close_after_send;
	uint32_t session_auth;
	uint32_t probe_partial;
	uint64_t deadline_ns;
	uint64_t probe_deadline_ns;
	uint8_t header[SPARK_DRAFT_BRIDGE_REQUEST_HEADER_BYTES];
	uint64_t header_got;
	uint8_t *body;
	const uint8_t *body_view;
	uint64_t body_capacity;
	uint64_t body_expected;
	uint64_t body_got;
	uint8_t *rx_buffer;
	uint64_t rx_head;
	uint64_t rx_tail;
	uint8_t *reply;
	uint64_t reply_capacity;
	uint64_t reply_bytes;
	uint64_t reply_sent;
	uint32_t reply_counts;
	uint32_t reply_pending_counts;
	uint32_t batch_cork;
	SparkDraftServerRequest request;
	SparkDraftServerStats stats;
};

typedef struct ReplyMeta {
	uint32_t status;
	uint32_t node_count;
	uint32_t elapsed_us;
	uint64_t sequence_id;
	uint64_t generation;
} ReplyMeta;

static void write_dword_le(uint8_t *dst, uint32_t val)
{
	memcpy(dst, &val, sizeof(val));
}

static void write_qword_le(uint8_t *dst, uint64_t val)
{
	memcpy(dst, &val, sizeof(val));
}

static uint32_t read_dword_le(const uint8_t *src)
{
	uint32_t val;
	memcpy(&val, src, sizeof(val));
	return val;
}

static uint64_t read_qword_le(const uint8_t *src)
{
	uint64_t val;
	memcpy(&val, src, sizeof(val));
	return val;
}

static float read_float_le(const uint8_t *src)
{
	float val;
	memcpy(&val, src, sizeof(val));
	return val;
}

static SparkDraftServer *ds_create_state(void)
{
	return (SparkDraftServer *)calloc(1u, sizeof(SparkDraftServer));
}

static void ds_destroy_state(SparkDraftServer *srv)
{
	free(srv->body);
	free(srv->rx_buffer);
	free(srv->reply);
	free(srv);
}

static SparkStatus set_nonblocking(int32_t fd)
{
	const int32_t flags = fcntl(fd, F_GETFL, 0);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static void set_quickack(int32_t fd)
{
#ifdef TCP_QUICKACK
	int32_t enabled = 1;
	(void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &enabled,
		(socklen_t)sizeof(enabled));
#else
	(void)fd;
#endif
}

static void ds_close_probe(SparkDraftServer *srv)
{
	if (srv->probe_fd != DRAFT_SERVER_CLOSED) {
		(void)close(srv->probe_fd);
		srv->probe_fd = DRAFT_SERVER_CLOSED;
	}
	srv->probe_partial = 0u;
	srv->probe_deadline_ns = 0u;
}

static void drop_client(SparkDraftServer *srv)
{
	ds_close_probe(srv);
	if (srv->socket_fd != DRAFT_SERVER_CLOSED) {
		if (srv->phase != DRAFT_SERVER_PHASE_HEADER || srv->header_got != 0u) {
			srv->stats.dropped++;
		}
		(void)close(srv->socket_fd);
	}
	srv->socket_fd = DRAFT_SERVER_CLOSED;
	srv->phase = DRAFT_SERVER_PHASE_IDLE;
	srv->header_got = 0u;
	srv->body_got = 0u;
	srv->body_view = 0;
	srv->rx_head = 0u;
	srv->rx_tail = 0u;
	srv->reply_bytes = 0u;
	srv->reply_sent = 0u;
	srv->reply_pending_counts = 0u;
	srv->batch_cork = 0u;
	srv->deadline_ns = 0u;
	srv->close_after_send = 0u;
	srv->session_auth = 0u;
}

static void await_header(SparkDraftServer *srv)
{
	srv->phase = DRAFT_SERVER_PHASE_HEADER;
	srv->header_got = 0u;
	srv->body_got = 0u;
	srv->deadline_ns = 0u;
}

static uint64_t next_deadline(const SparkDraftServer *srv)
{
	return SparkMonotonicNs() +
		(uint64_t)srv->io_timeout_ms * DRAFT_SERVER_NS_PER_MS;
}

static int32_t ds_idle_header(const SparkDraftServer *srv)
{
	if (srv->phase != DRAFT_SERVER_PHASE_HEADER || srv->header_got != 0u) {
		return 0;
	}
	return srv->reply_sent == srv->reply_bytes && srv->rx_head == srv->rx_tail;
}

static int32_t ds_peer_dead(int32_t fd)
{
	uint8_t b = 0u;
	const ssize_t n = recv(fd, &b, 1u, MSG_PEEK | MSG_DONTWAIT);
	if (n == 0) {
		return 1;
	}
	if (n > 0 || errno == EAGAIN) {
		return 0;
	}
	return errno != EWOULDBLOCK && errno != EINTR;
}

static int32_t can_accept(const SparkDraftServer *srv)
{
	if (srv->socket_fd == DRAFT_SERVER_CLOSED) {
		return 1;
	}
	if (srv->session_auth == 0u && ds_idle_header(srv) != 0) {
		return 1;
	}
	return ds_peer_dead(srv->socket_fd);
}

static void drop_stray_accept(const SparkDraftServer *srv)
{
	if (srv->listen_fd == DRAFT_SERVER_CLOSED || srv->session_auth == 0u) {
		return;
	}
	const int32_t fd = accept(srv->listen_fd, 0, 0);
	if (fd >= 0) {
		(void)close(fd);
	}
}

static int32_t ds_tune_client_fd(int32_t fd)
{
	int32_t enabled = 1;
	int32_t buf_bytes = DRAFT_SERVER_SOCKBUF_BYTES;
	if (set_nonblocking(fd) != SPARK_STATUS_OK) {
		return 0;
	}
	if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled,
		(socklen_t)sizeof(enabled)) != 0) {
		return 0;
	}
	set_quickack(fd);
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_bytes,
		(socklen_t)sizeof(buf_bytes));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes,
		(socklen_t)sizeof(buf_bytes));
#ifdef SO_NOSIGPIPE
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled,
		(socklen_t)sizeof(enabled));
#endif
	return 1;
}

static void accept_client(SparkDraftServer *srv)
{
	if (!can_accept(srv)) {
		return;
	}
	const int32_t fd = accept(srv->listen_fd, 0, 0);
	if (fd < 0) {
		return;
	}
	if (!ds_tune_client_fd(fd)) {
		(void)close(fd);
		return;
	}
	drop_client(srv);
	srv->socket_fd = fd;
	srv->stats.connections++;
	await_header(srv);
}

static int32_t ds_probe_prefix_ok(const SparkDraftServer *srv,
	const uint8_t *hdr, uint32_t got)
{
	static const uint8_t magic_ver[8] = {
		'D', 'F', 'T', '3',
		(uint8_t)SPARK_DRAFT_BRIDGE_PROTOCOL_VERSION, 0u, 0u, 0u
	};
	const uint32_t head = got < 8u ? got : 8u;
	if (memcmp(hdr, magic_ver, head) != 0) {
		return 0;
	}
	if (got >= 12u && read_dword_le(hdr + 8u) == 0u) {
		return 0;
	}
	if (got > 12u && memcmp(hdr + 12u, srv->target_model, got - 12u) != 0) {
		return 0;
	}
	return 1;
}

static void ds_open_probe(SparkDraftServer *srv)
{
	if (srv->probe_fd != DRAFT_SERVER_CLOSED ||
		srv->listen_fd == DRAFT_SERVER_CLOSED) {
		return;
	}
	const int32_t fd = accept(srv->listen_fd, 0, 0);
	if (fd < 0) {
		return;
	}
	if (!ds_tune_client_fd(fd)) {
		(void)close(fd);
		return;
	}
	srv->probe_fd = fd;
	srv->probe_partial = 0u;
	srv->probe_deadline_ns = next_deadline(srv);
}

static void ds_expire_probe(SparkDraftServer *srv)
{
	if (srv->probe_partial != 0u) {
		srv->stats.dropped++;
	}
	ds_close_probe(srv);
}

static uint32_t ds_probe_ready(SparkDraftServer *srv)
{
	uint8_t hdr[DRAFT_SERVER_AUTH_PEEK_BYTES];
	ds_open_probe(srv);
	if (srv->probe_fd == DRAFT_SERVER_CLOSED) {
		return 0u;
	}
	const ssize_t n = recv(srv->probe_fd, hdr, sizeof(hdr),
		MSG_PEEK | MSG_DONTWAIT);
	if (n == 0) {
		ds_expire_probe(srv);
		return 0u;
	}
	if (n < 0) {
		if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
			ds_close_probe(srv);
		} else if (SparkMonotonicNs() > srv->probe_deadline_ns) {
			ds_expire_probe(srv);
		}
		return 0u;
	}
	if (!ds_probe_prefix_ok(srv, hdr, (uint32_t)n)) {
		ds_close_probe(srv);
		return 0u;
	}
	if ((uint32_t)n < DRAFT_SERVER_AUTH_PEEK_BYTES) {
		srv->probe_partial = 1u;
		if (SparkMonotonicNs() > srv->probe_deadline_ns) {
			ds_expire_probe(srv);
		}
		return 0u;
	}
	return 1u;
}

static uint32_t ds_step_probe(SparkDraftServer *srv)
{
	if (ds_probe_ready(srv) == 0u) {
		return 0u;
	}
	const int32_t promoted = srv->probe_fd;
	srv->probe_fd = DRAFT_SERVER_CLOSED;
	srv->probe_partial = 0u;
	srv->probe_deadline_ns = 0u;
	drop_client(srv);
	srv->socket_fd = promoted;
	srv->stats.connections++;
	await_header(srv);
	return 1u;
}

static void send_reply(SparkDraftServer *srv);

static void compact_reply(SparkDraftServer *srv)
{
	if (srv->reply_sent != 0u) {
		const uint64_t pending = srv->reply_bytes - srv->reply_sent;
		memmove(srv->reply, srv->reply + srv->reply_sent, (size_t)pending);
		srv->reply_bytes = pending;
		srv->reply_sent = 0u;
	}
}

static int32_t reply_fits(const SparkDraftServer *srv, uint64_t record_bytes)
{
	return record_bytes <= srv->reply_capacity &&
		srv->reply_bytes <= srv->reply_capacity - record_bytes;
}

static SparkStatus ensure_reply_space(SparkDraftServer *srv,
	uint64_t record_bytes)
{
	if (srv->reply_sent == srv->reply_bytes) {
		srv->reply_sent = 0u;
		srv->reply_bytes = 0u;
	}
	if (reply_fits(srv, record_bytes)) {
		return SPARK_STATUS_OK;
	}
	compact_reply(srv);
	if (reply_fits(srv, record_bytes)) {
		return SPARK_STATUS_OK;
	}

	if (srv->reply_bytes != 0u) {
		send_reply(srv);
		if (srv->socket_fd == DRAFT_SERVER_CLOSED) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		compact_reply(srv);
	}
	if (!reply_fits(srv, record_bytes)) {
		drop_client(srv);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus build_reply(SparkDraftServer *srv, const ReplyMeta *meta,
	const SparkDraftBridgeNode *nodes, const SparkDraftBridgeProposalInfo *info)
{
	const uint64_t record_bytes = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
		(uint64_t)meta->node_count * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
		SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
	const SparkStatus st = ensure_reply_space(srv, record_bytes);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	uint8_t *cur = srv->reply + srv->reply_bytes;
	memcpy(cur, DRAFT_SERVER_MAGIC, DRAFT_SERVER_MAGIC_BYTES);
	cur += DRAFT_SERVER_MAGIC_BYTES;
	write_dword_le(cur, meta->status);
	write_dword_le(cur + 4u, meta->node_count);
	write_qword_le(cur + 8u, meta->sequence_id);
	write_qword_le(cur + 16u, meta->generation);
	cur += 24u;
	for (uint32_t i = 0u; i < meta->node_count; ++i) {
		write_dword_le(cur, nodes[i].token_id);
		write_dword_le(cur + 4u, nodes[i].parent_index);
		write_dword_le(cur + 8u, nodes[i].depth);
		write_dword_le(cur + 12u, nodes[i].source_bit);
		memcpy(cur + 16u, &nodes[i].score, sizeof(float));
		cur += SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES;
	}
	for (uint32_t s = 0u; s < SPARK_DRAFT_BRIDGE_DRAFTER_STAGE_COUNT; ++s) {
		write_dword_le(cur + 4u * s, info != 0 ? info->drafter_us[s] : 0u);
	}
	cur += 4u * SPARK_DRAFT_BRIDGE_DRAFTER_STAGE_COUNT;
	write_dword_le(cur, info != 0 ? info->graft_us : 0u);
	write_dword_le(cur + 4u, info != 0 ? info->expansions : 0u);
	write_dword_le(cur + 8u, meta->elapsed_us);
	write_dword_le(cur + 12u, 0u);
	cur += 16u;
	srv->reply_bytes = (uint64_t)(cur - srv->reply);
	srv->reply_pending_counts += srv->reply_counts;
	if (srv->batch_cork != 0u && srv->rx_head < srv->rx_tail &&
		srv->close_after_send == 0u) {
		await_header(srv);
		return SPARK_STATUS_OK;
	}
	srv->phase = DRAFT_SERVER_PHASE_SEND;
	srv->deadline_ns = next_deadline(srv);
	return SPARK_STATUS_OK;
}

static void refuse_request(SparkDraftServer *srv, uint32_t close_after_send,
	const char *reason)
{
	fprintf(stderr, "sparkpipe_draft_server: port %" PRIu32
		" refused a request: %s\n", srv->port, reason);
	srv->stats.bad_requests++;
	srv->reply_counts = 0u;
	srv->close_after_send = close_after_send;
	const ReplyMeta meta = {
		SPARK_DRAFT_BRIDGE_SERVER_STATUS_BAD_REQUEST, 0u, 0u,
		read_qword_le(srv->header + 44u), read_qword_le(srv->header + 52u)
	};
	(void)build_reply(srv, &meta, 0, 0);
}

static int32_t header_limits_ok(const SparkDraftServer *srv,
	uint32_t committed, uint32_t tap_rows)
{
	if (committed == 0u || committed > srv->max_committed_tokens) {
		return 0;
	}
	if (tap_rows > srv->max_tap_rows) {
		return 0;
	}
	if (tap_rows == 0u) {
		return 1;
	}
	if (srv->tap_row_bytes == 0u) {
		return 0;
	}
	const uint64_t rem = srv->body_capacity - (uint64_t)committed * sizeof(uint32_t);
	return srv->tap_row_bytes <= rem / tap_rows;
}

static void handle_header(SparkDraftServer *srv)
{
	const uint32_t committed = read_dword_le(srv->header + 72u);
	const uint32_t tap_rows = read_dword_le(srv->header + 76u);
	if (memcmp(srv->header, DRAFT_SERVER_MAGIC, DRAFT_SERVER_MAGIC_BYTES) != 0) {
		fprintf(stderr, "sparkpipe_draft_server: port %" PRIu32
			" dropped a connection whose request does not start with DFT3\n",
			srv->port);
		drop_client(srv);
		return;
	}
	if (!header_limits_ok(srv, committed, tap_rows)) {
		refuse_request(srv, 1u,
			"its committed tokens or tap rows exceed the server's limits");
		return;
	}
	srv->body_expected = (uint64_t)committed * sizeof(uint32_t) +
		(uint64_t)tap_rows * srv->tap_row_bytes;
	srv->body_got = 0u;
	srv->phase = DRAFT_SERVER_PHASE_BODY;
}

static void decode_request(const SparkDraftServer *srv,
	SparkDraftServerRequest *parsed)
{
	const uint8_t *hdr = srv->header;
	memset(parsed, 0, sizeof(*parsed));
	parsed->speculator_mask = read_dword_le(hdr + 8u);
	parsed->sequence_id = read_qword_le(hdr + 44u);
	parsed->generation = read_qword_le(hdr + 52u);
	parsed->position = read_qword_le(hdr + 60u);
	parsed->anchor_token_id = read_dword_le(hdr + 68u);
	parsed->committed_token_count = read_dword_le(hdr + 72u);
	parsed->tap_row_count = read_dword_le(hdr + 76u);
	parsed->depth = read_dword_le(hdr + 80u);
	parsed->time_budget_ms = read_dword_le(hdr + 84u);
	parsed->max_depth = read_dword_le(hdr + 88u);
	parsed->node_capacity = read_dword_le(hdr + 92u);
	parsed->sampling.seed = read_qword_le(hdr + 96u);
	parsed->sampling.inverse_temperature = read_float_le(hdr + 104u);
	parsed->sampling.nucleus = read_float_le(hdr + 108u);
	parsed->sampling.top_k = read_dword_le(hdr + 112u);
	const uint8_t *body = srv->body_view != 0 ? srv->body_view : srv->body;
	parsed->committed_token_ids = (const uint32_t *)(const void *)body;
	parsed->tap_rows = parsed->tap_row_count != 0u
		? body + (uint64_t)parsed->committed_token_count * sizeof(uint32_t) : 0;
	parsed->received_ns = SparkMonotonicNs();
}

static int32_t request_bounds_ok(const SparkDraftServer *srv,
	const SparkDraftServerRequest *req)
{
	if (req->depth == 0u || req->depth > SPARK_DRAFT_BRIDGE_MAX_DEPTH) {
		return 0;
	}
	if (req->max_depth == 0u || req->max_depth > SPARK_DRAFT_BRIDGE_MAX_TREE_DEPTH) {
		return 0;
	}
	if (req->node_capacity == 0u || req->node_capacity > srv->max_nodes) {
		return 0;
	}
	return req->time_budget_ms <= SPARK_DRAFT_BRIDGE_MAX_TIME_BUDGET_MS;
}

static uint32_t handle_body(SparkDraftServer *srv,
	SparkDraftServerRequest *request)
{
	SparkDraftServerRequest parsed;
	char target[SPARK_DRAFT_BRIDGE_TARGET_MODEL_BYTES];
	decode_request(srv, &parsed);
	memcpy(target, srv->header + 12u, sizeof(target));
	if (read_dword_le(srv->header + 4u) != SPARK_DRAFT_BRIDGE_PROTOCOL_VERSION) {
		refuse_request(srv, 0u, "its protocol version is not 2");
		return 0u;
	}
	if (memcmp(target, srv->target_model, sizeof(target)) != 0) {
		refuse_request(srv, 0u, "it names another target model");
		return 0u;
	}
	if (parsed.speculator_mask == 0u ||
		(uint64_t)parsed.committed_token_count != parsed.position + 1u ||
		parsed.committed_token_ids[parsed.position] != parsed.anchor_token_id) {
		refuse_request(srv, 0u,
			"its anchor is not its last committed token, or it asks no source");
		return 0u;
	}
	if (!request_bounds_ok(srv, &parsed)) {
		refuse_request(srv, 0u,
			"its depth, tree depth, node capacity or time budget is out of range");
		return 0u;
	}
	if (SparkSamplingRuleValid(&parsed.sampling) == 0u) {
		refuse_request(srv, 0u, "its sampling rule is not valid");
		return 0u;
	}
	srv->session_auth = 1u;
	srv->request = parsed;
	srv->stats.requests++;
	srv->phase = DRAFT_SERVER_PHASE_ANSWER;
	srv->deadline_ns = 0u;
	*request = parsed;
	return 1u;
}

