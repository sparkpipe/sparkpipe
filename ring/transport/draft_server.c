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
	uint32_t phase;
	uint32_t close_after_send;
	uint64_t deadline_ns;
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

static SparkDraftServer *server_alloc(void)
{
	return (SparkDraftServer *)calloc(1u, sizeof(SparkDraftServer));
}

static uint8_t *buf_alloc(size_t bytes)
{
	return (uint8_t *)malloc(bytes);
}

static uint8_t *reply_alloc_grow(uint8_t *ptr, size_t bytes)
{
	return (uint8_t *)realloc(ptr, bytes);
}

static void server_free(SparkDraftServer *srv)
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

static void drop_client(SparkDraftServer *srv)
{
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

static int32_t can_accept(const SparkDraftServer *srv)
{
	if (srv->socket_fd == DRAFT_SERVER_CLOSED) {
		return 1;
	}
	if (srv->phase == DRAFT_SERVER_PHASE_HEADER && srv->header_got == 0u) {
		if (srv->reply_sent == srv->reply_bytes && srv->rx_head == srv->rx_tail) {
			return 1;
		}
	}
	uint8_t b = 0u;
	const ssize_t n = recv(srv->socket_fd, &b, 1u, MSG_PEEK);
	if (n == 0) {
		return 1;
	}
	return n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

static void accept_client(SparkDraftServer *srv)
{
	int32_t enabled = 1;
	int32_t buf_bytes = DRAFT_SERVER_SOCKBUF_BYTES;
	const int32_t fd = accept(srv->listen_fd, 0, 0);
	if (fd < 0) {
		return;
	}
	if (set_nonblocking(fd) != SPARK_STATUS_OK ||
		setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled,
			(socklen_t)sizeof(enabled)) != 0) {
		(void)close(fd);
		return;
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
	drop_client(srv);
	srv->socket_fd = fd;
	srv->stats.connections++;
	await_header(srv);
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
	const uint64_t needed = srv->reply_bytes + record_bytes;
	uint8_t *grown = needed >= srv->reply_bytes
		? reply_alloc_grow(srv->reply, (size_t)needed) : 0;
	if (grown != 0) {
		srv->reply = grown;
		srv->reply_capacity = needed;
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
	srv->request = parsed;
	srv->stats.requests++;
	srv->phase = DRAFT_SERVER_PHASE_ANSWER;
	srv->deadline_ns = 0u;
	*request = parsed;
	return 1u;
}

static void drain_rx_buf(SparkDraftServer *srv, uint8_t *dst, uint64_t want,
	uint64_t *got)
{
	const uint64_t need = want - *got;
	const uint64_t avail = srv->rx_tail - srv->rx_head;
	const uint64_t take = avail < need ? avail : need;
	if (srv->deadline_ns == 0u) {
		srv->deadline_ns = next_deadline(srv);
	}
	memcpy(dst + *got, srv->rx_buffer + srv->rx_head, (size_t)take);
	*got += take;
	srv->rx_head += take;
	if (srv->rx_head == srv->rx_tail) {
		srv->rx_head = 0u;
		srv->rx_tail = 0u;
	}
}

static int32_t ds_recv_chunk(SparkDraftServer *srv, uint8_t *dst,
	uint64_t want, uint64_t *got, uint32_t *received_any)
{
	srv->rx_head = 0u;
	srv->rx_tail = 0u;
	const uint64_t need = want - *got;
	const int32_t direct = need >= DRAFT_SERVER_RX_BUFFER_BYTES || srv->rx_buffer == 0;
	const ssize_t part = direct
		? recv(srv->socket_fd, dst + *got, (size_t)need, 0)
		: recv(srv->socket_fd, srv->rx_buffer, DRAFT_SERVER_RX_BUFFER_BYTES, 0);
	if (part > 0) {
		*received_any = 1u;
		if (srv->deadline_ns == 0u) {
			srv->deadline_ns = next_deadline(srv);
		}
		if (direct) {
			*got += (uint64_t)part;
		} else {
			srv->rx_tail = (uint64_t)part;
		}
		return 1;
	}
	if (part < 0 && errno == EINTR) {
		return 1;
	}
	if (part < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
		return 0;
	}
	drop_client(srv);
	return -1;
}

static uint32_t receive_bytes(SparkDraftServer *srv, uint8_t *dst,
	uint64_t want, uint64_t *got)
{
	uint32_t received_any = 0u;
	while (*got < want) {
		if (srv->rx_tail != srv->rx_head) {
			drain_rx_buf(srv, dst, want, got);
			continue;
		}
		const int32_t rc = ds_recv_chunk(srv, dst, want, got, &received_any);
		if (rc <= 0) {
			if (rc == 0 && received_any != 0u) {
				set_quickack(srv->socket_fd);
			}
			return 0u;
		}
	}
	if (received_any != 0u) {
		set_quickack(srv->socket_fd);
	}
	return 1u;
}

static void send_reply(SparkDraftServer *srv)
{
	while (srv->reply_sent < srv->reply_bytes) {
		const ssize_t put = SparkIoSend(srv->socket_fd,
			srv->reply + srv->reply_sent,
			(size_t)(srv->reply_bytes - srv->reply_sent));
		if (put > 0) {
			srv->reply_sent += (uint64_t)put;
			continue;
		}
		if (put < 0 && errno == EINTR) {
			continue;
		}
		if (put < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			srv->phase = DRAFT_SERVER_PHASE_SEND;
			if (srv->deadline_ns == 0u) {
				srv->deadline_ns = next_deadline(srv);
			}
			return;
		}
		drop_client(srv);
		return;
	}
	srv->reply_bytes = 0u;
	srv->reply_sent = 0u;
	srv->stats.answered += srv->reply_pending_counts;
	srv->reply_pending_counts = 0u;
	if (srv->close_after_send != 0u) {
		srv->close_after_send = 0u;
		srv->phase = DRAFT_SERVER_PHASE_HEADER;
		srv->header_got = 0u;
		drop_client(srv);
		return;
	}
	if (srv->phase == DRAFT_SERVER_PHASE_SEND) {
		await_header(srv);
	}
}

static int32_t config_valid(const SparkDraftServerConfig *cfg)
{
	if (cfg == 0 || cfg->abi_version != SPARK_DRAFT_SERVER_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_DRAFT_SERVER_CONFIG_BYTES) {
		return 0;
	}
	if (cfg->host == 0 || cfg->port > SPARK_DRAFT_BRIDGE_MAX_PORT ||
		cfg->target_model[0] == '\0') {
		return 0;
	}
	if (cfg->max_committed_tokens == 0u || cfg->max_nodes == 0u ||
		cfg->max_nodes > SPARK_DRAFT_BRIDGE_MAX_TREE_NODES ||
		cfg->io_timeout_ms == 0u) {
		return 0;
	}
	const uint64_t tok_bytes = (uint64_t)cfg->max_committed_tokens * sizeof(uint32_t);
	if (tok_bytes > SIZE_MAX ||
		memchr(cfg->target_model, '\0', sizeof(cfg->target_model)) == 0) {
		return 0;
	}
	if (cfg->max_tap_rows != 0u) {
		if (cfg->tap_row_bytes == 0u ||
			cfg->tap_row_bytes > (SIZE_MAX - tok_bytes) / cfg->max_tap_rows) {
			return 0;
		}
	}
	return 1;
}

static SparkStatus bind_listener(SparkDraftServer *srv,
	const SparkDraftServerConfig *cfg, const struct addrinfo *addr)
{
	int32_t enabled = 1;
	struct sockaddr_storage bound;
	socklen_t bound_bytes = (socklen_t)sizeof(bound);
	srv->listen_fd = socket(addr->ai_family, addr->ai_socktype, addr->ai_protocol);
	if (srv->listen_fd < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (setsockopt(srv->listen_fd, SOL_SOCKET, SO_REUSEADDR, &enabled,
			(socklen_t)sizeof(enabled)) != 0 ||
		bind(srv->listen_fd, addr->ai_addr, addr->ai_addrlen) != 0 ||
		listen(srv->listen_fd, 4) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (set_nonblocking(srv->listen_fd) != SPARK_STATUS_OK ||
		getsockname(srv->listen_fd, (struct sockaddr *)&bound, &bound_bytes) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	srv->port = bound.ss_family == AF_INET6
		? ntohs(((const struct sockaddr_in6 *)(const void *)&bound)->sin6_port)
		: ntohs(((const struct sockaddr_in *)(const void *)&bound)->sin_port);
	(void)cfg;
	return SPARK_STATUS_OK;
}

static int32_t ds_init_buffers(SparkDraftServer *srv, const SparkDraftServerConfig *config)
{
	srv->body_capacity = (uint64_t)config->max_committed_tokens * sizeof(uint32_t) +
		(uint64_t)config->max_tap_rows * config->tap_row_bytes;
	srv->reply_capacity = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
		(uint64_t)config->max_nodes * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
		SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
	srv->body = buf_alloc((size_t)srv->body_capacity);
	srv->rx_buffer = buf_alloc(DRAFT_SERVER_RX_BUFFER_BYTES);
	srv->reply = buf_alloc((size_t)srv->reply_capacity);
	return srv->body != 0 && srv->rx_buffer != 0 && srv->reply != 0;
}

static SparkStatus ds_open_listener(SparkDraftServer *srv, const SparkDraftServerConfig *config)
{
	struct addrinfo hints;
	struct addrinfo *addresses = 0;
	char port_text[8];
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
	(void)snprintf(port_text, sizeof(port_text), "%" PRIu32, config->port);
	if (getaddrinfo(config->host, port_text, &hints, &addresses) != 0 || addresses == 0) {
		if (addresses != 0) {
			freeaddrinfo(addresses);
		}
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkStatus st = bind_listener(srv, config, addresses);
	freeaddrinfo(addresses);
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_draft_server: cannot listen on %s:%" PRIu32
			": %s\n", config->host, config->port, strerror(errno));
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDraftServerCreate(const SparkDraftServerConfig *config,
	SparkDraftServer **server_out)
{
	if (server_out != 0) {
		*server_out = 0;
	}
	if (server_out == 0 || !config_valid(config)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	SparkDraftServer *srv = server_alloc();
	if (srv == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	memcpy(srv->target_model, config->target_model, sizeof(srv->target_model));
	srv->tap_row_bytes = config->tap_row_bytes;
	srv->max_committed_tokens = config->max_committed_tokens;
	srv->max_tap_rows = config->max_tap_rows;
	srv->max_nodes = config->max_nodes;
	srv->io_timeout_ms = config->io_timeout_ms;
	srv->listen_fd = DRAFT_SERVER_CLOSED;
	srv->socket_fd = DRAFT_SERVER_CLOSED;
	if (!ds_init_buffers(srv, config)) {
		SparkDraftServerDestroy(srv);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const SparkStatus st = ds_open_listener(srv, config);
	if (st != SPARK_STATUS_OK) {
		SparkDraftServerDestroy(srv);
		return st;
	}
	*server_out = srv;
	return SPARK_STATUS_OK;
}

void SparkDraftServerDestroy(SparkDraftServer *server)
{
	if (server == 0) {
		return;
	}
	if (server->socket_fd != DRAFT_SERVER_CLOSED) {
		(void)close(server->socket_fd);
	}
	if (server->listen_fd != DRAFT_SERVER_CLOSED) {
		(void)close(server->listen_fd);
	}
	server_free(server);
}

uint32_t SparkDraftServerPort(const SparkDraftServer *server)
{
	return server != 0 ? server->port : 0u;
}

uint32_t SparkDraftServerPollFds(const SparkDraftServer *server, int32_t *fds,
	uint32_t *events, uint64_t *deadline_ns)
{
	uint32_t count = 0u;
	if (server == 0 || fds == 0 || events == 0) {
		return 0u;
	}
	if (can_accept(server)) {
		fds[count] = server->listen_fd;
		events[count++] = SPARK_DRAFT_BRIDGE_POLL_READ;
	}
	if (server->socket_fd != DRAFT_SERVER_CLOSED &&
		server->phase != DRAFT_SERVER_PHASE_ANSWER) {
		fds[count] = server->socket_fd;
		events[count++] = server->phase == DRAFT_SERVER_PHASE_SEND
			? SPARK_DRAFT_BRIDGE_POLL_WRITE : SPARK_DRAFT_BRIDGE_POLL_READ;
	}
	if (deadline_ns != 0) {
		*deadline_ns = server->deadline_ns;
	}
	return count;
}

static void ds_flush_reply(SparkDraftServer *srv)
{
	if (srv->socket_fd != DRAFT_SERVER_CLOSED && srv->reply_sent < srv->reply_bytes) {
		send_reply(srv);
	}
}

static uint32_t ds_check_timeout(SparkDraftServer *srv)
{
	if (srv->deadline_ns == 0u || SparkMonotonicNs() <= srv->deadline_ns) {
		return 0u;
	}
	fprintf(stderr, "sparkpipe_draft_server: port %" PRIu32
		" dropped a connection that stalled for %" PRIu32 " ms inside an exchange\n",
		srv->port, srv->io_timeout_ms);
	drop_client(srv);
	return 1u;
}

static uint32_t ds_zero_copy_body(SparkDraftServer *srv)
{
	const uintptr_t align_mask = (uintptr_t)(sizeof(uint32_t) - 1u);
	if (srv->body_got != 0u || srv->rx_buffer == 0) {
		return 0u;
	}
	if (srv->rx_tail - srv->rx_head < srv->body_expected) {
		return 0u;
	}
	if ((((uintptr_t)(srv->rx_buffer + srv->rx_head)) & align_mask) != 0u) {
		return 0u;
	}
	srv->body_view = srv->rx_buffer + srv->rx_head;
	srv->rx_head += srv->body_expected;
	srv->body_got = srv->body_expected;
	return 1u;
}

static uint32_t ds_step_header(SparkDraftServer *srv, SparkStatus *status_out)
{
	if (receive_bytes(srv, srv->header, sizeof(srv->header),
		&srv->header_got) == 0u) {
		ds_flush_reply(srv);
		*status_out = SPARK_STATUS_PENDING;
		return 0u;
	}
	handle_header(srv);
	return 1u;
}

static uint32_t ds_step_body(SparkDraftServer *srv,
	SparkDraftServerRequest *request_out, SparkStatus *status_out)
{
	if (ds_zero_copy_body(srv) == 0u) {
		if (receive_bytes(srv, srv->body, srv->body_expected,
			&srv->body_got) == 0u) {
			ds_flush_reply(srv);
			*status_out = SPARK_STATUS_PENDING;
			return 0u;
		}
		srv->body_view = srv->body;
	}
	if (handle_body(srv, request_out) != 0u) {
		*status_out = SPARK_STATUS_OK;
		return 0u;
	}
	return 1u;
}

static uint32_t ds_step_phase(SparkDraftServer *srv,
	SparkDraftServerRequest *request_out, SparkStatus *status_out)
{
	const uint32_t phase = srv->phase;
	if (srv->socket_fd == DRAFT_SERVER_CLOSED || phase == DRAFT_SERVER_PHASE_ANSWER) {
		*status_out = SPARK_STATUS_PENDING;
		return 0u;
	}
	if (ds_check_timeout(srv) != 0u) {
		*status_out = SPARK_STATUS_PENDING;
		return 0u;
	}
	if (phase == DRAFT_SERVER_PHASE_HEADER) {
		return ds_step_header(srv, status_out);
	}
	if (phase == DRAFT_SERVER_PHASE_BODY) {
		return ds_step_body(srv, request_out, status_out);
	}
	if (phase == DRAFT_SERVER_PHASE_SEND) {
		send_reply(srv);
		if (srv->phase == DRAFT_SERVER_PHASE_SEND) {
			*status_out = SPARK_STATUS_PENDING;
			return 0u;
		}
	}
	return 1u;
}

SparkStatus SparkDraftServerAdvance(SparkDraftServer *server,
	SparkDraftServerRequest *request_out)
{
	SparkStatus status = SPARK_STATUS_PENDING;
	if (server == 0 || request_out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (can_accept(server)) {
		accept_client(server);
	}
	while (ds_step_phase(server, request_out, &status) != 0u) {
	}
	return status;
}

void SparkDraftServerBeginBatch(SparkDraftServer *server)
{
	if (server != 0) {
		server->batch_cork = 1u;
	}
}

void SparkDraftServerFlushBatch(SparkDraftServer *server)
{
	if (server == 0) {
		return;
	}
	server->batch_cork = 0u;
	if (server->socket_fd != DRAFT_SERVER_CLOSED &&
		server->reply_sent < server->reply_bytes) {
		send_reply(server);
	}
}

SparkStatus SparkDraftServerAnswer(SparkDraftServer *server,
	uint32_t server_status, const SparkDraftBridgeNode *nodes,
	uint32_t node_count, const SparkDraftBridgeProposalInfo *info)
{
	if (server == 0 || (node_count != 0u && nodes == 0)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (server->phase != DRAFT_SERVER_PHASE_ANSWER) {
		SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	}
	if (node_count > server->request.node_capacity ||
		(server_status != SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK && node_count != 0u)) {
		fprintf(stderr, "sparkpipe_draft_server: port %" PRIu32
			": a drafter answered %" PRIu32 " nodes with status %" PRIu32
			" for a request of capacity %" PRIu32 "; sent INTERNAL\n",
			server->port, node_count, server_status, server->request.node_capacity);
		server->reply_counts = 0u;
		const ReplyMeta err_meta = {
			SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL, 0u, 0u,
			server->request.sequence_id, server->request.generation
		};
		(void)build_reply(server, &err_meta, 0, 0);
		if (server->phase == DRAFT_SERVER_PHASE_SEND) {
			send_reply(server);
		}
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t elapsed = (SparkMonotonicNs() - server->request.received_ns) / 1000u;
	server->reply_counts = 1u;
	const ReplyMeta meta = {
		server_status, node_count,
		elapsed > UINT32_MAX ? UINT32_MAX : (uint32_t)elapsed,
		server->request.sequence_id, server->request.generation
	};
	const SparkStatus st = build_reply(server, &meta, nodes, info);
	if (st != SPARK_STATUS_OK) {
		return st;
	}
	if (server->phase == DRAFT_SERVER_PHASE_SEND) {
		send_reply(server);
	}
	return SPARK_STATUS_OK;
}

void SparkDraftServerGetStats(const SparkDraftServer *server,
	SparkDraftServerStats *stats_out)
{
	if (stats_out == 0) {
		return;
	}
	memset(stats_out, 0, sizeof(*stats_out));
	if (server != 0) {
		*stats_out = server->stats;
	}
}
