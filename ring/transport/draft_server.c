#include "draft_server_internal.h"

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
	const uint64_t one_reply = SPARK_DRAFT_BRIDGE_RESPONSE_HEADER_BYTES +
		(uint64_t)config->max_nodes * SPARK_DRAFT_BRIDGE_NODE_RECORD_BYTES +
		SPARK_DRAFT_BRIDGE_RESPONSE_FOOTER_BYTES;
	srv->reply_capacity = (uint64_t)SPARK_DRAFT_BRIDGE_MAX_PIPELINE * one_reply;
	srv->body = (uint8_t *)malloc((size_t)srv->body_capacity);
	srv->rx_buffer = (uint8_t *)malloc(DRAFT_SERVER_RX_BUFFER_BYTES);
	srv->reply = (uint8_t *)malloc((size_t)srv->reply_capacity);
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
	SparkDraftServer *srv = ds_create_state();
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
	srv->probe_fd = DRAFT_SERVER_CLOSED;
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
	ds_close_probe(server);
	if (server->socket_fd != DRAFT_SERVER_CLOSED) {
		(void)close(server->socket_fd);
	}
	if (server->listen_fd != DRAFT_SERVER_CLOSED) {
		(void)close(server->listen_fd);
	}
	ds_destroy_state(server);
}

uint32_t SparkDraftServerPort(const SparkDraftServer *server)
{
	return server != 0 ? server->port : 0u;
}

static uint64_t ds_pick_deadline(const SparkDraftServer *srv)
{
	if (srv->probe_deadline_ns == 0u) {
		return srv->deadline_ns;
	}
	if (srv->deadline_ns == 0u || srv->probe_deadline_ns < srv->deadline_ns) {
		return srv->probe_deadline_ns;
	}
	return srv->deadline_ns;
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
	} else if (server->probe_fd != DRAFT_SERVER_CLOSED) {
		fds[count] = server->probe_fd;
		events[count++] = SPARK_DRAFT_BRIDGE_POLL_READ;
	} else if (server->listen_fd != DRAFT_SERVER_CLOSED &&
		(ds_idle_header(server) != 0 || server->phase == DRAFT_SERVER_PHASE_ANSWER)) {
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
		*deadline_ns = ds_pick_deadline(server);
	}
	return count;
}

uint32_t SparkDraftServerReplacementWaiting(SparkDraftServer *server)
{
	if (server == 0) {
		return 0u;
	}
	return (can_accept(server) != 0 || ds_probe_ready(server) != 0u) ? 1u : 0u;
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
	if (status != SPARK_STATUS_PENDING) {
		ds_close_probe(server);
		return status;
	}
	if (server->session_auth != 0u && ds_idle_header(server) != 0) {
		if (ds_step_probe(server) != 0u) {
			while (ds_step_phase(server, request_out, &status) != 0u) {
			}
		}
	} else if (!can_accept(server) && server->probe_fd == DRAFT_SERVER_CLOSED) {
		drop_stray_accept(server);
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
			server->request.sequence_id, server->request.generation,
			SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL, 0u, 0u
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
		server->request.sequence_id, server->request.generation,
		server_status, node_count,
		elapsed > UINT32_MAX ? UINT32_MAX : (uint32_t)elapsed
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
