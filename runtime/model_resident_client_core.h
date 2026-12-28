#ifndef MODEL_RESIDENT_CLIENT_CORE_H
#define MODEL_RESIDENT_CLIENT_CORE_H

#include "sparkpipe/spark_model_resident_client.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_error_site.h"
#include "model_resident_socket.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

typedef struct SparkModelResidentClientOutput {
	uint32_t message_bytes, sent_bytes;
} SparkModelResidentClientOutput;

typedef struct SparkModelResidentClientPending {
	uint32_t active, result_received, requires_decision, prepared, committed, continued;
	uint32_t decision_kind, decision_result_received, work_kind;
	uint32_t active_sequence_count, tokens_per_sequence;
	uint64_t message_id, decision_message_id, submission_id, request_id, sequence_id;
	uint64_t sequence_position, control_generation, transaction_id, dispatch_generation;
	uint64_t request_generation, step_generation;
	SparkModelDriverResidencyToken residency;
} SparkModelResidentClientPending;

typedef struct SmrcTcpSpec {
	const struct sockaddr *addr;
	int32_t family, socktype, protocol;
	socklen_t addr_len;
	uint32_t timeout_ms;
} SmrcTcpSpec;

struct SparkModelResidentClient {
	int32_t fd;
	uint32_t connected, rank_index, stage_index, reconnect_backoff_ms;
	uint64_t reconnect_not_before_ns, connected_since_ns;
	uint32_t queue_capacity, output_head, output_count, output_message_capacity;
	uint32_t input_capacity, input_bytes, pending_count, prepared_count;
	uint64_t client_generation, submission_id_floor, input_epoch, session_epoch;
	uint32_t max_sequence_positions, connect_timeout_ms;
	SparkModelServingRuntimeLimits runtime_limits;
	SparkModelResidentEndpoint endpoint;
	uint64_t next_message_id, last_submission_id, status_message_id, probe_message_id;
	uint32_t status_outstanding, probe_outstanding;
	SparkModelResidentStatusReport status_report;
	SparkModelResidentCacheProbeReport probe_report;
	uint64_t submitted_count, prepared_total, continued_total, admitted_count;
	uint64_t rejected_count, aborted_count, completed_count;
	const SparkModelServingAdapterDescriptor *adapter_descriptor;
	SparkModelResidentSubmitResultFunction submit_result_function;
	void *submit_result_context;
	SparkModelResidentDecisionResultFunction decision_result_function;
	void *decision_result_context;
	SparkModelServingCompletionFunction completion_function;
	void *completion_context;
	SparkModelResidentClientOutput *outputs;
	SparkModelResidentClientPending *pending;
	uint8_t *output_storage, *input;
	SparkModelServingCompletion *completion;
};

static SparkStatus smrc_set_nonblocking(int32_t fd)
{
	int32_t flags = fcntl(fd, F_GETFL, 0);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_poll_wait(int32_t fd, int16_t events, uint32_t timeout_ms)
{
	struct pollfd desc;
	int32_t rc;
	memset(&desc, 0, sizeof(desc));
	desc.fd = fd;
	desc.events = events;
	rc = poll(&desc, 1, (int32_t)timeout_ms);
	if (rc <= 0 || (desc.revents & events) == 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_write_full(
	int32_t fd, const void *msg, uint32_t bytes, uint32_t timeout_ms)
{
	uint64_t deadline = SparkMonotonicNs() + (uint64_t)timeout_ms * UINT64_C(1000000);
	SparkStatus st = SparkIoSendAllBefore(fd, msg, bytes, deadline);
	return st == SPARK_STATUS_BUSY ? SPARK_STATUS_IO_ERROR : st;
}

static SparkStatus smrc_read_full(
	int32_t fd, void *msg, uint32_t bytes, uint32_t timeout_ms)
{
	uint64_t deadline = SparkMonotonicNs() + (uint64_t)timeout_ms * UINT64_C(1000000);
	SparkStatus st = SparkIoRecvAllBefore(fd, msg, bytes, deadline);
	return st == SPARK_STATUS_BUSY ? SPARK_STATUS_IO_ERROR : st;
}

static SparkStatus smrc_validate_cfg(
	const SparkModelResidentClientConfiguration *cfg)
{
	SparkStatus st;
	if (cfg == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cfg->abi_version != SPARK_MODEL_RESIDENT_CLIENT_ABI_VERSION ||
		cfg->descriptor_bytes != SPARK_MODEL_RESIDENT_CLIENT_CONFIGURATION_BYTES) {
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	st = SparkModelServingAdapterValidateRuntimeLimits(
		cfg->adapter_descriptor, &cfg->runtime_limits);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = SparkModelResidentEndpointValidate(&cfg->endpoint);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (cfg->rank_index >= cfg->adapter_descriptor->stage_count ||
		cfg->stage_index >= cfg->adapter_descriptor->stage_count ||
		cfg->runtime_limits.max_inflight_submission_count >
			SPARK_MODEL_RESIDENT_CLIENT_MAX_QUEUE_CAPACITY) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (cfg->connect_timeout_ms == 0u || cfg->reserved0 != 0u ||
		cfg->completion_function == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return SPARK_STATUS_OK;
}

static void smrc_client_free(SparkModelResidentClient *client)
{
	if (client == 0) {
		return;
	}
	if (client->fd >= 0) {
		close(client->fd);
	}
	free(client->completion);
	free(client->input);
	free(client->output_storage);
	free(client->pending);
	free(client->outputs);
	free(client);
}

static SparkStatus smrc_client_alloc(
	const SparkModelResidentClientConfiguration *cfg,
	SparkModelResidentClient **client_out)
{
	SparkModelResidentClient *c;
	uint32_t in_bytes = 0u;
	uint32_t out_bytes = 0u;
	uint32_t tok_cap;
	SparkStatus st = SparkModelResidentIpcCalculateSubmitCapacity(
		&cfg->runtime_limits, &out_bytes);
	if (st == SPARK_STATUS_OK) {
		tok_cap = SparkModelServingAdapterCompletionTokenCapacity(cfg->adapter_descriptor);
		st = SparkModelResidentIpcCalculateCompletionBytes(
			tok_cap, SPARK_MODEL_SERVING_ADAPTER_MAX_EXTENSION_BYTES,
			SPARK_MODEL_SERVING_ADAPTER_MAX_LOGPROB_ENTRIES, &in_bytes);
	}
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	c = (SparkModelResidentClient *)calloc(1u, sizeof(*c));
	if (c == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	c->fd = -1;
	c->queue_capacity = cfg->runtime_limits.max_inflight_submission_count;
	c->output_message_capacity = out_bytes;
	c->input_capacity = in_bytes > SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES
		? in_bytes : SPARK_MODEL_RESIDENT_IPC_SUBMIT_RESULT_BYTES;
	if (c->input_capacity < SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES) {
		c->input_capacity = SPARK_MODEL_RESIDENT_IPC_STATUS_REPORT_BYTES;
	}
	c->outputs = (SparkModelResidentClientOutput *)calloc(
		c->queue_capacity, sizeof(c->outputs[0]));
	c->pending = (SparkModelResidentClientPending *)calloc(
		c->queue_capacity, sizeof(c->pending[0]));
	c->output_storage = (uint8_t *)calloc(c->queue_capacity, out_bytes);
	c->input = (uint8_t *)malloc(c->input_capacity);
	c->completion = (SparkModelServingCompletion *)calloc(1u, sizeof(*c->completion));
	if (c->outputs == 0 || c->pending == 0) {
		smrc_client_free(c);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	if (c->output_storage == 0 || c->input == 0 || c->completion == 0) {
		smrc_client_free(c);
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	*client_out = c;
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_prep_socket(int32_t fd)
{
	SparkStatus st = SparkModelResidentConfigureSocket(fd);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	return smrc_set_nonblocking(fd);
}

static SparkStatus smrc_finish_connect(
	int32_t fd, const struct sockaddr *addr, socklen_t addr_len, uint32_t timeout_ms)
{
	int32_t err = 0;
	socklen_t err_len = sizeof(err);
	SparkStatus st;
	if (connect(fd, addr, addr_len) == 0) {
		return SPARK_STATUS_OK;
	}
	if (errno != EINPROGRESS) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	st = smrc_poll_wait(fd, POLLOUT, timeout_ms);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &err_len) != 0 || err != 0) {
		fprintf(stderr, "client_connect_fail errno=%d\n", err);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_open_unix(
	SparkModelResidentClient *c,
	const SparkModelResidentEndpoint *ep,
	uint32_t timeout_ms)
{
	struct sockaddr_un addr;
	size_t path_len = strlen(ep->unix_socket_path);
	SparkStatus st;
	if (path_len >= sizeof(addr.sun_path)) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	c->fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (c->fd < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	st = smrc_prep_socket(c->fd);
	if (st == SPARK_STATUS_OK) {
		memset(&addr, 0, sizeof(addr));
		addr.sun_family = AF_UNIX;
		memcpy(addr.sun_path, ep->unix_socket_path, path_len + 1u);
		st = smrc_finish_connect(
			c->fd, (const struct sockaddr *)&addr, sizeof(addr), timeout_ms);
	}
	if (st != SPARK_STATUS_OK) {
		close(c->fd);
		c->fd = -1;
	}
	SPARK_RETURN(st);
}

static SparkStatus smrc_tcp_connect(
	SparkModelResidentClient *c, const SmrcTcpSpec *spec)
{
	SparkStatus st;
	c->fd = socket(spec->family, spec->socktype, spec->protocol);
	if (c->fd < 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	st = SparkModelResidentConfigureTcp(c->fd);
	if (st == SPARK_STATUS_OK) {
		st = smrc_prep_socket(c->fd);
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_finish_connect(c->fd, spec->addr, spec->addr_len, spec->timeout_ms);
	}
	if (st != SPARK_STATUS_OK) {
		close(c->fd);
		c->fd = -1;
	}
	SPARK_RETURN(st);
}

static SparkStatus smrc_resolve_tcp(
	const SparkModelResidentEndpoint *ep, struct addrinfo **out)
{
	struct addrinfo hints;
	struct addrinfo *list = 0;
	char service[16];
	uint32_t attempt;
	if (snprintf(service, sizeof(service), "%u", (uint32_t)ep->tcp_port) < 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_INET;
	hints.ai_socktype = SOCK_STREAM;
	hints.ai_protocol = IPPROTO_TCP;
	hints.ai_flags = AI_NUMERICSERV;
	for (attempt = 0u; attempt < 4u; ++attempt) {
		if (getaddrinfo(ep->tcp_host, service, &hints, &list) == 0 && list != 0) {
			*out = list;
			return SPARK_STATUS_OK;
		}
		list = 0;
		usleep(25000u);
	}
	SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
}

static SparkStatus smrc_open_tcp(
	SparkModelResidentClient *c,
	const SparkModelResidentEndpoint *ep,
	uint32_t timeout_ms)
{
	struct sockaddr_in num;
	struct addrinfo *list = 0;
	struct addrinfo *it;
	SmrcTcpSpec spec;
	SparkStatus st;
	memset(&num, 0, sizeof(num));
	num.sin_family = AF_INET;
	num.sin_port = htons(ep->tcp_port);
	if (inet_pton(AF_INET, ep->tcp_host, &num.sin_addr) == 1) {
		spec = (SmrcTcpSpec){
			(const struct sockaddr *)&num, AF_INET, SOCK_STREAM, IPPROTO_TCP,
			(socklen_t)sizeof(num), timeout_ms
		};
		return smrc_tcp_connect(c, &spec);
	}
	st = smrc_resolve_tcp(ep, &list);
	if (st != SPARK_STATUS_OK) {
		SPARK_RETURN(st);
	}
	st = SPARK_STATUS_IO_ERROR;
	for (it = list; it != 0 && st != SPARK_STATUS_OK; it = it->ai_next) {
		spec = (SmrcTcpSpec){
			it->ai_addr, it->ai_family, it->ai_socktype, it->ai_protocol,
			(socklen_t)it->ai_addrlen, timeout_ms
		};
		st = smrc_tcp_connect(c, &spec);
	}
	freeaddrinfo(list);
	SPARK_RETURN(st);
}

static SparkStatus smrc_open_endpoint(
	SparkModelResidentClient *c,
	const SparkModelResidentEndpoint *ep,
	uint32_t timeout_ms)
{
	if (ep->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX) {
		return smrc_open_unix(c, ep, timeout_ms);
	}
	if (ep->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP) {
		return smrc_open_tcp(c, ep, timeout_ms);
	}
	SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static SparkStatus smrc_resolve_epoch(
	SparkModelResidentClient *c,
	const SparkModelResidentClientConfiguration *cfg)
{
	uint64_t now_ns;
	if (c->session_epoch != 0u) {
		return SPARK_STATUS_OK;
	}
	if (cfg != 0 && cfg->session_epoch != 0u) {
		c->session_epoch = cfg->session_epoch;
		return SPARK_STATUS_OK;
	}
	now_ns = SparkMonotonicNs();
	if (now_ns == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	c->session_epoch = now_ns ^ ((uint64_t)(c->rank_index + 1u) << 48);
	if (c->session_epoch == 0u) {
		c->session_epoch = 1u;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus smrc_handshake(
	SparkModelResidentClient *c,
	const SparkModelResidentClientConfiguration *cfg)
{
	SparkModelResidentIpcHello hello;
	SparkModelResidentIpcHelloAck ack;
	uint32_t tmo = cfg->connect_timeout_ms;
	SparkStatus st = smrc_resolve_epoch(c, cfg);
	if (st == SPARK_STATUS_OK) {
		st = SparkModelResidentIpcInitializeHello(
			&hello, 1u, cfg->rank_index, cfg->stage_index,
			c->session_epoch, cfg->adapter_descriptor);
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_write_full(c->fd, &hello, sizeof(hello), tmo);
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_read_full(c->fd, &ack.header, sizeof(ack.header), tmo);
	}
	if (st == SPARK_STATUS_OK && ack.header.message_bytes != sizeof(ack)) {
		st = SPARK_STATUS_SCHEMA_ERROR;
	}
	if (st == SPARK_STATUS_OK) {
		st = smrc_read_full(
			c->fd, (uint8_t *)&ack + sizeof(ack.header),
			sizeof(ack) - sizeof(ack.header), tmo);
	}
	if (st == SPARK_STATUS_OK) {
		st = SparkModelResidentIpcValidateHelloAck(
			&ack, sizeof(ack), 1u, cfg->rank_index, cfg->stage_index,
			c->session_epoch, cfg->adapter_descriptor, &cfg->runtime_limits);
	}
	if (st == SPARK_STATUS_OK && ack.status != SPARK_STATUS_OK) {
		st = (SparkStatus)ack.status;
	}
	if (st == SPARK_STATUS_OK) {
		c->client_generation = ack.client_generation;
		c->max_sequence_positions = ack.max_sequence_positions;
		c->submission_id_floor = ack.submission_id_floor;
	}
	SPARK_RETURN(st);
}

static void smrc_bump_backoff(SparkModelResidentClient *c, uint64_t now_ns)
{
	if (now_ns == 0u) {
		return;
	}
	if (c->reconnect_backoff_ms == 0u) {
		c->reconnect_backoff_ms = 100u;
	} else if (c->reconnect_backoff_ms < 5000u) {
		c->reconnect_backoff_ms *= 2u;
	}
	c->reconnect_not_before_ns =
		now_ns + (uint64_t)c->reconnect_backoff_ms * UINT64_C(1000000);
}

static void smrc_note_connected(SparkModelResidentClient *c)
{
	uint64_t up_ns = SparkMonotonicNs();
	c->connected = 1u;
	c->connected_since_ns = up_ns;
	if (up_ns != 0u && c->reconnect_backoff_ms != 0u &&
		(up_ns - c->reconnect_not_before_ns) < UINT64_C(20000000000)) {
		if (c->reconnect_backoff_ms < 5000u) {
			c->reconnect_backoff_ms *= 2u;
		}
		c->reconnect_not_before_ns =
			up_ns + (uint64_t)c->reconnect_backoff_ms * UINT64_C(1000000);
		fprintf(stderr, "client_churn_guard rank=%u backoff_ms=%u\n",
			(uint32_t)c->rank_index, (uint32_t)c->reconnect_backoff_ms);
	} else {
		c->reconnect_not_before_ns = 0u;
		c->reconnect_backoff_ms = 0u;
	}
	c->next_message_id = 2u;
	c->input_bytes = 0u;
	c->input_epoch++;
}

static SparkStatus smrc_ensure_connected(SparkModelResidentClient *c)
{
	SparkModelResidentClientConfiguration cfg;
	SparkStatus st;
	uint64_t now_ns;
	if (c == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (c->connected != 0u) {
		return SPARK_STATUS_OK;
	}
	now_ns = SparkMonotonicNs();
	if (now_ns != 0u && c->reconnect_not_before_ns != 0u &&
		now_ns < c->reconnect_not_before_ns) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	st = smrc_open_endpoint(c, &c->endpoint, c->connect_timeout_ms);
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr, "client_reconnect_fail rank=%u status=%u\n",
			(uint32_t)c->rank_index, (uint32_t)st);
		smrc_bump_backoff(c, now_ns);
		SPARK_RETURN(st);
	}
	memset(&cfg, 0, sizeof(cfg));
	cfg.endpoint = c->endpoint;
	cfg.connect_timeout_ms = c->connect_timeout_ms;
	cfg.rank_index = c->rank_index;
	cfg.stage_index = c->stage_index;
	cfg.adapter_descriptor = c->adapter_descriptor;
	cfg.runtime_limits = c->runtime_limits;
	st = smrc_handshake(c, &cfg);
	if (st != SPARK_STATUS_OK) {
		if (c->fd >= 0) {
			close(c->fd);
			c->fd = -1;
		}
		smrc_bump_backoff(c, now_ns);
		SPARK_RETURN(st);
	}
	smrc_note_connected(c);
	return SPARK_STATUS_OK;
}

#endif
