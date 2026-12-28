#include "inference/runner/device_collective_auth.h"

#define TCP_COLLECTIVE_MAGIC UINT32_C(0x4c4f4354)
#define TCP_COLLECTIVE_CONNECT_SECONDS 600
#define TCP_COLLECTIVE_POOL_SLOTS 64u

typedef struct TcpMessage {
	uint64_t round;
	uint64_t bytes;
	uint32_t magic;
	uint16_t rank;
	uint16_t flags;
} TcpMessage;

typedef struct TcpPeer {
	uint64_t sent;
	uint64_t received;
	TcpMessage header_out;
	TcpMessage header_in;
	int32_t fd;
} TcpPeer;

typedef struct TcpCollective {
	_Atomic uint32_t in_use;
	uint32_t degree;
	uint32_t rank;
	uint32_t failed;
	uint64_t round;
	int32_t peer_fds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	TcpPeer peers[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	SparkDeviceBuffer out;
	SparkDeviceBuffer in;
} TcpCollective;

static TcpCollective g_tcp_pool[TCP_COLLECTIVE_POOL_SLOTS];

static TcpCollective *tcp_claim_slot(void)
{
	for (uint32_t idx = 0u; idx < TCP_COLLECTIVE_POOL_SLOTS; idx++) {
		uint32_t expected = 0u;
		if (atomic_compare_exchange_strong(&g_tcp_pool[idx].in_use, &expected, 1u)) {
			TcpCollective *slot = &g_tcp_pool[idx];
			slot->degree = 0u;
			slot->rank = 0u;
			slot->failed = 0u;
			slot->round = 0u;
			memset(slot->peers, 0, sizeof(slot->peers));
			memset(&slot->out, 0, sizeof(slot->out));
			memset(&slot->in, 0, sizeof(slot->in));
			for (uint32_t peer = 0u; peer < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; peer++) {
				slot->peer_fds[peer] = -1;
				slot->peers[peer].fd = -1;
			}
			return slot;
		}
	}
	return 0;
}

static void tcp_release_slot(TcpCollective *tcp)
{
	atomic_store(&tcp->in_use, 0u);
}

static SparkStatus tcp_refuse(TcpCollective *tcp, const char *what)
{
	fprintf(stderr, "device_collective_tcp: rank %u: %s (%s)\n", tcp->rank, what, strerror(errno));
	tcp->failed = 1u;
	return SPARK_STATUS_IO_ERROR;
}

static int32_t tcp_tune(int32_t fd)
{
	const int32_t one = 1, buffer = 8 << 20;
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buffer, (socklen_t)sizeof(buffer));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buffer, (socklen_t)sizeof(buffer));
	return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, (socklen_t)sizeof(one));
}

static int32_t tcp_try_addr_list(const struct addrinfo *found)
{
	for (const struct addrinfo *entry = found; entry != 0; entry = entry->ai_next) {
		int32_t fd = socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
		if (fd >= 0 && connect(fd, entry->ai_addr, entry->ai_addrlen) == 0) {
			return fd;
		}
		if (fd >= 0) {
			(void)close(fd);
		}
	}
	return -1;
}

static int32_t tcp_connect_peer(const char *host, uint16_t port, const DcAuthSpec *auth, uint32_t peer)
{
	struct addrinfo hints;
	char service[16];
	const time_t deadline = time(0) + TCP_COLLECTIVE_CONNECT_SECONDS;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	snprintf(service, sizeof(service), "%u", (uint32_t)port);
	while (time(0) < deadline) {
		struct addrinfo *found = 0;
		int32_t fd = -1;
		if (getaddrinfo(host, service, &hints, &found) == 0 && found != 0) {
			fd = tcp_try_addr_list(found);
			freeaddrinfo(found);
		}
		if (fd >= 0) {
			if (tcp_tune(fd) == 0 && dc_auth_dial(fd, auth, peer) == 0) {
				return fd;
			}
			(void)close(fd);
		}
		usleep(50000);
	}
	return -1;
}

static SparkStatus tcp_accept_higher(TcpCollective *tcp, int32_t listener, const DcAuthSpec *auth)
{
	uint32_t needed = tcp->degree - (tcp->rank + 1u);
	const time_t deadline = time(0) + TCP_COLLECTIVE_CONNECT_SECONDS;
	while (needed != 0u) {
		struct pollfd pfd = {.fd = listener, .events = POLLIN, .revents = 0};
		struct sockaddr_storage peer_addr;
		socklen_t peer_len = (socklen_t)sizeof(peer_addr);
		uint32_t crank = 0u;
		int32_t ready = poll(&pfd, 1u, 1000);
		if (ready < 0 && errno == EINTR) {
			continue;
		}
		if (ready < 0 || time(0) >= deadline) {
			return tcp_refuse(tcp, "timed out waiting for authenticated higher ranks");
		}
		if (ready == 0) {
			continue;
		}
		memset(&peer_addr, 0, sizeof(peer_addr));
		int32_t fd = accept(listener, (struct sockaddr *)&peer_addr, &peer_len);
		if (fd < 0) {
			continue;
		}
		if (tcp_tune(fd) != 0 || dc_auth_accept(fd, &peer_addr, auth, tcp->peer_fds, &crank) != 0) {
			(void)close(fd);
			continue;
		}
		tcp->peer_fds[crank] = fd;
		tcp->peers[crank].fd = fd;
		needed--;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tcp_staging(
	TcpCollective *tcp, SparkDeviceBuffer *buffer, uint64_t bytes, const char *owner)
{
	SparkStatus status = SPARK_STATUS_OK;
	if (buffer->handle != 0u && buffer->bytes >= bytes) {
		return SPARK_STATUS_OK;
	}
	if (buffer->handle != 0u) {
		status = SparkDeviceFree(buffer);
	}
	if (status == SPARK_STATUS_OK) {
		uint64_t aligned = (bytes + UINT64_C(0xfffff)) & ~UINT64_C(0xfffff);
		status = SparkDeviceAllocate(buffer, SPARK_DEVICE_SPACE_SHARED_COHERENT, aligned, owner);
	}
	if (status != SPARK_STATUS_OK) {
		tcp->failed = 1u;
	}
	return status;
}

static SparkStatus tcp_step_send(TcpCollective *tcp, uint32_t peer, uint64_t stride, uint64_t bytes)
{
	TcpPeer *link = &tcp->peers[peer];
	const uint64_t total = sizeof(TcpMessage) + bytes;
	const uint8_t *base = (const uint8_t *)tcp->out.host + (stride != 0u ? (uint64_t)peer * stride : 0u);
	const uint8_t *data = link->sent < sizeof(TcpMessage)
		? (const uint8_t *)&link->header_out + link->sent
		: base + (link->sent - sizeof(TcpMessage));
	const uint64_t left = link->sent < sizeof(TcpMessage)
		? sizeof(TcpMessage) - link->sent
		: total - link->sent;
	const ssize_t wrote = send(link->fd, data, (size_t)left, DC_SEND_FLAGS);
	if (wrote < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
		return tcp_refuse(tcp, "send to a peer failed");
	}
	if (wrote > 0) {
		link->sent += (uint64_t)wrote;
	}
	return SPARK_STATUS_OK;
}

static uint32_t tcp_hdr_valid(const TcpCollective *tcp, const TcpMessage *hdr, uint32_t peer, uint64_t bytes)
{
	if (hdr->magic != TCP_COLLECTIVE_MAGIC || (uint32_t)hdr->rank != peer || hdr->flags != 0u) {
		return 0u;
	}
	return (hdr->round == tcp->round && hdr->bytes == bytes) ? 1u : 0u;
}

static SparkStatus tcp_step_recv(TcpCollective *tcp, uint32_t peer, uint64_t bytes)
{
	TcpPeer *link = &tcp->peers[peer];
	const uint64_t total = sizeof(TcpMessage) + bytes;
	uint8_t *base = (uint8_t *)tcp->in.host + (uint64_t)peer * bytes;
	uint8_t *data = link->received < sizeof(TcpMessage)
		? (uint8_t *)&link->header_in + link->received
		: base + (link->received - sizeof(TcpMessage));
	const uint64_t left = link->received < sizeof(TcpMessage)
		? sizeof(TcpMessage) - link->received
		: total - link->received;
	const ssize_t got = recv(link->fd, data, (size_t)left, 0);
	int32_t transient = (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) ? 1 : 0;
	if (got == 0 || (got < 0 && transient == 0)) {
		return tcp_refuse(tcp, "a peer closed or failed while receiving");
	}
	if (got > 0) {
		link->received += (uint64_t)got;
	}
	if (link->received >= sizeof(TcpMessage) && tcp_hdr_valid(tcp, &link->header_in, peer, bytes) == 0u) {
		errno = EPROTO;
		return tcp_refuse(tcp, "a peer is at another round or moves another size; the ranks diverged");
	}
	return SPARK_STATUS_OK;
}

static uint32_t tcp_build_polls(
	const TcpCollective *tcp, uint64_t total, struct pollfd *polls, uint32_t *map)
{
	uint32_t count = 0u;
	for (uint32_t peer = 0u; peer < tcp->degree; peer++) {
		const TcpPeer *link = &tcp->peers[peer];
		if (peer == tcp->rank || (link->sent == total && link->received == total)) {
			continue;
		}
		int16_t ev = (int16_t)((link->sent < total ? POLLOUT : 0) | (link->received < total ? POLLIN : 0));
		polls[count].fd = link->fd;
		polls[count].events = ev;
		polls[count].revents = 0;
		map[count++] = peer;
	}
	return count;
}

static SparkStatus tcp_dispatch_ready(
	TcpCollective *tcp, const struct pollfd *pfd, uint32_t peer, uint64_t stride, uint64_t bytes)
{
	const uint64_t total = sizeof(TcpMessage) + bytes;
	if ((pfd->revents & (POLLERR | POLLNVAL)) != 0) {
		return tcp_refuse(tcp, "a peer connection failed");
	}
	if ((pfd->revents & POLLOUT) != 0 && tcp->peers[peer].sent < total) {
		SparkStatus st = tcp_step_send(tcp, peer, stride, bytes);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
	}
	if ((pfd->revents & (POLLIN | POLLHUP)) != 0 && tcp->peers[peer].received < total) {
		return tcp_step_recv(tcp, peer, bytes);
	}
	return SPARK_STATUS_OK;
}

static void tcp_reset_headers(TcpCollective *tcp, uint64_t bytes)
{
	for (uint32_t peer = 0u; peer < tcp->degree; peer++) {
		if (peer != tcp->rank) {
			TcpPeer *link = &tcp->peers[peer];
			link->header_out = (TcpMessage){tcp->round, bytes, TCP_COLLECTIVE_MAGIC, (uint16_t)tcp->rank, 0u};
			link->sent = 0u;
			link->received = 0u;
		}
	}
}

static SparkStatus tcp_move(TcpCollective *tcp, uint64_t stride, uint64_t bytes)
{
	const uint64_t total = sizeof(TcpMessage) + bytes;
	tcp_reset_headers(tcp, bytes);
	for (;;) {
		struct pollfd polls[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
		uint32_t map[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
		uint32_t count = tcp_build_polls(tcp, total, polls, map);
		if (count == 0u) {
			return SPARK_STATUS_OK;
		}
		if (poll(polls, count, 2000) < 0) {
			if (errno == EINTR) {
				continue;
			}
			return tcp_refuse(tcp, "poll failed");
		}
		for (uint32_t idx = 0u; idx < count; idx++) {
			SparkStatus st = tcp_dispatch_ready(tcp, &polls[idx], map[idx], stride, bytes);
			if (st != SPARK_STATUS_OK) {
				return st;
			}
		}
	}
}

static SparkStatus tcp_copy_wait(
	SparkDeviceQueue *queue, SparkDeviceRange dst, SparkDeviceRange src, uint64_t bytes)
{
	SparkStatus st = SparkDeviceCopy(queue, dst, src, bytes);
	if (st == SPARK_STATUS_OK && queue != 0) {
		st = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	}
	return st;
}

static SparkStatus TcpExchange(SPARK_COLLECTIVE_EXCHANGE_PARAMS)
{
	TcpCollective *tcp = (TcpCollective *)context;
	const uint64_t span = source_stride != 0u ? (uint64_t)(tcp->degree - 1u) * source_stride + bytes : bytes;
	const uint64_t out_bytes = (uint64_t)tcp->degree * bytes;
	SparkStatus status;
	if (tcp == 0 || tcp->failed != 0u || rank != tcp->rank || bytes == 0u) {
		return SPARK_STATUS_IO_ERROR;
	}
	status = tcp_staging(tcp, &tcp->out, span, "tcp collective send staging");
	if (status == SPARK_STATUS_OK) {
		status = tcp_staging(tcp, &tcp->in, out_bytes, "tcp collective receive staging");
	}
	if (status == SPARK_STATUS_OK) {
		status = tcp_copy_wait(queue, (SparkDeviceRange){&tcp->out, 0u}, local, span);
	}
	if (status != SPARK_STATUS_OK) {
		tcp->failed = 1u;
		return status;
	}
	memcpy((uint8_t *)tcp->in.host + (uint64_t)rank * bytes,
		(const uint8_t *)tcp->out.host + (source_stride != 0u ? (uint64_t)rank * source_stride : 0u),
		(size_t)bytes);
	status = tcp_move(tcp, source_stride, bytes);
	tcp->round++;
	if (status == SPARK_STATUS_OK) {
		status = tcp_copy_wait(queue, lanes, (SparkDeviceRange){&tcp->in, 0u}, out_bytes);
	}
	if (status != SPARK_STATUS_OK) {
		tcp->failed = 1u;
	}
	return status;
}

static void TcpAbort(void *context)
{
	TcpCollective *tcp = (TcpCollective *)context;
	if (tcp == 0) {
		return;
	}
	tcp->failed = 1u;
	for (uint32_t peer = 0u; peer < tcp->degree; peer++) {
		if (tcp->peers[peer].fd >= 0) {
			(void)shutdown(tcp->peers[peer].fd, SHUT_RDWR);
		}
	}
}

static uint32_t tcp_create_args_ok(
	uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t base_port)
{
	if (dc_hosts_valid(hosts, degree) == 0u || rank >= degree) {
		return 0u;
	}
	return (base_port != 0u && (uint32_t)base_port + degree <= 65535u) ? 1u : 0u;
}

static SparkStatus tcp_set_peers_nonblock(TcpCollective *tcp)
{
	for (uint32_t peer = 0u; peer < tcp->degree; peer++) {
		if (peer != tcp->rank) {
			int32_t fl = fcntl(tcp->peers[peer].fd, F_GETFL, 0);
			if (fl < 0 || fcntl(tcp->peers[peer].fd, F_SETFL, fl | O_NONBLOCK) != 0) {
				return tcp_refuse(tcp, "cannot make a peer connection non-blocking");
			}
		}
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceCollectiveTcpCreate(
	SparkDeviceCollective *collective,
	uint32_t degree,
	uint32_t rank,
	const char *const *hosts,
	uint16_t base_port)
{
	DcAuthSpec auth = {TCP_COLLECTIVE_MAGIC, degree, rank, base_port, 0u, hosts, 0, 0};
	TcpCollective *tcp;
	int32_t listener = -1;
	SparkStatus status = SPARK_STATUS_OK;
	if (collective == 0) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	memset(collective, 0, sizeof(*collective));
	if (tcp_create_args_ok(degree, rank, hosts, base_port) == 0u) {
		return SPARK_STATUS_INVALID_ARGUMENT;
	}
	tcp = tcp_claim_slot();
	if (tcp == 0) {
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	tcp->degree = degree;
	tcp->rank = rank;
	if (rank + 1u < degree) {
		listener = dc_bind_host_port(hosts[rank], (uint16_t)(base_port + rank), (int32_t)degree);
		if (listener < 0) {
			status = tcp_refuse(tcp, "cannot listen on configured rank interface");
		}
	}
	for (uint32_t peer = 0u; status == SPARK_STATUS_OK && peer < rank; peer++) {
		int32_t fd = tcp_connect_peer(hosts[peer], (uint16_t)(base_port + peer), &auth, peer);
		tcp->peer_fds[peer] = fd;
		tcp->peers[peer].fd = fd;
		if (fd < 0) {
			status = tcp_refuse(tcp, "cannot reach or authenticate a lower rank");
		}
	}
	if (status == SPARK_STATUS_OK && rank + 1u < degree) {
		status = tcp_accept_higher(tcp, listener, &auth);
	}
	if (listener >= 0) {
		(void)close(listener);
	}
	if (status == SPARK_STATUS_OK) {
		status = tcp_set_peers_nonblock(tcp);
	}
	collective->context = tcp;
	collective->degree = degree;
	collective->exchange = TcpExchange;
	collective->abort = TcpAbort;
	if (status != SPARK_STATUS_OK) {
		SparkDeviceCollectiveTcpDestroy(collective);
	}
	return status;
}

void SparkDeviceCollectiveTcpDestroy(SparkDeviceCollective *collective)
{
	TcpCollective *tcp;
	if (collective == 0) {
		return;
	}
	tcp = (TcpCollective *)collective->context;
	if (tcp != 0) {
		for (uint32_t peer = 0u; peer < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; peer++) {
			if (tcp->peers[peer].fd >= 0) {
				(void)close(tcp->peers[peer].fd);
				tcp->peers[peer].fd = -1;
				tcp->peer_fds[peer] = -1;
			}
		}
		if (tcp->out.handle != 0u) {
			(void)SparkDeviceFree(&tcp->out);
		}
		if (tcp->in.handle != 0u) {
			(void)SparkDeviceFree(&tcp->in);
		}
		tcp_release_slot(tcp);
	}
	memset(collective, 0, sizeof(*collective));
}
