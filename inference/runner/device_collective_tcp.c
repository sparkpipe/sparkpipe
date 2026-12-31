#include "inference/runner/device_collective_auth.h"

#define TCP_COLLECTIVE_MAGIC UINT32_C(0x4c4f4354)
#define TCP_COLLECTIVE_CONNECT_MS UINT64_C(600000)
#define TCP_COLLECTIVE_POOL_SLOTS 64u

typedef struct {
	uint64_t round, bytes;
	uint32_t magic;
	uint16_t rank, flags;
} TcpMessage;

typedef struct {
	_Atomic uint32_t in_use;
	uint32_t degree, rank, failed;
	uint64_t round;
	int32_t peer_fds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	TcpMessage hdr_out[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	TcpMessage hdr_in[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	SparkDeviceBuffer out, in;
} TcpCollective;

static TcpCollective g_tcp_pool[TCP_COLLECTIVE_POOL_SLOTS];

static TcpCollective *tcp_claim_slot(void)
{
	SP_FOR(idx, TCP_COLLECTIVE_POOL_SLOTS) {
		uint32_t expected = 0u;
		if (atomic_compare_exchange_strong(&g_tcp_pool[idx].in_use, &expected, 1u)) {
			TcpCollective *s = &g_tcp_pool[idx];
			memset((uint8_t *)s + offsetof(TcpCollective, degree), 0,
				sizeof *s - offsetof(TcpCollective, degree));
			memset(s->peer_fds, -1, sizeof s->peer_fds);
			return s;
		}
	}
	return 0;
}

static SparkStatus tcp_refuse(TcpCollective *tcp, const char *what)
{
	SP_ERR("device_collective_tcp: rank %u: %s (%s)\n", tcp->rank, what, strerror(errno));
	tcp->failed = 1u;
	return SPARK_STATUS_IO_ERROR;
}

static SparkStatus tcp_accept_higher(TcpCollective *tcp, int32_t lfd, const DcAuthSpec *auth)
{
	uint32_t need = tcp->degree - (tcp->rank + 1u);
	uint64_t deadline = dc_now_ms() + TCP_COLLECTIVE_CONNECT_MS;
	while (need) {
		struct pollfd pfd = {.fd = lfd, .events = POLLIN};
		struct sockaddr_storage pa;
		socklen_t pl = sizeof pa;
		uint32_t cr = 0u;
		int32_t rdy = poll(&pfd, 1u, 1000);
		if (rdy < 0 && errno == EINTR)
			continue;
		if (rdy < 0 || dc_now_ms() >= deadline)
			return tcp_refuse(tcp, "timed out waiting for authenticated higher ranks");
		if (!rdy)
			continue;
		SP_Z0(pa);
		int32_t fd = accept(lfd, (struct sockaddr *)&pa, &pl);
		if (fd < 0)
			continue;
		if (dc_tune_sock(fd) || dc_auth_accept(fd, &pa, auth, tcp->peer_fds, &cr)) {
			close(fd);
			continue;
		}
		tcp->peer_fds[cr] = fd;
		need--;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tcp_step_one(TcpCollective *tcp, uint32_t p, int16_t rev, DcSpanXfer *xf, uint64_t bytes)
{
    const TcpMessage *h = &tcp->hdr_in[p];
    if (dc_handle_xfer_poll(tcp->peer_fds[p], rev, &xf[p]))
        return tcp_refuse(tcp, "peer transfer failed");
    if (xf[p].recvd < sizeof *h)
        return SPARK_STATUS_OK;
    if (h->magic != TCP_COLLECTIVE_MAGIC || h->rank != p || h->flags)
        return errno = EPROTO, tcp_refuse(tcp, "peer round or byte size diverged");
    return (h->round == tcp->round && h->bytes == bytes)
        ? SPARK_STATUS_OK : (errno = EPROTO, tcp_refuse(tcp, "peer round or byte size diverged"));
}

static uint32_t tcp_build_poll(const TcpCollective *tcp, const DcSpanXfer *xf, struct pollfd *pfds, uint32_t *map)
{
    uint32_t n = 0u;
    SP_FOR(p, tcp->degree) {
        int16_t ev = p == tcp->rank ? 0 : dc_xfer_events(&xf[p]);
        if (ev) {
            map[n] = p;
            pfds[n++] = (struct pollfd){.fd = tcp->peer_fds[p], .events = ev};
        }
    }
    return n;
}

static void tcp_prep_xfers(TcpCollective *tcp, uint64_t stride, uint64_t bytes, DcSpanXfer *xf)
{
    const uint8_t *ob = (const uint8_t *)tcp->out.host;
    uint8_t *ib = (uint8_t *)tcp->in.host;
    memset(xf, 0, sizeof *xf * tcp->degree);
    SP_FOR(p, tcp->degree) {
        if (p == tcp->rank)
            continue;
        tcp->hdr_out[p] = (TcpMessage){tcp->round, bytes, TCP_COLLECTIVE_MAGIC, (uint16_t)tcp->rank, 0u};
        xf[p] = (DcSpanXfer){(const uint8_t *)&tcp->hdr_out[p], ob + (uint64_t)p * stride,
            sizeof(TcpMessage), bytes, 0u, (uint8_t *)&tcp->hdr_in[p], ib + (uint64_t)p * bytes,
            sizeof(TcpMessage), bytes, 0u};
    }
}

static SparkStatus tcp_move(TcpCollective *tcp, uint64_t stride, uint64_t bytes)
{
    DcSpanXfer xf[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
    struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
    uint32_t map[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
    tcp_prep_xfers(tcp, stride, bytes, xf);
    for (;;) {
        uint32_t n = tcp_build_poll(tcp, xf, pfds, map);
        if (!n)
            return SPARK_STATUS_OK;
        if (poll(pfds, n, 2000) < 0) {
            if (errno == EINTR)
                continue;
            return tcp_refuse(tcp, "poll failed");
        }
        SP_FOR(i, n) {
            SparkStatus st = tcp_step_one(tcp, map[i], pfds[i].revents, xf, bytes);
            if (st)
                return st;
        }
    }
}

static SparkStatus tcp_copy_wait(SparkDeviceQueue *q, SparkDeviceRange dst, SparkDeviceRange src, uint64_t n)
{
	SparkStatus st = SparkDeviceCopy(q, dst, src, n);
	return (!st && q) ? SparkDeviceQueueWait(q, SPARK_DEVICE_WAIT_FOREVER) : st;
}

static SparkStatus TcpExchange(SPARK_COLLECTIVE_EXCHANGE_PARAMS)
{
	TcpCollective *tcp = (TcpCollective *)context;
	SparkStatus st;
	if (!tcp || tcp->failed || rank != tcp->rank || !bytes)
		return SPARK_STATUS_IO_ERROR;
	if ((bytes | source_stride) >> 40u)
		return SPARK_STATUS_INVALID_ARGUMENT;
	uint64_t span = bytes + (uint64_t)(tcp->degree - 1u) * source_stride, out_n = (
	    uint64_t)tcp->degree * bytes;
	st = dc_grow_buf(&tcp->out, (span + 0xfffffULL) & ~0xfffffULL, "tcp send");
	if (!st)
		st = dc_grow_buf(&tcp->in, (out_n + 0xfffffULL) & ~0xfffffULL, "tcp recv");
	if (!st)
		st = tcp_copy_wait(queue, (SparkDeviceRange){&tcp->out, 0u}, local, span);
	if (st)
		return tcp->failed = 1u, st;
	memcpy((uint8_t *)tcp->in.host + (uint64_t)rank * bytes,
		(const uint8_t *)tcp->out.host + (uint64_t)rank * source_stride,
		(size_t)bytes);
	st = tcp_move(tcp, source_stride, bytes);
	tcp->round++;
	if (!st)
		st = tcp_copy_wait(queue, lanes, (SparkDeviceRange){&tcp->in, 0u}, out_n);
	if (st)
		tcp->failed = 1u;
	return st;
}

static void TcpAbort(void *context)
{
	TcpCollective *tcp = (TcpCollective *)context;
	if (!tcp)
		return;
	tcp->failed = 1u;
	SP_FOR(p, tcp->degree) {
		if (tcp->peer_fds[p] >= 0)
			(void)shutdown(tcp->peer_fds[p], SHUT_RDWR);
	}
}

static int32_t tcp_dial_retry(const DcAuthSpec *a, uint32_t p)
{
    for (uint64_t dl = dc_now_ms() + TCP_COLLECTIVE_CONNECT_MS; dc_now_ms() < dl; usleep(50000u)) {
        int32_t fd = dc_dial_host(a->hosts[p], (uint16_t)(a->base_port + p), 1u, a, p);
        if (fd >= 0)
            return fd;
    }
    return -1;
}

static SparkStatus tcp_finish_create(TcpCollective *tcp, int32_t lfd, const DcAuthSpec *auth)
{
    SP_FOR(p, tcp->rank) {
        tcp->peer_fds[p] = tcp_dial_retry(auth, p);
        if (tcp->peer_fds[p] < 0)
            return tcp_refuse(tcp, "cannot reach or authenticate a lower rank");
    }
    if (tcp->rank + 1u < tcp->degree && tcp_accept_higher(tcp, lfd, auth))
        return SPARK_STATUS_IO_ERROR;
    SP_FOR(p, tcp->degree)
        if (p != tcp->rank && dc_set_nonblock(tcp->peer_fds[p], 1u))
            return tcp_refuse(tcp, "cannot make peer connection non-blocking");
    return SPARK_STATUS_OK;
}

SparkStatus SparkDeviceCollectiveTcpCreate(SparkDeviceCollective *collective,
	uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t base_port)
{
	DcAuthSpec auth = {TCP_COLLECTIVE_MAGIC, degree, rank, base_port, 0u, hosts, 0, 0};
	char sec[256];
	size_t slen = 0u;
	int32_t lfd = -1;
	SparkStatus st = SPARK_STATUS_OK;
	if (!collective)
		return SPARK_STATUS_INVALID_ARGUMENT;
	memset(collective, 0, sizeof *collective);
	if (!dc_create_args_ok(collective, degree, rank, hosts, base_port))
		return SPARK_STATUS_INVALID_ARGUMENT;
	if (!dc_resolve_secret(sec, &slen))
		return SPARK_STATUS_IO_ERROR;
	memset(sec, 0, sizeof sec);
	TcpCollective *tcp = tcp_claim_slot();
	if (!tcp)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	tcp->degree = degree;
	tcp->rank = rank;
	if (rank + 1u < degree) {
		lfd = dc_bind_host_flags(hosts[rank], (uint16_t)(base_port + rank), (int32_t)degree, 0);
		if (lfd < 0)
			st = tcp_refuse(tcp, "cannot listen on configured rank interface");
	}
	if (!st)
		st = tcp_finish_create(tcp, lfd, &auth);
	if (lfd >= 0)
		close(lfd);
	*collective = (SparkDeviceCollective){tcp, degree, TcpExchange, TcpAbort};
	if (st)
		SparkDeviceCollectiveTcpDestroy(collective);
	return st;
}

void SparkDeviceCollectiveTcpDestroy(SparkDeviceCollective *collective)
{
	if (!collective)
		return;
	TcpCollective *tcp = (TcpCollective *)collective->context;
	if (tcp) {
		SP_FOR(p, SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
			if (tcp->peer_fds[p] >= 0) {
				close(tcp->peer_fds[p]);
				tcp->peer_fds[p] = -1;
			}
		}
		if (tcp->out.handle)
			SparkDeviceFree(&tcp->out);
		if (tcp->in.handle)
			SparkDeviceFree(&tcp->in);
		atomic_store(&tcp->in_use, 0u);
	}
	memset(collective, 0, sizeof *collective);
}
