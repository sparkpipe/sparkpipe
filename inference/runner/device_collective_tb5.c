#include "inference/runner/device_collective_tb5_mesh.h"
#include "inference/runner/device_collective_tb5_quad.h"

static Tb5Context g_tb5_pool[TB5_POOL_SLOTS];

static Tb5Context *tb5_claim_ctx(void)
{
	for (uint32_t idx = 0u; idx < TB5_POOL_SLOTS; idx++) {
		uint32_t expected = 0u;
		if (atomic_compare_exchange_strong(&g_tb5_pool[idx].in_use, &expected, 1u)) {
			Tb5Context *ctx = &g_tb5_pool[idx];
			atomic_store(&ctx->aborted, 0u);
			ctx->degree = 0u;
			ctx->rank = 0u;
			ctx->missing_u = UINT32_MAX;
			ctx->missing_v = UINT32_MAX;
			ctx->relay_count = 0u;
			ctx->rdma_active = 0u;
			ctx->rdma_quad = 0u;
			ctx->force_tcp = 0u;
			ctx->local_ip_count = 0u;
			ctx->relay_index = -1;
			ctx->abort_pipe[0] = -1;
			ctx->abort_pipe[1] = -1;
			memset(ctx->relays, 0, sizeof(ctx->relays));
			memset(ctx->peer_ips, 0, sizeof(ctx->peer_ips));
			memset(ctx->fallback_ips, 0, sizeof(ctx->fallback_ips));
			memset(ctx->local_ips, 0, sizeof(ctx->local_ips));
			memset(ctx->rdma_devs, 0, sizeof(ctx->rdma_devs));
			memset(&ctx->verbs, 0, sizeof(ctx->verbs));
			memset(ctx->rdma, 0, sizeof(ctx->rdma));
			memset(&ctx->stage_in, 0, sizeof(ctx->stage_in));
			memset(&ctx->stage_out, 0, sizeof(ctx->stage_out));
			memset(&ctx->relay_u, 0, sizeof(ctx->relay_u));
			memset(&ctx->relay_v, 0, sizeof(ctx->relay_v));
			for (uint32_t i = 0u; i < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; i++) {
				ctx->fds[i] = -1;
			}
			return ctx;
		}
	}
	return 0;
}

static void tb5_release_ctx(Tb5Context *ctx)
{
	atomic_store(&ctx->in_use, 0u);
}

static SparkStatus tb5_prune_unused_rdma(Tb5Context *ctx)
{
	const uint32_t qbase = ctx->rank & ~3u, partner = ctx->rank ^ 4u;
	for (uint32_t peer = 0u; peer < ctx->degree; peer++) {
		uint32_t in_quad = (peer >= qbase && peer < qbase + 4u) || peer == partner;
		if (ctx->rdma_active == 0u && (ctx->rdma_quad == 0u || in_quad == 0u)) {
			tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[peer]);
		}
		if (ctx->fds[peer] >= 0 && tb5_set_nonblock(ctx->fds[peer], 1u) != 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_finalize_mesh_rdma(Tb5Context *ctx)
{
	uint32_t active_edges = 0u, rdma_edges = 0u;
	for (uint32_t peer = 0u; peer < ctx->degree; peer++) {
		if (ctx->fds[peer] < 0) {
			continue;
		}
		active_edges++;
		if (ctx->verbs.ok != 0u && ctx->force_tcp == 0u) {
			tb5_negotiate_rdma_peer(ctx, peer);
			rdma_edges += ctx->rdma[peer].active != 0u ? 1u : 0u;
		}
	}
	ctx->rdma_active = (active_edges != 0u && rdma_edges == active_edges && ctx->missing_u == UINT32_MAX) ? 1u : 0u;
	ctx->rdma_quad = (ctx->rdma_active == 0u && Tb5ProbeQuadConsensus(ctx) != 0u) ? 1u : 0u;
	return tb5_prune_unused_rdma(ctx);
}

static SparkStatus tb5_connect_mesh(Tb5Context *ctx, const char *const *hosts, uint16_t base_port)
{
	DcAuthSpec auth = {TB5_RDMA_MAGIC, ctx->degree, ctx->rank, base_port, 0u, hosts, ctx->peer_ips, ctx->fallback_ips};
	int32_t lfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	uint32_t expected_accepts = 0u, lcount = 0u;
	for (uint32_t i = 0u; i < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; i++) {
		lfds[i] = -1;
	}
	for (uint32_t peer = ctx->rank + 1u; peer < ctx->degree; peer++) {
		if (tb5_is_missing_edge(ctx, ctx->rank, peer) == 0u) {
			expected_accepts++;
		}
	}
	if (expected_accepts != 0u) {
		lcount = tb5_open_listeners(ctx, (uint16_t)(base_port + ctx->rank), lfds);
		if (lcount == 0u) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	for (uint32_t peer = 0u; peer < ctx->rank; peer++) {
		if (tb5_is_missing_edge(ctx, ctx->rank, peer) != 0u) {
			continue;
		}
		ctx->fds[peer] = tb5_connect_peer(ctx, peer, (uint16_t)(base_port + peer), &auth);
		if (ctx->fds[peer] < 0) {
			tb5_close_listeners(lfds, lcount);
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	SparkStatus st = tb5_accept_mesh_peers(ctx, lfds, lcount, expected_accepts, &auth);
	tb5_close_listeners(lfds, lcount);
	return st == SPARK_STATUS_OK ? tb5_finalize_mesh_rdma(ctx) : st;
}

static SparkStatus tb5_post_peer_chunks(
	Tb5Context *ctx, const Tb5RdmaOp *op, uint32_t peer, uint64_t base_off, uint32_t chunks)
{
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	const uint64_t p_off = op->stride != 0u ? (uint64_t)peer * op->stride : 0u;
	for (uint32_t c = 0u; c < chunks; c++) {
		const uint64_t off = base_off + (uint64_t)c * TB5_RDMA_SLOT;
		const size_t len = (size_t)(op->bytes - off < TB5_RDMA_SLOT ? op->bytes - off : TB5_RDMA_SLOT);
		memcpy(rp->send_buf[c], op->in_base + p_off + off, len);
		if (tb5_post_send_slot(&ctx->verbs, rp, c, (uint32_t)len) != 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_drain_peer_wave(
	Tb5Context *ctx, const Tb5RdmaOp *op, const uint32_t pc[2], uint64_t base_off, uint32_t sr[2])
{
	const uint32_t peer = pc[0], chunks = pc[1];
	const uint32_t max_sr[2] = {chunks, chunks};
	const uint32_t pr = sr[1];
	if (sr[0] >= chunks && sr[1] >= chunks) {
		return SPARK_STATUS_OK;
	}
	if (tb5_poll_peer_cq(&ctx->verbs, &ctx->rdma[peer], max_sr, &sr[0], &sr[1]) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	for (uint32_t c = pr; c < sr[1]; c++) {
		uint64_t off = base_off + (uint64_t)c * TB5_RDMA_SLOT;
		if (Tb5RdmaDrainRecv(&ctx->verbs, &ctx->rdma[peer], op, peer, off) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus Tb5RdmaWave(Tb5Context *ctx, const Tb5RdmaOp *op, uint64_t base_off, uint32_t chunks)
{
	uint32_t sr[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2] = {{0}};
	uint32_t rem = 0u;
	const uint64_t deadline = tb5_now_ms() + (uint64_t)TB5_POLL_TIMEOUT_MS;
	for (uint32_t p = 0u; p < ctx->degree; p++) {
		if (p == ctx->rank || ctx->fds[p] < 0 || (op->mask & (1u << p)) == 0u) {
			sr[p][0] = chunks;
			sr[p][1] = chunks;
			continue;
		}
		if (tb5_post_peer_chunks(ctx, op, p, base_off, chunks) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		rem += 2u * chunks;
	}
	while (rem != 0u) {
		if (atomic_load(&ctx->aborted) != 0u || tb5_now_ms() >= deadline) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		for (uint32_t p = 0u; p < ctx->degree; p++) {
			uint32_t before = sr[p][0] + sr[p][1];
			if (tb5_drain_peer_wave(ctx, op, (const uint32_t[2]){p, chunks}, base_off, sr[p]) != SPARK_STATUS_OK) {
				SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			}
			rem -= (sr[p][0] + sr[p][1]) - before;
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_step_send(int32_t fd, Tb5PeerTransfer *t)
{
	const uint64_t total = t->send_a_len + t->send_b_len;
	while (t->sent < total) {
		const uint8_t *ptr = t->sent < t->send_a_len ? (t->send_a + t->sent) : (t->send_b + (t->sent - t->send_a_len));
		const uint64_t rem = t->sent < t->send_a_len ? (t->send_a_len - t->sent) : (total - t->sent);
		const ssize_t n = send(fd, ptr, (size_t)rem, DC_SEND_FLAGS);
		if (n > 0) {
			t->sent += (uint64_t)n;
			continue;
		}
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			return SPARK_STATUS_OK;
		}
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_step_recv(int32_t fd, Tb5PeerTransfer *t)
{
	const uint64_t total = t->recv_a_len + t->recv_b_len;
	while (t->recvd < total) {
		uint8_t *ptr = t->recvd < t->recv_a_len ? (t->recv_a + t->recvd) : (t->recv_b + (t->recvd - t->recv_a_len));
		const uint64_t rem = t->recvd < t->recv_a_len ? (t->recv_a_len - t->recvd) : (total - t->recvd);
		const ssize_t n = recv(fd, ptr, (size_t)rem, 0);
		if (n > 0) {
			t->recvd += (uint64_t)n;
			continue;
		}
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			return SPARK_STATUS_OK;
		}
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static uint32_t tb5_build_poll(
	const Tb5Context *ctx, const Tb5PeerTransfer *xfers, struct pollfd *pfds, uint32_t *peer_map)
{
	uint32_t nfds = 0u;
	pfds[nfds++] = (struct pollfd){.fd = ctx->abort_pipe[0], .events = POLLIN, .revents = 0};
	for (uint32_t p = 0u; p < ctx->degree; p++) {
		if (ctx->fds[p] < 0) {
			continue;
		}
		int16_t ev = (int16_t)((xfers[p].sent < xfers[p].send_a_len + xfers[p].send_b_len ? POLLOUT : 0) |
			(xfers[p].recvd < xfers[p].recv_a_len + xfers[p].recv_b_len ? POLLIN : 0));
		if (ev != 0) {
			peer_map[nfds] = p;
			pfds[nfds++] = (struct pollfd){.fd = ctx->fds[p], .events = ev, .revents = 0};
		}
	}
	return nfds;
}

static SparkStatus tb5_handle_poll_event(int32_t fd, int16_t rev, Tb5PeerTransfer *xf)
{
	if ((rev & (POLLERR | POLLNVAL)) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ((rev & POLLOUT) != 0 && tb5_step_send(fd, xf) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ((rev & POLLIN) != 0 && tb5_step_recv(fd, xf) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ((rev & POLLHUP) != 0 &&
			(xf->sent < xf->send_a_len + xf->send_b_len || xf->recvd < xf->recv_a_len + xf->recv_b_len)) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_dispatch_polls(
	Tb5Context *ctx, const struct pollfd *pfds, const uint32_t *peer_map, uint32_t nfds, Tb5PeerTransfer *xfers)
{
	for (uint32_t i = 1u; i < nfds; i++) {
		uint32_t p = peer_map[i];
		if (tb5_handle_poll_event(ctx->fds[p], pfds[i].revents, &xfers[p]) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus Tb5PollRound(Tb5Context *ctx, Tb5PeerTransfer *xfers)
{
	struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
	uint32_t peer_map[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
	for (;;) {
		if (atomic_load(&ctx->aborted) != 0u) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		const uint32_t nfds = tb5_build_poll(ctx, xfers, pfds, peer_map);
		if (nfds == 1u) {
			return SPARK_STATUS_OK;
		}
		const int32_t ready = poll(pfds, nfds, TB5_POLL_TIMEOUT_MS);
		if (ready < 0 && errno == EINTR) {
			continue;
		}
		if (ready <= 0 || (pfds[0].revents & POLLIN) != 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		if (tb5_dispatch_polls(ctx, pfds, peer_map, nfds, xfers) != SPARK_STATUS_OK) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
}

static SparkStatus tb5_grow_dev_buf(SparkDeviceBuffer *buf, uint64_t need, const char *label)
{
	if (need == 0u || buf->bytes >= need) {
		return SPARK_STATUS_OK;
	}
	if (buf->handle != 0u) {
		(void)SparkDeviceFree(buf);
	}
	return SparkDeviceAllocate(buf, SPARK_DEVICE_SPACE_SHARED_COHERENT, need, label);
}

static SparkStatus tb5_ensure_buffers(
	Tb5Context *ctx, uint64_t in_bytes, uint64_t out_bytes, uint64_t relay_bytes, uint32_t need_stage)
{
	SparkStatus st = SPARK_STATUS_OK;
	if (need_stage != 0u) {
		st = tb5_grow_dev_buf(&ctx->stage_in, in_bytes, "tb5 stage in");
		if (st == SPARK_STATUS_OK) {
			st = tb5_grow_dev_buf(&ctx->stage_out, out_bytes, "tb5 stage out");
		}
	}
	if (st == SPARK_STATUS_OK && relay_bytes != 0u) {
		st = tb5_grow_dev_buf(&ctx->relay_u, relay_bytes, "tb5 relay u");
		if (st == SPARK_STATUS_OK) {
			st = tb5_grow_dev_buf(&ctx->relay_v, relay_bytes, "tb5 relay v");
		}
	}
	return st;
}

static void tb5_stripe_bounds(uint64_t bytes, uint32_t relay_count, uint32_t k, uint64_t *off, uint64_t *len)
{
	*off = (bytes * k) / relay_count;
	*len = (bytes * (k + 1u)) / relay_count - *off;
}

static void tb5_attach_scatter_stripes(
	const Tb5Context *ctx, const uint8_t *in_base, const uint64_t geom[2], Tb5PeerTransfer *xfers)
{
	const uint64_t source_stride = geom[0], bytes = geom[1];
	if (ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v) {
		const uint32_t target = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		const uint8_t *payload = in_base + (source_stride != 0u ? (uint64_t)target * source_stride : 0u);
		for (uint32_t k = 0u; k < ctx->relay_count; k++) {
			uint64_t off = 0u, len = 0u;
			tb5_stripe_bounds(bytes, ctx->relay_count, k, &off, &len);
			xfers[ctx->relays[k]].send_b = payload + off;
			xfers[ctx->relays[k]].send_b_len = len;
		}
	} else if (ctx->relay_index >= 0) {
		uint64_t off = 0u, len = 0u;
		tb5_stripe_bounds(bytes, ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xfers[ctx->missing_u].recv_b = (uint8_t *)ctx->relay_u.host;
		xfers[ctx->missing_u].recv_b_len = len;
		xfers[ctx->missing_v].recv_b = (uint8_t *)ctx->relay_v.host;
		xfers[ctx->missing_v].recv_b_len = len;
	}
}

static void tb5_prep_scatter_relay(
	const Tb5Context *ctx, const uint8_t *in_base, uint8_t *out_base, const uint64_t geom[2], Tb5PeerTransfer *xfers)
{
	const uint64_t source_stride = geom[0], bytes = geom[1];
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	for (uint32_t p = 0u; p < ctx->degree; p++) {
		if (ctx->fds[p] >= 0) {
			xfers[p] = (Tb5PeerTransfer){
				.send_a = in_base + (source_stride != 0u ? (uint64_t)p * source_stride : 0u),
				.send_a_len = bytes,
				.recv_a = out_base + (uint64_t)p * bytes,
				.recv_a_len = bytes
			};
		}
	}
	if (ctx->missing_u != UINT32_MAX && ctx->relay_count != 0u) {
		tb5_attach_scatter_stripes(ctx, in_base, geom, xfers);
	}
}

static void tb5_prep_gather_relay(
	const Tb5Context *ctx, uint8_t *out_base, uint64_t bytes, Tb5PeerTransfer *xfers)
{
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	if (ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v) {
		const uint32_t source = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		for (uint32_t k = 0u; k < ctx->relay_count; k++) {
			uint64_t off = 0u, len = 0u;
			tb5_stripe_bounds(bytes, ctx->relay_count, k, &off, &len);
			xfers[ctx->relays[k]].recv_a = out_base + (uint64_t)source * bytes + off;
			xfers[ctx->relays[k]].recv_a_len = len;
		}
	} else if (ctx->relay_index >= 0) {
		uint64_t off = 0u, len = 0u;
		tb5_stripe_bounds(bytes, ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xfers[ctx->missing_v].send_a = (const uint8_t *)ctx->relay_u.host;
		xfers[ctx->missing_v].send_a_len = len;
		xfers[ctx->missing_u].send_a = (const uint8_t *)ctx->relay_v.host;
		xfers[ctx->missing_u].send_a_len = len;
	}
}

static SparkStatus tb5_run_transport(
	Tb5Context *ctx, const uint8_t *in_base, uint8_t *out_base, uint64_t source_stride, uint64_t bytes)
{
	Tb5PeerTransfer xfers[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	if (ctx->rdma_active != 0u) {
		const Tb5RdmaOp all_op = {~(1u << ctx->rank), 0u, in_base, out_base, source_stride, bytes};
		return Tb5RdmaMasked(ctx, &all_op);
	}
	if (ctx->degree == 8u && source_stride == 0u && ctx->missing_u == UINT32_MAX) {
		return Tb5ExchangeQuad(ctx, in_base, out_base, bytes, xfers);
	}
	const uint64_t geom[2] = {source_stride, bytes};
	tb5_prep_scatter_relay(ctx, in_base, out_base, geom, xfers);
	SparkStatus st = Tb5PollRound(ctx, xfers);
	if (st == SPARK_STATUS_OK && ctx->missing_u != UINT32_MAX && ctx->relay_count != 0u) {
		tb5_prep_gather_relay(ctx, out_base, bytes, xfers);
		st = Tb5PollRound(ctx, xfers);
	}
	return st;
}

static uint32_t tb5_exchange_args_ok(
	const Tb5Context *ctx, uint32_t rank, uint64_t bytes, SparkDeviceRange local, SparkDeviceRange lanes)
{
	if (ctx == 0 || rank != ctx->rank || bytes == 0u) {
		return 0u;
	}
	return (local.buffer != 0 && lanes.buffer != 0) ? 1u : 0u;
}

static SparkStatus tb5_stage_input(
	Tb5Context *ctx, SparkDeviceQueue *queue, SparkDeviceRange local, uint64_t in_bytes, uint32_t zero_copy)
{
	SparkStatus st = SPARK_STATUS_OK;
	if (zero_copy == 0u) {
		if (queue == 0) {
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		}
		st = SparkDeviceCopy(queue, (SparkDeviceRange){&ctx->stage_in, 0u}, local, in_bytes);
	}
	if (st == SPARK_STATUS_OK && queue != 0) {
		st = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	}
	return st;
}

static SparkStatus Tb5Exchange(SPARK_COLLECTIVE_EXCHANGE_PARAMS)
{
	Tb5Context *ctx = (Tb5Context *)context;
	void *direct_in = 0, *direct_out = 0;
	if (tb5_exchange_args_ok(ctx, rank, bytes, local, lanes) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	const uint64_t in_bytes = source_stride != 0u ? (uint64_t)(ctx->degree - 1u) * source_stride + bytes : bytes;
	const uint64_t out_bytes = (uint64_t)ctx->degree * bytes;
	const uint64_t relay_bytes = ctx->relay_count != 0u ? (bytes / ctx->relay_count) + 1u : 0u;
	uint32_t zero_copy = 0u;
	if (SparkDeviceHostOf(local, in_bytes, &direct_in) == SPARK_STATUS_OK &&
			SparkDeviceHostOf(lanes, out_bytes, &direct_out) == SPARK_STATUS_OK) {
		zero_copy = (direct_in != 0 && direct_out != 0) ? 1u : 0u;
	}
	SparkStatus status = tb5_ensure_buffers(ctx, in_bytes, out_bytes, relay_bytes, zero_copy == 0u ? 1u : 0u);
	if (status == SPARK_STATUS_OK) {
		status = tb5_stage_input(ctx, queue, local, in_bytes, zero_copy);
	}
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	const uint8_t *in_base = zero_copy != 0u ? (const uint8_t *)direct_in : (const uint8_t *)ctx->stage_in.host;
	uint8_t *out_base = zero_copy != 0u ? (uint8_t *)direct_out : (uint8_t *)ctx->stage_out.host;
	memcpy(out_base + (uint64_t)rank * bytes,
		in_base + (source_stride != 0u ? (uint64_t)rank * source_stride : 0u),
		(size_t)bytes);
	status = tb5_run_transport(ctx, in_base, out_base, source_stride, bytes);
	if (status == SPARK_STATUS_OK && zero_copy == 0u) {
		status = SparkDeviceCopy(queue, lanes, (SparkDeviceRange){&ctx->stage_out, 0u}, out_bytes);
	}
	return status;
}

static void Tb5Abort(void *context)
{
	Tb5Context *ctx = (Tb5Context *)context;
	const uint8_t byte = 1u;
	if (ctx == 0) {
		return;
	}
	atomic_store(&ctx->aborted, 1u);
	if (ctx->abort_pipe[1] >= 0) {
		ssize_t wrote = write(ctx->abort_pipe[1], &byte, 1u);
		(void)wrote;
	}
}

static uint32_t tb5_create_args_ok(
	const SparkDeviceCollective *coll, uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t base_port)
{
	if (coll == 0 || dc_hosts_valid(hosts, degree) == 0u || rank >= degree) {
		return 0u;
	}
	return (base_port != 0u && (uint32_t)base_port + degree <= 65535u) ? 1u : 0u;
}

SparkStatus SparkTb5CollectiveCreate(
	SparkDeviceCollective *collective,
	uint32_t degree,
	uint32_t rank,
	const char *const *hosts,
	uint16_t base_port)
{
	Tb5Context *ctx;
	SparkStatus status;
	if (tb5_create_args_ok(collective, degree, rank, hosts, base_port) == 0u) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	ctx = tb5_claim_ctx();
	if (ctx == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	ctx->degree = degree;
	ctx->rank = rank;
	if (pipe(ctx->abort_pipe) != 0) {
		tb5_release_ctx(ctx);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	(void)tb5_set_nonblock(ctx->abort_pipe[0], 1u);
	(void)tb5_set_nonblock(ctx->abort_pipe[1], 1u);
	tb5_parse_env_topology(ctx, hosts);
	if (ctx->force_tcp == 0u) {
		tb5_probe_verbs(&ctx->verbs);
	}
	status = tb5_connect_mesh(ctx, hosts, base_port);
	if (status != SPARK_STATUS_OK) {
		collective->context = ctx;
		SparkTb5CollectiveDestroy(collective);
		return status;
	}
	*collective = (SparkDeviceCollective){
		.context = ctx, .degree = degree, .exchange = Tb5Exchange, .abort = Tb5Abort
	};
	return SPARK_STATUS_OK;
}

void SparkTb5CollectiveDestroy(SparkDeviceCollective *collective)
{
	Tb5Context *ctx;
	if (collective == 0 || collective->context == 0) {
		return;
	}
	ctx = (Tb5Context *)collective->context;
	for (uint32_t i = 0u; i < SPARK_DEVICE_COLLECTIVE_MAX_RANKS; i++) {
		tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[i]);
		if (ctx->fds[i] >= 0) {
			(void)close(ctx->fds[i]);
			ctx->fds[i] = -1;
		}
	}
	if (ctx->abort_pipe[0] >= 0) {
		(void)close(ctx->abort_pipe[0]);
	}
	if (ctx->abort_pipe[1] >= 0) {
		(void)close(ctx->abort_pipe[1]);
	}
	if (ctx->stage_in.handle != 0u) {
		(void)SparkDeviceFree(&ctx->stage_in);
	}
	if (ctx->stage_out.handle != 0u) {
		(void)SparkDeviceFree(&ctx->stage_out);
	}
	if (ctx->relay_u.handle != 0u) {
		(void)SparkDeviceFree(&ctx->relay_u);
	}
	if (ctx->relay_v.handle != 0u) {
		(void)SparkDeviceFree(&ctx->relay_v);
	}
	if (ctx->verbs.handle != 0) {
		(void)dlclose(ctx->verbs.handle);
	}
	tb5_release_ctx(ctx);
	memset(collective, 0, sizeof(*collective));
}
