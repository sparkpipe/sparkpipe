#include "inference/runner/device_collective_tb5_quad.h"

static Tb5Context g_tb5_pool[TB5_POOL_SLOTS];

static Tb5Context *tb5_claim_ctx(void)
{
	SP_FOR(idx, TB5_POOL_SLOTS) {
		uint32_t expected = 0u;
		if (atomic_compare_exchange_strong(&g_tb5_pool[idx].in_use, &expected, 1u)) {
			Tb5Context *ctx = &g_tb5_pool[idx];
			memset((uint8_t *)ctx + offsetof(Tb5Context, degree), 0,
				sizeof *ctx - offsetof(Tb5Context, degree));
			atomic_store(&ctx->aborted, 0u);
			ctx->missing_u = ctx->missing_v = UINT32_MAX;
			ctx->relay_index = ctx->abort_pipe[0] = ctx->abort_pipe[1] = -1;
			memset(ctx->fds, -1, sizeof ctx->fds);
			return ctx;
		}
	}
	return 0;
}

static SparkStatus tb5_finalize_mesh_rdma(Tb5Context *ctx)
{
    uint32_t ae = 0u, re = 0u, qb = ctx->rank & ~3u, pt = ctx->rank ^ 4u;
    SP_FOR(p, ctx->degree) {
        if (ctx->fds[p] < 0)
            continue;
        ae++;
        if (ctx->verbs.ok && !ctx->force_tcp) {
            tb5_negotiate_rdma_peer(ctx, p);
            re += ctx->rdma[p].active != 0u;
        }
    }
    ctx->rdma_active = ae && re == ae && ctx->missing_u == UINT32_MAX;
    ctx->rdma_quad = !ctx->rdma_active && Tb5ProbeQuadConsensus(ctx);
    SP_FOR(p, ctx->degree) {
        uint32_t in_q = (p >= qb && p < qb + 4u) || p == pt;
        if (!ctx->rdma_active && (!ctx->rdma_quad || !in_q))
            tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[p]);
        if (ctx->fds[p] >= 0 && dc_set_nonblock(ctx->fds[p], 1u))
            DC_IOF();
    }
    return SPARK_STATUS_OK;
}

static SparkStatus tb5_connect_mesh(Tb5Context *ctx, const char *const *hosts, uint16_t base_port)
{
	DcAuthSpec auth = {TB5_RDMA_MAGIC, ctx->degree, ctx->rank, base_port, 0u, hosts, ctx->peer_ips, ctx->fallback_ips};
	int32_t lfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	uint32_t exp = 0u, lc = 0u;
	memset(lfds, -1, sizeof lfds);
	for (uint32_t p = ctx->rank + 1u; p < ctx->degree; p++)
		exp += !tb5_is_missing_edge(ctx, ctx->rank, p);
	if (exp) {
		lc = tb5_open_listeners(ctx, (uint16_t)(base_port + ctx->rank), lfds);
		if (!lc)
			DC_IOF();
	}
	SP_FOR(p, ctx->rank) {
		if (tb5_is_missing_edge(ctx, ctx->rank, p))
			continue;
		ctx->fds[p] = tb5_connect_peer(ctx, p, (uint16_t)(base_port + p), &auth);
		if (ctx->fds[p] < 0) {
			tb5_close_listeners(lfds, lc);
			DC_IOF();
		}
	}
	SparkStatus st = tb5_accept_mesh_peers(ctx, lfds, lc, exp, &auth);
	tb5_close_listeners(lfds, lc);
	return st ? st : tb5_finalize_mesh_rdma(ctx);
}

static SparkStatus tb5_post_peer_chunks(Tb5Context *ctx, const Tb5RdmaOp *op,
	uint32_t peer, uint64_t base_off, uint32_t chunks)
{
	Tb5RdmaPeer *rp = &ctx->rdma[peer];
	uint64_t po = (uint64_t)peer * op->stride;
	SP_FOR(c, chunks) {
		uint64_t off = base_off + (uint64_t)c * TB5_RDMA_SLOT;
		size_t len = (size_t)(op->bytes - off < TB5_RDMA_SLOT ? op->bytes - off : TB5_RDMA_SLOT);
		memcpy(rp->send_buf[c], op->in_base + po + off, len);
		if (tb5_post_send_slot(&ctx->verbs, rp, c, (uint32_t)len))
			DC_IOF();
	}
	return SPARK_STATUS_OK;
}

static SparkStatus tb5_drain_peer_wave(Tb5Context *ctx, const Tb5RdmaOp *op,
	const uint32_t pc[2], uint64_t base_off, uint32_t sr[2])
{
	uint32_t peer = pc[0], ch = pc[1], pr = sr[1], lim[2] = {ch, ch};
	if (sr[0] >= ch && sr[1] >= ch)
		return SPARK_STATUS_OK;
	if (tb5_poll_peer_cq(&ctx->verbs, &ctx->rdma[peer], lim, &sr[0], &sr[1]))
		DC_IOF();
	for (uint32_t c = pr; c < sr[1]; c++) {
		if (Tb5RdmaDrainRecv(&ctx->verbs, &ctx->rdma[peer], op, peer, base_off + (uint64_t)c * TB5_RDMA_SLOT))
			DC_IOF();
	}
	return SPARK_STATUS_OK;
}

static SparkStatus Tb5RdmaWave(Tb5Context *ctx, const Tb5RdmaOp *op, uint64_t base_off, uint32_t chunks)
{
	uint32_t sr[SPARK_DEVICE_COLLECTIVE_MAX_RANKS][2] = {{0}}, rem = 0u;
	uint64_t dl = dc_now_ms() + (uint64_t)TB5_POLL_TIMEOUT_MS;
	SP_FOR(p, ctx->degree) {
		if (p == ctx->rank || ctx->fds[p] < 0 || !(op->mask & (1u << p))) {
			sr[p][0] = sr[p][1] = chunks;
			continue;
		}
		if (tb5_post_peer_chunks(ctx, op, p, base_off, chunks))
			DC_IOF();
		rem += 2u * chunks;
	}
	while (rem) {
		if (atomic_load(&ctx->aborted) || dc_now_ms() >= dl)
			DC_IOF();
		SP_FOR(p, ctx->degree) {
			uint32_t b = sr[p][0] + sr[p][1], pc[2] = {p, chunks};
			if (tb5_drain_peer_wave(ctx, op, pc, base_off, sr[p]))
				DC_IOF();
			rem -= (sr[p][0] + sr[p][1]) - b;
		}
	}
	return SPARK_STATUS_OK;
}

static uint32_t tb5_build_poll(const Tb5Context *ctx, const Tb5PeerTransfer *xf,
	struct pollfd *pfds, uint32_t *map)
{
	uint32_t n = 0u;
	pfds[n++] = (struct pollfd){.fd = ctx->abort_pipe[0], .events = POLLIN};
	SP_FOR(p, ctx->degree) {
		int16_t ev = ctx->fds[p] >= 0 ? dc_xfer_events(&xf[p]) : 0;
		if (ev) {
			map[n] = p;
			pfds[n++] = (struct pollfd){.fd = ctx->fds[p], .events = ev};
		}
	}
	return n;
}

static SparkStatus Tb5PollRound(Tb5Context *ctx, Tb5PeerTransfer *xf)
{
    struct pollfd pfds[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
    uint32_t map[SPARK_DEVICE_COLLECTIVE_MAX_RANKS + 1u];
    for (;;) {
        if (atomic_load(&ctx->aborted))
            DC_IOF();
        uint32_t n = tb5_build_poll(ctx, xf, pfds, map);
        if (n == 1u)
            return SPARK_STATUS_OK;
        int32_t rdy = poll(pfds, n, TB5_POLL_TIMEOUT_MS);
        if (rdy < 0 && errno == EINTR)
            continue;
        if (rdy <= 0 || (pfds[0].revents & POLLIN))
            DC_IOF();
        for (uint32_t i = 1u; i < n; i++)
            if (dc_handle_xfer_poll(ctx->fds[map[i]], pfds[i].revents, &xf[map[i]]))
                DC_IOF();
    }
}

static SparkStatus tb5_ensure_buffers(Tb5Context *ctx, uint64_t in_n, uint64_t out_n,
	uint64_t rel_n, uint32_t stg)
{
	SparkDeviceBuffer *bs[4] = {&ctx->stage_in, &ctx->stage_out, &ctx->relay_u, &ctx->relay_v};
	uint64_t ns[4] = {stg ? in_n : 0u, stg ? out_n : 0u, rel_n, rel_n};
	SP_FOR(i, 4u) {
		SparkStatus st = dc_grow_buf(bs[i], ns[i], "tb5");
		if (st)
			return st;
	}
	return SPARK_STATUS_OK;
}

#define tb5_stripe_bounds(b, rc, k, o, l) (*(o) = ((b) * (k)) / (rc), *(l) = ((b) * ((k) + 1u)) / (rc) - *(o))

static void tb5_attach_scatter_stripes(const Tb5Context *ctx, const uint8_t *in_b,
	const uint64_t geom[2], Tb5PeerTransfer *xf)
{
	uint64_t off = 0u, len = 0u;
	if (ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v) {
		uint32_t tgt = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		const uint8_t *pay = in_b + (uint64_t)tgt * geom[0];
		SP_FOR(k, ctx->relay_count) {
			tb5_stripe_bounds(geom[1], ctx->relay_count, k, &off, &len);
			xf[ctx->relays[k]].send_b = pay + off;
			xf[ctx->relays[k]].send_b_len = len;
		}
	} else if (ctx->relay_index >= 0) {
		tb5_stripe_bounds(geom[1], ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xf[ctx->missing_u].recv_b = (uint8_t *)ctx->relay_u.host;
		xf[ctx->missing_u].recv_b_len = len;
		xf[ctx->missing_v].recv_b = (uint8_t *)ctx->relay_v.host;
		xf[ctx->missing_v].recv_b_len = len;
	}
}

static void tb5_prep_scatter_relay(const Tb5Context *ctx, const uint8_t *in_b, uint8_t *out_b,
	const uint64_t geom[2], Tb5PeerTransfer *xf)
{
	memset(xf, 0, sizeof *xf * ctx->degree);
	SP_FOR(p, ctx->degree) {
		if (ctx->fds[p] >= 0)
			xf[p] = (Tb5PeerTransfer){
				.send_a = in_b + (uint64_t)p * geom[0], .send_a_len = geom[1],
				.recv_a = out_b + (uint64_t)p * geom[1], .recv_a_len = geom[1]
			};
	}
	if (ctx->missing_u != UINT32_MAX && ctx->relay_count)
		tb5_attach_scatter_stripes(ctx, in_b, geom, xf);
}

static void tb5_prep_gather_relay(const Tb5Context *ctx, uint8_t *out_b, uint64_t bytes, Tb5PeerTransfer *xf)
{
	uint64_t off = 0u, len = 0u;
	memset(xf, 0, sizeof *xf * ctx->degree);
	if (ctx->rank == ctx->missing_u || ctx->rank == ctx->missing_v) {
		uint32_t src = ctx->rank == ctx->missing_u ? ctx->missing_v : ctx->missing_u;
		SP_FOR(k, ctx->relay_count) {
			tb5_stripe_bounds(bytes, ctx->relay_count, k, &off, &len);
			xf[ctx->relays[k]].recv_a = out_b + (uint64_t)src * bytes + off;
			xf[ctx->relays[k]].recv_a_len = len;
		}
	} else if (ctx->relay_index >= 0) {
		tb5_stripe_bounds(bytes, ctx->relay_count, (uint32_t)ctx->relay_index, &off, &len);
		xf[ctx->missing_v].send_a = (const uint8_t *)ctx->relay_u.host;
		xf[ctx->missing_v].send_a_len = len;
		xf[ctx->missing_u].send_a = (const uint8_t *)ctx->relay_v.host;
		xf[ctx->missing_u].send_a_len = len;
	}
}

static SparkStatus tb5_run_transport(Tb5Context *ctx, const uint8_t *in_b, uint8_t *out_b,
	uint64_t stride, uint64_t bytes)
{
	Tb5PeerTransfer xf[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	if (ctx->rdma_active) {
		const Tb5RdmaOp all_op = {~(1u << ctx->rank), 0u, in_b, out_b, stride, bytes};
		return Tb5RdmaMasked(ctx, &all_op);
	}
	if (ctx->degree == 8u && !stride && ctx->missing_u == UINT32_MAX)
		return Tb5ExchangeQuad(ctx, in_b, out_b, bytes, xf);
	const uint64_t geom[2] = {stride, bytes};
	tb5_prep_scatter_relay(ctx, in_b, out_b, geom, xf);
	SparkStatus st = Tb5PollRound(ctx, xf);
	if (!st && ctx->missing_u != UINT32_MAX && ctx->relay_count) {
		tb5_prep_gather_relay(ctx, out_b, bytes, xf);
		st = Tb5PollRound(ctx, xf);
	}
	return st;
}

static SparkStatus Tb5Exchange(SPARK_COLLECTIVE_EXCHANGE_PARAMS)
{
	Tb5Context *ctx = (Tb5Context *)context;
	void *di = 0, *do_p = 0;
	if (!ctx || rank != ctx->rank || !bytes || ((bytes | source_stride) >> 40u))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!local.buffer || !lanes.buffer)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	uint64_t in_n = bytes + (uint64_t)(ctx->degree - 1u) * source_stride, out_n = (
	    uint64_t)ctx->degree * bytes;
	uint64_t rel_n = ctx->relay_count ? (bytes / ctx->relay_count) + 1u : 0u;
	uint32_t zc = !SparkDeviceHostOf(local, in_n, &di) && !SparkDeviceHostOf(lanes, out_n, &do_p);
	zc = zc && di && do_p;
	SparkStatus st = tb5_ensure_buffers(ctx, in_n, out_n, rel_n, !zc);
	if (!st && !zc) {
		if (!queue)
			SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
		st = SparkDeviceCopy(queue, (SparkDeviceRange){&ctx->stage_in, 0u}, local, in_n);
	}
	if (!st && queue)
		st = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	if (st)
		return st;
	const uint8_t *in_b = zc ? (const uint8_t *)di : (const uint8_t *)ctx->stage_in.host;
	uint8_t *out_b = zc ? (uint8_t *)do_p : (uint8_t *)ctx->stage_out.host;
	memcpy(out_b + (uint64_t)rank * bytes, in_b + (uint64_t)rank * source_stride, (size_t)bytes);
	st = tb5_run_transport(ctx, in_b, out_b, source_stride, bytes);
	return (!st && !zc) ? SparkDeviceCopy(queue, lanes, (SparkDeviceRange){&ctx->stage_out, 0u}, out_n) : st;
}

static void Tb5Abort(void *context)
{
	Tb5Context *ctx = (Tb5Context *)context;
	uint8_t b = 1u;
	if (!ctx)
		return;
	atomic_store(&ctx->aborted, 1u);
	if (ctx->abort_pipe[1] >= 0) {
		ssize_t w = write(ctx->abort_pipe[1], &b, 1u);
		(void)w;
	}
}

SparkStatus SparkTb5CollectiveCreate(SparkDeviceCollective *collective,
	uint32_t degree, uint32_t rank, const char *const *hosts, uint16_t base_port)
{
	char sec[256];
	size_t slen = 0u;
	if (!dc_create_args_ok(collective, degree, rank, hosts, base_port))
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if (!dc_resolve_secret(sec, &slen))
		DC_IOF();
	memset(sec, 0, sizeof sec);
	Tb5Context *ctx = tb5_claim_ctx();
	if (!ctx)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	ctx->degree = degree;
	ctx->rank = rank;
	if (pipe(ctx->abort_pipe)) {
		atomic_store(&ctx->in_use, 0u);
		DC_IOF();
	}
	dc_set_nonblock(ctx->abort_pipe[0], 1u);
	dc_set_nonblock(ctx->abort_pipe[1], 1u);
	const char *ft = getenv("SPARK_TB5_FORCE_TCP");
	ctx->force_tcp = ft && !strcmp(ft, "1");
	SP_FOR(p, degree) {
		tb5_copy_str(ctx->peer_ips[p], 64u, hosts[p]);
		tb5_copy_str(ctx->fallback_ips[p], 64u, hosts[p]);
	}
	tb5_load_topology_json(ctx, hosts);
	tb5_add_local_ip(ctx, hosts[rank]);
	tb5_parse_chord_overrides(ctx, getenv("SPARK_TB5_CHORD_HOSTS"));
	tb5_parse_missing_chord(ctx, getenv("SPARK_TB5_MISSING_CHORD"));
	if (!ctx->force_tcp)
		tb5_probe_verbs(&ctx->verbs);
	SparkStatus st = tb5_connect_mesh(ctx, hosts, base_port);
	if (st) {
		collective->context = ctx;
		SparkTb5CollectiveDestroy(collective);
		return st;
	}
	*collective = (SparkDeviceCollective){ctx, degree, Tb5Exchange, Tb5Abort};
	return SPARK_STATUS_OK;
}

void SparkTb5CollectiveDestroy(SparkDeviceCollective *collective)
{
	if (!collective || !collective->context)
		return;
	Tb5Context *ctx = (Tb5Context *)collective->context;
	SparkDeviceBuffer *bs[4] = {&ctx->stage_in, &ctx->stage_out, &ctx->relay_u, &ctx->relay_v};
	SP_FOR(i, SPARK_DEVICE_COLLECTIVE_MAX_RANKS) {
		tb5_free_rdma_peer(&ctx->verbs, &ctx->rdma[i]);
		if (ctx->fds[i] >= 0)
			close(ctx->fds[i]);
	}
	SP_FOR(i, 2u) {
		if (ctx->abort_pipe[i] >= 0)
			close(ctx->abort_pipe[i]);
	}
	SP_FOR(i, 4u) {
		if (bs[i]->handle)
			SparkDeviceFree(bs[i]);
	}
	if (ctx->verbs.handle)
		(void)dlclose(ctx->verbs.handle);
	atomic_store(&ctx->in_use, 0u);
	memset(collective, 0, sizeof *collective);
}
