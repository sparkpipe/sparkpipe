#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_QUAD_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_QUAD_H

typedef struct Tb5RdmaOp {
	uint32_t mask;
	uint32_t single_dst;
	const uint8_t *in_base;
	uint8_t *out_base;
	uint64_t stride;
	uint64_t bytes;
} Tb5RdmaOp;

static SparkStatus Tb5RdmaWave(Tb5Context *ctx, const Tb5RdmaOp *op, uint64_t base_off, uint32_t chunks);
static SparkStatus Tb5PollRound(Tb5Context *ctx, Tb5PeerTransfer *xfers);

static SparkStatus Tb5RdmaMasked(Tb5Context *ctx, const Tb5RdmaOp *op)
{
	const uint64_t step = (uint64_t)TB5_RDMA_DEPTH * TB5_RDMA_SLOT;
	SparkStatus status = SPARK_STATUS_OK;
	for (uint64_t off = 0u; off < op->bytes && status == SPARK_STATUS_OK; off += step) {
		const uint64_t rem = op->bytes - off;
		const uint32_t chunks = rem >= step ? TB5_RDMA_DEPTH : (uint32_t)((rem + TB5_RDMA_SLOT - 1u) / TB5_RDMA_SLOT);
		status = Tb5RdmaWave(ctx, op, off, chunks);
	}
	return status;
}

static SparkStatus Tb5RdmaDrainRecv(
	const Tb5VerbsApi *a, Tb5RdmaPeer *rp, const Tb5RdmaOp *op, uint32_t peer, uint64_t base_off)
{
	const uint32_t sl = rp->slot % TB5_RDMA_RQ_SLOTS;
	const size_t len = (size_t)(op->bytes - base_off < TB5_RDMA_SLOT ? op->bytes - base_off : TB5_RDMA_SLOT);
	const uint64_t dst = op->single_dst != 0u ? 0u : (uint64_t)peer * op->bytes;
	if (rp->stub_abi == 0u && rp->recv_bytes[sl] != (uint32_t)len) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	memcpy(op->out_base + dst + base_off, rp->recv_buf[sl], len);
	rp->slot = (rp->slot + 1u) % TB5_RDMA_RQ_SLOTS;
	if (tb5_post_recv(a, rp, sl) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static uint32_t Tb5ProbeQuadConsensus(Tb5Context *ctx)
{
	const uint32_t qbase = ctx->rank & ~3u, partner = ctx->rank ^ 4u;
	if (ctx->degree != 8u || ctx->missing_u != UINT32_MAX) {
		return 0u;
	}
	uint8_t local_ok = ctx->rdma[partner].active != 0u ? 1u : 0u;
	for (uint32_t p = qbase; local_ok != 0u && p < qbase + 4u; p++) {
		if (p != ctx->rank && ctx->rdma[p].active == 0u) {
			local_ok = 0u;
		}
	}
	uint8_t all_ok = local_ok;
	for (uint32_t p = 0u; p < ctx->degree; p++) {
		uint8_t rem = 0u;
		if (ctx->fds[p] >= 0 &&
				(tb5_exchange_bytes(ctx->fds[p], ctx->rank < p ? 1u : 0u, &local_ok, &rem, 1u) == 0 || rem == 0u)) {
			all_ok = 0u;
		}
	}
	return (uint32_t)all_ok;
}

static SparkStatus Tb5ExchangeQuad(
	Tb5Context *ctx, const uint8_t *in_base, uint8_t *out_base, uint64_t bytes, Tb5PeerTransfer *xfers)
{
	const uint32_t qbase = ctx->rank & ~3u, partner = ctx->rank ^ 4u;
	uint8_t *my_q = out_base + (uint64_t)qbase * bytes;
	uint8_t *other_q = out_base + (uint64_t)(qbase ^ 4u) * bytes;
	if (ctx->rdma_quad != 0u) {
		const Tb5RdmaOp p1 = {(0xfu << qbase) & ~(1u << ctx->rank), 0u, in_base, out_base, 0u, bytes};
		const Tb5RdmaOp p2 = {1u << partner, 1u, my_q, other_q, 0u, 4u * bytes};
		SparkStatus status = Tb5RdmaMasked(ctx, &p1);
		return status == SPARK_STATUS_OK ? Tb5RdmaMasked(ctx, &p2) : status;
	}
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	for (uint32_t p = qbase; p < qbase + 4u; p++) {
		if (p != ctx->rank) {
			xfers[p] = (Tb5PeerTransfer){
				.send_a = in_base, .send_a_len = bytes,
				.recv_a = out_base + (uint64_t)p * bytes, .recv_a_len = bytes
			};
		}
	}
	SparkStatus status = Tb5PollRound(ctx, xfers);
	if (status != SPARK_STATUS_OK) {
		return status;
	}
	memset(xfers, 0, sizeof(*xfers) * ctx->degree);
	xfers[partner] = (Tb5PeerTransfer){
		.send_a = my_q, .send_a_len = 4u * bytes, .recv_a = other_q, .recv_a_len = 4u * bytes
	};
	return Tb5PollRound(ctx, xfers);
}

#endif
