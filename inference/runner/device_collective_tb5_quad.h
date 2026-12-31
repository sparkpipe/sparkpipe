#ifndef SPARKPIPE_DEVICE_COLLECTIVE_TB5_QUAD_H
#define SPARKPIPE_DEVICE_COLLECTIVE_TB5_QUAD_H

#include "inference/runner/device_collective_tb5_mesh.h"

typedef struct {
	uint32_t mask, single_dst;
	const uint8_t *in_base;
	uint8_t *out_base;
	uint64_t stride, bytes;
} Tb5RdmaOp;

static SparkStatus Tb5RdmaWave(Tb5Context *ctx, const Tb5RdmaOp *op, uint64_t base_off, uint32_t chunks);
static SparkStatus Tb5PollRound(Tb5Context *ctx, Tb5PeerTransfer *xfers);

static SparkStatus Tb5RdmaMasked(Tb5Context *ctx, const Tb5RdmaOp *op)
{
	uint64_t step = (uint64_t)TB5_RDMA_DEPTH * TB5_RDMA_SLOT;
	SparkStatus st = SPARK_STATUS_OK;
	for (uint64_t off = 0u; off < op->bytes && !st; off += step) {
		uint64_t rem = op->bytes - off;
		uint32_t ch = rem >= step ? TB5_RDMA_DEPTH : (uint32_t)((rem + TB5_RDMA_SLOT - 1u) / TB5_RDMA_SLOT);
		st = Tb5RdmaWave(ctx, op, off, ch);
	}
	return st;
}

static SparkStatus Tb5RdmaDrainRecv(const Tb5VerbsApi *a, Tb5RdmaPeer *rp,
	const Tb5RdmaOp *op, uint32_t peer, uint64_t base_off)
{
	uint32_t sl = rp->slot % TB5_RDMA_RQ_SLOTS;
	size_t len = (size_t)(op->bytes - base_off < TB5_RDMA_SLOT ? op->bytes - base_off : TB5_RDMA_SLOT);
	uint64_t dst = op->single_dst ? 0u : (uint64_t)peer * op->bytes;
	if (rp->recv_bytes[sl] != (uint32_t)len)
		DC_IOF();
	memcpy(op->out_base + dst + base_off, rp->recv_buf[sl], len);
	rp->slot = (rp->slot + 1u) % TB5_RDMA_RQ_SLOTS;
	if (tb5_post_recv(a, rp, sl))
		DC_IOF();
	return SPARK_STATUS_OK;
}

static uint32_t Tb5ProbeQuadConsensus(Tb5Context *ctx)
{
	uint32_t qb = ctx->rank & ~3u, pt = ctx->rank ^ 4u;
	if (ctx->degree != 8u || ctx->missing_u != UINT32_MAX)
		return 0u;
	uint8_t ok = ctx->rdma[pt].active ? 1u : 0u;
	for (uint32_t p = qb; ok && p < qb + 4u; p++) {
		if (p != ctx->rank && !ctx->rdma[p].active)
			ok = 0u;
	}
	uint8_t all = ok;
	SP_FOR(p, ctx->degree) {
		uint8_t rem = 0u;
		if (ctx->fds[p] >= 0 && (!tb5_exchange_bytes(ctx->fds[p], ctx->rank < p, &ok, &rem, 1u) || !rem))
			all = 0u;
	}
	return all;
}

static SparkStatus Tb5ExchangeQuad(Tb5Context *ctx, const uint8_t *in_b, uint8_t *out_b,
	uint64_t bytes, Tb5PeerTransfer *xf)
{
	uint32_t qb = ctx->rank & ~3u, pt = ctx->rank ^ 4u;
	uint8_t *my_q = out_b + (uint64_t)qb * bytes, *ot_q = out_b + (uint64_t)(qb ^ 4u) * bytes;
	if (ctx->rdma_quad) {
		const Tb5RdmaOp p1 = {(0xfu << qb) & ~(1u << ctx->rank), 0u, in_b, out_b, 0u, bytes};
		const Tb5RdmaOp p2 = {1u << pt, 1u, my_q, ot_q, 0u, 4u * bytes};
		SparkStatus st = Tb5RdmaMasked(ctx, &p1);
		return st ? st : Tb5RdmaMasked(ctx, &p2);
	}
	memset(xf, 0, sizeof *xf * ctx->degree);
	for (uint32_t p = qb; p < qb + 4u; p++) {
		if (p != ctx->rank)
			xf[p] = (Tb5PeerTransfer){.send_a = in_b, .send_a_len = bytes,
				.recv_a = out_b + (uint64_t)p * bytes, .recv_a_len = bytes};
	}
	SparkStatus st = Tb5PollRound(ctx, xf);
	if (st)
		return st;
	memset(xf, 0, sizeof *xf * ctx->degree);
	xf[pt] = (Tb5PeerTransfer){.send_a = my_q, .send_a_len = 4u * bytes,
		.recv_a = ot_q, .recv_a_len = 4u * bytes};
	return Tb5PollRound(ctx, xf);
}

#endif
