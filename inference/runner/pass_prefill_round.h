#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_ROUND_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_ROUND_H
#include "inference/runner/pass_prefill_types.h"
#include <inttypes.h>
#include <time.h>

typedef struct LmPassRoundReq
{
	void *stream;
	uint32_t op;
	uint32_t rows;
	uint32_t row_e;
	const void *send;
	void *recv;
} LmPassRoundReq;

typedef struct LmPassRoundBlock
{
	void *stream;
	uint32_t op;
	uint32_t first;
	uint32_t cnt;
	uint32_t row_e;
	uint32_t peers;
	uint64_t rb;
	uint64_t pitch;
	const uint8_t *send;
	uint8_t *recv;
} LmPassRoundBlock;

static inline uint32_t LmPassOutPeers(uint32_t op)
{
	if ( op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER ||
		op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL )
		return LM_PASS_RANKS;
	return op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_PAIR_GATHER ? 2u : 1u;
}

static inline uint32_t LmPassFindMismatch(
	const LmPassRoundContext *rd, uint32_t in_peers, uint32_t out_peers)
{
	const uint64_t recv_off = LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS;
	const uint32_t base = out_peers == 2u ? (rd->rank & ~1u) : 0u;
	const uint32_t col = in_peers == 1u ? 0u : rd->rank;
	uint32_t peer;
	for ( peer = 0u; peer < out_peers; peer++ )
	{
		uint64_t exp_idx = LM_PASS_RANKS + (uint64_t)(base + peer) * LM_PASS_RANKS + col;
		if ( rd->sums_host[recv_off + peer] != rd->sums_host[exp_idx] )
			return base + peer;
	}
	return UINT32_MAX;
}

static inline SparkStatus LmPassPullLandingSums(
	LmPassRoundContext *rd, SparkGpuStream sm, uint8_t *land, uint64_t w, uint32_t out_peers)
{
	const uint64_t sum_off = LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS;
	const size_t cb = (size_t)(2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS) * sizeof(uint64_t);
	if ( AllReduceSkl2_runner_pass_sum_u64(
		out_peers, 1u, 1u, 0u, 1u, sm, land, w, w, rd->sums + sum_off) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	if ( SparkGpuMemcpyAsync(rd->sums_host, rd->sums, cb, SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	return SparkGpuStreamSynchronize(sm) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
}

static inline SparkStatus LmPassVerifyLanding(
	LmPassRoundContext *rd, const LmPassRoundBlock *b, uint8_t *land, uint64_t w, uint32_t out_peers)
{
	SparkGpuStream sm = (SparkGpuStream)b->stream;
	uint32_t att;
	for ( att = 0u; ; att++ )
	{
		uint32_t bad;
		SparkStatus st = LmPassPullLandingSums(rd, sm, land, w, out_peers);
		if ( st != SPARK_STATUS_OK )
			return st;
		bad = LmPassFindMismatch(rd, b->peers, out_peers);
		if ( bad == UINT32_MAX )
		{
			rd->late += att != 0u ? 1u : 0u;
			return SPARK_STATUS_OK;
		}
		rd->mismatches += att == 0u ? 1u : 0u;
		if ( att >= 2000u )
		{
			fprintf(stderr,
				"%s: streamed exchange op=%u rows=%u: the block from rank %u does not match its sender's checksum after 2 s\n",
				rd->tag, b->op, b->cnt, bad);
			return SPARK_STATUS_VALIDATION_FAILED;
		}
		nanosleep(&(const struct timespec){0, 1000000}, 0);
	}
}

static inline SparkStatus LmPassRoundChunk(LmPassRoundContext *rd, const LmPassRoundBlock *b)
{
	const uint32_t ring = rd->next_stage++ % LM_PASS_ROUND_RING;
	const uint32_t flags = SPARK_STAGE_RUNNER_ROUND_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE;
	const uint32_t out_peers = LmPassOutPeers(b->op);
	const uint64_t w = (uint64_t)b->cnt * b->rb;
	SparkGpuStream sm = (SparkGpuStream)b->stream;
	uint8_t *stg = rd->send_stage[ring];
	uint8_t *land = rd->receive_stage[ring];
	SparkStatus st;
	if ( SparkGpuMemcpy2DAsync(
		stg, (size_t)w, b->send + (uint64_t)b->first * b->rb, (size_t)b->pitch,
		(size_t)w, b->peers, SPARK_GPU_COPY_DEVICE_TO_DEVICE, sm) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_IO_ERROR;
	if ( AllReduceSkl2_runner_pass_sum_u64(
		b->peers, 1u, 1u, 0u, 1u, sm, stg, w, w, rd->sums) != SPARK_GPU_SUCCESS )
		return SPARK_STATUS_INTERNAL_ERROR;
	st = rd->services->round(
		rd->services->context, b->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		flags, 1u, 4u * LM_PASS_RANKS, rd->sums, rd->sums + LM_PASS_RANKS);
	if ( st == SPARK_STATUS_OK )
		st = rd->services->round(rd->services->context, b->stream, b->op, flags, b->cnt, b->row_e, stg, land);
	if ( st == SPARK_STATUS_OK && out_peers > 1u )
		st = LmPassVerifyLanding(rd, b, land, w, out_peers);
	if ( st == SPARK_STATUS_OK &&
		SparkGpuMemcpy2DAsync(
			b->recv + (uint64_t)b->first * b->rb, (size_t)b->pitch, land,
			(size_t)w, (size_t)w, out_peers, SPARK_GPU_COPY_DEVICE_TO_DEVICE, sm) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	return st;
}

static inline SparkStatus LmPassSplitRows(const LmPassRoundContext *rd, uint32_t *rows, uint32_t *row_e)
{
	uint32_t spl;
	if ( *row_e == 0u || rd->row_elements == 0u || rd->max_rows == 0u )
		return SPARK_STATUS_INVALID_ARGUMENT;
	spl = 1u + (*row_e - 1u) / rd->row_elements;
	while ( (*row_e % spl) != 0u )
		spl++;
	if ( (uint64_t)(*rows) * spl > UINT32_MAX )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	*rows *= spl;
	*row_e /= spl;
	return SPARK_STATUS_OK;
}

static inline int32_t LmPassRoundReady(const LmPassRoundContext *rd, uint64_t rb)
{
	if ( rd->send_stage[LM_PASS_ROUND_RING - 1u] == 0 || rd->receive_stage[LM_PASS_ROUND_RING - 1u] == 0 )
		return 0;
	return rd->sums_host != 0 && rb <= LM_PASS_ROUND_BLOCK_BYTES ? 1 : 0;
}

static inline void LmPassRoundFail(LmPassRoundContext *rd, SparkStatus st)
{
	if ( rd->status == SPARK_STATUS_OK )
		rd->status = st;
}

static inline void LmPassFillBlock(
	LmPassRoundBlock *b, const LmPassRoundReq *req, uint32_t f, uint32_t rows, uint32_t blk)
{
	const uint32_t rem = rows - f;
	b->stream = req->stream;
	b->op = req->op;
	b->first = f;
	b->cnt = rem < blk ? rem : blk;
	b->peers = req->op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL ? LM_PASS_RANKS : 1u;
	b->send = (const uint8_t *)req->send;
	b->recv = (uint8_t *)req->recv;
}

static inline void (LmPassRound)(void *ctx, const LmPassRoundReq *req)
{
	LmPassRoundContext *rd = (LmPassRoundContext *)ctx;
	uint32_t rows, row_e, blk, f;
	uint64_t rb, br;
	SparkStatus st;
	if ( rd == 0 || req == 0 || req->rows == 0u )
		return;
	if ( rd->services == 0 || rd->services->round == 0 )
		return;
	rows = req->rows;
	row_e = req->row_e;
	st = LmPassSplitRows(rd, &rows, &row_e);
	if ( st != SPARK_STATUS_OK )
	{
		LmPassRoundFail(rd, st);
		return;
	}
	rb = (uint64_t)row_e * sizeof(uint16_t);
	if ( LmPassRoundReady(rd, rb) == 0 )
	{
		LmPassRoundFail(rd, SPARK_STATUS_CAPACITY_EXCEEDED);
		return;
	}
	br = LM_PASS_ROUND_BLOCK_BYTES / rb;
	br = br != 0u ? br : 1u;
	blk = (uint32_t)(br < rd->max_rows ? br : rd->max_rows);
	for ( f = 0u; f < rows && rd->status == SPARK_STATUS_OK; f += blk )
	{
		LmPassRoundBlock b;
		LmPassFillBlock(&b, req, f, rows, blk);
		b.row_e = row_e;
		b.rb = rb;
		b.pitch = (uint64_t)rows * rb;
		st = LmPassRoundChunk(rd, &b);
		if ( st != SPARK_STATUS_OK )
			LmPassRoundFail(rd, st);
	}
}

#define LmPassRoundCall(ctx, sm, op, rows, row_e, send, recv) \
	(LmPassRound)((ctx), &(const LmPassRoundReq){(sm), (op), (rows), (row_e), (send), (recv)})

#define LmPassRound LmPassRoundCall

#endif
