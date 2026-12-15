#pragma once

#include <errno.h>
#include <fcntl.h>
#include <assert.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "runtime/launch.h"
#include "inference/runner/allreduce_skl2.h"
#include "sparkpipe/spark_huge_pages.h"
#include "sparkpipe/spark_pack_window.h"
#include "sparkpipe/spark_pass_plan.h"
#include "sparkpipe/spark_stage_runner.h"
#include "sparkpipe/spark_stage_runner_model.h"
#include "sparkpipe/spark_tp_device_collective.h"
#include "sparkpipe/spark_weight_stream.h"
#include "sparkpipe/spark_weightd_attach.h"
#include "sparkpipe/spark_weightd_lazy_pack.h"
#include "sparkpipe/spark_weightd_map.h"
#include "sparkpipe/spark_gpu.h"

#define LM_PASS_RANKS SPARK_PASS_PLAN_MAX_RANKS
#define LM_PASS_MAX_LAYERS 128u
#define LM_PASS_RANGE_GAP 4096u
#define LM_PASS_HELP_MIN_SHARE 0.005
#define LM_PASS_HELP_LAYERS 6u
#define LM_PASS_STREAM_CHUNK (4u << 20)
#define LM_PASS_STREAM_DEPTH 32u
#define LM_PASS_MAX_ALLOCATIONS 160u
#define LM_PASS_GATHER_BYTES 4096u
#define LM_PASS_ROUND_BLOCK_BYTES (2u << 20)
#define LM_PASS_ROUND_RING 4u
#define LM_PASS_DIRECT_ALIGN 4096u
#define LM_PASS_DIRECT_CHUNK (64ull << 20)
#define LM_PASS_SPENT 7u
#define LM_PASS_THREADS 256u
#define LM_PASS_ASSERT static_assert

LM_PASS_ASSERT(LM_PASS_RANKS == 16u && LM_PASS_RANKS <= SPARK_WEIGHT_STREAM_MAX_RANKS && LM_PASS_RANKS <= SPARK_TP_DEVICE_COLLECTIVE_MAX_DEGREE, "every pass rank is a stream and collective rank");

typedef struct LmPassVocabSlices { const uint16_t *slice[LM_PASS_RANKS]; } LmPassVocabSlices;
LM_PASS_ASSERT(sizeof(LmPassVocabSlices) == 128u && alignof(LmPassVocabSlices) == 8u, "vocab slices blob ABI");
typedef struct LmPassVocab { const uint16_t *slice[LM_PASS_RANKS]; uint32_t slice_rows, slices, width; } LmPassVocab;

static inline int32_t LmPassEmbed(const LmPassVocab *v, const uint32_t *tok, uint16_t *hid, uint32_t rows, SparkGpuStream sm)
{
	LmPassVocabSlices sl;
	if ( v == 0 || v->slice_rows == 0u || v->slices == 0u || v->slices > LM_PASS_RANKS || v->width == 0u || (v->width * sizeof(uint16_t)) % 16u != 0u || tok == 0 || hid == 0 || rows == 0u )
		return LM_LAUNCH_ERR_SHAPE;
	memcpy(sl.slice, v->slice, sizeof(sl.slice));
	return AllReduceSkl2_runner_pass_embed_bf16(rows, 1u, 1u, 0u, 1u, sm, &sl, v->slice_rows, v->slices, v->width, tok, hid, rows) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

typedef struct LmPassRoundContext
{
	const SparkStageRunnerServices *services; const char *tag; SparkStatus status;
	uint8_t *send_stage[LM_PASS_ROUND_RING], *receive_stage[LM_PASS_ROUND_RING];
	uint32_t next_stage, rank, row_elements, max_rows;
	uint64_t *sums, *sums_host, mismatches, late;
} LmPassRoundContext;

static inline void LmPassRound(void *ctx, void *sm, uint32_t op, uint32_t rows, uint32_t row_e, const void *send, void *recv)
{
	LmPassRoundContext *rd = (LmPassRoundContext *)ctx; uint32_t spl; SparkStatus st;
	if ( rd == 0 || rd->services == 0 || rd->services->round == 0 || rows == 0u ) return;
	if ( row_e == 0u || rd->row_elements == 0u || rd->max_rows == 0u ) { if ( rd->status == SPARK_STATUS_OK ) rd->status = SPARK_STATUS_INVALID_ARGUMENT; return; }
	spl = 1u + (row_e - 1u) / rd->row_elements;
	while ( row_e % spl != 0u ) spl++;
	if ( (uint64_t)rows * spl > UINT32_MAX ) { if ( rd->status == SPARK_STATUS_OK ) rd->status = SPARK_STATUS_CAPACITY_EXCEEDED; return; }
	rows *= spl; row_e /= spl;
	const uint64_t rb = (uint64_t)row_e * sizeof(uint16_t), br = LM_PASS_ROUND_BLOCK_BYTES / rb != 0u ? LM_PASS_ROUND_BLOCK_BYTES / rb : 1u;
	const uint32_t blk = (uint32_t)(br < rd->max_rows ? br : rd->max_rows), peers = op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL ? LM_PASS_RANKS : 1u;
	if ( rd->send_stage[LM_PASS_ROUND_RING - 1u] == 0 || rd->receive_stage[LM_PASS_ROUND_RING - 1u] == 0 || rd->sums_host == 0 || rb > LM_PASS_ROUND_BLOCK_BYTES )
		{ if ( rd->status == SPARK_STATUS_OK ) rd->status = SPARK_STATUS_CAPACITY_EXCEEDED; return; }
	for ( uint32_t f = 0u; f < rows && rd->status == SPARK_STATUS_OK; f += blk )
	{
		const uint32_t cnt = rows - f < blk ? rows - f : blk, ring = rd->next_stage++ % LM_PASS_ROUND_RING;
		const uint64_t w = (uint64_t)cnt * rb, pitch = (uint64_t)rows * rb;
		uint8_t *stg = rd->send_stage[ring], *land = rd->receive_stage[ring];
		if ( SparkGpuMemcpy2DAsync(stg, (size_t)w, (const uint8_t *)send + (uint64_t)f * rb, (size_t)pitch, (size_t)w, peers, SPARK_GPU_COPY_DEVICE_TO_DEVICE, (SparkGpuStream)sm) != SPARK_GPU_SUCCESS ) { rd->status = SPARK_STATUS_IO_ERROR; return; }
		if ( AllReduceSkl2_runner_pass_sum_u64(peers, 1u, 1u, 0u, 1u, (SparkGpuStream)sm, stg, w, w, rd->sums) != SPARK_GPU_SUCCESS ) { rd->status = SPARK_STATUS_INTERNAL_ERROR; return; }
		st = rd->services->round(rd->services->context, sm, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE, 1u, 4u * LM_PASS_RANKS, rd->sums, rd->sums + LM_PASS_RANKS);
		if ( st == SPARK_STATUS_OK ) st = rd->services->round(rd->services->context, sm, op, SPARK_STAGE_RUNNER_ROUND_ALL | SPARK_STAGE_RUNNER_ROUND_NO_WIRE, cnt, row_e, stg, land);
		for ( uint32_t att = 0u; st == SPARK_STATUS_OK; att++ )
		{
			uint32_t peer, bad = UINT32_MAX;
			if ( AllReduceSkl2_runner_pass_sum_u64(LM_PASS_RANKS, 1u, 1u, 0u, 1u, (SparkGpuStream)sm, land, w, w, rd->sums + LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS) != SPARK_GPU_SUCCESS ) { st = SPARK_STATUS_INTERNAL_ERROR; break; }
			if ( SparkGpuMemcpyAsync(rd->sums_host, rd->sums, (size_t)(2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS) * sizeof(uint64_t), SPARK_GPU_COPY_DEVICE_TO_HOST, (SparkGpuStream)sm) != SPARK_GPU_SUCCESS ||
				SparkGpuStreamSynchronize((SparkGpuStream)sm) != SPARK_GPU_SUCCESS ) { st = SPARK_STATUS_IO_ERROR; break; }
			for ( peer = 0u; peer < LM_PASS_RANKS && bad == UINT32_MAX; peer++ )
				if ( rd->sums_host[LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS + peer] != rd->sums_host[LM_PASS_RANKS + (uint64_t)peer * LM_PASS_RANKS + (peers == 1u ? 0u : rd->rank)] ) bad = peer;
			if ( bad == UINT32_MAX ) { rd->late += att != 0u ? 1u : 0u; break; }
			if ( att == 0u ) rd->mismatches++;
			if ( att >= 2000u ) { fprintf(stderr, "%s: streamed exchange op=%u rows=%u: the block from rank %u does not match its sender's checksum after 2 s\n", rd->tag, op, cnt, bad); st = SPARK_STATUS_VALIDATION_FAILED; break; }
			usleep(1000u);
		}
		if ( st == SPARK_STATUS_OK && SparkGpuMemcpy2DAsync((uint8_t *)recv + (uint64_t)f * rb, (size_t)pitch, land, (size_t)w, (size_t)w, LM_PASS_RANKS, SPARK_GPU_COPY_DEVICE_TO_DEVICE, (SparkGpuStream)sm) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
		if ( st != SPARK_STATUS_OK && rd->status == SPARK_STATUS_OK ) rd->status = st;
	}
}

typedef struct LmPassTensor { uint64_t start, bytes; uint32_t expert, reserved0; } LmPassTensor;

static inline int32_t LmPassLayerRanges(const LmPassTensor *ts, uint32_t tc, SparkPackWindowLayer *rg)
{
	uint64_t *st, *en, es = UINT64_MAX, ee = 0u; uint32_t cnt = 0u, i, j, d; int32_t res = 0;
	if ( ts == 0 || rg == 0 ) return -1;
	memset(rg, 0, sizeof(*rg));
	st = (uint64_t *)calloc((size_t)tc + 1u, sizeof(uint64_t)); en = (uint64_t *)calloc((size_t)tc + 1u, sizeof(uint64_t));
	if ( st == 0 || en == 0 ) { free(st); free(en); return -1; }
	for ( i = 0u; i < tc; i++ )
	{
		const uint64_t f = ts[i].start, l = f + ts[i].bytes;
		if ( ts[i].bytes > UINT64_MAX - f ) { res = -1; break; }
		if ( ts[i].expert != 0u ) { es = f < es ? f : es; ee = l > ee ? l : ee; continue; }
		st[cnt] = f; en[cnt++] = l;
	}
	for ( i = 1u; i < cnt; i++ )
		for ( j = i; j > 0u && st[j - 1u] > st[j]; j-- )
			{ uint64_t ss = st[j], se = en[j]; st[j] = st[j - 1u]; en[j] = en[j - 1u]; st[j - 1u] = ss; en[j - 1u] = se; }
	if ( ee != 0u ) { rg->experts.offset = es; rg->experts.bytes = ee - es; }
	for ( i = 0u, d = 0u; i < cnt && res == 0; i++ )
	{
		const uint32_t cr = ee != 0u && d != 0u && rg->dense[d - 1u].offset < es && st[i] >= ee ? 1u : 0u;
		if ( ee != 0u && st[i] < ee && en[i] > es ) { res = -1; break; }
		if ( d != 0u && cr == 0u && rg->dense[d - 1u].bytes <= UINT64_MAX - LM_PASS_RANGE_GAP && st[i] - rg->dense[d - 1u].offset <= rg->dense[d - 1u].bytes + LM_PASS_RANGE_GAP )
		{ uint64_t re = rg->dense[d - 1u].offset + rg->dense[d - 1u].bytes; if ( en[i] > re ) rg->dense[d - 1u].bytes = en[i] - rg->dense[d - 1u].offset; continue; }
		if ( d == SPARK_PACK_WINDOW_MAX_DENSE_RANGES ) { res = -1; break; }
		rg->dense[d].offset = st[i]; rg->dense[d++].bytes = en[i] - st[i];
	}
	free(st); free(en); rg->dense_count = d;
	return res == 0 && (d != 0u || ee != 0u) ? 0 : -1;
}

typedef struct LmPassStep { uint32_t pass, passes; uint64_t base, pass_tokens; uint32_t rows, pass_rows; uint64_t node_first, node_tokens; uint32_t sequence_slot, reserved0; } LmPassStep;

typedef struct LmPass
{
	SparkStageRunnerStreamedPrefillConfig config; const char *tag; SparkWeightdLazyPack *lazy_pack;
	int device, partner_fd, own_fd, partner_direct_fd, own_direct_fd;
	uint32_t rank, layers, node_rows, row_align, hidden, opened, tag_counter, rows_tag, streams_experts, vocab_rows, synchronization, stream_passes, allocation_count;
	uint64_t pack_file_bytes, pass_rows_max, region_bytes, engine_bytes, rows_region_bytes, rows_block_bytes, pass_helped, dense_published, dense_released, expert_published, expert_released, stage_ready, stage_consumed, step_end_ns;
	uint8_t *bounce, *stage_bounce, *region, *rows_region, *gather_device, *dense_base[SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS][LM_PASS_RANKS];
	const uint8_t *pool, *slot_block[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	SparkWeightStream *stream, *rows_stream; SparkPackWindow window; SparkPackWindowLayer ranges[LM_PASS_MAX_LAYERS], vocab;
	uint32_t experts_per_layer[LM_PASS_MAX_LAYERS], balances[LM_PASS_MAX_LAYERS], tensor_first[LM_PASS_MAX_LAYERS + 1u], slot_source[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS];
	LmPassTensor *tensors; uint32_t *tokens, *positions, *pass_positions, *host_staging, *health;
	SparkGpuStream gather_stream, copy_stream;
	SparkGpuEvent dense_done[SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS], slot_done[SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS], marks[LM_PASS_MAX_LAYERS][3], own_marks[LM_PASS_MAX_LAYERS][2];
	float *balance_device; SparkPassBalance balance; double pass_attention[LM_PASS_RANKS];
	pthread_mutex_t lock; pthread_cond_t changed; SparkStatus stream_status; LmPassRoundContext round;
	uint64_t spent[LM_PASS_SPENT], stage_held[SPARK_PACK_WINDOW_STAGES][2], step_ns[LM_PASS_RANKS][4], step_count[LM_PASS_RANKS];
	void *allocations[LM_PASS_MAX_ALLOCATIONS];
} LmPass;

typedef struct LmPassModelLayout
{
	const char *tag; SparkWeightdLazyPack *lazy_pack; const char *own_pack_path; uint64_t pack_file_bytes;
	int device; uint32_t rank, layers, row_align, hidden, row_elements, round_rows;
	const LmPassTensor *tensors; const uint32_t *tensor_first, *experts_per_layer, *balances;
	uint64_t vocab_offset, vocab_bytes; uint32_t vocab_rows; uint64_t rows_block_bytes;
} LmPassModelLayout;

typedef struct LmPassModelOps
{
	SparkStatus (*begin)(void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request, uint64_t padded_keys, SparkGpuStream stream);
	SparkStatus (*pass_begin)(void *model, LmPass *p, const LmPassStep *step, SparkGpuStream stream);
	uint64_t (*help_capacity)(const void *model);
	void (*help_changed)(void *model, LmPass *p);
	uint16_t *(*hidden)(const void *model);
	SparkStatus (*layer)(void *model, LmPass *p, uint32_t layer, uint64_t dense_item, uint64_t *expert_item, uint32_t rows, uint32_t multiprocessors, SparkGpuStream stream);
	void (*pass_report)(void *model, LmPass *p, uint32_t pass);
	SparkStatus (*end)(void *model, LmPass *p, const SparkStageRunnerStreamedPrefill *request, SparkGpuStream stream);
} LmPassModelOps;

static inline void *LmPassAllocBytes(LmPass *p, uint64_t count, size_t elem_size)
{
	void *ptr = 0; uint64_t bytes;
	if ( p->allocation_count >= LM_PASS_MAX_ALLOCATIONS || (elem_size != 0u && (count > (UINT64_MAX - 256u) / elem_size || count * elem_size + 256u > SIZE_MAX)) ) return 0;
	bytes = count * elem_size + 256u;
	if ( SparkGpuMalloc(&ptr, bytes) != SPARK_GPU_SUCCESS ) return 0;
	if ( SparkGpuMemset(ptr, 0, bytes) != SPARK_GPU_SUCCESS ) { SparkGpuFree(ptr); return 0; }
	p->allocations[p->allocation_count++] = ptr; p->engine_bytes += bytes;
	return ptr;
}
#define LM_PASS_ALLOC(p, T, count) ((T *)LmPassAllocBytes((p), (count), sizeof(T)))

static inline uint64_t LmPassNowNs(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }

static inline SparkStatus LmPassCopyTensor(const LmPass *p, uint64_t start, uint64_t bytes, uint64_t off, uint64_t len, uint8_t *dst)
{
	if ( bytes > UINT64_MAX - start || len > UINT64_MAX - off ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	const uint64_t f = start > off ? start : off, l = start + bytes < off + len ? start + bytes : off + len; const void *sl = 0;
	if ( f >= l ) return SPARK_STATUS_OK;
	if ( SparkWeightdLazyPackSlice(p->lazy_pack, start, bytes, &sl) != SPARK_STATUS_OK || sl == 0 ||
		SparkGpuMemcpyAsync(dst + (f - off), (const uint8_t *)sl + (f - start), (size_t)(l - f), SPARK_GPU_COPY_DEFAULT, p->copy_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(p->copy_stream) != SPARK_GPU_SUCCESS )
		{ fprintf(stderr, "%s: streamed prefill cannot read the own tensor at %llu (%llu bytes) from the spine\n", p->tag, (unsigned long long)start, (unsigned long long)bytes); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassPreadSpan(int fd, uint64_t off, uint64_t bytes, uint8_t *dst, uint64_t chunk)
{
	if ( off > (uint64_t)INT64_MAX || bytes > (uint64_t)INT64_MAX - off ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint64_t done = 0u; done < bytes; )
	{
		ssize_t g = pread(fd, dst + done, (size_t)(bytes - done < chunk ? bytes - done : chunk), (off_t)(off + done));
		if ( g < 0 && errno == EINTR ) continue;
		if ( g <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (uint64_t)g;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassPread(int fd, int dfd, uint8_t *bnc, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	if ( off > (uint64_t)INT64_MAX || bytes > (uint64_t)INT64_MAX - off ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( dfd < 0 || bnc == 0 ) { SparkStatus s = LmPassPreadSpan(fd, off, bytes, dst, 1ull << 30); (void)posix_fadvise(fd, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED); return s; }
	if ( ((off | bytes | (uint64_t)(uintptr_t)dst) % LM_PASS_DIRECT_ALIGN) == 0u ) return LmPassPreadSpan(dfd, off, bytes, dst, LM_PASS_DIRECT_CHUNK);
	for ( uint64_t done = 0u; done < bytes; )
	{
		const uint64_t st = (off + done) / LM_PASS_DIRECT_ALIGN * LM_PASS_DIRECT_ALIGN, sk = off + done - st;
		const uint64_t w = bytes - done < LM_PASS_DIRECT_CHUNK - sk ? bytes - done : LM_PASS_DIRECT_CHUNK - sk;
		const uint64_t sp = (sk + w + LM_PASS_DIRECT_ALIGN - 1u) / LM_PASS_DIRECT_ALIGN * LM_PASS_DIRECT_ALIGN;
		int used_fb = 0;
		for ( uint64_t got = 0u; got < sk + w; ) {
			ssize_t g = pread(dfd, bnc + got, (size_t)(sp - got), (off_t)(st + got));
			if ( g < 0 && errno == EINTR ) continue;
			if ( g <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			got += (uint64_t)g;
			if ( got < sk + w && (got % LM_PASS_DIRECT_ALIGN) != 0u ) { SparkStatus fb = LmPassPreadSpan(fd, off + done, w, dst + done, 1ull << 30); if ( fb != SPARK_STATUS_OK ) return fb; used_fb = 1; break; }
		}
		if ( !used_fb ) memcpy(dst + done, bnc + sk, (size_t)w);
		done += w;
	}
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassReadOwn(void *ctx, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	LmPass *p = (LmPass *)ctx; SparkStatus st = SPARK_STATUS_OK;
	if ( bytes > p->pack_file_bytes || off > p->pack_file_bytes - bytes ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( uint32_t l = 0u; l < p->layers; l++ )
		if ( p->ranges[l].experts.bytes != 0u && off >= p->ranges[l].experts.offset && off + bytes <= p->ranges[l].experts.offset + p->ranges[l].experts.bytes )
		{
			if ( p->pool == 0 ) { const uint64_t m = LmPassNowNs(); st = LmPassPread(p->own_fd, p->own_direct_fd, p->bounce, off, bytes, dst); p->spent[6] += LmPassNowNs() - m; return st; }
			if ( SparkGpuMemcpyAsync(dst, p->pool + off, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, p->copy_stream) != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(p->copy_stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
			return SPARK_STATUS_OK;
		}
	if ( off == p->vocab.dense[0].offset && bytes == p->vocab.dense[0].bytes ) return LmPassCopyTensor(p, off, bytes, off, bytes, dst);
	for ( uint32_t l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
		for ( uint32_t i = p->tensor_first[l]; i < p->tensor_first[l + 1u] && st == SPARK_STATUS_OK; i++ )
		{
			const LmPassTensor *t = &p->tensors[i];
			if ( t->bytes > UINT64_MAX - t->start ) { st = SPARK_STATUS_INVALID_ARGUMENT; break; }
			if ( t->start < off + bytes && t->start + t->bytes > off && !(p->ranges[l].experts.bytes != 0u && t->start >= p->ranges[l].experts.offset && t->start < p->ranges[l].experts.offset + p->ranges[l].experts.bytes) )
				st = LmPassCopyTensor(p, t->start, t->bytes, off, bytes, dst);
		}
	return st;
}

static inline SparkStatus LmPassReadPartner(void *ctx, uint64_t off, uint64_t bytes, uint8_t *dst)
{ LmPass *p = (LmPass *)ctx; const uint64_t m = LmPassNowNs(); SparkStatus s = LmPassPread(p->partner_fd, p->partner_direct_fd, p->bounce, off, bytes, dst); p->spent[6] += LmPassNowNs() - m; return s; }

static inline SparkStatus LmPassGather(void *ctx, const void *mine, void *all, uint64_t bpr)
{
	LmPass *p = (LmPass *)ctx; uint8_t *send = p->gather_device, *recv = p->gather_device + LM_PASS_GATHER_BYTES;
	if ( bpr == 0u || bpr > LM_PASS_GATHER_BYTES || (bpr % 2u) != 0u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuMemcpyAsync(send, mine, (size_t)bpr, SPARK_GPU_COPY_HOST_TO_DEVICE, p->gather_stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	LmPassRound(&p->round, (void *)p->gather_stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)(bpr / 2u), send, recv);
	if ( p->round.status != SPARK_STATUS_OK || SparkGpuMemcpyAsync(all, recv, (size_t)(bpr * LM_PASS_RANKS), SPARK_GPU_COPY_DEVICE_TO_HOST, p->gather_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(p->gather_stream) != SPARK_GPU_SUCCESS ) SPARK_FAIL(p->round.status != SPARK_STATUS_OK ? p->round.status : SPARK_STATUS_IO_ERROR);
	return SPARK_STATUS_OK;
}

static inline int LmPassOnHugePages(const LmPass *p, const void *reg, uint64_t bytes, const char *name)
{
	const uint64_t held = SparkHugePageBytes(reg, bytes);
	fprintf(stderr, "%s: the %llu-byte streamed %s holds %llu bytes of huge pages\n", p->tag, (unsigned long long)bytes, name, (unsigned long long)held);
	if ( held * 2u >= bytes ) return 1;
	fprintf(stderr, "%s: the streamed %s got only %llu of %llu bytes on huge pages, and streaming on 4 KB pages is slower through the IOMMU; free memory on this node is too fragmented\n", p->tag, name, (unsigned long long)held, (unsigned long long)bytes);
	return 0;
}

static inline void LmPassDestroyEvents(SparkGpuEvent *ev, uint32_t n) { for ( uint32_t i = 0u; i < n; i++ ) if ( ev[i] != 0 ) (void)SparkGpuEventDestroy(ev[i]); }

static inline void LmPassDestroy(LmPass *p)
{
	if ( p == 0 ) return;
	if ( p->stream != 0 ) SparkWeightStreamClose(p->stream);
	if ( p->rows_stream != 0 ) SparkWeightStreamClose(p->rows_stream);
	if ( p->region != 0 ) { (void)SparkGpuHostUnregister(p->region); free(p->region); }
	if ( p->rows_region != 0 ) { (void)SparkGpuHostUnregister(p->rows_region); free(p->rows_region); }
	if ( p->partner_fd >= 0 ) close(p->partner_fd);
	if ( p->own_fd >= 0 ) close(p->own_fd);
	if ( p->partner_direct_fd >= 0 ) close(p->partner_direct_fd);
	if ( p->own_direct_fd >= 0 ) close(p->own_direct_fd);
	free(p->bounce); free(p->stage_bounce); free(p->tensors);
	LmPassDestroyEvents(p->slot_done, SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS);
	LmPassDestroyEvents(p->dense_done, SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS);
	LmPassDestroyEvents(&p->marks[0][0], LM_PASS_MAX_LAYERS * 3u);
	LmPassDestroyEvents(&p->own_marks[0][0], LM_PASS_MAX_LAYERS * 2u);
	if ( p->copy_stream != 0 ) (void)SparkGpuStreamDestroy(p->copy_stream);
	if ( p->synchronization != 0u ) { (void)pthread_cond_destroy(&p->changed); (void)pthread_mutex_destroy(&p->lock); }
	if ( p->gather_stream != 0 ) (void)SparkGpuStreamDestroy(p->gather_stream);
	SparkGpuFreeHost(p->host_staging); SparkGpuFreeHost(p->health); SparkGpuFreeHost(p->round.sums_host);
	for ( uint32_t i = 0u; i < p->allocation_count; i++ ) SparkGpuFree(p->allocations[i]);
	p->allocation_count = 0u;
}

static inline SparkStatus LmPassBuffers(LmPass *p)
{
	const uint64_t pass = (uint64_t)LM_PASS_RANKS * p->node_rows;
	p->tokens = LM_PASS_ALLOC(p, uint32_t, p->node_rows); p->positions = LM_PASS_ALLOC(p, uint32_t, p->node_rows);
	p->pass_positions = LM_PASS_ALLOC(p, uint32_t, pass); p->gather_device = LM_PASS_ALLOC(p, uint8_t, (uint64_t)(LM_PASS_RANKS + 1u) * LM_PASS_GATHER_BYTES);
	for ( uint32_t s = 0u; s < LM_PASS_ROUND_RING; s++ ) { p->round.send_stage[s] = LM_PASS_ALLOC(p, uint8_t, (uint64_t)LM_PASS_RANKS * LM_PASS_ROUND_BLOCK_BYTES); p->round.receive_stage[s] = LM_PASS_ALLOC(p, uint8_t, (uint64_t)LM_PASS_RANKS * LM_PASS_ROUND_BLOCK_BYTES); }
	p->round.rank = p->rank; p->round.tag = p->tag; p->round.sums = LM_PASS_ALLOC(p, uint64_t, 2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS);
	if ( SparkGpuMallocHost((void **)&p->round.sums_host, (size_t)(2u * LM_PASS_RANKS + LM_PASS_RANKS * LM_PASS_RANKS) * sizeof(uint64_t)) != SPARK_GPU_SUCCESS ) p->round.sums_host = 0;
	p->balance_device = LM_PASS_ALLOC(p, float, 4u + 4u * LM_PASS_RANKS); p->pass_rows_max = pass;
	if ( SparkGpuMallocHost((void **)&p->host_staging, (size_t)(pass + 64u) * sizeof(uint32_t)) != SPARK_GPU_SUCCESS ) p->host_staging = 0;
	const size_t hb = (size_t)(p->layers + 1u) * 2u * sizeof(uint32_t);
	if ( SparkGpuHostAlloc((void **)&p->health, hb, SPARK_GPU_HOST_ALLOC_MAPPED) != SPARK_GPU_SUCCESS ) p->health = 0;
	if ( p->tokens == 0 || p->positions == 0 || p->pass_positions == 0 || p->gather_device == 0 || p->round.sums == 0 || p->round.sums_host == 0 || p->balance_device == 0 || p->host_staging == 0 || p->health == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	for ( uint32_t s = 0u; s < LM_PASS_ROUND_RING; s++ ) if ( p->round.send_stage[s] == 0 || p->round.receive_stage[s] == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassCreate(LmPass *p, const SparkStageRunnerStreamedPrefillConfig *cfg, const LmPassModelLayout *ly)
{
	uint64_t dcap, ecap = 0u; int usable = 0; SparkStatus st;
	memset(p, 0, sizeof(*p)); p->partner_fd = p->own_fd = p->partner_direct_fd = p->own_direct_fd = -1; p->tag = ly->tag;
	if ( ly->layers == 0u || ly->layers > LM_PASS_MAX_LAYERS || ly->row_align == 0u || cfg->node_rows == 0u || (cfg->node_rows % ly->row_align) != 0u || ly->hidden == 0u || ly->row_elements == 0u || ly->round_rows == 0u || ly->vocab_bytes == 0u || ly->vocab_rows == 0u || ly->tensors == 0 || ly->tensor_first == 0 )
		{ fprintf(stderr, "%s: streamed prefill needs node rows in multiples of %u, at most %u layers and a vocab slice per rank\n", ly->tag, ly->row_align, LM_PASS_MAX_LAYERS); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( cfg->dense_buffers == 0u || cfg->dense_buffers > SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS || cfg->expert_slots > SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS )
		{ fprintf(stderr, "%s: streamed prefill takes 1..%u dense buffers and up to %u expert slots (got %u and %u)\n", ly->tag, SPARK_PACK_WINDOW_MAX_DENSE_BUFFERS, SPARK_PACK_WINDOW_MAX_EXPERT_SLOTS, cfg->dense_buffers, cfg->expert_slots); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( SparkGpuDeviceGetAttribute(&usable, SPARK_GPU_ATTRIBUTE_HOST_POINTER_FOR_REGISTERED_MEMORY, ly->device) != SPARK_GPU_SUCCESS || usable == 0 )
		{ fprintf(stderr, "%s: streamed prefill needs a device that reads registered host memory at the host address\n", ly->tag); SPARK_FAIL(SPARK_STATUS_UNSUPPORTED); }
	p->config = *cfg; p->lazy_pack = ly->lazy_pack; p->pack_file_bytes = ly->pack_file_bytes; p->device = ly->device; p->rank = ly->rank; p->layers = ly->layers;
	p->node_rows = cfg->node_rows; p->row_align = ly->row_align; p->hidden = ly->hidden; p->round.row_elements = ly->row_elements; p->round.max_rows = ly->round_rows;
	p->vocab_rows = ly->vocab_rows; p->vocab.dense_count = 1u; p->vocab.dense[0].offset = ly->vocab_offset; p->vocab.dense[0].bytes = ly->vocab_bytes; p->balance.ranks = LM_PASS_RANKS;
	dcap = ly->vocab_bytes; uint32_t tc = ly->tensor_first[ly->layers];
	p->tensors = (LmPassTensor *)calloc((size_t)tc + 1u, sizeof(LmPassTensor)); if ( p->tensors == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	memcpy(p->tensors, ly->tensors, (size_t)tc * sizeof(LmPassTensor)); memcpy(p->tensor_first, ly->tensor_first, (size_t)(ly->layers + 1u) * sizeof(uint32_t));
	for ( uint32_t l = 0u; l < p->layers; l++ )
	{
		p->experts_per_layer[l] = ly->experts_per_layer[l]; p->balances[l] = ly->balances[l];
		if ( LmPassLayerRanges(p->tensors + p->tensor_first[l], p->tensor_first[l + 1u] - p->tensor_first[l], &p->ranges[l]) != 0 || (p->experts_per_layer[l] != 0u && (p->ranges[l].experts.bytes == 0u || (p->ranges[l].experts.bytes % 2u) != 0u)) )
			{ fprintf(stderr, "%s: streamed prefill cannot place layer %u of the pack in window ranges\n", p->tag, l); LmPassDestroy(p); SPARK_FAIL(SPARK_STATUS_PARSE_ERROR); }
		dcap = SparkPackWindowDenseBytes(&p->ranges[l]) > dcap ? SparkPackWindowDenseBytes(&p->ranges[l]) : dcap;
		if ( p->experts_per_layer[l] != 0u ) { ecap = p->ranges[l].experts.bytes > ecap ? p->ranges[l].experts.bytes : ecap; p->streams_experts = 1u; }
	}
	if ( p->streams_experts != 0u && (cfg->partner_pack_path == 0 || cfg->expert_slots < 2u) )
		{ fprintf(stderr, "%s: streamed prefill streams expert blocks, so it needs the partner's pack and at least 2 expert slots\n", p->tag); LmPassDestroy(p); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	if ( ly->rows_block_bytes != 0u )
	{
		p->rows_block_bytes = (ly->rows_block_bytes + (2ull << 20) - 1u) & ~((2ull << 20) - 1u); p->rows_region_bytes = 2u * (uint64_t)LM_PASS_RANKS * p->rows_block_bytes;
		p->rows_region = (uint8_t *)aligned_alloc(2ull << 20, (size_t)p->rows_region_bytes);
		if ( p->rows_region != 0 ) (void)madvise(p->rows_region, (size_t)p->rows_region_bytes, MADV_HUGEPAGE);
		if ( p->rows_region == 0 || SparkGpuHostRegister(p->rows_region, (size_t)p->rows_region_bytes, SPARK_GPU_HOST_REGISTER_DEFAULT) != SPARK_GPU_SUCCESS )
			{ fprintf(stderr, "%s: the %llu-byte streamed row exchange region could not be allocated and registered\n", p->tag, (unsigned long long)p->rows_region_bytes); free(p->rows_region); p->rows_region = 0; LmPassDestroy(p); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	}
	p->region_bytes = (SparkPackWindowRegionBytes(LM_PASS_RANKS, p->config.dense_buffers, dcap, p->streams_experts != 0u ? p->config.expert_slots : 0u, ecap) + (2ull << 20) - 1u) & ~((2ull << 20) - 1u);
	p->region = (uint8_t *)aligned_alloc(2ull << 20, (size_t)p->region_bytes);
	if ( p->region != 0 ) (void)madvise(p->region, (size_t)p->region_bytes, MADV_HUGEPAGE);
	if ( p->region == 0 || SparkGpuHostRegister(p->region, (size_t)p->region_bytes, SPARK_GPU_HOST_REGISTER_DEFAULT) != SPARK_GPU_SUCCESS )
		{ fprintf(stderr, "%s: the %llu-byte streamed weight window could not be allocated and registered\n", p->tag, (unsigned long long)p->region_bytes); free(p->region); p->region = 0; LmPassDestroy(p); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	if ( LmPassOnHugePages(p, p->region, p->region_bytes, "weight window") == 0 || (p->rows_region != 0 && LmPassOnHugePages(p, p->rows_region, p->rows_region_bytes, "row exchange region") == 0) ) { LmPassDestroy(p); SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED); }
	p->window.config.dense_capacity = dcap; p->window.config.expert_capacity = ecap;
	p->partner_fd = cfg->partner_pack_path != 0 ? open(cfg->partner_pack_path, O_RDONLY | O_CLOEXEC) : -1;
	p->own_fd = ly->own_pack_path != 0 ? open(ly->own_pack_path, O_RDONLY | O_CLOEXEC) : -1;
	p->partner_direct_fd = cfg->partner_pack_path != 0 ? open(cfg->partner_pack_path, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
	p->own_direct_fd = ly->own_pack_path != 0 ? open(ly->own_pack_path, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
	p->bounce = p->own_direct_fd >= 0 && (p->partner_direct_fd >= 0 || p->streams_experts == 0u) ? (uint8_t *)aligned_alloc(LM_PASS_DIRECT_ALIGN, (size_t)(LM_PASS_DIRECT_CHUNK + LM_PASS_DIRECT_ALIGN)) : 0;
	p->stage_bounce = p->bounce != 0 ? (uint8_t *)aligned_alloc(LM_PASS_DIRECT_ALIGN, (size_t)(LM_PASS_DIRECT_CHUNK + LM_PASS_DIRECT_ALIGN)) : 0;
	st = (p->partner_fd >= 0 || p->streams_experts == 0u) && p->own_fd >= 0 ? LmPassBuffers(p) : SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK && (SparkGpuStreamCreateWithFlags(&p->gather_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS || SparkGpuStreamCreateWithFlags(&p->copy_stream, SPARK_GPU_STREAM_NON_BLOCKING) != SPARK_GPU_SUCCESS) ) st = SPARK_STATUS_IO_ERROR;
	for ( uint32_t i = 0u; st == SPARK_STATUS_OK && i < p->config.dense_buffers; i++ ) if ( SparkGpuEventCreateWithFlags(&p->dense_done[i], SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	for ( uint32_t i = 0u; st == SPARK_STATUS_OK && i < p->config.expert_slots; i++ ) if ( SparkGpuEventCreateWithFlags(&p->slot_done[i], SPARK_GPU_EVENT_DISABLE_TIMING) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	for ( uint32_t i = 0u; st == SPARK_STATUS_OK && i < p->layers * 3u; i++ ) if ( SparkGpuEventCreate(&p->marks[i / 3u][i % 3u]) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	for ( uint32_t i = 0u; st == SPARK_STATUS_OK && i < p->layers * 2u; i++ ) if ( SparkGpuEventCreate(&p->own_marks[i / 2u][i % 2u]) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK )
	{
		if ( pthread_mutex_init(&p->lock, 0) != 0 ) st = SPARK_STATUS_INTERNAL_ERROR;
		else if ( pthread_cond_init(&p->changed, 0) != 0 ) { (void)pthread_mutex_destroy(&p->lock); st = SPARK_STATUS_INTERNAL_ERROR; }
		else p->synchronization = 1u;
	}
	if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "%s: streamed prefill resources failed status=%d (own pack %s, partner pack %s)\n", p->tag, (int)st, ly->own_pack_path != 0 ? ly->own_pack_path : "(none)", cfg->partner_pack_path != 0 ? cfg->partner_pack_path : "(none)"); LmPassDestroy(p); }
	return st;
}

static inline SparkStatus LmPassOpen(LmPass *p, const SparkStageRunnerServices *sv)
{
	SparkWeightStreamConfig sc; SparkPackWindowConfig wc; const void *pool = 0; uint32_t res = 0u; SparkStatus st;
	p->round.services = sv; p->round.status = SPARK_STATUS_OK;
	if ( p->opened != 0u ) return SPARK_STATUS_OK;
	st = p->lazy_pack != 0 && p->lazy_pack->map != 0 ? SparkWeightdMapResident(p->lazy_pack->map, SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS, &res) : SPARK_STATUS_INVALID_ARGUMENT;
	if ( st == SPARK_STATUS_OK && res != 0u ) st = SparkWeightdMapPool(p->lazy_pack->map, &pool);
	if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "%s: streamed prefill cannot ask weightd whether the own shard is resident (status=%d)\n", p->tag, (int)st); return st; }
	p->pool = res != 0u ? (const uint8_t *)pool : 0;
	fprintf(stderr, "%s: streamed prefill reads the own shard's experts from %s\n", p->tag, p->pool != 0 ? "the resident pool" : "the own pack on local NVMe");
	memset(&sc, 0, sizeof(sc)); sc.rank = p->rank; sc.ranks = LM_PASS_RANKS; sc.chunk_bytes = LM_PASS_STREAM_CHUNK; sc.depth = LM_PASS_STREAM_DEPTH;
	sc.fabric_gid_index = p->config.gid_index; sc.pair_gid_index = p->config.pair_gid_index; sc.traffic_class = p->config.traffic_class;
	sc.fabric_device = p->config.fabric_device; sc.pair_device = p->config.pair_device; sc.region = p->region; sc.region_bytes = p->region_bytes; sc.gather = LmPassGather; sc.gather_context = p;
	if ( (st = SparkWeightStreamOpen(&sc, &p->stream)) != SPARK_STATUS_OK ) { fprintf(stderr, "%s: the streamed weight stream did not open status=%d (fabric %s, pair %s)\n", p->tag, (int)st, p->config.fabric_device, p->config.pair_device); p->stream = 0; return st; }
	memset(&wc, 0, sizeof(wc)); wc.stream = p->stream; wc.region = p->region; wc.region_bytes = p->region_bytes; wc.rank = p->rank; wc.ranks = LM_PASS_RANKS;
	wc.dense_buffers = p->config.dense_buffers; wc.expert_slots = p->streams_experts != 0u ? p->config.expert_slots : 0u;
	wc.dense_capacity = p->window.config.dense_capacity; wc.expert_capacity = p->window.config.expert_capacity;
	wc.read_own = LmPassReadOwn; wc.own_context = p; wc.read_partner = p->streams_experts != 0u ? LmPassReadPartner : 0; wc.partner_context = p;
	if ( (st = SparkPackWindowInitialize(&p->window, &wc)) != SPARK_STATUS_OK ) return st;
	if ( p->rows_region != 0 )
	{
		sc.region = p->rows_region; sc.region_bytes = p->rows_region_bytes;
		if ( (st = SparkWeightStreamOpen(&sc, &p->rows_stream)) != SPARK_STATUS_OK ) { fprintf(stderr, "%s: the streamed row exchange did not open status=%d (fabric %s, pair %s)\n", p->tag, (int)st, p->config.fabric_device, p->config.pair_device); p->rows_stream = 0; return st; }
	}
	p->opened = 1u;
	return SPARK_STATUS_OK;
}

static inline uint8_t *LmPassRowsSend(const LmPass *p, uint32_t d) { return p->rows_region != 0 ? p->rows_region + (uint64_t)d * p->rows_block_bytes : 0; }
static inline uint8_t *LmPassRowsLanding(const LmPass *p, uint32_t s, uint64_t b) { return p->rows_region != 0 ? p->rows_region + (uint64_t)LM_PASS_RANKS * p->rows_block_bytes + (uint64_t)s * b : 0; }

static inline SparkStatus LmPassRowsOp(LmPass *p, uint64_t bytes, SparkGpuStream sm, uint32_t is_ag)
{
	const uint64_t land = (uint64_t)LM_PASS_RANKS * p->rows_block_bytes, m = LmPassNowNs();
	if ( p->rows_stream == 0 || bytes == 0u || bytes > p->rows_block_bytes ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	SparkStatus st = is_ag ? SparkWeightStreamBroadcast(p->rows_stream, land + (uint64_t)p->rank * bytes, bytes, land, p->rows_tag++)
		: SparkWeightStreamExchange(p->rows_stream, 0u, p->rows_block_bytes, bytes, land, p->rows_tag++);
	p->spent[2] += LmPassNowNs() - m;
	if ( st != SPARK_STATUS_OK ) fprintf(stderr, "%s: streamed row %s of %llu bytes per rank failed status=%d\n", p->tag, is_ag ? "all-gather" : "exchange", (unsigned long long)bytes, (int)st);
	return st;
}

static inline SparkStatus LmPassRowsAllGather(LmPass *p, uint64_t b, SparkGpuStream s) { return LmPassRowsOp(p, b, s, 1u); }
static inline SparkStatus LmPassRowsExchange(LmPass *p, uint64_t b, SparkGpuStream s) { return LmPassRowsOp(p, b, s, 0u); }

static inline int32_t LmPassSumBlocks(const LmPass *p, uint64_t e, uint16_t *ob, float *of, uint32_t acc, SparkGpuStream s)
{
	if ( p->rows_region == 0 || e == 0u || e > p->rows_block_bytes / sizeof(uint16_t) || (ob == 0 && of == 0) ) return LM_LAUNCH_ERR_SHAPE;
	return AllReduceSkl2_runner_pass_sum_blocks_bf16(512u, 1u, 1u, 0u, 1u, s, LmPassRowsLanding(p, 0u, e * sizeof(uint16_t)), e, e, ob, of, acc) == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH;
}

static inline SparkStatus LmPassCheck(LmPass *p, int32_t l, const char *what, uint32_t layer)
{
	if ( l == LM_LAUNCH_OK && p->round.status == SPARK_STATUS_OK ) return SPARK_STATUS_OK;
	fprintf(stderr, "%s: streamed prefill %s failed at layer %u launch=%d collective=%d\n", p->tag, what, layer, (int)l, (int)p->round.status);
	return p->round.status != SPARK_STATUS_OK ? p->round.status : SPARK_STATUS_INTERNAL_ERROR;
}

static inline void LmPassStreamFail(LmPass *p, SparkStatus st)
{ pthread_mutex_lock(&p->lock); if ( p->stream_status == SPARK_STATUS_OK ) p->stream_status = st; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock); }

static inline SparkStatus LmPassAwaitRelease(LmPass *p, const uint64_t *rel, uint64_t item, uint32_t depth, SparkGpuEvent ev)
{
	const uint64_t m = LmPassNowNs(); if ( item < depth ) return SPARK_STATUS_OK;
	pthread_mutex_lock(&p->lock); while ( *rel < item - depth + 1u && p->stream_status == SPARK_STATUS_OK ) pthread_cond_wait(&p->changed, &p->lock);
	SparkStatus st = p->stream_status; pthread_mutex_unlock(&p->lock);
	if ( st == SPARK_STATUS_OK && SparkGpuEventSynchronize(ev) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	p->spent[0] += LmPassNowNs() - m;
	return st;
}

static inline SparkStatus LmPassAwaitPublished(LmPass *p, const uint64_t *pub, uint64_t item, uint32_t which)
{
	const uint64_t m = LmPassNowNs();
	pthread_mutex_lock(&p->lock); while ( *pub <= item && p->stream_status == SPARK_STATUS_OK ) pthread_cond_wait(&p->changed, &p->lock);
	SparkStatus st = *pub > item ? SPARK_STATUS_OK : p->stream_status; pthread_mutex_unlock(&p->lock);
	p->spent[which] += LmPassNowNs() - m;
	return st;
}

static inline SparkStatus LmPassRelease(LmPass *p, uint64_t *rel, SparkGpuEvent ev, SparkGpuStream sm)
{
	if ( SparkGpuEventRecord(ev, sm) != SPARK_GPU_SUCCESS ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	pthread_mutex_lock(&p->lock); (*rel)++; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassStreamDense(LmPass *p, const SparkPackWindowLayer *rg, uint64_t item)
{
	const uint32_t buf = (uint32_t)(item % p->config.dense_buffers); uint8_t *base[LM_PASS_RANKS];
	SparkStatus st = LmPassAwaitRelease(p, &p->dense_released, item, p->config.dense_buffers, p->dense_done[buf]);
	const uint64_t m = LmPassNowNs();
	if ( st == SPARK_STATUS_OK ) st = SparkPackWindowDense(&p->window, rg, buf, p->tag_counter++, base);
	p->spent[4] += LmPassNowNs() - m;
	if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "%s: streamed prefill dense broadcast %llu failed status=%d\n", p->tag, (unsigned long long)item, (int)st); return st; }
	pthread_mutex_lock(&p->lock); memcpy(p->dense_base[buf], base, sizeof(base)); p->dense_published = item + 1u; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock);
	return SPARK_STATUS_OK;
}

static inline SparkStatus LmPassStreamStep(LmPass *p, uint32_t l, uint32_t step, uint64_t item, uint32_t stage)
{
	const uint32_t sl = (uint32_t)(item % p->config.expert_slots); const uint8_t *blk = 0; uint32_t src = UINT32_MAX;
	SparkStatus st = LmPassAwaitRelease(p, &p->expert_released, item, p->config.expert_slots, p->slot_done[sl]);
	const uint64_t m = LmPassNowNs();
	if ( st == SPARK_STATUS_OK ) st = SparkPackWindowExpertStep(&p->window, &p->ranges[l], step, sl, p->tag_counter++, &src, &blk);
	p->spent[5] += LmPassNowNs() - m;
	if ( st == SPARK_STATUS_OK && step < LM_PASS_RANKS )
	{
		p->step_ns[step][0] += p->window.last_rotation.ready_ns; p->step_ns[step][1] += p->window.last_rotation.posted_ns;
		p->step_ns[step][2] += p->window.last_rotation.total_ns; p->step_ns[step][3] += p->step_end_ns != 0u ? m - p->step_end_ns : 0u;
		p->step_count[step]++; p->step_end_ns = LmPassNowNs();
	}
	if ( st == SPARK_STATUS_OK && (src >= LM_PASS_RANKS || (src != p->rank && blk == 0)) ) st = SPARK_STATUS_INTERNAL_ERROR;
	if ( st == SPARK_STATUS_OK && src == p->rank && p->pool == 0 ) blk = p->region + p->window.own_staging;
	if ( st != SPARK_STATUS_OK ) { fprintf(stderr, "%s: streamed prefill expert step %u failed at layer %u status=%d\n", p->tag, step, l, (int)st); return st; }
	pthread_mutex_lock(&p->lock);
	if ( src == p->rank && p->pool == 0 ) p->stage_held[stage][0] = item; else if ( src == (p->rank ^ 1u) ) p->stage_held[stage][1] = item;
	p->slot_source[sl] = src; p->slot_block[sl] = blk; p->expert_published = item + 1u; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock);
	return SPARK_STATUS_OK;
}

static inline uint32_t LmPassLayerStaged(const LmPass *p, uint32_t l) { return p->experts_per_layer[l] != 0u && p->ranges[l].experts.bytes != 0u ? 1u : 0u; }

static inline SparkStatus LmPassStageFree(LmPass *p, uint64_t seq)
{
	const uint32_t stg = (uint32_t)(seq % SPARK_PACK_WINDOW_STAGES); uint64_t held[2];
	pthread_mutex_lock(&p->lock);
	while ( p->stream_status == SPARK_STATUS_OK && p->stage_consumed + SPARK_PACK_WINDOW_STAGES <= seq ) pthread_cond_wait(&p->changed, &p->lock);
	held[0] = p->stage_held[stg][0]; held[1] = p->stage_held[stg][1]; p->stage_held[stg][0] = p->stage_held[stg][1] = UINT64_MAX;
	while ( p->stream_status == SPARK_STATUS_OK && ((held[0] != UINT64_MAX && p->expert_released <= held[0]) || (held[1] != UINT64_MAX && p->expert_released <= held[1])) ) pthread_cond_wait(&p->changed, &p->lock);
	SparkStatus st = p->stream_status; pthread_mutex_unlock(&p->lock);
	for ( uint32_t i = 0u; i < 2u && st == SPARK_STATUS_OK; i++ )
		if ( held[i] != UINT64_MAX && SparkGpuEventSynchronize(p->slot_done[held[i] % p->config.expert_slots]) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	return st;
}

static inline SparkStatus LmPassStageRead(LmPass *p, const SparkPackWindowRange *ex, uint32_t stg)
{
	const uint64_t half = ex->bytes / 2u, m = LmPassNowNs();
	SparkStatus st = p->pool == 0 ? LmPassPread(p->own_fd, p->own_direct_fd, p->stage_bounce, ex->offset, ex->bytes, p->region + p->window.stage_own[stg])
		: LmPassReadOwn(p, ex->offset, half, p->region + p->window.stage_own[stg]);
	if ( st == SPARK_STATUS_OK ) st = LmPassPread(p->partner_fd, p->partner_direct_fd, p->stage_bounce, ex->offset + half, half, p->region + p->window.stage_partner[stg] + half);
	p->spent[6] += LmPassNowNs() - m;
	return st;
}

static inline void *LmPassStager(void *arg)
{
	LmPass *p = (LmPass *)arg; uint64_t seq = 0u; SparkStatus st = SparkGpuSetDevice(p->device) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	for ( uint32_t pass = 0u; pass < p->stream_passes && st == SPARK_STATUS_OK; pass++ )
		for ( uint32_t l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
		{
			if ( LmPassLayerStaged(p, l) == 0u ) continue;
			if ( (st = LmPassStageFree(p, seq)) == SPARK_STATUS_OK ) st = LmPassStageRead(p, &p->ranges[l].experts, (uint32_t)(seq % SPARK_PACK_WINDOW_STAGES));
			if ( st == SPARK_STATUS_OK ) { pthread_mutex_lock(&p->lock); p->stage_ready = ++seq; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock); }
		}
	if ( st != SPARK_STATUS_OK ) LmPassStreamFail(p, st);
	return 0;
}

static inline void *LmPassStreamer(void *arg)
{
	LmPass *p = (LmPass *)arg; uint64_t dense = 0u, ex = 0u, stg = 0u;
	SparkStatus st = SparkGpuSetDevice(p->device) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	for ( uint32_t pass = 0u; pass < p->stream_passes && st == SPARK_STATUS_OK; pass++ )
	{
		st = LmPassStreamDense(p, &p->vocab, dense++);
		for ( uint32_t l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
		{
			const uint32_t staged = LmPassLayerStaged(p, l), set = (uint32_t)(stg % SPARK_PACK_WINDOW_STAGES);
			st = LmPassStreamDense(p, &p->ranges[l], dense++);
			if ( st == SPARK_STATUS_OK && staged != 0u ) st = LmPassAwaitPublished(p, &p->stage_ready, stg, 3u);
			if ( st == SPARK_STATUS_OK && staged != 0u ) SparkPackWindowUseStage(&p->window, &p->ranges[l], set);
			for ( uint32_t step = 0u; step < p->experts_per_layer[l] && st == SPARK_STATUS_OK; step++ ) st = LmPassStreamStep(p, l, step, ex++, set);
			if ( st == SPARK_STATUS_OK && staged != 0u ) { pthread_mutex_lock(&p->lock); p->stage_consumed = ++stg; pthread_cond_broadcast(&p->changed); pthread_mutex_unlock(&p->lock); }
		}
	}
	if ( st != SPARK_STATUS_OK ) LmPassStreamFail(p, st);
	return 0;
}

static inline SparkStatus LmPassDense(LmPass *p, uint64_t item, uint8_t **rb)
{ SparkStatus st = LmPassAwaitPublished(p, &p->dense_published, item, 1u); if ( st == SPARK_STATUS_OK ) memcpy(rb, p->dense_base[item % p->config.dense_buffers], sizeof(uint8_t *) * LM_PASS_RANKS); return st; }
static inline SparkStatus LmPassReleaseDense(LmPass *p, uint64_t item, SparkGpuStream s) { return LmPassRelease(p, &p->dense_released, p->dense_done[item % p->config.dense_buffers], s); }
static inline SparkStatus LmPassExpert(LmPass *p, uint64_t item, uint32_t *src, const uint8_t **blk)
{ SparkStatus st = LmPassAwaitPublished(p, &p->expert_published, item, 2u); if ( st == SPARK_STATUS_OK ) { uint32_t sl = (uint32_t)(item % p->config.expert_slots); *src = p->slot_source[sl]; *blk = p->slot_block[sl]; } return st; }
static inline SparkStatus LmPassReleaseExpert(LmPass *p, uint64_t item, SparkGpuStream s) { return LmPassRelease(p, &p->expert_released, p->slot_done[item % p->config.expert_slots], s); }
static inline float LmPassBf16(uint32_t bits) { const uint32_t w = bits << 16u; float v; memcpy(&v, &w, sizeof(v)); return v; }
static inline SparkStatus LmPassUpload(void *d, const void *h, uint64_t b, SparkGpuStream s) { return SparkGpuMemcpyAsync(d, h, (size_t)b, SPARK_GPU_COPY_HOST_TO_DEVICE, s) == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR; }

static inline SparkStatus LmPassHealth(LmPass *p, uint32_t pass)
{
	char line[4096]; uint32_t len = 0u, bad = UINT32_MAX; line[0] = '\0';
	for ( uint32_t l = 0u; l <= p->layers; l++ )
	{
		if ( p->health[2u * l] != 0u && bad == UINT32_MAX ) bad = l;
		if ( len + 16u < sizeof(line) && (l < 8u || l % 8u == 0u || l == p->layers || l == bad) ) {
			int nw = snprintf(line + len, sizeof(line) - len, " %d:%.3g", (int)l - 1, LmPassBf16(p->health[2u * l + 1u]));
			if ( nw > 0 ) len += (size_t)nw < sizeof(line) - len ? (uint32_t)nw : (uint32_t)(sizeof(line) - len - 1u);
		}
	}
	fprintf(stderr, "%s: streamed prefill pass %u rank %u hidden absmax by layer (-1 = embedding):%s\n", p->tag, pass, p->rank, line);
	if ( bad == UINT32_MAX ) return SPARK_STATUS_OK;
	fprintf(stderr, "%s: streamed prefill pass %u rank %u: %u non-finite hidden values after layer %d; the prefill fails before its KV reaches decode\n", p->tag, pass, p->rank, p->health[2u * bad], (int)bad - 1);
	SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
}

static inline SparkStatus LmPassMeasureHelp(LmPass *p, uint32_t fl, uint32_t el, uint64_t fk, uint32_t rows, uint64_t pt, SparkGpuStream sm)
{
	float sent[4] = {0,0,0,0}, recv[4u * LM_PASS_RANKS], part; uint32_t meas = 0u;
	for ( uint32_t l = fl; l < el; l++ )
		if ( p->balances[l] != 0u ) { sent[0] = SparkGpuEventElapsedTime(&part, p->own_marks[l][0], p->own_marks[l][1]) == SPARK_GPU_SUCCESS && sent[0] >= 0.0f ? sent[0] + part : -1.0f; meas++; }
	if ( LmPassUpload(p->balance_device, sent, sizeof(sent), sm) != SPARK_STATUS_OK ) return SPARK_STATUS_IO_ERROR;
	LmPassRound(&p->round, (void *)sm, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, 1u, (uint32_t)(sizeof(sent) / 2u), p->balance_device, p->balance_device + 4u);
	if ( SparkGpuMemcpyAsync(recv, p->balance_device + 4u, sizeof(recv), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS || SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) return SPARK_STATUS_IO_ERROR;
	if ( p->round.status != SPARK_STATUS_OK ) return p->round.status;
	for ( uint32_t n = 0u; n < LM_PASS_RANKS; n++ )
	{
		p->balance.node_speed[n] = recv[4u * n] > 0.0f && meas != 0u ? (double)meas * SparkPassOwnAttention(&p->balance, n, fk, rows, pt) / (double)recv[4u * n] : 0.0;
		p->pass_attention[n] += recv[4u * n] > 0.0f ? (double)recv[4u * n] : 0.0;
	}
	for ( uint32_t n = 0u; n < LM_PASS_RANKS * LM_PASS_RANKS; n++ ) p->pass_helped += p->balance.help_active != 0u ? (uint64_t)p->balance.help[n] * meas : 0u;
	return SPARK_STATUS_OK;
}

static inline void LmPassReportHelp(LmPass *p, uint32_t pass)
{
	uint32_t sl = 0u, fa = 0u;
	for ( uint32_t n = 1u; n < LM_PASS_RANKS; n++ ) { sl = p->pass_attention[n] > p->pass_attention[sl] ? n : sl; fa = p->pass_attention[n] < p->pass_attention[fa] ? n : fa; }
	if ( p->rank == 0u ) fprintf(stderr, "%s: streamed prefill pass %u attention per node: slowest rank %u %.1f s, fastest rank %u %.1f s; helpers attended %llu head-group rows over the pass's layers\n", p->tag, pass + 1u, sl, p->pass_attention[sl] / 1e3, fa, p->pass_attention[fa] / 1e3, (unsigned long long)p->pass_helped);
	memset(p->pass_attention, 0, sizeof(p->pass_attention)); p->pass_helped = 0u;
}

static inline SparkStatus LmPassRunC(LmPass *p, const LmPassModelOps *ops, void *model, const SparkStageRunnerStreamedPrefill *req, const SparkStageRunnerServices *sv, SparkGpuStream sm)
{
	const uint64_t keys = req != 0 ? (uint64_t)req->first_position + req->token_count : 0u, t0 = LmPassNowNs();
	uint64_t di = 0u, ei = 0u; SparkPassPlan plan; pthread_t streamer, stager; LmPassVocab vocab; SparkStatus st;
	if ( req == 0 || req->token_ids == 0 || req->token_count == 0u || keys > UINT32_MAX || SparkPassPlanTokens(req->first_position, req->token_count, LM_PASS_RANKS, p->node_rows, p->row_align, &plan) != 0 )
		{ fprintf(stderr, "%s: streamed prefill takes at least one token for a known slot (got %u tokens, slot %u, state %u)\n", p->tag, req != 0 ? req->token_count : 0u, req != 0 ? req->sequence_slot : 0u, req != 0 ? req->state_target : 0u); SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT); }
	st = LmPassOpen(p, sv);
	if ( st == SPARK_STATUS_OK ) st = ops->begin(model, p, req, plan.padded_keys, sm);
	if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	if ( st != SPARK_STATUS_OK ) return st;
	p->stream_passes = plan.passes; p->stream_status = SPARK_STATUS_OK; p->dense_published = p->dense_released = p->expert_published = p->expert_released = p->stage_ready = p->stage_consumed = 0u;
	memset(p->stage_held, 0xff, sizeof(p->stage_held)); memset(p->spent, 0, sizeof(p->spent));
	if ( pthread_create(&streamer, 0, LmPassStreamer, p) != 0 ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( p->streams_experts != 0u && pthread_create(&stager, 0, LmPassStager, p) != 0 ) { LmPassStreamFail(p, SPARK_STATUS_INTERNAL_ERROR); (void)pthread_join(streamer, 0); SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR); }
	for ( uint32_t pass = 0u; pass < plan.passes && st == SPARK_STATUS_OK; pass++ )
	{
		LmPassStep step; memset(&step, 0, sizeof(step)); uint32_t *host = p->host_staging;
		step.pass = pass; step.passes = plan.passes; step.base = (uint64_t)req->first_position + (uint64_t)pass * plan.pass_share;
		step.pass_tokens = pass + 1u < plan.passes ? plan.pass_share : plan.last_tokens;
		uint32_t rows = step.rows = SparkPassNodeRows(step.pass_tokens, LM_PASS_RANKS, p->row_align); step.pass_rows = LM_PASS_RANKS * rows;
		step.node_first = step.base + (uint64_t)p->rank * rows;
		step.node_tokens = step.pass_tokens > (uint64_t)p->rank * rows ? (step.pass_tokens - (uint64_t)p->rank * rows < rows ? step.pass_tokens - (uint64_t)p->rank * rows : rows) : 0u;
		step.sequence_slot = req->sequence_slot;
		if ( SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) { st = SPARK_STATUS_IO_ERROR; break; }
		for ( uint32_t r = 0u; r < step.pass_rows; r++ ) host[r] = (uint32_t)(step.base + r);
		st = LmPassUpload(p->pass_positions, host, (uint64_t)step.pass_rows * sizeof(uint32_t), sm);
		if ( st == SPARK_STATUS_OK ) st = LmPassUpload(p->positions, host + (uint64_t)p->rank * rows, (uint64_t)rows * sizeof(uint32_t), sm);
		if ( st == SPARK_STATUS_OK && step.node_tokens != 0u ) st = LmPassUpload(p->tokens, req->token_ids + (step.node_first - req->first_position), step.node_tokens * sizeof(uint32_t), sm);
		if ( st == SPARK_STATUS_OK && step.node_tokens < rows && SparkGpuMemsetAsync(p->tokens + step.node_tokens, 0, (size_t)(rows - step.node_tokens) * sizeof(uint32_t), sm) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
		if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
		if ( st == SPARK_STATUS_OK ) st = ops->pass_begin(model, p, &step, sm);
		if ( st != SPARK_STATUS_OK ) break;
		p->balance.help_capacity = ops->help_capacity(model); SparkPassPlanHelp(&p->balance, step.base, rows, step.pass_tokens, LM_PASS_HELP_MIN_SHARE); ops->help_changed(model, p);
		if ( (st = LmPassAwaitPublished(p, &p->dense_published, di, 1u)) != SPARK_STATUS_OK ) break;
		memset(&vocab, 0, sizeof(vocab)); for ( uint32_t r = 0u; r < LM_PASS_RANKS; r++ ) vocab.slice[r] = (const uint16_t *)p->dense_base[di % p->config.dense_buffers][r];
		vocab.slice_rows = p->vocab_rows; vocab.slices = LM_PASS_RANKS; vocab.width = p->hidden;
		{ const size_t hb = (size_t)(p->layers + 1u) * 2u * sizeof(uint32_t); memset(p->health, 0, hb); }
		st = LmPassCheck(p, LmPassEmbed(&vocab, p->tokens, ops->hidden(model), rows, sm), "embedding", 0u);
		if ( st == SPARK_STATUS_OK && AllReduceSkl2_runner_pass_health_bf16(256u, 1u, 1u, 0u, 1u, sm, ops->hidden(model), (uint64_t)rows * p->hidden, p->health) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
		if ( st == SPARK_STATUS_OK ) st = LmPassReleaseDense(p, di, sm);
		di++;
		uint32_t bal = 0u, mfrom = 0u;
		for ( uint32_t l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
		{
			if ( p->balances[l] != 0u && bal != 0u && bal % LM_PASS_HELP_LAYERS == 0u )
			{
				st = SparkGpuStreamSynchronize(sm) == SPARK_GPU_SUCCESS ? LmPassMeasureHelp(p, mfrom, l, step.base, rows, step.pass_tokens, sm) : SPARK_STATUS_IO_ERROR;
				SparkPassPlanHelp(&p->balance, step.base, rows, step.pass_tokens, LM_PASS_HELP_MIN_SHARE); ops->help_changed(model, p); mfrom = l;
				if ( st != SPARK_STATUS_OK ) break;
			}
			st = ops->layer(model, p, l, di++, &ei, rows, req->multiprocessors, sm);
			if ( st == SPARK_STATUS_OK && AllReduceSkl2_runner_pass_health_bf16(256u, 1u, 1u, 0u, 1u, sm, ops->hidden(model), (uint64_t)rows * p->hidden, p->health + 2u * (l + 1u)) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_INTERNAL_ERROR;
			if ( st == SPARK_STATUS_OK ) st = LmPassReleaseDense(p, di - 1u, sm);
			bal += p->balances[l] != 0u ? 1u : 0u;
		}
		if ( st == SPARK_STATUS_OK ) st = SparkGpuStreamSynchronize(sm) == SPARK_GPU_SUCCESS ? LmPassHealth(p, pass) : SPARK_STATUS_IO_ERROR;
		if ( st == SPARK_STATUS_OK ) { ops->pass_report(model, p, pass); st = LmPassMeasureHelp(p, mfrom, p->layers, step.base, rows, step.pass_tokens, sm); LmPassReportHelp(p, pass); }
		fprintf(stderr, "%s: streamed prefill pass %u/%u rows %u x %u keys to %llu status=%d at %.1f s; streamer waited %.1f s for the GPU to release buffers, compute waited %.1f s for dense and %.1f s for expert blocks; streamer waited %.1f s for the pack reader and spent %.1f s in dense broadcasts and %.1f s in expert steps, %.1f s of them reading the packs\n",
			p->tag, pass + 1u, plan.passes, rows, LM_PASS_RANKS, (unsigned long long)(step.base + step.pass_tokens), (int)st, (double)(LmPassNowNs() - t0) / 1e9, (double)p->spent[0] / 1e9, (double)p->spent[1] / 1e9, (double)p->spent[2] / 1e9, (double)p->spent[3] / 1e9, (double)p->spent[4] / 1e9, (double)p->spent[5] / 1e9, (double)p->spent[6] / 1e9);
		char steps[1024]; uint32_t slen = 0u; steps[0] = '\0';
		for ( uint32_t i = 0u; i < LM_PASS_RANKS && slen + 48u < sizeof(steps); i++ )
		{
			const double c = p->step_count[i] != 0u ? (double)p->step_count[i] * 1e6 : 1e6;
			int nw = snprintf(steps + slen, sizeof(steps) - slen, " %u:%.1f/%.1f/%.1f/%.1f", i, (double)p->step_ns[i][0] / c, (double)p->step_ns[i][1] / c, (double)p->step_ns[i][2] / c, (double)p->step_ns[i][3] / c);
			if ( nw > 0 ) slen += (size_t)nw < sizeof(steps) - slen ? (uint32_t)nw : (uint32_t)(sizeof(steps) - slen - 1u);
		}
		fprintf(stderr, "%s: streamed prefill pass %u step ms ready/posted/done/gap:%s\n", p->tag, pass + 1u, steps);
		memset(p->step_ns, 0, sizeof(p->step_ns)); memset(p->step_count, 0, sizeof(p->step_count)); memset(p->spent, 0, sizeof(p->spent));
	}
	if ( st != SPARK_STATUS_OK ) LmPassStreamFail(p, st);
	(void)pthread_join(streamer, 0); if ( p->streams_experts != 0u ) (void)pthread_join(stager, 0);
	if ( st == SPARK_STATUS_OK && p->stream_status != SPARK_STATUS_OK ) st = p->stream_status;
	if ( st == SPARK_STATUS_OK ) st = SparkGpuStreamSynchronize(sm) == SPARK_GPU_SUCCESS ? p->round.status : SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK ) st = ops->end(model, p, req, sm);
	if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS ) st = SPARK_STATUS_IO_ERROR;
	fprintf(stderr, "%s: streamed prefill sequence %llu positions %u..%llu in %u passes status=%d %.1f s; exchanges with a block late or wrong at first check %llu, settled after waiting %llu\n",
		p->tag, (unsigned long long)req->sequence_id, req->first_position, (unsigned long long)keys, plan.passes, (int)st, (double)(LmPassNowNs() - t0) / 1e9, (unsigned long long)p->round.mismatches, (unsigned long long)p->round.late);
	return st;
}
