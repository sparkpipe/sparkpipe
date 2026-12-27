#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_IO_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_IO_H
#include <inttypes.h>

#include "inference/runner/pass_prefill_round.h"

static inline void LmPassSortSpans(uint64_t *st, uint64_t *en, uint32_t cnt)
{
	uint32_t i, j;
	for ( i = 1u; i < cnt; i++ )
	{
		for ( j = i; j > 0u && st[j - 1u] > st[j]; j-- )
		{
			uint64_t ss = st[j];
			uint64_t se = en[j];
			st[j] = st[j - 1u];
			en[j] = en[j - 1u];
			st[j - 1u] = ss;
			en[j - 1u] = se;
		}
	}
}

static inline int32_t LmPassTryExtendDense(
	SparkPackWindowRange *prev, uint64_t s, uint64_t e, uint64_t es, uint64_t ee)
{
	uint64_t re;
	if ( ee != 0u && prev->offset < es && s >= ee )
		return(0);
	if ( prev->bytes > UINT64_MAX - LM_PASS_RANGE_GAP )
		return(0);
	if ( s - prev->offset > prev->bytes + LM_PASS_RANGE_GAP )
		return(0);
	re = prev->offset + prev->bytes;
	if ( e > re )
		prev->bytes = e - prev->offset;
	return(1);
}

static inline int32_t LmPassBuildDenseRanges(
	const uint64_t *st, const uint64_t *en, uint32_t cnt, SparkPackWindowLayer *rg)
{
	const uint64_t es = rg->experts.offset;
	const uint64_t ee = rg->experts.bytes != 0u ? es + rg->experts.bytes : 0u;
	uint32_t i, d = 0u;
	for ( i = 0u; i < cnt; i++ )
	{
		if ( ee != 0u && st[i] < ee && en[i] > es )
			return(-1);
		if ( d != 0u && LmPassTryExtendDense(&rg->dense[d - 1u], st[i], en[i], es, ee) != 0 )
			continue;
		if ( d == SPARK_PACK_WINDOW_MAX_DENSE_RANGES )
			return(-1);
		rg->dense[d].offset = st[i];
		rg->dense[d].bytes = en[i] - st[i];
		d++;
	}
	rg->dense_count = d;
	return((d != 0u || ee != 0u) ? 0 : -1);
}

static inline int32_t LmPassCollectSpans(
	const LmPassTensor *ts, uint32_t tc, uint64_t *st, uint64_t *en,
	SparkPackWindowLayer *rg)
{
	uint64_t es = UINT64_MAX, ee = 0u;
	uint32_t cnt = 0u, i;
	for ( i = 0u; i < tc; i++ )
	{
		const uint64_t f = ts[i].start, l = f + ts[i].bytes;
		if ( ts[i].bytes > UINT64_MAX - f )
			return(-1);
		if ( ts[i].expert != 0u )
		{
			es = f < es ? f : es;
			ee = l > ee ? l : ee;
		}
		else if ( cnt >= LM_PASS_MAX_DENSE_TENSORS )
			return(-1);
		else
		{
			st[cnt] = f;
			en[cnt++] = l;
		}
	}
	if ( ee != 0u )
	{
		rg->experts.offset = es;
		rg->experts.bytes = ee - es;
	}
	return((int32_t)cnt);
}

static inline int32_t LmPassLayerRanges(
	const LmPassTensor *ts, uint32_t tc, SparkPackWindowLayer *rg)
{
	uint64_t st[LM_PASS_MAX_DENSE_TENSORS];
	uint64_t en[LM_PASS_MAX_DENSE_TENSORS];
	int32_t cnt;
	if ( ts == 0 || rg == 0 )
		return(-1);
	memset(rg, 0, sizeof(*rg));
	cnt = LmPassCollectSpans(ts, tc, st, en, rg);
	if ( cnt < 0 )
		return(-1);
	LmPassSortSpans(st, en, (uint32_t)cnt);
	return(LmPassBuildDenseRanges(st, en, (uint32_t)cnt, rg));
}

typedef struct LmPassTensorClip
{
	uint64_t start;
	uint64_t bytes;
	uint64_t off;
	size_t len;
} LmPassTensorClip;

static inline SparkStatus LmPassCopyClip(
	const LmPass *p, const LmPassTensorClip *c, uint8_t *dst)
{
	uint64_t f, l;
	const void *sl = 0;
	if ( c->bytes > UINT64_MAX - c->start || c->len > UINT64_MAX - c->off )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	f = c->start > c->off ? c->start : c->off;
	l = c->start + c->bytes < c->off + c->len ? c->start + c->bytes : c->off + c->len;
	if ( f >= l )
		return(SPARK_STATUS_OK);
	if ( SparkWeightdLazyPackSlice(p->lazy_pack, c->start, c->bytes, &sl) != SPARK_STATUS_OK || sl == 0 )
	{
		fprintf(stderr,
			"%s: streamed prefill cannot read the own tensor at %" PRIu64 " (%" PRIu64 " bytes) from the spine\n",
			p->tag, (uint64_t)c->start, (uint64_t)c->bytes);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( SparkGpuMemcpyAsync(
			dst + (f - c->off), (const uint8_t *)sl + (f - c->start),
			(size_t)(l - f), SPARK_GPU_COPY_DEFAULT, p->copy_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(p->copy_stream) != SPARK_GPU_SUCCESS )
	{
		fprintf(stderr,
			"%s: streamed prefill cannot read the own tensor at %" PRIu64 " (%" PRIu64 " bytes) from the spine\n",
			p->tag, (uint64_t)c->start, (uint64_t)c->bytes);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassPreadSpan(
	int32_t fd, uint64_t off, uint64_t bytes, uint8_t *dst, uint64_t chunk)
{
	uint64_t done = 0u;
	if ( off > (uint64_t)INT64_MAX || bytes > (uint64_t)INT64_MAX - off )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while ( done < bytes )
	{
		size_t ask = (size_t)(bytes - done < chunk ? bytes - done : chunk);
		ssize_t g = pread(fd, dst + done, ask, (off_t)(off + done));
		if ( g < 0 && errno == EINTR )
			continue;
		if ( g <= 0 )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (uint64_t)g;
	}
	return(SPARK_STATUS_OK);
}

typedef struct LmPassDirectIo
{
	int32_t fd;
	int32_t dfd;
	uint8_t *bnc;
} LmPassDirectIo;

static inline SparkStatus LmPassDirectChunk(
	const LmPassDirectIo *io, uint64_t off, uint64_t w, uint8_t *dst)
{
	const uint64_t st = (off / LM_PASS_DIRECT_ALIGN) * LM_PASS_DIRECT_ALIGN;
	const uint64_t sk = off - st;
	const uint64_t blocks = (sk + w + LM_PASS_DIRECT_ALIGN - 1u) / LM_PASS_DIRECT_ALIGN;
	const uint64_t sp = blocks * LM_PASS_DIRECT_ALIGN;
	uint64_t got = 0u;
	while ( got < sk + w )
	{
		ssize_t g = pread(io->dfd, io->bnc + got, (size_t)(sp - got), (off_t)(st + got));
		if ( g < 0 && errno == EINTR )
			continue;
		if ( g <= 0 )
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		got += (uint64_t)g;
		if ( got < sk + w && (got % LM_PASS_DIRECT_ALIGN) != 0u )
			return(LmPassPreadSpan(io->fd, off, w, dst, 1ull << 30));
	}
	memcpy(dst, io->bnc + sk, (size_t)w);
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassPreadIo(
	const LmPassDirectIo *io, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	uint64_t done = 0u;
	if ( off > (uint64_t)INT64_MAX || bytes > (uint64_t)INT64_MAX - off )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( io->dfd < 0 || io->bnc == 0 )
	{
		SparkStatus s = LmPassPreadSpan(io->fd, off, bytes, dst, 1ull << 30);
		(void)posix_fadvise(io->fd, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED);
		return(s);
	}
	if ( ((off | bytes | (uint64_t)(uintptr_t)dst) % LM_PASS_DIRECT_ALIGN) == 0u )
		return(LmPassPreadSpan(io->dfd, off, bytes, dst, LM_PASS_DIRECT_CHUNK));
	while ( done < bytes )
	{
		const uint64_t sk = (off + done) % LM_PASS_DIRECT_ALIGN;
		const uint64_t w = bytes - done < LM_PASS_DIRECT_CHUNK - sk ? bytes - done : LM_PASS_DIRECT_CHUNK - sk;
		SparkStatus s = LmPassDirectChunk(io, off + done, w, dst + done);
		if ( s != SPARK_STATUS_OK )
			return(s);
		done += w;
	}
	return(SPARK_STATUS_OK);
}

static inline int32_t LmPassInExpertRange(const SparkPackWindowRange *ex, uint64_t start)
{
	if ( ex->bytes == 0u )
		return(0);
	return((start >= ex->offset && start < ex->offset + ex->bytes) ? 1 : 0);
}

static inline SparkStatus LmPassReadOwnExpert(
	LmPass *p, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	if ( p->pool == 0 )
	{
		const uint64_t m = LmPassNowNs();
		const LmPassDirectIo io = {p->own_fd, p->own_direct_fd, p->bounce};
		SparkStatus st = LmPassPreadIo(&io, off, bytes, dst);
		p->spent[6] += LmPassNowNs() - m;
		return(st);
	}
	if ( SparkGpuMemcpyAsync(
			dst, p->pool + off, (size_t)bytes, SPARK_GPU_COPY_DEFAULT, p->copy_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(p->copy_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassReadOwnLayer(
	const LmPass *p, uint32_t l, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	uint32_t i;
	for ( i = p->tensor_first[l]; i < p->tensor_first[l + 1u]; i++ )
	{
		const LmPassTensor *t = &p->tensors[i];
		if ( t->bytes > UINT64_MAX - t->start )
			return(SPARK_STATUS_INVALID_ARGUMENT);
		if ( t->start < off + bytes && t->start + t->bytes > off &&
			LmPassInExpertRange(&p->ranges[l].experts, t->start) == 0 )
		{
			const LmPassTensorClip c = {t->start, t->bytes, off, bytes};
			SparkStatus st = LmPassCopyClip(p, &c, dst);
			if ( st != SPARK_STATUS_OK )
				return(st);
		}
	}
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassReadOwn(
	void *ctx, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	LmPass *p = (LmPass *)ctx;
	uint32_t l;
	if ( bytes > p->pack_file_bytes || off > p->pack_file_bytes - bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for ( l = 0u; l < p->layers; l++ )
	{
		const SparkPackWindowRange *ex = &p->ranges[l].experts;
		if ( ex->bytes != 0u && off >= ex->offset && off + bytes <= ex->offset + ex->bytes )
			return(LmPassReadOwnExpert(p, off, bytes, dst));
	}
	if ( off == p->vocab.dense[0].offset && bytes == p->vocab.dense[0].bytes )
	{
		const LmPassTensorClip vc = {off, bytes, off, bytes};
		return(LmPassCopyClip(p, &vc, dst));
	}
	for ( l = 0u; l < p->layers; l++ )
	{
		SparkStatus st = LmPassReadOwnLayer(p, l, off, bytes, dst);
		if ( st != SPARK_STATUS_OK )
			return(st);
	}
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassReadPartner(
	void *ctx, uint64_t off, uint64_t bytes, uint8_t *dst)
{
	LmPass *p = (LmPass *)ctx;
	const uint64_t m = LmPassNowNs();
	const LmPassDirectIo io = {p->partner_fd, p->partner_direct_fd, p->bounce};
	SparkStatus s = LmPassPreadIo(&io, off, bytes, dst);
	p->spent[6] += LmPassNowNs() - m;
	return(s);
}

static inline SparkStatus LmPassGather(
	void *ctx, const void *mine, void *all, uint64_t bpr)
{
	LmPass *p = (LmPass *)ctx;
	uint8_t *send = p->gather_device;
	uint8_t *recv = p->gather_device + LM_PASS_GATHER_BYTES;
	if ( bpr == 0u || bpr > LM_PASS_GATHER_BYTES || (bpr % 2u) != 0u )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if ( SparkGpuMemcpyAsync(
			send, mine, (size_t)bpr, SPARK_GPU_COPY_HOST_TO_DEVICE, p->gather_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	LmPassRoundCall(
		&p->round, (void *)p->gather_stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		1u, (uint32_t)(bpr / 2u), send, recv);
	if ( p->round.status != SPARK_STATUS_OK ||
		SparkGpuMemcpyAsync(
			all, recv, (size_t)(bpr * LM_PASS_RANKS), SPARK_GPU_COPY_DEVICE_TO_HOST, p->gather_stream) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(p->gather_stream) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(p->round.status != SPARK_STATUS_OK ? p->round.status : SPARK_STATUS_IO_ERROR);
	return(SPARK_STATUS_OK);
}

#define LmPassCopyTensor(p, start, bytes, off, len, dst) \
	LmPassCopyClip((p), &(const LmPassTensorClip){(start), (bytes), (off), (len)}, (dst))

#define LmPassPread(fd, dfd, bnc, off, bytes, dst) \
	LmPassPreadIo(&(const LmPassDirectIo){(fd), (dfd), (bnc)}, (off), (bytes), (dst))

#endif
