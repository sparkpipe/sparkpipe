#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_STREAM_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_STREAM_H
#include <inttypes.h>

#include "inference/runner/pass_prefill_init.h"

static inline uint8_t *LmPassRowsSend(const LmPass *p, uint32_t d)
{
	return(p->rows_region != 0 ? p->rows_region + (uint64_t)d * p->rows_block_bytes : 0);
}

static inline uint8_t *LmPassRowsLanding(const LmPass *p, uint32_t s, uint64_t b)
{
	return(p->rows_region != 0
		? p->rows_region + (uint64_t)LM_PASS_RANKS * p->rows_block_bytes + (uint64_t)s * b
		: 0);
}

static inline SparkStatus LmPassRowsOp(
	LmPass *p, uint64_t bytes, SparkGpuStream sm, uint32_t is_ag)
{
	const uint64_t land = (uint64_t)LM_PASS_RANKS * p->rows_block_bytes;
	const uint64_t m = LmPassNowNs();
	SparkStatus st;
	if ( p->rows_stream == 0 || bytes == 0u || bytes > p->rows_block_bytes )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	st = is_ag != 0u
		? SparkWeightStreamBroadcast(p->rows_stream, land + (uint64_t)p->rank * bytes, bytes, land, p->rows_tag++)
		: SparkWeightStreamExchange(p->rows_stream, 0u, p->rows_block_bytes, bytes, land, p->rows_tag++);
	p->spent[2] += LmPassNowNs() - m;
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: streamed row %s of %" PRIu64 " bytes per rank failed status=%d\n",
			p->tag, is_ag != 0u ? "all-gather" : "exchange", (uint64_t)bytes, st);
	}
	return(st);
}

static inline SparkStatus LmPassRowsAllGather(LmPass *p, uint64_t b, SparkGpuStream s)
{
	return(LmPassRowsOp(p, b, s, 1u));
}

static inline SparkStatus LmPassRowsExchange(LmPass *p, uint64_t b, SparkGpuStream s)
{
	return(LmPassRowsOp(p, b, s, 0u));
}

typedef struct LmPassSumArgs
{
	uint64_t elements;
	uint16_t *out_bf16;
	float *out_f32;
	uint32_t accumulate;
	SparkGpuStream stream;
} LmPassSumArgs;

static inline int32_t LmPassSumBlocksExec(const LmPass *p, const LmPassSumArgs *a)
{
	SparkGpuError err;
	if ( p->rows_region == 0 || a->elements == 0u || a->elements > p->rows_block_bytes / sizeof(uint16_t) )
		return(LM_LAUNCH_ERR_SHAPE);
	if ( a->out_bf16 == 0 && a->out_f32 == 0 )
		return(LM_LAUNCH_ERR_SHAPE);
	err = AllReduceSkl2_runner_pass_sum_blocks_bf16(
		512u, 1u, 1u, 0u, 1u, a->stream,
		LmPassRowsLanding(p, 0u, a->elements * sizeof(uint16_t)),
		a->elements, a->elements, a->out_bf16, a->out_f32, a->accumulate);
	return(err == SPARK_GPU_SUCCESS ? LM_LAUNCH_OK : LM_LAUNCH_ERR_LAUNCH);
}

#define LmPassSumBlocks(p, e, ob, of, acc, s) \
	LmPassSumBlocksExec((p), &(const LmPassSumArgs){(e), (ob), (of), (acc), (s)})

static inline SparkStatus LmPassCheck(
	LmPass *p, int32_t l, const char *what, uint32_t layer)
{
	if ( l == LM_LAUNCH_OK && p->round.status == SPARK_STATUS_OK )
		return(SPARK_STATUS_OK);
	fprintf(stderr, "%s: streamed prefill %s failed at layer %u launch=%d collective=%d\n",
		p->tag, what, layer, l, p->round.status);
	return(p->round.status != SPARK_STATUS_OK ? p->round.status : SPARK_STATUS_INTERNAL_ERROR);
}

static inline void LmPassStreamFail(LmPass *p, SparkStatus st)
{
	pthread_mutex_lock(&p->lock);
	if ( p->stream_status == SPARK_STATUS_OK )
		p->stream_status = st;
	pthread_cond_broadcast(&p->changed);
	pthread_mutex_unlock(&p->lock);
}

static inline SparkStatus LmPassAwaitRelease(
	LmPass *p, const uint64_t *rel, uint64_t item, uint32_t depth, SparkGpuEvent ev)
{
	const uint64_t m = LmPassNowNs();
	SparkStatus st;
	if ( item < depth )
		return(SPARK_STATUS_OK);
	pthread_mutex_lock(&p->lock);
	while ( *rel < item - depth + 1u && p->stream_status == SPARK_STATUS_OK )
		pthread_cond_wait(&p->changed, &p->lock);
	st = p->stream_status;
	pthread_mutex_unlock(&p->lock);
	if ( st == SPARK_STATUS_OK && SparkGpuEventSynchronize(ev) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	p->spent[0] += LmPassNowNs() - m;
	return(st);
}

static inline SparkStatus LmPassAwaitPublished(
	LmPass *p, const uint64_t *pub, uint64_t item, uint32_t which)
{
	const uint64_t m = LmPassNowNs();
	SparkStatus st;
	pthread_mutex_lock(&p->lock);
	while ( *pub <= item && p->stream_status == SPARK_STATUS_OK )
		pthread_cond_wait(&p->changed, &p->lock);
	st = *pub > item ? SPARK_STATUS_OK : p->stream_status;
	pthread_mutex_unlock(&p->lock);
	p->spent[which] += LmPassNowNs() - m;
	return(st);
}

static inline SparkStatus LmPassRelease(
	LmPass *p, uint64_t *rel, SparkGpuEvent ev, SparkGpuStream sm)
{
	if ( SparkGpuEventRecord(ev, sm) != SPARK_GPU_SUCCESS )
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	pthread_mutex_lock(&p->lock);
	(*rel)++;
	pthread_cond_broadcast(&p->changed);
	pthread_mutex_unlock(&p->lock);
	return(SPARK_STATUS_OK);
}

static inline SparkStatus LmPassStreamDense(
	LmPass *p, const SparkPackWindowLayer *rg, uint64_t item)
{
	const uint32_t buf = (uint32_t)(item % p->config.dense_buffers);
	uint8_t *base[LM_PASS_RANKS];
	SparkStatus st = LmPassAwaitRelease(p, &p->dense_released, item, p->config.dense_buffers, p->dense_done[buf]);
	const uint64_t m = LmPassNowNs();
	if ( st == SPARK_STATUS_OK )
		st = SparkPackWindowDense(&p->window, rg, buf, p->tag_counter++, base);
	p->spent[4] += LmPassNowNs() - m;
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: streamed prefill dense broadcast %" PRIu64 " failed status=%d\n",
			p->tag, (uint64_t)item, st);
		return(st);
	}
	pthread_mutex_lock(&p->lock);
	memcpy(p->dense_base[buf], base, sizeof(base));
	p->dense_published = item + 1u;
	pthread_cond_broadcast(&p->changed);
	pthread_mutex_unlock(&p->lock);
	return(SPARK_STATUS_OK);
}

static inline void LmPassRecordStepTiming(LmPass *p, uint32_t step, uint64_t m)
{
	if ( step >= LM_PASS_RANKS )
		return;
	p->step_ns[step][0] += p->window.last_rotation.ready_ns;
	p->step_ns[step][1] += p->window.last_rotation.posted_ns;
	p->step_ns[step][2] += p->window.last_rotation.total_ns;
	p->step_ns[step][3] += p->step_end_ns != 0u ? m - p->step_end_ns : 0u;
	p->step_count[step]++;
	p->step_end_ns = LmPassNowNs();
}

static inline SparkStatus LmPassStreamStep(
	LmPass *p, uint32_t l, uint32_t step, uint64_t item, uint32_t stage)
{
	const uint32_t sl = (uint32_t)(item % p->config.expert_slots);
	const uint8_t *blk = 0;
	uint32_t src = UINT32_MAX;
	SparkStatus st = LmPassAwaitRelease(p, &p->expert_released, item, p->config.expert_slots, p->slot_done[sl]);
	const uint64_t m = LmPassNowNs();
	if ( st == SPARK_STATUS_OK )
		st = SparkPackWindowExpertStep(&p->window, &p->ranges[l], step, sl, p->tag_counter++, &src, &blk);
	p->spent[5] += LmPassNowNs() - m;
	if ( st == SPARK_STATUS_OK )
		LmPassRecordStepTiming(p, step, m);
	if ( st == SPARK_STATUS_OK && (src >= LM_PASS_RANKS || (src != p->rank && blk == 0)) )
		st = SPARK_STATUS_INTERNAL_ERROR;
	if ( st == SPARK_STATUS_OK && src == p->rank && p->pool == 0 )
		blk = p->region + p->window.own_staging;
	if ( st != SPARK_STATUS_OK )
	{
		fprintf(stderr, "%s: streamed prefill expert step %u failed at layer %u status=%d\n",
			p->tag, step, l, st);
		return(st);
	}
	pthread_mutex_lock(&p->lock);
	if ( src == p->rank && p->pool == 0 )
		p->stage_held[stage][0] = item;
	else if ( src == (p->rank ^ 1u) )
		p->stage_held[stage][1] = item;
	p->slot_source[sl] = src;
	p->slot_block[sl] = blk;
	p->expert_published = item + 1u;
	pthread_cond_broadcast(&p->changed);
	pthread_mutex_unlock(&p->lock);
	return(SPARK_STATUS_OK);
}

static inline uint32_t LmPassLayerStaged(const LmPass *p, uint32_t l)
{
	return((p->experts_per_layer[l] != 0u && p->ranges[l].experts.bytes != 0u) ? 1u : 0u);
}

static inline int32_t LmPassHeldPending(const LmPass *p, const uint64_t *held)
{
	if ( held[0] != UINT64_MAX && p->expert_released <= held[0] )
		return(1);
	if ( held[1] != UINT64_MAX && p->expert_released <= held[1] )
		return(1);
	return(0);
}

static inline SparkStatus LmPassStageFree(LmPass *p, uint64_t seq)
{
	const uint32_t stg = (uint32_t)(seq % SPARK_PACK_WINDOW_STAGES);
	uint64_t held[2];
	uint32_t i;
	SparkStatus st;
	pthread_mutex_lock(&p->lock);
	while ( p->stream_status == SPARK_STATUS_OK && p->stage_consumed + SPARK_PACK_WINDOW_STAGES <= seq )
		pthread_cond_wait(&p->changed, &p->lock);
	held[0] = p->stage_held[stg][0];
	held[1] = p->stage_held[stg][1];
	p->stage_held[stg][0] = UINT64_MAX;
	p->stage_held[stg][1] = UINT64_MAX;
	while ( p->stream_status == SPARK_STATUS_OK && LmPassHeldPending(p, held) != 0 )
		pthread_cond_wait(&p->changed, &p->lock);
	st = p->stream_status;
	pthread_mutex_unlock(&p->lock);
	for ( i = 0u; i < 2u && st == SPARK_STATUS_OK; i++ )
	{
		if ( held[i] != UINT64_MAX &&
			SparkGpuEventSynchronize(p->slot_done[held[i] % p->config.expert_slots]) != SPARK_GPU_SUCCESS )
			st = SPARK_STATUS_IO_ERROR;
	}
	return(st);
}

static inline SparkStatus LmPassStageRead(
	LmPass *p, const SparkPackWindowRange *ex, uint32_t stg)
{
	const uint64_t half = ex->bytes / 2u;
	const uint64_t m = LmPassNowNs();
	const LmPassDirectIo own_io = {p->own_fd, p->own_direct_fd, p->stage_bounce};
	const LmPassDirectIo prt_io = {p->partner_fd, p->partner_direct_fd, p->stage_bounce};
	SparkStatus st = p->pool == 0
		? LmPassPreadIo(&own_io, ex->offset, ex->bytes, p->region + p->window.stage_own[stg])
		: LmPassReadOwn(p, ex->offset, half, p->region + p->window.stage_own[stg]);
	if ( st == SPARK_STATUS_OK )
		st = LmPassPreadIo(&prt_io, ex->offset + half, half, p->region + p->window.stage_partner[stg] + half);
	p->spent[6] += LmPassNowNs() - m;
	return(st);
}

static inline SparkStatus LmPassStageOneLayer(LmPass *p, uint32_t l, uint64_t *seq)
{
	SparkStatus st;
	if ( LmPassLayerStaged(p, l) == 0u )
		return(SPARK_STATUS_OK);
	st = LmPassStageFree(p, *seq);
	if ( st == SPARK_STATUS_OK )
		st = LmPassStageRead(p, &p->ranges[l].experts, (uint32_t)(*seq % SPARK_PACK_WINDOW_STAGES));
	if ( st == SPARK_STATUS_OK )
	{
		pthread_mutex_lock(&p->lock);
		SparkPackWindowMarkStage(
			&p->window, (uint32_t)(*seq % SPARK_PACK_WINDOW_STAGES), p->ranges[l].experts.offset);
		*seq += 1u;
		p->stage_ready = *seq;
		pthread_cond_broadcast(&p->changed);
		pthread_mutex_unlock(&p->lock);
	}
	return(st);
}

static inline void *LmPassStager(void *arg)
{
	LmPass *p = (LmPass *)arg;
	uint64_t seq = 0u;
	uint32_t pass, l;
	SparkStatus st = SparkGpuSetDevice(p->device) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK
		: SPARK_STATUS_IO_ERROR;
	for ( pass = 0u; pass < p->stream_passes && st == SPARK_STATUS_OK; pass++ )
	{
		for ( l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
			st = LmPassStageOneLayer(p, l, &seq);
	}
	if ( st != SPARK_STATUS_OK )
		LmPassStreamFail(p, st);
	return(0);
}

static inline SparkStatus LmPassStreamOneLayer(
	LmPass *p, uint32_t l, uint64_t *dense, uint64_t *ex, uint64_t *stg)
{
	const uint32_t staged = LmPassLayerStaged(p, l);
	const uint32_t set = (uint32_t)(*stg % SPARK_PACK_WINDOW_STAGES);
	uint32_t step;
	SparkStatus st = LmPassStreamDense(p, &p->ranges[l], (*dense)++);
	if ( st == SPARK_STATUS_OK && staged != 0u )
		st = LmPassAwaitPublished(p, &p->stage_ready, *stg, 3u);
	if ( st == SPARK_STATUS_OK && staged != 0u )
		SparkPackWindowUseStage(&p->window, &p->ranges[l], set);
	for ( step = 0u; step < p->experts_per_layer[l] && st == SPARK_STATUS_OK; step++ )
		st = LmPassStreamStep(p, l, step, (*ex)++, set);
	if ( st == SPARK_STATUS_OK && staged != 0u )
	{
		pthread_mutex_lock(&p->lock);
		SparkPackWindowClearStage(&p->window, set);
		*stg += 1u;
		p->stage_consumed = *stg;
		pthread_cond_broadcast(&p->changed);
		pthread_mutex_unlock(&p->lock);
	}
	return(st);
}

static inline void *LmPassStreamer(void *arg)
{
	LmPass *p = (LmPass *)arg;
	uint64_t dense = 0u, ex = 0u, stg = 0u;
	uint32_t pass, l;
	SparkStatus st = SparkGpuSetDevice(p->device) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK
		: SPARK_STATUS_IO_ERROR;
	for ( pass = 0u; pass < p->stream_passes && st == SPARK_STATUS_OK; pass++ )
	{
		st = LmPassStreamDense(p, &p->vocab, dense++);
		for ( l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
			st = LmPassStreamOneLayer(p, l, &dense, &ex, &stg);
	}
	if ( st != SPARK_STATUS_OK )
		LmPassStreamFail(p, st);
	return(0);
}

static inline SparkStatus LmPassDense(LmPass *p, uint64_t item, uint8_t **rb)
{
	SparkStatus st = LmPassAwaitPublished(p, &p->dense_published, item, 1u);
	if ( st == SPARK_STATUS_OK )
		memcpy(rb, p->dense_base[item % p->config.dense_buffers], sizeof(uint8_t *) * LM_PASS_RANKS);
	return(st);
}

static inline SparkStatus LmPassReleaseDense(LmPass *p, uint64_t item, SparkGpuStream s)
{
	return(LmPassRelease(p, &p->dense_released, p->dense_done[item % p->config.dense_buffers], s));
}

static inline SparkStatus LmPassExpert(
	LmPass *p, uint64_t item, uint32_t *src, const uint8_t **blk)
{
	SparkStatus st = LmPassAwaitPublished(p, &p->expert_published, item, 2u);
	if ( st == SPARK_STATUS_OK )
	{
		uint32_t sl = (uint32_t)(item % p->config.expert_slots);
		*src = p->slot_source[sl];
		*blk = p->slot_block[sl];
	}
	return(st);
}

static inline SparkStatus LmPassReleaseExpert(LmPass *p, uint64_t item, SparkGpuStream s)
{
	return(LmPassRelease(p, &p->expert_released, p->slot_done[item % p->config.expert_slots], s));
}

static inline float LmPassBf16(uint32_t bits)
{
	const uint32_t w = bits << 16u;
	float v;
	memcpy(&v, &w, sizeof(v));
	return(v);
}

static inline SparkStatus LmPassUpload(void *d, const void *h, uint64_t b, SparkGpuStream s)
{
	return(SparkGpuMemcpyAsync(d, h, (size_t)b, SPARK_GPU_COPY_HOST_TO_DEVICE, s) == SPARK_GPU_SUCCESS
		? SPARK_STATUS_OK
		: SPARK_STATUS_IO_ERROR);
}

#endif
