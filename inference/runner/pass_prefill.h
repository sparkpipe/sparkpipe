#ifndef SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_H
#define SPARKPIPE_INFERENCE_RUNNER_PASS_PREFILL_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <inttypes.h>

#include "inference/runner/pass_prefill_types.h"
#include "inference/runner/pass_prefill_round.h"
#include "inference/runner/pass_prefill_io.h"
#include "inference/runner/pass_prefill_init.h"
#include "inference/runner/pass_prefill_stream.h"

static inline int32_t LmPassShouldLogLayer(uint32_t l, uint32_t layers, uint32_t bad)
{
	if ( l < 8u || (l % 8u) == 0u )
		return(1);
	return((l == layers || l == bad) ? 1 : 0);
}

static inline SparkStatus LmPassHealth(LmPass *p, uint32_t pass)
{
	char line[4096];
	uint32_t len = 0u, bad = UINT32_MAX, l;
	line[0] = '\0';
	for ( l = 0u; l <= p->layers; l++ )
	{
		if ( p->health[2u * l] != 0u && bad == UINT32_MAX )
			bad = l;
		if ( len + 16u < sizeof(line) && LmPassShouldLogLayer(l, p->layers, bad) != 0 )
		{
			float val = LmPassBf16(p->health[2u * l + 1u]);
			int32_t nw = snprintf(line + len, sizeof(line) - len, " %d:%.3g", (int32_t)l - 1, val);
			if ( nw > 0 )
				len += (size_t)nw < sizeof(line) - len ? (uint32_t)nw : (uint32_t)(sizeof(line) - len - 1u);
		}
	}
	fprintf(stderr,
		"%s: streamed prefill pass %u rank %u hidden absmax by layer (-1 = embedding):%s\n",
		p->tag, pass, p->rank, line);
	if ( bad == UINT32_MAX )
		return(SPARK_STATUS_OK);
	fprintf(stderr,
		"%s: streamed prefill pass %u rank %u: %u non-finite hidden values after layer %d; "
		"the prefill fails before its KV reaches decode\n",
		p->tag, pass, p->rank, p->health[2u * bad], (int32_t)bad - 1);
	SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
}

typedef struct LmPassHelpSpan
{
	uint32_t fl;
	uint32_t el;
	uint64_t fk;
	uint32_t rows;
	uint64_t pt;
} LmPassHelpSpan;

static inline uint32_t LmPassSampleOwnElapsed(
	const LmPass *p, uint32_t fl, uint32_t el, float *elapsed)
{
	uint32_t meas = 0u, l;
	*elapsed = 0.0f;
	for ( l = fl; l < el; l++ )
	{
		float part = 0.0f;
		if ( p->balances[l] == 0u )
			continue;
		if ( SparkGpuEventElapsedTime(&part, p->own_marks[l][0], p->own_marks[l][1]) == SPARK_GPU_SUCCESS &&
			*elapsed >= 0.0f )
			*elapsed += part;
		else
			*elapsed = -1.0f;
		meas++;
	}
	return(meas);
}

static inline SparkStatus LmPassMeasureHelp(
	LmPass *p, const LmPassHelpSpan *sp, SparkGpuStream sm)
{
	float sent[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float recv[4u * LM_PASS_RANKS];
	uint32_t meas = LmPassSampleOwnElapsed(p, sp->fl, sp->el, &sent[0]);
	uint32_t n;
	if ( LmPassUpload(p->balance_device, sent, sizeof(sent), sm) != SPARK_STATUS_OK )
		return(SPARK_STATUS_IO_ERROR);
	LmPassRoundCall(
		&p->round, (void *)sm, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER,
		1u, (uint32_t)(sizeof(sent) / 2u), p->balance_device, p->balance_device + 4u);
	if ( SparkGpuMemcpyAsync(
			recv, p->balance_device + 4u, sizeof(recv), SPARK_GPU_COPY_DEVICE_TO_HOST, sm) != SPARK_GPU_SUCCESS ||
		SparkGpuStreamSynchronize(sm) != SPARK_GPU_SUCCESS )
		return(SPARK_STATUS_IO_ERROR);
	if ( p->round.status != SPARK_STATUS_OK )
		return(p->round.status);
	for ( n = 0u; n < LM_PASS_RANKS; n++ )
	{
		double own = SparkPassOwnAttention(&p->balance, n, sp->fk, sp->rows, sp->pt);
		p->balance.node_speed[n] = (recv[4u * n] > 0.0f && meas != 0u)
			? ((double)meas * own / (double)recv[4u * n])
			: 0.0;
		p->pass_attention[n] += recv[4u * n] > 0.0f ? (double)recv[4u * n] : 0.0;
	}
	if ( p->balance.help_active != 0u )
	{
		for ( n = 0u; n < LM_PASS_RANKS * LM_PASS_RANKS; n++ )
			p->pass_helped += (uint64_t)p->balance.help[n] * meas;
	}
	return(SPARK_STATUS_OK);
}

static inline void LmPassReportHelp(LmPass *p, uint32_t pass)
{
	uint32_t sl = 0u, fa = 0u, n;
	for ( n = 1u; n < LM_PASS_RANKS; n++ )
	{
		sl = p->pass_attention[n] > p->pass_attention[sl] ? n : sl;
		fa = p->pass_attention[n] < p->pass_attention[fa] ? n : fa;
	}
	if ( p->rank == 0u )
	{
		fprintf(stderr,
			"%s: streamed prefill pass %u attention per node: slowest rank %u %.1f s, "
			"fastest rank %u %.1f s; helpers attended %" PRIu64 " head-group rows over the pass's layers\n",
			p->tag, pass + 1u, sl, p->pass_attention[sl] / 1e3,
			fa, p->pass_attention[fa] / 1e3, (uint64_t)p->pass_helped);
	}
	memset(p->pass_attention, 0, sizeof(p->pass_attention));
	p->pass_helped = 0u;
}

typedef struct LmPassExecArgs
{
	const LmPassModelOps *ops;
	void *model;
	const SparkStageRunnerStreamedPrefill *req;
	const SparkStageRunnerServices *sv;
	SparkGpuStream sm;
} LmPassExecArgs;

static inline void LmPassInitStep(
	const LmPass *p, const SparkPassPlan *plan,
	const SparkStageRunnerStreamedPrefill *req, uint32_t pass, LmPassStep *step)
{
	uint64_t rank_off;
	memset(step, 0, sizeof(*step));
	step->pass = pass;
	step->passes = plan->passes;
	step->base = (uint64_t)req->first_position + (uint64_t)pass * plan->pass_share;
	step->pass_tokens = pass + 1u < plan->passes ? plan->pass_share : plan->last_tokens;
	step->rows = SparkPassNodeRows(step->pass_tokens, LM_PASS_RANKS, p->row_align);
	step->pass_rows = LM_PASS_RANKS * step->rows;
	rank_off = (uint64_t)p->rank * step->rows;
	step->node_first = step->base + rank_off;
	if ( step->pass_tokens > rank_off )
	{
		uint64_t rem = step->pass_tokens - rank_off;
		step->node_tokens = rem < step->rows ? rem : step->rows;
	}
	step->sequence_slot = req->sequence_slot;
}

static inline SparkStatus LmPassStageInputs(
	LmPass *p, const LmPassExecArgs *a, const LmPassStep *step)
{
	uint32_t *host = p->host_staging;
	uint32_t r;
	SparkStatus st;
	if ( SparkGpuStreamSynchronize(a->sm) != SPARK_GPU_SUCCESS )
		return(SPARK_STATUS_IO_ERROR);
	for ( r = 0u; r < step->pass_rows; r++ )
		host[r] = (uint32_t)(step->base + r);
	st = LmPassUpload(p->pass_positions, host, (uint64_t)step->pass_rows * sizeof(uint32_t), a->sm);
	if ( st == SPARK_STATUS_OK )
	{
		const uint32_t * rank_pos = host + (uint64_t)p->rank * step->rows;
		st = LmPassUpload(p->positions, rank_pos, (uint64_t)step->rows * sizeof(uint32_t), a->sm);
	}
	if ( st == SPARK_STATUS_OK && step->node_tokens != 0u )
	{
		const uint32_t *src_tok = a->req->token_ids + (step->node_first - a->req->first_position);
		st = LmPassUpload(p->tokens, src_tok, step->node_tokens * sizeof(uint32_t), a->sm);
	}
	if ( st == SPARK_STATUS_OK && step->node_tokens < step->rows &&
		SparkGpuMemsetAsync(
			p->tokens + step->node_tokens, 0,
			(size_t)(step->rows - step->node_tokens) * sizeof(uint32_t), a->sm) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(a->sm) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	return(st);
}

static inline SparkStatus LmPassRunEmbed(
	LmPass *p, const LmPassExecArgs *a, uint32_t rows, uint64_t *di)
{
	LmPassVocab vocab;
	const size_t hb = (size_t)(p->layers + 1u) * 2u * sizeof(uint32_t);
	uint32_t r;
	SparkStatus st = LmPassAwaitPublished(p, &p->dense_published, *di, 1u);
	if ( st != SPARK_STATUS_OK )
		return(st);
	memset(&vocab, 0, sizeof(vocab));
	for ( r = 0u; r < LM_PASS_RANKS; r++ )
		vocab.slice[r] = (const uint16_t *)p->dense_base[*di % p->config.dense_buffers][r];
	vocab.slice_rows = p->vocab_rows;
	vocab.slices = LM_PASS_RANKS;
	vocab.width = p->hidden;
	memset(p->health, 0, hb);
	st = LmPassCheck(p, LmPassEmbed(&vocab, p->tokens, a->ops->hidden(a->model), rows, a->sm), "embedding", 0u);
	if ( st == SPARK_STATUS_OK &&
		AllReduceSkl2_runner_pass_health_bf16(
			256u, 1u, 1u, 0u, 1u, a->sm, a->ops->hidden(a->model),
			(uint64_t)rows * p->hidden, p->health) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_INTERNAL_ERROR;
	if ( st == SPARK_STATUS_OK )
		st = LmPassReleaseDense(p, *di, a->sm);
	*di += 1u;
	return(st);
}

static inline SparkStatus LmPassRebalanceWindow(
	LmPass *p, const LmPassExecArgs *a, const LmPassStep *step, uint32_t *mfrom, uint32_t l)
{
	const LmPassHelpSpan hs = {*mfrom, l, step->base, step->rows, step->pass_tokens};
	SparkStatus st = SparkGpuStreamSynchronize(a->sm) == SPARK_GPU_SUCCESS
		? LmPassMeasureHelp(p, &hs, a->sm)
		: SPARK_STATUS_IO_ERROR;
	SparkPassPlanHelp(&p->balance, step->base, step->rows, step->pass_tokens, LM_PASS_HELP_MIN_SHARE);
	a->ops->help_changed(a->model, p);
	*mfrom = l;
	return(st);
}

typedef struct LmPassItemCursor
{
	uint64_t di;
	uint64_t ei;
} LmPassItemCursor;

static inline SparkStatus LmPassExecOneLayer(
	LmPass *p, const LmPassExecArgs *a, uint32_t l, uint32_t rows, LmPassItemCursor *cur)
{
	const LmPassLayerArgs la = { a->model, p, cur->di++, &cur->ei, l, rows, a->req->multiprocessors, a->sm };
	SparkStatus st = a->ops->layer(&la);
	if ( st == SPARK_STATUS_OK &&
		AllReduceSkl2_runner_pass_health_bf16(
			256u, 1u, 1u, 0u, 1u, a->sm, a->ops->hidden(a->model),
			(uint64_t)rows * p->hidden, p->health + 2u * (l + 1u)) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_INTERNAL_ERROR;
	if ( st == SPARK_STATUS_OK )
		st = LmPassReleaseDense(p, cur->di - 1u, a->sm);
	return(st);
}

static inline SparkStatus LmPassRunLayers(
	LmPass *p, const LmPassExecArgs *a, const LmPassStep *step, LmPassItemCursor *cur)
{
	uint32_t bal = 0u, mfrom = 0u, l;
	SparkStatus st = SPARK_STATUS_OK;
	for ( l = 0u; l < p->layers && st == SPARK_STATUS_OK; l++ )
	{
		if ( p->balances[l] != 0u && bal != 0u && (bal % LM_PASS_HELP_LAYERS) == 0u )
		{
			st = LmPassRebalanceWindow(p, a, step, &mfrom, l);
			if ( st != SPARK_STATUS_OK )
				break;
		}
		st = LmPassExecOneLayer(p, a, l, step->rows, cur);
		bal += p->balances[l] != 0u ? 1u : 0u;
	}
	if ( st == SPARK_STATUS_OK )
		st = SparkGpuStreamSynchronize(a->sm) == SPARK_GPU_SUCCESS ? LmPassHealth(p, step->pass) : SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK )
	{
		const LmPassHelpSpan tail = {mfrom, p->layers, step->base, step->rows, step->pass_tokens};
		a->ops->pass_report(a->model, p, step->pass);
		st = LmPassMeasureHelp(p, &tail, a->sm);
		LmPassReportHelp(p, step->pass);
	}
	return(st);
}

static inline void LmPassLogPassStats(
	LmPass *p, const LmPassStep *step, SparkStatus st, uint64_t t0)
{
	char steps[1024];
	uint32_t slen = 0u, i;
	fprintf(stderr,
		"%s: streamed prefill pass %u/%u rows %u x %u keys to %" PRIu64 " status=%d at %.1f s; "
		"streamer waited %.1f s for the GPU to release buffers, compute waited %.1f s for dense "
		"and %.1f s for expert blocks; streamer waited %.1f s for the pack reader and spent %.1f s "
		"in dense broadcasts and %.1f s in expert steps, %.1f s of them reading the packs\n",
		p->tag, step->pass + 1u, step->passes, step->rows, LM_PASS_RANKS,
		(uint64_t)(step->base + step->pass_tokens), st, (double)(LmPassNowNs() - t0) / 1e9,
		(double)p->spent[0] / 1e9, (double)p->spent[1] / 1e9, (double)p->spent[2] / 1e9,
		(double)p->spent[3] / 1e9, (double)p->spent[4] / 1e9, (double)p->spent[5] / 1e9,
		(double)p->spent[6] / 1e9);
	steps[0] = '\0';
	for ( i = 0u; i < LM_PASS_RANKS && slen + 48u < sizeof(steps); i++ )
	{
		const double c = p->step_count[i] != 0u ? (double)p->step_count[i] * 1e6 : 1e6;
		int32_t nw = snprintf(steps + slen, sizeof(steps) - slen, " %u:%.1f/%.1f/%.1f/%.1f",
			i, (double)p->step_ns[i][0] / c, (double)p->step_ns[i][1] / c,
			(double)p->step_ns[i][2] / c, (double)p->step_ns[i][3] / c);
		if ( nw > 0 )
			slen += (size_t)nw < sizeof(steps) - slen ? (uint32_t)nw : (uint32_t)(sizeof(steps) - slen - 1u);
	}
	fprintf(stderr, "%s: streamed prefill pass %u step ms ready/posted/done/gap:%s\n",
		p->tag, step->pass + 1u, steps);
	memset(p->step_ns, 0, sizeof(p->step_ns));
	memset(p->step_count, 0, sizeof(p->step_count));
	memset(p->spent, 0, sizeof(p->spent));
}

static inline SparkStatus LmPassRunOne(
	LmPass *p, const LmPassExecArgs *a, const LmPassStep *step, LmPassItemCursor *cur)
{
	SparkStatus st = LmPassStageInputs(p, a, step);
	if ( st == SPARK_STATUS_OK )
		st = a->ops->pass_begin(a->model, p, step, a->sm);
	if ( st != SPARK_STATUS_OK )
		return(st);
	p->balance.help_capacity = a->ops->help_capacity(a->model);
	SparkPassPlanHelp(&p->balance, step->base, step->rows, step->pass_tokens, LM_PASS_HELP_MIN_SHARE);
	a->ops->help_changed(a->model, p);
	st = LmPassRunEmbed(p, a, step->rows, &cur->di);
	if ( st == SPARK_STATUS_OK )
		st = LmPassRunLayers(p, a, step, cur);
	return(st);
}

static inline int32_t LmPassReqValid(const SparkStageRunnerStreamedPrefill *req, uint64_t keys)
{
	if ( req == 0 || req->token_ids == 0 )
		return(0);
	return((req->token_count != 0u && keys <= UINT32_MAX) ? 1 : 0);
}

static inline SparkStatus LmPassPlanRequest(
	const LmPass *p, const SparkStageRunnerStreamedPrefill *req, SparkPassPlan *plan)
{
	const uint64_t keys = req != 0 ? (uint64_t)req->first_position + req->token_count : 0u;
	if ( LmPassReqValid(req, keys) == 0 ||
		SparkPassPlanTokens(req->first_position, req->token_count, LM_PASS_RANKS, p->node_rows, p->row_align, plan) != 0 )
	{
		fprintf(stderr,
			"%s: streamed prefill takes at least one token for a known slot (got %u tokens, slot %u, state %u)\n",
			p->tag, req != 0 ? req->token_count : 0u,
			req != 0 ? req->sequence_slot : 0u, req != 0 ? req->state_target : 0u);
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	return(SPARK_STATUS_OK);
}

static inline void LmPassResetCounters(LmPass *p, uint32_t passes)
{
	p->stream_passes = passes;
	p->stream_status = SPARK_STATUS_OK;
	p->dense_published = 0u;
	p->dense_released = 0u;
	p->expert_published = 0u;
	p->expert_released = 0u;
	p->stage_ready = 0u;
	p->stage_consumed = 0u;
	memset(p->stage_held, 0xff, sizeof(p->stage_held));
	memset(p->spent, 0, sizeof(p->spent));
}

static inline SparkStatus LmPassFinishRun(LmPass *p, const LmPassExecArgs *a, SparkStatus st)
{
	if ( st == SPARK_STATUS_OK && p->stream_status != SPARK_STATUS_OK )
		st = p->stream_status;
	if ( st == SPARK_STATUS_OK )
		st = SparkGpuStreamSynchronize(a->sm) == SPARK_GPU_SUCCESS ? p->round.status : SPARK_STATUS_IO_ERROR;
	if ( st == SPARK_STATUS_OK )
		st = a->ops->end(a->model, p, a->req, a->sm);
	if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(a->sm) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	return(st);
}

static inline SparkStatus LmPassRunExec(LmPass *p, const LmPassExecArgs *a)
{
	const uint64_t t0 = LmPassNowNs();
	LmPassItemCursor cur = {0u, 0u};
	SparkPassPlan plan;
	pthread_t streamer, stager;
	uint32_t pass;
	SparkStatus st = LmPassPlanRequest(p, a->req, &plan);
	if ( st != SPARK_STATUS_OK )
		return(st);
	st = LmPassOpen(p, a->sv);
	if ( st == SPARK_STATUS_OK )
		st = a->ops->begin(a->model, p, a->req, plan.padded_keys, a->sm);
	if ( st == SPARK_STATUS_OK && SparkGpuStreamSynchronize(a->sm) != SPARK_GPU_SUCCESS )
		st = SPARK_STATUS_IO_ERROR;
	if ( st != SPARK_STATUS_OK )
		return(st);
	LmPassResetCounters(p, plan.passes);
	if ( pthread_create(&streamer, 0, LmPassStreamer, p) != 0 )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	if ( p->streams_experts != 0u && pthread_create(&stager, 0, LmPassStager, p) != 0 )
	{
		LmPassStreamFail(p, SPARK_STATUS_INTERNAL_ERROR);
		(void)pthread_join(streamer, 0);
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	}
	for ( pass = 0u; pass < plan.passes && st == SPARK_STATUS_OK; pass++ )
	{
		LmPassStep step;
		LmPassInitStep(p, &plan, a->req, pass, &step);
		st = LmPassRunOne(p, a, &step, &cur);
		LmPassLogPassStats(p, &step, st, t0);
	}
	if ( st != SPARK_STATUS_OK )
		LmPassStreamFail(p, st);
	(void)pthread_join(streamer, 0);
	if ( p->streams_experts != 0u )
		(void)pthread_join(stager, 0);
	st = LmPassFinishRun(p, a, st);
	fprintf(stderr,
		"%s: streamed prefill sequence %" PRIu64 " positions %u..%" PRIu64 " in %u passes status=%d %.1f s; "
		"exchanges with a block late or wrong at first check %" PRIu64 ", settled after waiting %" PRIu64 "\n",
		p->tag, (uint64_t)a->req->sequence_id, a->req->first_position,
		(uint64_t)a->req->first_position + a->req->token_count, plan.passes, st,
		(double)(LmPassNowNs() - t0) / 1e9, (uint64_t)p->round.mismatches, (uint64_t)p->round.late);
	return(st);
}

#define LmPassRunC(p, ops, model, req, sv, sm) \
	LmPassRunExec((p), &(const LmPassExecArgs){(ops), (model), (req), (sv), (sm)})

#endif
