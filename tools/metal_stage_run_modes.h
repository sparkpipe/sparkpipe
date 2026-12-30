#pragma once

#include "tools/metal_stage_run_session.h"

static void WriteTeacherJson(FILE *json, const SparkTokenPrompt *prompt,
	uint32_t prefill, uint32_t vocab, const float *logprob)
{
	const uint32_t positions = prompt->count - 1u;
	const uint32_t *argmax = (const uint32_t *)(const void *)(logprob + positions);
	fprintf(json, "{\"name\":\"%s\",\"positions\":%u,\"prefill_positions\":%u,"
		"\"vocab\":%u,\"target_logprob\":[", prompt->name, positions, prefill, vocab);
	for (uint32_t row = 0u; row < positions; row++)
		fprintf(json, "%s%.9g", row != 0u ? "," : "", logprob[row]);
	fprintf(json, "],\"argmax\":[");
	for (uint32_t row = 0u; row < positions; row++)
		fprintf(json, "%s%u", row != 0u ? "," : "", argmax[row]);
	fprintf(json, "]}\n");
	printf("teacher %s: %u positions (%u by prefill, %u by decode)\n",
		prompt->name, positions, prefill, positions - prefill);
}

static uint32_t TeacherPrefillCount(const RunOptions *opt, uint32_t positions)
{
	if (opt->decode_positions != 0u && opt->decode_positions < positions)
		return positions - opt->decode_positions;
	return (positions + 1u) / 2u;
}

static SparkStatus TeacherRecordRow(const SparkDeviceStageRunnerResult *res,
	uint32_t row, uint32_t vocab, FILE *logits, float *dst_lp_and_arg[2])
{
	dst_lp_and_arg[0][0] = res->logprob[row * 4u + 2u];
	((uint32_t *)(void *)dst_lp_and_arg[1])[0] = res->argmax[row];
	if (fwrite(res->logits + (size_t)row * res->logit_stride, sizeof(float), vocab, logits) != vocab)
		return SPARK_STATUS_IO_ERROR;
	return SPARK_STATUS_OK;
}

static int32_t RunTeacher(Session *s, const RunOptions *opt,
	const SparkTokenPrompt *prompt, uint32_t vocab)
{
	const size_t mark = s->arena.used;
	const uint32_t positions = prompt->count - 1u;
	const uint32_t prefill = TeacherPrefillCount(opt, positions);
	FILE *logits = OpenOut(opt, prompt->name, ".metal.logits", "wb");
	FILE *json = OpenOut(opt, prompt->name, ".metal.json", "w");
	float *logprob = (float *)msr_arena_take(&s->arena, (size_t)positions * 2u, sizeof(float));
	uint32_t *argmax = logprob != 0 ? (uint32_t *)(void *)(logprob + positions) : 0;
	const bool io_ok = logits != 0 && json != 0 && logprob != 0;
	SparkStatus st = (io_ok && LoadPinnedRoutes(s, opt, prompt) == 0)
		? SparkDeviceStageRunnerResetSequence(s->runner, 0u) : SPARK_STATUS_IO_ERROR;
	for (uint32_t first = 0u; st == SPARK_STATUS_OK && first < positions; ) {
		const uint32_t rem = first < prefill ? prefill - first : 1u;
		const uint32_t rows = rem < opt->prefill_rows ? rem : opt->prefill_rows;
		SparkDeviceStageRunnerResult res;
		const SessionStepReq req = { 0u, prompt->tokens + first, first, rows, 1u,
			prompt->tokens + first + 1u };
		st = SessionStepReqRun(s, &req, &res);
		for (uint32_t row = 0u; st == SPARK_STATUS_OK && row < rows; row++) {
			float *ptrs[2] = { &logprob[first + row], (float *)(void *)&argmax[first + row] };
			st = TeacherRecordRow(&res, row, vocab, logits, ptrs);
		}
		first += rows;
	}
	if (st == SPARK_STATUS_OK)
		WriteTeacherJson(json, prompt, prefill, vocab, logprob);
	if (logits != 0)
		fclose(logits);
	if (json != 0)
		fclose(json);
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}

static void WriteGreedyJson(FILE *json, const SparkTokenPrompt *prompt, uint32_t new_tokens,
	const uint32_t *gen, uint32_t first_prompt)
{
	const float *scores = (const float *)(const void *)(gen + new_tokens);
	fprintf(json, "%s{\"name\":\"%s\",\"prompt_tokens\":%u,\"generated\":[",
		first_prompt != 0u ? "" : ",\n", prompt->name, prompt->count);
	for (uint32_t i = 0u; i < new_tokens; i++)
		fprintf(json, "%s%u", i != 0u ? "," : "", gen[i]);
	fprintf(json, "],\"top1_logprob_after\":[");
	for (uint32_t i = 0u; i < new_tokens; i++)
		fprintf(json, "%s%.9g", i != 0u ? "," : "", scores[i]);
	fprintf(json, "]}");
	printf("greedy %s: %u tokens after a %u-token prompt\n",
		prompt->name, new_tokens, prompt->count);
}

static int32_t RunGreedy(Session *s, const RunOptions *opt, const SparkTokenPrompt *prompt,
	FILE *json, uint32_t first_prompt)
{
	const size_t mark = s->arena.used;
	uint32_t *gen = (uint32_t *)msr_arena_take(&s->arena, (size_t)opt->new_tokens * 2u, sizeof(uint32_t));
	float *scores = gen != 0 ? (float *)(void *)(gen + opt->new_tokens) : 0;
	SparkStatus st = gen != 0
		? SparkDeviceStageRunnerResetSequence(s->runner, 0u) : SPARK_STATUS_CAPACITY_EXCEEDED;
	if (st == SPARK_STATUS_OK)
		st = SessionPrefillSeq(s, 0u, prompt->tokens, prompt->count, opt->prefill_rows);
	uint32_t token = s->targets[0];
	for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < opt->new_tokens; i++) {
		SparkDeviceStageRunnerResult res;
		gen[i] = token;
		st = SessionStepOne(s, &gen[i], prompt->count + i, &res);
		if (st == SPARK_STATUS_OK) {
			scores[i] = res.logprob[0];
			token = res.argmax[0];
		}
	}
	if (st == SPARK_STATUS_OK)
		WriteGreedyJson(json, prompt, opt->new_tokens, gen, first_prompt);
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}

static SparkStatus PairStepOnce(Session *s, const SparkTokenPrompt * const pair[2],
	uint32_t * const gen[2], uint32_t token[2], uint32_t index)
{
	SparkDeviceStageRunnerBatch batch;
	SparkDeviceStageRunnerResult res;
	for (uint32_t lane = 0u; lane < 2u; lane++) {
		gen[lane][index] = token[lane];
		s->positions[lane] = pair[lane]->count + index;
		s->sequence[lane] = lane;
		s->rows[lane] = lane;
	}
	memset(&batch, 0, sizeof(batch));
	batch.rows = 2u;
	batch.token_ids = token;
	batch.positions = s->positions;
	batch.sequence_of_row = s->sequence;
	batch.head_rows = 2u;
	batch.head_row_index = s->rows;
	SparkStatus st = SparkDeviceStageRunnerStep(s->runner, &batch, &res);
	if (st == SPARK_STATUS_OK) {
		token[0] = res.argmax[0];
		token[1] = res.argmax[1];
	}
	return st;
}

static void WritePairJson(FILE *json, const SparkTokenPrompt * const pair[2],
	uint32_t new_tokens, uint32_t * const gen[2], double sec_and_first[2])
{
	const double secs = sec_and_first[0];
	const double rps = secs > 0.0 ? (2.0 * new_tokens / secs) : 0.0;
	const uint32_t first_pair = sec_and_first[1] != 0.0 ? 1u : 0u;
	for (uint32_t lane = 0u; lane < 2u; lane++) {
		fprintf(json, "%s{\"name\":\"%s\",\"batched_with\":\"%s\",\"generated\":[",
			(first_pair != 0u && lane == 0u) ? "" : ",\n",
			pair[lane]->name, pair[1u - lane]->name);
		for (uint32_t i = 0u; i < new_tokens; i++)
			fprintf(json, "%s%u", i != 0u ? "," : "", gen[lane][i]);
		fprintf(json, "],\"decode_steps\":%u,\"decode_seconds\":%.6f,\"rows_per_second\":%.4f}",
			new_tokens, secs, rps);
	}
	printf("pair %s + %s: %u two-row decode steps, %.3f rows/s\n",
		pair[0]->name, pair[1]->name, new_tokens, rps);
}

static int32_t RunPair(Session *s, const RunOptions *opt,
	const SparkTokenPrompt * const pair[2], FILE *json, uint32_t first_pair)
{
	const size_t mark = s->arena.used;
	uint32_t *gen[2], token[2] = { 0u, 0u };
	uint64_t total = 0u;
	SparkStatus st = SPARK_STATUS_OK;
	gen[0] = (uint32_t *)msr_arena_take(&s->arena, opt->new_tokens, sizeof(uint32_t));
	gen[1] = (uint32_t *)msr_arena_take(&s->arena, opt->new_tokens, sizeof(uint32_t));
	for (uint32_t lane = 0u; st == SPARK_STATUS_OK && lane < 2u; lane++) {
		st = gen[lane] != 0
			? SparkDeviceStageRunnerResetSequence(s->runner, lane) : SPARK_STATUS_CAPACITY_EXCEEDED;
		if (st == SPARK_STATUS_OK)
			st = SessionPrefillSeq(s, lane, pair[lane]->tokens, pair[lane]->count, opt->prefill_rows);
		token[lane] = s->targets[0];
	}
	for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < opt->new_tokens; i++) {
		const uint64_t before = NowNs();
		st = PairStepOnce(s, pair, gen, token, i);
		total += NowNs() - before;
	}
	if (st == SPARK_STATUS_OK) {
		double meta[2] = { total / 1e9, first_pair != 0u ? 1.0 : 0.0 };
		WritePairJson(json, pair, opt->new_tokens, gen, meta);
	}
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}

static int32_t CompareU64(const void *a, const void *b)
{
	const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	if (x < y)
		return -1;
	return x > y ? 1 : 0;
}

static SparkStatus BenchDecodeOnce(Session *s, const RunOptions *opt, const uint32_t *tokens,
	uint32_t prompt_tokens, uint64_t *step_ns)
{
	SparkDeviceStageRunnerResult res;
	SparkStatus st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
	if (st == SPARK_STATUS_OK)
		st = SessionPrefillSeq(s, 0u, tokens, prompt_tokens, opt->prefill_rows);
	uint32_t token = s->targets[0];
	const uint64_t start = NowNs();
	for (uint32_t i = 0u; st == SPARK_STATUS_OK && i < opt->new_tokens; i++) {
		const uint64_t before = NowNs();
		st = SessionStepOne(s, &token, prompt_tokens + i, &res);
		step_ns[i] = NowNs() - before;
		if (st == SPARK_STATUS_OK)
			token = res.argmax[0];
	}
	step_ns[opt->new_tokens] = NowNs() - start;
	return st;
}

static void BenchEmitRun(FILE *json, uint32_t rep, uint32_t steps,
	uint64_t total_ns, uint64_t *step_ns)
{
	qsort(step_ns, steps, sizeof(uint64_t), CompareU64);
	const double secs = total_ns / 1e9;
	fprintf(json, "%s{\"warmup\":%s,\"seconds\":%.6f,\"tokens_per_second\":%.4f,"
		"\"step_ms_median\":%.4f,\"step_ms_p90\":%.4f}",
		rep != 0u ? "," : "", rep == 0u ? "true" : "false", secs,
		steps / secs, step_ns[steps / 2u] / 1e6, step_ns[(steps * 9u) / 10u] / 1e6);
	printf("decode run %u%s: %.3f tok/s (median step %.3f ms)\n",
		rep, rep == 0u ? " (warm-up)" : "", steps / secs, step_ns[steps / 2u] / 1e6);
}

static int32_t BenchDecode(Session *s, const RunOptions *opt, const uint32_t *tokens,
	uint32_t prompt_tokens, FILE *json)
{
	const size_t mark = s->arena.used;
	const uint32_t steps = opt->new_tokens;
	uint64_t *totals = (uint64_t *)msr_arena_take(&s->arena, opt->repeats + 1u, sizeof(uint64_t));
	uint64_t *step_ns = (uint64_t *)msr_arena_take(&s->arena, steps + 1u, sizeof(uint64_t));
	SparkStatus st = (totals != 0 && step_ns != 0) ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
	fprintf(json, "\"decode\":{\"prompt_tokens\":%u,\"output_tokens\":%u,\"runs\":[",
		prompt_tokens, steps);
	for (uint32_t rep = 0u; st == SPARK_STATUS_OK && rep <= opt->repeats; rep++) {
		st = BenchDecodeOnce(s, opt, tokens, prompt_tokens, step_ns);
		totals[rep] = step_ns[steps];
		if (st == SPARK_STATUS_OK)
			BenchEmitRun(json, rep, steps, totals[rep], step_ns);
	}
	if (st == SPARK_STATUS_OK) {
		double bytes = 0.0;
		qsort(totals + 1, opt->repeats, sizeof(uint64_t), CompareU64);
		const uint64_t med = totals[1u + opt->repeats / 2u];
		for (uint32_t i = 0u; i < steps; i++)
			bytes += (double)SparkDeviceStageRunnerDecodeBytes(s->runner, prompt_tokens + i + 1u) / steps;
		fprintf(json, "],\"median_tokens_per_second\":%.4f,\"bytes_per_token_mean\":%.0f}",
			steps / (med / 1e9), bytes);
		printf("decode median of %u: %.3f tok/s\n", opt->repeats, steps / (med / 1e9));
	}
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}

static int32_t BenchPrefill(Session *s, const RunOptions *opt, const uint32_t *tokens,
	uint32_t count, FILE *json)
{
	const size_t mark = s->arena.used;
	uint64_t *ns = (uint64_t *)msr_arena_take(&s->arena, opt->repeats + 1u, sizeof(uint64_t));
	SparkStatus st = ns != 0 ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
	fprintf(json, ",\"prefill_%u\":{\"chunk_rows\":%u,\"runs_seconds\":[", count, opt->prefill_rows);
	for (uint32_t rep = 0u; st == SPARK_STATUS_OK && rep <= opt->repeats; rep++) {
		st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
		if (st == SPARK_STATUS_OK)
			st = SessionPrefillTimed(s, tokens, count, opt->prefill_rows, &ns[rep]);
		if (st == SPARK_STATUS_OK) {
			fprintf(json, "%s%.6f", rep != 0u ? "," : "", ns[rep] / 1e9);
			printf("prefill %u run %u%s: %.2f tok/s\n", count, rep,
				rep == 0u ? " (warm-up)" : "", count / (ns[rep] / 1e9));
		}
	}
	if (st == SPARK_STATUS_OK) {
		qsort(ns + 1, opt->repeats, sizeof(uint64_t), CompareU64);
		const uint64_t med = ns[1u + opt->repeats / 2u];
		fprintf(json, "],\"warmup_discarded\":true,\"median_tokens_per_second\":%.4f}",
			count / (med / 1e9));
	}
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}

static uint32_t *Synthesize(MsrArena *ar, const SparkTokenPrompts *prompts, uint32_t count)
{
	uint32_t *tokens = (uint32_t *)msr_arena_take(ar, count, sizeof(uint32_t));
	uint32_t filled = 0u, index = 0u;
	while (tokens != 0 && filled < count && prompts->count != 0u) {
		const SparkTokenPrompt *p = &prompts->prompts[index++ % prompts->count];
		const uint32_t take = p->count < count - filled ? p->count : count - filled;
		memcpy(tokens + filled, p->tokens, (size_t)take * sizeof(uint32_t));
		filled += take;
	}
	return tokens;
}

static int32_t RunBench(Session *s, const RunOptions *opt, const SparkTokenPrompts *prompts,
	const SparkDeviceStageRunnerInfo *info)
{
	const size_t mark = s->arena.used;
	FILE *json = OpenOut(opt, "bench", ".metal.json", "w");
	uint32_t *dec_p = Synthesize(&s->arena, prompts, 1024u);
	uint32_t *short_p = Synthesize(&s->arena, prompts, 1024u);
	uint32_t *long_p = Synthesize(&s->arena, prompts, opt->bench_long_tokens);
	int32_t failed = (json == 0 || dec_p == 0 || short_p == 0) || long_p == 0;
	if (!failed) {
		fprintf(json, "{\"device\":\"%s\",\"target\":\"%s\",\"pack_bytes\":%" PRIu64 ","
			"\"streamed_bytes_per_token\":%" PRIu64 ",\"streamed_bytes_per_chunk\":%" PRIu64 ",",
			info->device, info->target, (uint64_t)info->pack_bytes,
			(uint64_t)info->streamed_bytes_per_token, (uint64_t)info->streamed_bytes_per_chunk);
		failed = BenchDecode(s, opt, dec_p, 1024u, json) != 0;
	}
	if (!failed)
		failed = BenchPrefill(s, opt, short_p, 1024u, json) != 0;
	if (!failed)
		failed = BenchPrefill(s, opt, long_p, opt->bench_long_tokens, json) != 0;
	if (json != 0) {
		fprintf(json, "}\n");
		fclose(json);
	}
	s->arena.used = mark;
	return failed;
}

static uint32_t *SynthesizeAt(MsrArena *ar, const SparkTokenPrompts *prompts,
	uint32_t count, uint64_t offset)
{
	uint64_t total = 0u;
	uint32_t *tokens = (uint32_t *)msr_arena_take(ar, count, sizeof(uint32_t));
	for (uint32_t i = 0u; i < prompts->count; i++)
		total += prompts->prompts[i].count;
	if (tokens == 0 || total == 0u)
		return 0;
	offset %= total;
	uint32_t filled = 0u;
	for (uint32_t i = 0u; filled < count; i = (i + 1u) % prompts->count) {
		const SparkTokenPrompt *p = &prompts->prompts[i];
		if (offset >= p->count) {
			offset -= p->count;
			continue;
		}
		const uint32_t skip = (uint32_t)offset;
		offset = 0u;
		const uint32_t take = p->count - skip < count - filled ? p->count - skip : count - filled;
		memcpy(tokens + filled, p->tokens + skip, (size_t)take * sizeof(uint32_t));
		filled += take;
	}
	return tokens;
}

static void Top2(const float *logits, uint32_t vocab, uint32_t *first, uint32_t *second, float *gap)
{
	uint32_t a = logits[1] > logits[0] ? 1u : 0u;
	uint32_t b = 1u - a;
	for (uint32_t i = 2u; i < vocab; i++) {
		if (logits[i] > logits[a]) {
			b = a;
			a = i;
		} else if (logits[i] > logits[b]) {
			b = i;
		}
	}
	*first = a;
	*second = b;
	*gap = logits[a] - logits[b];
}

typedef struct LadderTrace
{
	uint32_t *token;
	uint32_t *second;
	float *gap;
} LadderTrace;

typedef struct LadderCfg
{
	const RunOptions *opt;
	LadderTrace *trace;
	uint64_t *ns;
	uint32_t batch;
	uint32_t vocab;
} LadderCfg;

static void LadderRecordRow(const LadderCfg *cfg, const SparkDeviceStageRunnerResult *res,
	uint32_t lane, uint32_t step_idx, LadderTrace *trace)
{
	uint32_t first = 0u;
	const size_t at = (size_t)lane * cfg->opt->new_tokens + step_idx;
	const uint32_t tok = res->argmax[lane];
	Top2(res->logits + (size_t)lane * res->logit_stride, cfg->vocab,
		&first, &trace->second[at], &trace->gap[at]);
	trace->token[at] = tok;
	if (first != tok)
		trace->gap[at] = 0.0f;
}

static void LadderFillStep(Session *s, const LadderCfg *cfg, const uint32_t *token,
	uint32_t idx, SparkDeviceStageRunnerBatch *step)
{
	for (uint32_t lane = 0u; lane < cfg->batch; lane++) {
		s->positions[lane] = cfg->opt->prompt_tokens + idx;
		s->sequence[lane] = lane;
		s->rows[lane] = lane;
	}
	memset(step, 0, sizeof(*step));
	step->rows = cfg->batch;
	step->token_ids = token;
	step->positions = s->positions;
	step->sequence_of_row = s->sequence;
	step->head_rows = cfg->batch;
	step->head_row_index = s->rows;
	step->verify = cfg->opt->exact_rows;
}

static SparkStatus LadderDecode(Session *s, const LadderCfg *cfg, uint32_t *token,
	LadderTrace *trace, uint64_t *ns)
{
	SparkStatus st = SPARK_STATUS_OK;
	const uint64_t start = NowNs();
	for (uint32_t idx = 0u; st == SPARK_STATUS_OK && idx < cfg->opt->new_tokens; idx++) {
		SparkDeviceStageRunnerBatch step;
		SparkDeviceStageRunnerResult res;
		LadderFillStep(s, cfg, token, idx, &step);
		st = SparkDeviceStageRunnerStep(s->runner, &step, &res);
		for (uint32_t lane = 0u; st == SPARK_STATUS_OK && lane < cfg->batch; lane++) {
			s->kept[lane] = 1u;
			token[lane] = res.argmax[lane];
			if (trace != 0)
				LadderRecordRow(cfg, &res, lane, idx, trace);
		}
		if (st == SPARK_STATUS_OK && cfg->opt->exact_rows != 0u)
			st = SparkDeviceStageRunnerKeepRows(s->runner, s->kept, cfg->batch);
	}
	*ns = NowNs() - start;
	return st;
}

static SparkStatus LadderPrefill(Session *s, const LadderCfg *cfg,
	uint32_t * const *prompt, uint32_t *token)
{
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t lane = 0u; st == SPARK_STATUS_OK && lane < cfg->batch; lane++) {
		st = SparkDeviceStageRunnerResetSequence(s->runner, lane);
		if (st == SPARK_STATUS_OK)
			st = SessionPrefillSeq(s, lane, prompt[lane], cfg->opt->prompt_tokens, cfg->opt->prefill_rows);
		token[lane] = s->targets[0];
	}
	return st;
}

static uint32_t LadderWriteDivergences(FILE *json, uint32_t batch, uint32_t steps,
	const LadderTrace *solo, const LadderTrace *run)
{
	uint32_t identical = 0u, divergences = 0u;
	for (uint32_t lane = 0u; lane < batch; lane++) {
		uint32_t idx = 0u;
		const size_t base = (size_t)lane * steps;
		while (idx < steps && run->token[base + idx] == solo->token[base + idx])
			idx++;
		if (idx == steps) {
			identical++;
			continue;
		}
		const size_t at = base + idx;
		fprintf(json, "%s{\"sequence\":%u,\"step\":%u,\"solo_token\":%u,\"solo_second\":%u,"
			"\"solo_gap\":%.6g,\"batch_token\":%u,\"batch_second\":%u,\"batch_gap\":%.6g}",
			divergences != 0u ? "," : "", lane, idx, solo->token[at], solo->second[at],
			solo->gap[at], run->token[at], run->second[at], run->gap[at]);
		divergences++;
	}
	return identical;
}

typedef struct LadderWork
{
	uint32_t **prompt;
	uint32_t *token;
	uint32_t *first;
	uint64_t *ns;
	LadderTrace solo;
	LadderTrace run;
	uint32_t vocab;
} LadderWork;

static SparkStatus LadderSoloRefs(Session *s, const RunOptions *opt, LadderWork *w)
{
	SparkStatus st = SPARK_STATUS_OK;
	uint64_t solo_ns = 0u;
	const LadderCfg cfg = { opt, 0, 0, 1u, w->vocab };
	for (uint32_t lane = 0u; st == SPARK_STATUS_OK && lane < opt->max_batch; lane++) {
		uint64_t elapsed = 0u;
		const size_t off = (size_t)lane * opt->new_tokens;
		LadderTrace view = { w->solo.token + off, w->solo.second + off, w->solo.gap + off };
		st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
		if (st == SPARK_STATUS_OK)
			st = SessionPrefillSeq(s, 0u, w->prompt[lane], opt->prompt_tokens, opt->prefill_rows);
		w->token[0] = s->targets[0];
		w->first[lane] = w->token[0];
		if (st == SPARK_STATUS_OK)
			st = LadderDecode(s, &cfg, w->token, &view, &elapsed);
		solo_ns += elapsed;
	}
	if (st == SPARK_STATUS_OK)
		printf("solo references: %u sequences x %u steps in %.2f s\n",
			opt->max_batch, opt->new_tokens, solo_ns / 1e9);
	return st;
}

static uint32_t LadderCountMismatch(const uint32_t *a, const uint32_t *b,
	uint32_t batch, uint32_t stride, uint32_t offset)
{
	uint32_t diff = 0u;
	for (uint32_t lane = 0u; lane < batch; lane++)
		if (a[lane] != b[(size_t)lane * stride + offset])
			diff++;
	return diff;
}

static void LadderEmitEntry(const RunOptions *opt, LadderWork *w,
	uint32_t entry, uint32_t nondet, FILE *json)
{
	const uint32_t batch = opt->batches[entry], steps = opt->new_tokens;
	qsort(w->ns + 1, opt->repeats, sizeof(uint64_t), CompareU64);
	const uint64_t med = w->ns[1u + opt->repeats / 2u];
	fprintf(json, "%s\n{\"batch\":%u,\"step_ms\":%.4f,\"per_sequence_tokens_per_second\":%.4f,"
		"\"aggregate_tokens_per_second\":%.4f,\"runs_seconds\":[",
		entry != 0u ? "," : "", batch, med / 1e6 / steps,
		steps / (med / 1e9), (double)batch * steps / (med / 1e9));
	for (uint32_t rep = 0u; rep <= opt->repeats; rep++)
		fprintf(json, "%s%.6f", rep != 0u ? "," : "", w->ns[rep] / 1e9);
	fprintf(json, "],\"warmup_discarded\":true,\"divergences\":[");
	const uint32_t id = LadderWriteDivergences(json, batch, steps, &w->solo, &w->run);
	fprintf(json, "],\"sequences_identical_to_solo\":%u,\"nondeterministic\":%u}", id, nondet);
	printf("B%u: step %.3f ms, %.3f tok/s per sequence, %.2f tok/s aggregate, "
		"%u/%u sequences identical to solo%s\n", batch, med / 1e6 / steps,
		steps / (med / 1e9), (double)batch * steps / (med / 1e9),
		id, batch, nondet != 0u ? ", NONDETERMINISTIC" : "");
	fflush(stdout);
}

static SparkStatus LadderRunEntry(Session *s, const RunOptions *opt, LadderWork *w,
	uint32_t entry, FILE *json)
{
	const uint32_t batch = opt->batches[entry], steps = opt->new_tokens;
	const LadderCfg cfg = { opt, 0, 0, batch, w->vocab };
	uint32_t nondet = 0u;
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t rep = 0u; st == SPARK_STATUS_OK && rep <= opt->repeats; rep++) {
		st = LadderPrefill(s, &cfg, w->prompt, w->token);
		if (st == SPARK_STATUS_OK)
			nondet += LadderCountMismatch(w->token, w->first, batch, 1u, 0u);
		if (st == SPARK_STATUS_OK)
			st = LadderDecode(s, &cfg, w->token, rep == 0u ? &w->run : 0, &w->ns[rep]);
		if (st == SPARK_STATUS_OK && rep != 0u)
			nondet += LadderCountMismatch(w->token, w->run.token, batch, steps, steps - 1u);
	}
	if (st != SPARK_STATUS_OK)
		return st;
	LadderEmitEntry(opt, w, entry, nondet, json);
	return SPARK_STATUS_OK;
}

static SparkStatus LadderAllocWork(MsrArena *ar, const RunOptions *opt,
	const SparkTokenPrompts *prompts, LadderWork *w)
{
	const uint32_t most = opt->max_batch;
	const size_t cells = (size_t)most * opt->new_tokens;
	w->prompt = (uint32_t **)msr_arena_take(ar, most, sizeof(uint32_t *));
	w->token = (uint32_t *)msr_arena_take(ar, most, sizeof(uint32_t));
	w->first = (uint32_t *)msr_arena_take(ar, most, sizeof(uint32_t));
	w->ns = (uint64_t *)msr_arena_take(ar, opt->repeats + 1u, sizeof(uint64_t));
	w->solo.token = (uint32_t *)msr_arena_take(ar, cells, sizeof(uint32_t));
	w->solo.second = (uint32_t *)msr_arena_take(ar, cells, sizeof(uint32_t));
	w->solo.gap = (float *)msr_arena_take(ar, cells, sizeof(float));
	w->run.token = (uint32_t *)msr_arena_take(ar, cells, sizeof(uint32_t));
	w->run.second = (uint32_t *)msr_arena_take(ar, cells, sizeof(uint32_t));
	w->run.gap = (float *)msr_arena_take(ar, cells, sizeof(float));
	const bool base_ok = w->prompt != 0 && w->token != 0 && w->first != 0 && w->ns != 0;
	const bool solo_ok = w->solo.token != 0 && w->solo.second != 0 && w->solo.gap != 0;
	const bool run_ok = w->run.token != 0 && w->run.second != 0 && w->run.gap != 0;
	if (!base_ok || !solo_ok || !run_ok)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	for (uint32_t lane = 0u; lane < most; lane++) {
		w->prompt[lane] = SynthesizeAt(ar, prompts, opt->prompt_tokens,
			(uint64_t)lane * RUN_PROMPT_STRIDE);
		if (w->prompt[lane] == 0)
			return SPARK_STATUS_CAPACITY_EXCEEDED;
	}
	return SPARK_STATUS_OK;
}

static int32_t RunLadder(Session *s, const RunOptions *opt,
	const SparkTokenPrompts *prompts, const SparkDeviceStageRunnerInfo *info)
{
	const size_t mark = s->arena.used;
	FILE *json = OpenOut(opt, "ladder", ".metal.json", "w");
	LadderWork w;
	memset(&w, 0, sizeof(w));
	w.vocab = info->vocab;
	SparkStatus st = json != 0
		? LadderAllocWork(&s->arena, opt, prompts, &w) : SPARK_STATUS_CAPACITY_EXCEEDED;
	if (st == SPARK_STATUS_OK) {
		fprintf(json, "{\"device\":\"%s\",\"streamed_bytes_per_token\":%" PRIu64 ","
			"\"prompt_tokens\":%u,\"decode_steps\":%u,\"repeats\":%u,\"exact_rows\":%s,"
			"\"batches\":[", info->device, (uint64_t)info->streamed_bytes_per_token,
			opt->prompt_tokens, opt->new_tokens, opt->repeats,
			opt->exact_rows != 0u ? "true" : "false");
		st = LadderSoloRefs(s, opt, &w);
	}
	for (uint32_t e = 0u; st == SPARK_STATUS_OK && e < opt->batch_count; e++)
		st = LadderRunEntry(s, opt, &w, e, json);
	if (json != 0) {
		fprintf(json, "\n]}\n");
		fclose(json);
	}
	s->arena.used = mark;
	return st == SPARK_STATUS_OK ? 0 : 1;
}
