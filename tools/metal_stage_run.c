#include "tools/metal_stage_run_modes.h"

typedef struct SpecRun
{
	SparkSpeculationFrameModel *model;
	uint32_t *tokens;
	uint32_t count;
	uint32_t frames;
	uint32_t drafted;
	uint32_t accepted;
	uint32_t tree_frames;
	uint32_t branches;
	uint32_t off_trunk;
	uint64_t ns;
} SpecRun;

typedef struct SpecFrameReq
{
	const uint32_t *rows;
	uint32_t count;
	uint32_t first;
	const uint32_t *parents;
} SpecFrameReq;

static SparkStatus SpecFrame(Session *s, const SpecFrameReq *req,
	SparkDeviceStageRunnerResult *result)
{
	SparkDeviceStageRunnerBatch batch;
	for (uint32_t row = 0u; row < req->count; row++) {
		const bool has_par = req->parents != 0 && row != 0u;
		s->positions[row] = has_par ? s->positions[req->parents[row]] + 1u : req->first + row;
		s->sequence[row] = 0u;
		s->rows[row] = row;
	}
	memset(&batch, 0, sizeof(batch));
	batch.rows = req->count;
	batch.token_ids = req->rows;
	batch.positions = s->positions;
	batch.sequence_of_row = s->sequence;
	batch.head_rows = req->count;
	batch.head_row_index = s->rows;
	batch.verify = 1u;
	batch.parent_rows = req->parents;
	return SparkDeviceStageRunnerStep(s->runner, &batch, result);
}

typedef struct SpecDraftState
{
	uint32_t *history;
	uint32_t length;
	uint32_t next;
	uint32_t proven;
	uint32_t frame_class;
	uint32_t drafts;
	uint32_t rows;
	uint32_t frame[SPARK_DEVICE_STAGE_VERIFY_ROWS];
	uint32_t parents[SPARK_DEVICE_STAGE_VERIFY_ROWS];
	SparkSpeculationHazard hazards[SPARK_SPECULATION_FRAME_CLASSES];
	SparkSpeculationLookupIndex index;
} SpecDraftState;

static uint32_t SpecHasSibling(const SpecDraftState *st, uint32_t fork, uint32_t tok)
{
	for (uint32_t sib = 1u; sib < st->rows; sib++)
		if (st->parents[sib] == fork - 1u && st->frame[sib] == tok)
			return 1u;
	return 0u;
}

static uint32_t SpecTryBranch(SpecDraftState *st, uint32_t trunk,
	const SparkSpeculationLookupMatch *match)
{
	const uint32_t *alt = st->history + match->source_end + 1u;
	const uint32_t avail = st->length - 1u - match->source_end;
	uint32_t fork = 1u;
	while (fork < trunk && fork <= avail && alt[fork - 1u] == st->frame[fork])
		fork++;
	if (fork >= trunk || fork > avail || SpecHasSibling(st, fork, alt[fork - 1u]) != 0u)
		return 0u;
	uint32_t count = avail - (fork - 1u);
	if (count > trunk - fork)
		count = trunk - fork;
	if (count > SPARK_DEVICE_STAGE_VERIFY_ROWS - st->rows)
		count = SPARK_DEVICE_STAGE_VERIFY_ROWS - st->rows;
	for (uint32_t step = 0u; step < count; step++) {
		st->frame[st->rows + step] = alt[fork - 1u + step];
		st->parents[st->rows + step] = step == 0u ? fork - 1u : st->rows + step - 1u;
	}
	st->rows += count;
	return count != 0u ? 1u : 0u;
}

static void SpecTreeBranches(const Session *s, const RunOptions *opt, SpecDraftState *st,
	const SparkSpeculationLookupMatch *matches, uint32_t match_count)
{
	const uint32_t trunk = st->rows;
	uint32_t branches = 0u;
	if (s->tree_verify == 0u || opt->tree_branches == 0u || trunk < 2u)
		return;
	for (uint32_t idx = 1u; idx < match_count && branches < opt->tree_branches; idx++)
		branches += SpecTryBranch(st, trunk, &matches[idx]);
}

static uint32_t SpecChoose(SpecRun *run, SpecDraftState *st, uint32_t match_len, uint32_t feasible)
{
	SparkSpeculationFrameRequest req;
	SparkSpeculationFrameChoice choice;
	memset(&req, 0, sizeof(req));
	st->frame_class = SparkSpeculationFrameClass(match_len, 0u);
	req.feasible = feasible;
	req.context = st->length;
	req.match_length = match_len;
	req.lanes = 1u;
	req.proven_drafts = st->proven;
	SparkSpeculationFrameChoose(run->model, &st->hazards[st->frame_class], &req, &choice);
	return choice.drafts < feasible ? choice.drafts : feasible;
}

static void SpecBuildFrame(const Session *s, const RunOptions *opt, uint32_t speculate,
	SpecRun *run, SpecDraftState *st)
{
	SparkSpeculationLookupMatch matches[RUN_TREE_MATCHES];
	uint32_t match_count = 0u;
	memset(matches, 0, sizeof(matches));
	st->drafts = 0u;
	st->frame_class = 0u;
	if (speculate != 0u &&
		SparkSpeculationLookupIndexFindRanked(&st->index, st->history, RUN_LOOKUP_MAX_MATCH,
			RUN_LOOKUP_CANDIDATES, matches, RUN_TREE_MATCHES, &match_count) == SPARK_STATUS_OK &&
		match_count != 0u) {
		const uint32_t avail = st->length - 1u - matches[0].source_end;
		const uint32_t feas = avail < opt->draft_max ? avail : opt->draft_max;
		st->drafts = SpecChoose(run, st, matches[0].match_length, feas);
	}
	st->frame[0] = st->next;
	memcpy(st->frame + 1, st->history + matches[0].source_end + 1u,
		(size_t)st->drafts * sizeof(uint32_t));
	st->parents[0] = SPARK_SPECULATION_TREE_FRAME_NO_ROW;
	for (uint32_t r = 1u; r <= st->drafts; r++)
		st->parents[r] = r - 1u;
	st->rows = st->drafts + 1u;
	SpecTreeBranches(s, opt, st, matches, match_count);
}

typedef struct SpecAcceptOut
{
	uint32_t accepted;
	uint32_t trunk_accepted;
	uint32_t bonus_row;
	uint32_t path[SPARK_DEVICE_STAGE_VERIFY_ROWS];
} SpecAcceptOut;

static SparkStatus SpecAcceptTree(Session *s, SpecRun *run, const SpecDraftState *st,
	const uint32_t *argmax, SpecAcceptOut *out)
{
	uint32_t path_begin[2] = { 0u, 1u };
	path_begin[1] = SparkSpeculationTreeResolvePath(st->parents, st->frame, argmax,
		st->rows, out->path);
	out->accepted = path_begin[1] - 1u;
	out->trunk_accepted = 0u;
	while (out->trunk_accepted < out->accepted &&
		out->path[out->trunk_accepted + 1u] == out->trunk_accepted + 1u)
		out->trunk_accepted++;
	out->bonus_row = out->path[out->accepted];
	run->tree_frames++;
	run->off_trunk += out->accepted - out->trunk_accepted;
	for (uint32_t k = st->drafts + 1u; k < st->rows; k++)
		run->branches += st->parents[k] != k - 1u ? 1u : 0u;
	return SparkDeviceStageRunnerKeepPath(s->runner, out->path, path_begin, 1u);
}

static SparkStatus SpecAcceptChain(Session *s, const SpecDraftState *st,
	const uint32_t *argmax, SpecAcceptOut *out)
{
	out->accepted = 0u;
	while (out->accepted < st->drafts && argmax[out->accepted] == st->frame[out->accepted + 1u])
		out->accepted++;
	out->trunk_accepted = out->accepted;
	out->bonus_row = out->accepted;
	for (uint32_t k = 0u; k <= out->accepted; k++)
		out->path[k] = k;
	if (st->drafts == 0u)
		return SPARK_STATUS_OK;
	uint32_t kept = out->accepted + 1u;
	return SparkDeviceStageRunnerKeepRows(s->runner, &kept, 1u);
}

static void SpecObserveDrafts(const RunOptions *opt, SpecRun *run, SpecDraftState *st,
	const SpecAcceptOut *acc, uint64_t elapsed)
{
	const uint64_t obs_ns = opt->tp_degree > 1u
		? 10000000ull + (uint64_t)(st->rows - 1u) * 1500000ull : elapsed;
	SparkSpeculationFrameObserveFrame(run->model, st->rows, st->length, obs_ns);
	SparkSpeculationHazardObserve(&run->model->classes[st->frame_class],
		st->drafts, acc->trunk_accepted, SPARK_SPECULATION_FRAME_ENGINE_DECAY);
	SparkSpeculationHazardObserve(&st->hazards[st->frame_class],
		st->drafts, acc->trunk_accepted, SPARK_SPECULATION_FRAME_REQUEST_DECAY);
	if (acc->trunk_accepted > st->proven)
		st->proven = acc->trunk_accepted;
	run->frames++;
	run->drafted += st->rows - 1u;
	run->accepted += acc->accepted;
}

static SparkStatus SpecStepOnce(Session *s, const RunOptions *opt, uint32_t speculate,
	SpecRun *run, SpecDraftState *st)
{
	const uint32_t pos = st->length;
	st->history[st->length++] = st->next;
	run->tokens[run->count++] = st->next;
	SparkStatus status = SparkSpeculationLookupIndexAppend(&st->index, st->history, st->length);
	if (status != SPARK_STATUS_OK)
		return status;
	SpecBuildFrame(s, opt, speculate, run, st);
	SparkDeviceStageRunnerResult res;
	const uint64_t before = NowNs();
	if (st->drafts == 0u) {
		status = SessionStepOne(s, &st->next, pos, &res);
		if (status == SPARK_STATUS_OK)
			SparkSpeculationFrameObserveChain(run->model, 1u, st->length,
				opt->tp_degree > 1u ? 10000000ull : NowNs() - before);
	} else {
		const SpecFrameReq req = { st->frame, st->rows, pos,
			st->rows > st->drafts + 1u ? st->parents : 0 };
		status = SpecFrame(s, &req, &res);
	}
	if (status != SPARK_STATUS_OK)
		return status;
	SpecAcceptOut acc;
	memset(&acc, 0, sizeof(acc));
	status = (st->rows > st->drafts + 1u)
		? SpecAcceptTree(s, run, st, res.argmax, &acc)
		: SpecAcceptChain(s, st, res.argmax, &acc);
	if (st->drafts != 0u)
		SpecObserveDrafts(opt, run, st, &acc, NowNs() - before);
	uint32_t k = 0u;
	for (; k < acc.accepted && run->count < opt->new_tokens; k++) {
		const uint32_t tok = st->frame[acc.path[k + 1u]];
		st->history[st->length++] = tok;
		run->tokens[run->count++] = tok;
	}
	if (k == acc.accepted)
		st->next = res.argmax[acc.bonus_row];
	return status;
}

static SparkStatus SpecGreedy(Session *s, const RunOptions *opt,
	const SparkTokenPrompt *prompt, uint32_t speculate, SpecRun *run)
{
	const size_t mark = s->arena.used;
	const uint32_t cap = prompt->count + opt->new_tokens + opt->draft_max + 2u;
	SpecDraftState *st = (SpecDraftState *)msr_arena_take(&s->arena, 1u, sizeof(SpecDraftState));
	uint32_t *heads = (uint32_t *)msr_arena_take(&s->arena, RUN_LOOKUP_BUCKETS, sizeof(uint32_t));
	uint32_t *chain = (uint32_t *)msr_arena_take(&s->arena, cap, sizeof(uint32_t));
	if (st != 0)
		st->history = (uint32_t *)msr_arena_take(&s->arena, cap, sizeof(uint32_t));
	const bool mem_ok = st != 0 && st->history != 0 && heads != 0;
	SparkStatus status = (mem_ok && chain != 0 && run->tokens != 0)
		? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
	if (status == SPARK_STATUS_OK)
		status = SparkSpeculationLookupIndexBind(&st->index, heads, RUN_LOOKUP_BUCKETS,
			chain, cap, RUN_LOOKUP_GRAM);
	if (status == SPARK_STATUS_OK)
		status = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
	if (status == SPARK_STATUS_OK)
		status = SessionPrefillSeq(s, 0u, prompt->tokens, prompt->count, opt->prefill_rows);
	if (status == SPARK_STATUS_OK) {
		st->next = s->targets[0];
		st->length = prompt->count;
		memcpy(st->history, prompt->tokens, (size_t)prompt->count * sizeof(uint32_t));
		run->count = run->frames = run->drafted = run->accepted = 0u;
		run->tree_frames = run->branches = run->off_trunk = 0u;
		memset(run->model->classes, 0, sizeof(run->model->classes));
	}
	const uint64_t start = NowNs();
	while (status == SPARK_STATUS_OK && run->count < opt->new_tokens)
		status = SpecStepOnce(s, opt, speculate, run, st);
	run->ns = NowNs() - start;
	s->arena.used = mark;
	return status;
}

static int32_t CompareDoubles(const void *a, const void *b)
{
	const double x = *(const double *)a, y = *(const double *)b;
	if (x < y)
		return -1;
	return x > y ? 1 : 0;
}

static void SpecObserveCurve(uint32_t tp_degree, uint32_t rows, uint32_t length,
	double ms, SparkSpeculationFrameModel *model)
{
	if (rows == 1u) {
		const uint64_t ns = tp_degree > 1u ? 10000000ull : (uint64_t)(ms * 1e6);
		SparkSpeculationFrameObserveChain(model, 1u, length, ns);
		return;
	}
	const uint64_t ns = tp_degree > 1u
		? 10000000ull + (uint64_t)(rows - 1u) * 1500000ull : (uint64_t)(ms * 1e6);
	SparkSpeculationFrameObserveFrame(model, rows, length, ns);
}

static SparkStatus SpecCostSize(Session *s, const RunOptions *opt,
	const SparkTokenPrompt *p, uint32_t rows, double *verify_and_keep)
{
	double *verify = verify_and_keep;
	double *keep = verify_and_keep + opt->repeats + 1u;
	SparkDeviceStageRunnerResult res;
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t rep = 0u; st == SPARK_STATUS_OK && rep <= opt->repeats; rep++) {
		uint32_t kept = rows;
		st = SparkDeviceStageRunnerResetSequence(s->runner, 0u);
		if (st == SPARK_STATUS_OK)
			st = SessionPrefillSeq(s, 0u, p->tokens, p->count, opt->prefill_rows);
		uint64_t before = NowNs();
		if (st == SPARK_STATUS_OK) {
			const SpecFrameReq req = { p->tokens, rows, p->count, 0 };
			st = SpecFrame(s, &req, &res);
		}
		verify[rep] = (NowNs() - before) / 1e6;
		before = NowNs();
		if (st == SPARK_STATUS_OK)
			st = SparkDeviceStageRunnerKeepRows(s->runner, &kept, 1u);
		keep[rep] = (NowNs() - before) / 1e6;
	}
	return st;
}

static SparkStatus SpecCostCurve(Session *s, const RunOptions *opt,
	const SparkTokenPrompt *p, SparkSpeculationFrameModel *model, FILE *json)
{
	const size_t mark = s->arena.used;
	const uint32_t stride = opt->repeats + 1u;
	double *buf = (double *)msr_arena_take(&s->arena, (size_t)stride * 2u, sizeof(double));
	SparkStatus st = buf != 0 ? SPARK_STATUS_OK : SPARK_STATUS_CAPACITY_EXCEEDED;
	fprintf(json, "\"verify_frames\":[");
	for (uint32_t sz = 0u; st == SPARK_STATUS_OK && sz < RUN_FRAME_SIZES; sz++) {
		const uint32_t rows = run_frame_sizes[sz];
		double *verify = buf, *keep = buf + stride;
		st = SpecCostSize(s, opt, p, rows, buf);
		if (st != SPARK_STATUS_OK)
			break;
		for (uint32_t rep = 1u; rep <= opt->repeats; rep++)
			SpecObserveCurve(opt->tp_degree, rows, p->count,
				rows == 1u ? verify[rep] : verify[rep] + keep[rep], model);
		qsort(verify + 1, opt->repeats, sizeof(double), CompareDoubles);
		qsort(keep + 1, opt->repeats, sizeof(double), CompareDoubles);
		const uint32_t mid = 1u + opt->repeats / 2u;
		fprintf(json, "%s{\"rows\":%u,\"verify_ms\":%.4f,\"keep_all_ms\":%.4f}",
			sz != 0u ? "," : "", rows, verify[mid], keep[mid]);
		printf("verify frame %2u rows: %.3f ms, keeping all rows %.3f ms\n",
			rows, verify[mid], keep[mid]);
	}
	fprintf(json, "]");
	s->arena.used = mark;
	return st;
}

typedef struct SpecBenchWork
{
	SpecRun plain;
	SpecRun spec;
	double *plain_rate;
	double *spec_rate;
	FILE *json;
} SpecBenchWork;

static uint32_t SpecSamePrefix(const SpecRun *a, const SpecRun *b, uint32_t cur)
{
	for (uint32_t t = 0u; t < cur; t++)
		if (t >= a->count || t >= b->count || a->tokens[t] != b->tokens[t])
			return t;
	return cur;
}

static void SpecEmitPromptStats(const RunOptions *opt, const SparkTokenPrompt *p,
	uint32_t idx, uint32_t same, SpecBenchWork *w)
{
	qsort(w->plain_rate + 1, opt->repeats, sizeof(double), CompareDoubles);
	qsort(w->spec_rate + 1, opt->repeats, sizeof(double), CompareDoubles);
	const uint32_t mid = 1u + opt->repeats / 2u, last = opt->repeats;
	fprintf(w->json, "%s{\"name\":\"%s\",\"prompt_tokens\":%u,\"tokens_identical\":%u,"
		"\"plain_tokens_per_second\":%.4f,\"spec_tokens_per_second\":%.4f,"
		"\"plain_runs_tokens_per_second\":[%.4f,%.4f],\"spec_runs_tokens_per_second\":[%.4f,%.4f],"
		"\"frames\":%u,\"drafted\":%u,\"accepted\":%u,\"tree_frames\":%u,\"branches\":%u,"
		"\"accepted_off_trunk\":%u,\"spec_tokens\":[",
		idx != 0u ? "," : "", p->name, p->count, same, w->plain_rate[mid], w->spec_rate[mid],
		w->plain_rate[1], w->plain_rate[last], w->spec_rate[1], w->spec_rate[last],
		w->spec.frames, w->spec.drafted, w->spec.accepted, w->spec.tree_frames,
		w->spec.branches, w->spec.off_trunk);
	for (uint32_t t = 0u; t < w->spec.count; t++)
		fprintf(w->json, "%s%u", t != 0u ? "," : "", w->spec.tokens[t]);
	fprintf(w->json, "]}");
	printf("%s: %u of %u tokens identical in every run; %.2f tok/s plain (%.2f-%.2f), "
		"%.2f tok/s with lookup speculation (%.2f-%.2f); %u frames, %u of %u drafts accepted, "
		"%u tree frames with %u branches, %u accepted off the trunk\n",
		p->name, same, opt->new_tokens, w->plain_rate[mid], w->plain_rate[1], w->plain_rate[last],
		w->spec_rate[mid], w->spec_rate[1], w->spec_rate[last], w->spec.frames,
		w->spec.accepted, w->spec.drafted, w->spec.tree_frames, w->spec.branches, w->spec.off_trunk);
	fflush(stdout);
}

static SparkStatus SpecEvalPrompt(Session *s, const RunOptions *opt,
	const SparkTokenPrompt *p, uint32_t idx, SpecBenchWork *w)
{
	uint32_t same = opt->new_tokens;
	SparkStatus st = SPARK_STATUS_OK;
	for (uint32_t run = 0u; st == SPARK_STATUS_OK && run <= opt->repeats; run++) {
		st = SpecGreedy(s, opt, p, 0u, &w->plain);
		if (st == SPARK_STATUS_OK)
			st = SpecGreedy(s, opt, p, 1u, &w->spec);
		w->plain_rate[run] = w->plain.count / (w->plain.ns / 1e9);
		w->spec_rate[run] = w->spec.count / (w->spec.ns / 1e9);
		if (st == SPARK_STATUS_OK)
			same = SpecSamePrefix(&w->plain, &w->spec, same);
	}
	if (st != SPARK_STATUS_OK)
		return st;
	SpecEmitPromptStats(opt, p, idx, same, w);
	w->plain.off_trunk = (same == opt->new_tokens) ? 1u : 0u;
	return SPARK_STATUS_OK;
}

static int32_t RunSpec(Session *s, const RunOptions *opt,
	const SparkTokenPrompts *gate, const SparkTokenPrompts *extra)
{
	const size_t mark = s->arena.used;
	SpecBenchWork w;
	memset(&w, 0, sizeof(w));
	w.json = OpenOut(opt, "spec", ".metal.json", "w");
	SparkSpeculationFrameModel *model =
		(SparkSpeculationFrameModel *)msr_arena_take(&s->arena, 1u, sizeof(*model));
	w.plain_rate = (double *)msr_arena_take(&s->arena, opt->repeats + 1u, sizeof(double));
	w.spec_rate = (double *)msr_arena_take(&s->arena, opt->repeats + 1u, sizeof(double));
	w.plain.tokens = (uint32_t *)msr_arena_take(&s->arena, opt->new_tokens, sizeof(uint32_t));
	w.spec.tokens = (uint32_t *)msr_arena_take(&s->arena, opt->new_tokens, sizeof(uint32_t));
	w.plain.model = model;
	w.spec.model = model;
	const bool ok1 = w.json != 0 && model != 0 && w.plain_rate != 0;
	SparkStatus st = (ok1 && w.spec_rate != 0 && w.spec.tokens != 0)
		? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
	if (st == SPARK_STATUS_OK) {
		fprintf(w.json, "{\"new_tokens\":%u,\"draft_max\":%u,\"repeats\":%u,"
			"\"lookup\":{\"gram\":%u,\"max_match\":%u,\"candidates\":%u},",
			opt->new_tokens, opt->draft_max, opt->repeats,
			RUN_LOOKUP_GRAM, RUN_LOOKUP_MAX_MATCH, RUN_LOOKUP_CANDIDATES);
		st = SpecCostCurve(s, opt, &extra->prompts[0], model, w.json);
		fprintf(w.json, ",\"prompts\":[");
	}
	const uint32_t total = gate->count + extra->count;
	uint32_t identical = 0u;
	for (uint32_t idx = 0u; st == SPARK_STATUS_OK && idx < total; idx++) {
		const SparkTokenPrompt *p = idx < gate->count
			? &gate->prompts[idx] : &extra->prompts[idx - gate->count];
		st = SpecEvalPrompt(s, opt, p, idx, &w);
		identical += w.plain.off_trunk;
	}
	if (w.json != 0) {
		fprintf(w.json, "],\"prompts_identical\":%u,\"prompt_count\":%u}\n", identical, total);
		fclose(w.json);
	}
	s->arena.used = mark;
	return (st == SPARK_STATUS_OK && identical == total) ? 0 : 1;
}

static int32_t RunRankProcess(const RunOptions *opt, SparkDeviceStageRunnerConfig *cfg,
	SparkDeviceCollective *collective, char *pack, size_t pack_bytes)
{
	char hosts_text[4096];
	const char *hosts[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
	const bool bad_tp = opt->tp_degree < 2u || opt->tp_rank >= opt->tp_degree ||
		opt->tp_degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS;
	if (bad_tp || strlen(opt->pack) + 2u >= pack_bytes) {
		fprintf(stderr, "metal_stage_run: --rank needs --tp N with the rank below N\n");
		return 1;
	}
	snprintf(hosts_text, sizeof(hosts_text), "%s", opt->tp_hosts != 0 ? opt->tp_hosts : "");
	char *cursor = hosts_text;
	for (uint32_t i = 0u; i < opt->tp_degree; i++) {
		char *comma = cursor != 0 ? strchr(cursor, ',') : 0;
		hosts[i] = (cursor != 0 && *cursor != 0) ? cursor : "127.0.0.1";
		if (comma != 0)
			*comma = 0;
		cursor = comma != 0 ? comma + 1 : 0;
	}
	(void)SparkDeviceRankPath(opt->pack, opt->tp_rank, pack, pack_bytes);
	const uint16_t port = (uint16_t)(opt->tp_port != 0u ? opt->tp_port : 47100u);
	if (SparkDeviceCollectiveTb5Create(collective, opt->tp_degree, opt->tp_rank,
		hosts, port) != SPARK_STATUS_OK) {
		fprintf(stderr, "metal_stage_run: rank %u could not connect to its %u peers\n",
			opt->tp_rank, opt->tp_degree - 1u);
		return 1;
	}
	cfg->pack_path = pack;
	cfg->tp_rank = opt->tp_rank;
	cfg->collective = collective;
	return 0;
}

static int32_t LoadSpecExtra(const RunOptions *opt, SparkTokenPrompts *extra)
{
	memset(extra, 0, sizeof(*extra));
	if (strcmp(opt->mode, "spec") != 0)
		return 0;
	if (opt->spec_prompts == 0 || SparkTokenPromptsLoad(opt->spec_prompts, extra) != SPARK_STATUS_OK) {
		fprintf(stderr, "metal_stage_run: spec mode needs --spec-prompts\n");
		return 1;
	}
	const uint32_t need = run_frame_sizes[RUN_FRAME_SIZES - 1u];
	if (extra->prompts[0].count < need) {
		fprintf(stderr,
			"metal_stage_run: the verify frames are built from the first speculation prompt, "
			"%s, which has %u tokens; it needs at least %u\n",
			extra->prompts[0].name, extra->prompts[0].count, need);
		SparkTokenPromptsFree(extra);
		return 1;
	}
	return 0;
}

static void ConfigureRunner(const RunOptions *opt, SparkDeviceStageRunnerConfig *cfg)
{
	cfg->pack_path = opt->pack;
	cfg->max_rows = opt->prefill_rows;
	cfg->sequences = strcmp(opt->mode, "pairs") == 0 ? 2u : 1u;
	cfg->max_context = RUN_MAX_CONTEXT;
	cfg->head_rows = 1u;
	if (strcmp(opt->mode, "teacher") == 0)
		cfg->head_rows = opt->prefill_rows;
	else if (strcmp(opt->mode, "pairs") == 0)
		cfg->head_rows = 2u;
	cfg->state_budget_bytes = RUN_STATE_BUDGET;
	if (strcmp(opt->mode, "spec") == 0)
		cfg->head_rows = SPARK_DEVICE_STAGE_VERIFY_ROWS;
	if (strcmp(opt->mode, "ladder") == 0) {
		cfg->sequences = opt->max_batch;
		cfg->head_rows = opt->max_batch;
		cfg->max_context = opt->prompt_tokens + opt->new_tokens + 1u;
		cfg->state_budget_bytes = RUN_LADDER_STATE_BUDGET;
	}
	if (cfg->max_rows < cfg->head_rows)
		cfg->max_rows = cfg->head_rows;
	cfg->linear_weight_codec = SPARK_WEIGHT_CODEC_BF16;
	cfg->verify_pack = opt->verify;
	cfg->tp_degree = opt->tp_degree;
	cfg->weight_segment_bytes = opt->stream_weights != 0u ? RUN_WEIGHT_SEGMENT_BYTES : 0u;
}

static int32_t SessionOpen(Session *s, const RunOptions *opt,
	const SparkDeviceStageRunnerConfig *cfg, SparkDeviceStageRunnerInfo *info)
{
	memset(s, 0, sizeof(*s));
	uint32_t min_cap = (cfg != 0 && cfg->max_rows > cfg->sequences) ? cfg->max_rows : (cfg != 0 ? cfg->sequences : 0u);
	if (opt->mode != 0 && strcmp(opt->mode, "pairs") == 0 && min_cap < 2u)
		min_cap = 2u;
	s->capacity = opt->prefill_rows > min_cap ? opt->prefill_rows : min_cap;
	if (msr_arena_init(&s->arena, 0u) != 0 || msr_arena_init(&s->route_arena, 128ull << 20) != 0)
		return 1;
	uint32_t *slab = (uint32_t *)msr_arena_take(&s->arena, (size_t)s->capacity * 6u, sizeof(uint32_t));
	if (slab == 0)
		return 1;
	s->rows = slab;
	s->positions = slab + s->capacity;
	s->sequence = slab + (size_t)s->capacity * 2u;
	s->targets = slab + (size_t)s->capacity * 3u;
	s->kept = slab + (size_t)s->capacity * 4u;
	s->parents = slab + (size_t)s->capacity * 5u;
	const uint64_t start = NowNs();
	if (SparkDeviceStageRunnerOpen(&s->runner, cfg) != SPARK_STATUS_OK)
		return 1;
	SparkDeviceStageRunnerInfoGet(s->runner, info);
	s->layers = info->layers;
	s->tree_verify = info->tree_verify;
	printf("opened %s on %s (%s) in %.2f s: pack %" PRIu64 " bytes%s%s, device state %" PRIu64 " bytes\n",
		opt->pack, info->device, info->target, (NowNs() - start) / 1e9,
		(uint64_t)info->pack_bytes, opt->verify != 0u ? ", sha256 " : "",
		opt->verify != 0u ? info->pack_sha256 : "", (uint64_t)info->device_state_bytes);
	return 0;
}

static void SessionClose(Session *s)
{
	if (s->runner != 0)
		SparkDeviceStageRunnerClose(s->runner);
	if (s->routes.host != 0)
		SparkDeviceFree(&s->routes);
	msr_arena_destroy(&s->route_arena);
	msr_arena_destroy(&s->arena);
}

static int32_t RunGreedyOrPairs(Session *s, const RunOptions *opt,
	const SparkTokenPrompts *prompts, uint32_t is_pairs)
{
	FILE *json = OpenOut(opt, is_pairs != 0u ? "pairs" : "greedy", ".metal.json", "w");
	if (json == 0)
		return 1;
	fprintf(json, "{\"new_tokens\":%u,\"prompts\":[\n", opt->new_tokens);
	int32_t failed = 0;
	const uint32_t step = is_pairs != 0u ? 2u : 1u;
	for (uint32_t idx = 0u; !failed && idx + (step - 1u) < prompts->count; idx += step) {
		if (is_pairs != 0u) {
			const SparkTokenPrompt *pair[2] = {
				&prompts->prompts[idx], &prompts->prompts[idx + 1u]
			};
			failed = RunPair(s, opt, pair, json, idx == 0u);
		} else {
			failed = RunGreedy(s, opt, &prompts->prompts[idx], json, idx == 0u);
		}
	}
	fprintf(json, "\n]}\n");
	fclose(json);
	return failed;
}

static int32_t DispatchMode(Session *s, const RunOptions *opt,
	const SparkTokenPrompts *prompts, const SparkTokenPrompts *extra,
	const SparkDeviceStageRunnerInfo *info)
{
	if (strcmp(opt->mode, "teacher") == 0) {
		int32_t failed = 0;
		for (uint32_t i = 0u; !failed && i < prompts->count; i++)
			failed = RunTeacher(s, opt, &prompts->prompts[i], info->vocab);
		return failed;
	}
	if (strcmp(opt->mode, "greedy") == 0)
		return RunGreedyOrPairs(s, opt, prompts, 0u);
	if (strcmp(opt->mode, "pairs") == 0)
		return RunGreedyOrPairs(s, opt, prompts, 1u);
	if (strcmp(opt->mode, "bench") == 0)
		return RunBench(s, opt, prompts, info);
	if (strcmp(opt->mode, "ladder") == 0)
		return RunLadder(s, opt, prompts, info);
	if (strcmp(opt->mode, "spec") == 0)
		return RunSpec(s, opt, prompts, extra);
	return 2;
}

int main(int argc, char **argv)
{
	RunOptions opt;
	SparkTokenPrompts prompts, extra;
	SparkDeviceStageRunnerConfig cfg;
	SparkDeviceStageRunnerInfo info;
	Session session;
	SparkDeviceCollective collective;
	char rank_pack[4096];
	setvbuf(stdout, 0, _IOLBF, 0);
	memset(&collective, 0, sizeof(collective));
	memset(&cfg, 0, sizeof(cfg));
	if (ParseOptions((int32_t)argc, argv, &opt) != 0)
		return Usage(argv[0]);
	cfg.model = RunModel(opt.model, opt.tp_degree);
	cfg.output_vocabulary = cfg.model != 0 ? RunModelOutputVocabulary(cfg.model) : 0u;
	if (cfg.model == 0 || cfg.output_vocabulary == 0u)
		return Usage(argv[0]);
	if (SparkTokenPromptsLoad(opt.prompts, &prompts) != SPARK_STATUS_OK)
		return 1;
	if (LoadSpecExtra(&opt, &extra) != 0) {
		SparkTokenPromptsFree(&prompts);
		return 1;
	}
	mkdir(opt.out, 0755);
	ConfigureRunner(&opt, &cfg);
	if (opt.tp_process != 0u &&
		RunRankProcess(&opt, &cfg, &collective, rank_pack, sizeof(rank_pack)) != 0)
		return 1;
	int32_t failed = SessionOpen(&session, &opt, &cfg, &info);
	if (!failed) {
		failed = DispatchMode(&session, &opt, &prompts, &extra, &info);
		if (failed == 2)
			failed = Usage(argv[0]);
	}
	SessionClose(&session);
	if (collective.context != 0)
		SparkDeviceCollectiveTb5Destroy(&collective);
	SparkTokenPromptsFree(&extra);
	SparkTokenPromptsFree(&prompts);
	return failed ? 1 : 0;
}
