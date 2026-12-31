#include "draftd_control_helpers.h"

static uint64_t DraftdRuleKey(const SparkRowSampling *rule)
{
	uint32_t inv = 0u, nuc = 0u;
	memcpy(&inv, &rule->inverse_temperature, sizeof(inv));
	memcpy(&nuc, &rule->nucleus, sizeof(nuc));
	return (rule->seed * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)inv << 32u) ^ nuc ^ ((uint64_t)rule->top_k << 17u);
}

static uint32_t DraftdStartsWith(const uint32_t *toks, uint32_t count, const uint32_t *pfx, uint32_t pfx_cnt)
{
	if ( !pfx_cnt ) return 1u;
	return count >= pfx_cnt && toks && pfx && !memcmp(toks, pfx, sizeof(*toks) * pfx_cnt);
}

static const DraftdStream *DraftdContinuation(const DraftdReplay *rep, uint64_t rule,
	const uint32_t *committed, uint32_t count)
{
	const DraftdStream *best = 0;
	for ( uint32_t idx = 0u; idx < rep->count; ++idx ) {
		const DraftdStream *st = &rep->streams[idx];
		if ( st->rule == rule && st->count > count && (!best || st->count > best->count) ) {
			if ( DraftdStartsWith(&rep->token_slab[st->offset], st->count, committed, count) ) best = st;
		}
	}
	return best;
}

static void DraftdDropStream(DraftdReplay *rep, uint32_t idx)
{
	const uint32_t off = rep->streams[idx].offset, cnt = rep->streams[idx].count;
	memmove(&rep->token_slab[off], &rep->token_slab[off + cnt], sizeof(*rep->token_slab) * (rep->slab_used - off - cnt));
	rep->slab_used -= cnt;
	for ( uint32_t cur = idx + 1u; cur < rep->count; ++cur ) rep->streams[cur].offset -= cnt;
	memmove(&rep->streams[idx], &rep->streams[idx + 1u], (--rep->count - idx) * sizeof(*rep->streams));
}

static int32_t DraftdExtendStream(DraftdReplay *rep, uint32_t idx, const uint32_t *committed, uint32_t count)
{
	DraftdStream *st = &rep->streams[idx];
	const uint32_t *toks = &rep->token_slab[st->offset];
	if ( DraftdStartsWith(toks, st->count, committed, count) ) return 1;
	if ( !DraftdStartsWith(committed, count, toks, st->count) ) return 0;
	const uint32_t extra = count - st->count;
	if ( idx + 1u == rep->count && extra <= rep->slab_capacity - rep->slab_used ) {
		memcpy(&rep->token_slab[st->offset + st->count], committed + st->count, sizeof(*rep->token_slab) * extra);
		st->count = count;
		rep->slab_used += extra;
		return 1;
	}
	DraftdDropStream(rep, idx);
	return -1;
}

static SparkStatus DraftdLearn(DraftdReplay *rep, uint64_t rule, const uint32_t *committed, uint32_t count)
{
	if ( count && !committed ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( !rep->token_slab || count > rep->slab_capacity ) return SPARK_STATUS_OK;
	for ( uint32_t idx = 0u; idx < rep->count; ++idx ) {
		if ( rep->streams[idx].rule != rule ) continue;
		const int32_t ext = DraftdExtendStream(rep, idx, committed, count);
		if ( ext > 0 ) return SPARK_STATUS_OK;
		if ( ext < 0 ) break;
	}
	while ( rep->count && (rep->count >= rep->capacity || count > rep->slab_capacity - rep->slab_used) )
		DraftdDropStream(rep, 0u);
	if ( count ) memcpy(&rep->token_slab[rep->slab_used], committed, sizeof(*rep->token_slab) * count);
	rep->streams[rep->count++] = (DraftdStream){rule, rep->slab_used, count};
	rep->slab_used += count;
	return SPARK_STATUS_OK;
}

static uint64_t DraftdTapEnd(const DraftdReplay *rep, uint64_t seq_id)
{
	for ( uint32_t idx = 0u; idx < rep->seen_count; ++idx )
		if ( rep->seen[idx].sequence_id == seq_id ) return rep->seen[idx].end;
	return 0u;
}

static void DraftdIngest(DraftdReplay *rep, const SparkTapStreamReaderFrame *frame)
{
	const uint64_t first = frame->header.first_position, end = first + frame->header.row_count;
	uint32_t idx = 0u;
	while ( idx < rep->seen_count && rep->seen[idx].sequence_id != frame->header.sequence_id ) idx++;
	if ( idx == rep->seen_count ) {
		if ( rep->seen_count == DRAFTD_SUMMARY_KEYS ) {
			memmove(rep->seen, rep->seen + 1u, (DRAFTD_SUMMARY_KEYS - 1u) * sizeof(*rep->seen));
			idx = --rep->seen_count;
		}
		rep->seen[idx] = (DraftdTapSeen){frame->header.sequence_id, 0u};
		rep->seen_count++;
	}
	if ( !first || (first <= rep->seen[idx].end && end > rep->seen[idx].end) ) rep->seen[idx].end = end;
}

static uint32_t DraftdEnginePropose(DraftdLane *lane, const SparkDraftServerRequest *req)
{
	uint32_t count = 0u;
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	lane->answer_count = 0u;
	if ( !lane->active ) return DraftdMarkUnavail(lane);
	const uint32_t cap = req->node_capacity < lane->max_nodes ? req->node_capacity : lane->max_nodes;
	const SparkStatus st = lane->module->propose(lane->module_state, req, lane->answer_nodes, cap, &count);
	if ( st == SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS ) return 0u;
	if ( st == SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT ) return DraftdMarkUnavail(lane);
	if ( st != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS ) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		return 1u;
	}
	if ( count > 1u ) lane->replay.drafted++;
	else lane->replay.unknown++;
	lane->answer_count = count;
	return 1u;
}

static void DraftdPropose(DraftdLane *lane, const SparkDraftServerRequest *req)
{
	DraftdReplay *rep = &lane->replay;
	const uint64_t rule = DraftdRuleKey(&req->sampling);
	const uint32_t sbit = req->speculator_mask & (~req->speculator_mask + 1u);
	const uint32_t cap = req->node_capacity < lane->max_nodes ? req->node_capacity : lane->max_nodes;
	if ( !cap ) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_BAD_REQUEST;
		lane->answer_count = 0u;
		return;
	}
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	if ( rep->require_taps && DraftdTapEnd(rep, req->sequence_id) < req->position ) {
		DraftdMarkUnavail(lane);
		return;
	}
	const DraftdStream *fol = DraftdContinuation(rep, rule, req->committed_token_ids, req->committed_token_count);
	uint32_t depth = fol ? (fol->count - req->committed_token_count) : 0u, count = 1u;
	if ( depth > req->depth ) depth = req->depth;
	if ( depth > cap - 1u ) depth = cap - 1u;
	lane->answer_nodes[0] = (SparkDraftBridgeNode){
		req->anchor_token_id, SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX, 0u, sbit, 1.0f
	};
	for ( uint32_t idx = 0u; idx < depth; ++idx ) {
		const uint32_t tok = rep->token_slab[fol->offset + req->committed_token_count + idx];
		lane->answer_nodes[count++] = (SparkDraftBridgeNode){tok, idx, idx + 1u, sbit, rep->confidence};
	}
	if ( DraftdLearn(rep, rule, req->committed_token_ids, req->committed_token_count) != SPARK_STATUS_OK ) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		lane->answer_count = 0u;
		return;
	}
	if ( count > 1u ) rep->drafted++;
	else rep->unknown++;
	lane->answer_count = count;
}

static int32_t DraftdCheckLaneSchema(const SparkJsonDocument *doc, int32_t obj, int32_t taps, int32_t drafter)
{
	const char *lane_m[] = {
		"name", "host", "draft_port", "target_model", "max_committed_tokens",
		"max_nodes", "io_timeout_ms", "taps", "drafter"
	};
	const char *tap_m[] = {"host", "port", "model_tag", "hidden", "entries", "max_rows"};
	const char *draft_m[] = {
		"kind", "confidence", "streams", "require_taps", "delay_ms", "module",
		"pack", "model", "revision", "context_bytes", "wait_ms"
	};
	int32_t unk = -1;
	int32_t bad = SparkJsonValidateObjectMembersKnown(doc, obj, lane_m, 9u, &unk) != SPARK_STATUS_OK || drafter < 0;
	if ( !bad ) bad = SparkJsonValidateObjectMembersKnown(doc, drafter, draft_m, 11u, &unk) != SPARK_STATUS_OK;
	if ( !bad && taps >= 0 ) bad = SparkJsonValidateObjectMembersKnown(doc, taps, tap_m, 6u, &unk) != SPARK_STATUS_OK;
	if ( bad ) fprintf(stderr, "sparkpipe_draftd: a lane has an unknown member or no \"drafter\"\n");
	return !bad;
}

static int32_t DraftdReadLaneCore(const SparkJsonDocument *doc, int32_t obj,
	int32_t drafter, DraftdLane *lane, char kind[32])
{
	SparkDraftServerConfig *srv = &lane->server_config;
	if ( !DraftdStr(doc, obj, "*name", lane->name, sizeof(lane->name)) ||
		!DraftdStr(doc, obj, "host", lane->draft_host, sizeof(lane->draft_host)) ||
		!DraftdStr(doc, obj, "*target_model", srv->target_model, sizeof(srv->target_model)) )
		return 0;
	if ( !DraftdUInt(doc, obj, "draft_port", &srv->port, 0u) ||
		!DraftdUInt(doc, obj, "max_committed_tokens", &srv->max_committed_tokens, 1048576u) ||
		!DraftdUInt(doc, obj, "max_nodes", &srv->max_nodes, 256u) ||
		!DraftdUInt(doc, obj, "io_timeout_ms", &srv->io_timeout_ms, 2000u) )
		return 0;
	return DraftdStr(doc, drafter, "*kind", kind, 32u) &&
		DraftdUInt(doc, drafter, "streams", &lane->replay.capacity, 256u) &&
		DraftdUInt(doc, drafter, "require_taps", &lane->replay.require_taps, 0u) &&
		DraftdUInt(doc, drafter, "delay_ms", &lane->replay.delay_ms, 0u) &&
		DraftdUInt(doc, drafter, "wait_ms", &lane->wait_ms, 12u);
}

static int32_t DraftdReadEngineSpec(const SparkJsonDocument *doc, int32_t drafter, DraftdLane *lane)
{
	const int32_t ctx = SparkJsonFindObjectMember(doc, drafter, "context_bytes");
	int32_t ok = DraftdStr(doc, drafter, "*module", lane->module_path, DRAFTD_PATH_BYTES) &&
			DraftdStr(doc, drafter, "*pack", lane->pack_path, DRAFTD_PATH_BYTES) &&
			DraftdStr(doc, drafter, "*model", lane->model, sizeof(lane->model));
	if ( !ok || !DraftdStr(doc, drafter, "*revision", lane->revision, sizeof(lane->revision)) ||
			ctx < 0 || SparkJsonGetUInt64(doc, ctx, &lane->context_bytes) != SPARK_STATUS_OK ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: an engine drafter names its module, pack, model, "
			"revision and context_bytes\n", lane->name);
		return 0;
	}
	if ( !draftd_weightd_socket[0] ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: an engine drafter needs the config's \"weightd_socket\"\n",
			lane->name);
		return 0;
	}
	return 1;
}

static int32_t DraftdReadTapSpec(const SparkJsonDocument *doc, int32_t taps, DraftdLane *lane)
{
	SparkTapStreamReaderConfig *rdr = &lane->tap_config;
	char entries[512] = "";
	*rdr = (SparkTapStreamReaderConfig){
		.abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION,
		.descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES,
		.host = lane->tap_host, .io_timeout_ms = lane->server_config.io_timeout_ms
	};
	int32_t ok = DraftdStr(doc, taps, "host", lane->tap_host, sizeof(lane->tap_host)) &&
			DraftdStr(doc, taps, "model_tag", rdr->model_tag, sizeof(rdr->model_tag)) &&
			DraftdStr(doc, taps, "*entries", entries, sizeof(entries)) &&
			DraftdUInt(doc, taps, "port", &rdr->port, 0u);
	if ( !ok || !DraftdUInt(doc, taps, "hidden", &rdr->hidden, 0u) ||
			!DraftdUInt(doc, taps, "max_rows", &rdr->max_rows, 2048u) ||
			SparkTapStreamReaderParseEntries(entries, rdr->required,
				SPARK_TAP_STREAM_MAX_ENTRIES, &rdr->required_count) != SPARK_STATUS_OK ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: the \"taps\" object is not valid\n", lane->name);
		return 0;
	}
	lane->has_taps = 1u;
	return 1;
}

static SparkStatus DraftdValidateRules(const SparkJsonDocument *doc, int32_t drafter,
	int32_t taps, DraftdLane *lane, const char *kind)
{
	lane->replay.confidence = 0.9f;
	const int32_t ctok = SparkJsonFindObjectMember(doc, drafter, "confidence");
	if ( ctok >= 0 && (SparkJsonGetFloat(doc, ctok, &lane->replay.confidence) != SPARK_STATUS_OK ||
		!(lane->replay.confidence >= 0.0f && lane->replay.confidence <= 1.0f)) ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: \"confidence\" must be a number in [0, 1]\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	lane->engine = !strcmp(kind, "engine") ? 1u : 0u;
	if ( (!lane->engine && strcmp(kind, "replay")) || !lane->replay.capacity || lane->replay.require_taps > 1u ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: the drafter kind must be \"replay\" or \"engine\", "
			"with streams of at least 1 and require_taps 0 or 1\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( lane->replay.require_taps && taps < 0 ) {
		fprintf(stderr, "sparkpipe_draftd: lane %s requires taps but has no \"taps\" stream\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if ( lane->replay.capacity > DRAFTD_MAX_STREAMS || lane->server_config.max_nodes > DRAFTD_MAX_NODES )
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	return SPARK_STATUS_OK;
}

static SparkStatus DraftdLaneOpen(const SparkJsonDocument *doc, int32_t object, DraftdLane *lane)
{
	SparkDraftServerConfig *srv = &lane->server_config;
	char kind[32] = "";
	const int32_t taps = SparkJsonFindObjectMember(doc, object, "taps");
	const int32_t drafter = SparkJsonFindObjectMember(doc, object, "drafter");
	*srv = (SparkDraftServerConfig){
		.abi_version = SPARK_DRAFT_SERVER_ABI_VERSION,
		.descriptor_bytes = SPARK_DRAFT_SERVER_CONFIG_BYTES
	};
	strcpy(lane->draft_host, "127.0.0.1");
	strcpy(lane->tap_host, "0.0.0.0");
	if ( !DraftdCheckLaneSchema(doc, object, taps, drafter) || !DraftdReadLaneCore(doc, object, drafter, lane, kind) )
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	const SparkStatus rrc = DraftdValidateRules(doc, drafter, taps, lane, kind);
	if ( rrc != SPARK_STATUS_OK ) SPARK_FAIL(rrc);
	if ( lane->engine && !DraftdReadEngineSpec(doc, drafter, lane) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	srv->host = lane->draft_host;
	lane->max_nodes = srv->max_nodes;
	if ( taps >= 0 && !DraftdReadTapSpec(doc, taps, lane) ) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if ( lane->engine ) {
		printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s listening=on-activate\n",
			lane->name, srv->port, lane->has_taps ? lane->tap_config.port : 0u, kind);
		fflush(stdout);
		return SPARK_STATUS_OK;
	}
	const SparkStatus src = draftd_replay_slab_alloc(&lane->replay, srv->max_committed_tokens);
	if ( src != SPARK_STATUS_OK ) SPARK_FAIL(src);
	if ( DraftdLanePortsOpen(lane) != SPARK_STATUS_OK ) {
		draftd_replay_slab_free(&lane->replay);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s\n",
		lane->name, SparkDraftServerPort(lane->server), SparkTapStreamReaderPort(lane->taps), kind);
	fflush(stdout);
	return SPARK_STATUS_OK;
}

static uint32_t DraftdConnectionWaiting(const DraftdLane *lane)
{
	int32_t fds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t evs[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t dl = 0u;
	if ( !SparkDraftServerPollFds(lane->server, fds, evs, &dl) ) return 0u;
	struct pollfd pfd = {fds[0], POLLIN, 0};
	return poll(&pfd, 1u, 0) > 0 && (pfd.revents & POLLIN);
}

static void DraftdEngineWaitStep(DraftdLane *lane, uint32_t ingested)
{
	uint32_t answered = 0u;
	if ( !lane->waiting ) return;
	const uint32_t lost = DraftdConnectionWaiting(lane);
	if ( lane->active && ingested && !lost && SparkMonotonicNs() < lane->waiting_deadline_ns )
		answered = DraftdEnginePropose(lane, &lane->waiting_request);
	if ( !answered && (!lane->active || lost || SparkMonotonicNs() >= lane->waiting_deadline_ns) )
		answered = DraftdMarkUnavail(lane);
	if ( !answered ) return;
	lane->waiting = 0u;
	DraftdSendAnswer(lane);
}

static uint32_t DraftdDrainTaps(DraftdLane *lane)
{
	SparkTapStreamReaderFrame frame;
	uint32_t ingested = 0u;
	while ( lane->taps && SparkTapStreamReaderAdvance(lane->taps, &frame) == SPARK_STATUS_OK ) {
		if ( !lane->engine ) DraftdIngest(&lane->replay, &frame);
		else if ( lane->active && lane->module->ingest(lane->module_state, &frame) != SPARK_STATUS_OK )
			fprintf(stderr, "sparkpipe_draftd: lane %s: the drafter module refused a tap frame\n", lane->name);
		else if ( lane->active ) ingested = 1u;
	}
	return ingested;
}

static void DraftdDispatchReq(DraftdLane *lane, const SparkDraftServerRequest *req)
{
	if ( lane->engine && !DraftdEnginePropose(lane, req) ) {
		lane->replay.waited++;
		lane->waiting = 1u;
		lane->waiting_request = *req;
		lane->waiting_deadline_ns = SparkMonotonicNs() + lane->wait_ms * DRAFTD_NS_PER_MS;
		return;
	}
	if ( !lane->engine ) DraftdPropose(lane, req);
	if ( lane->replay.delay_ms ) {
		lane->answer_pending = 1u;
		lane->answer_due_ns = SparkMonotonicNs() + lane->replay.delay_ms * DRAFTD_NS_PER_MS;
	} else DraftdSendAnswer(lane);
}

static void DraftdLaneStep(DraftdLane *lane)
{
	SparkDraftServerRequest req;
	SparkDraftServerStats stats;
	if ( !lane->server ) return;
	const uint32_t ingested = DraftdDrainTaps(lane);
	if ( lane->answer_pending && SparkMonotonicNs() >= lane->answer_due_ns ) {
		lane->answer_pending = 0u;
		DraftdSendAnswer(lane);
	}
	DraftdEngineWaitStep(lane, ingested);
	SparkDraftServerBeginBatch(lane->server);
	while ( !lane->answer_pending && !lane->waiting &&
		SparkDraftServerAdvance(lane->server, &req) == SPARK_STATUS_OK )
		DraftdDispatchReq(lane, &req);
	SparkDraftServerFlushBatch(lane->server);
	SparkDraftServerGetStats(lane->server, &stats);
	if ( stats.requests >= lane->requests_reported + 64u ) {
		lane->requests_reported = stats.requests;
		DraftdReport(lane);
	}
}

static void DraftdAddLanePolls(const DraftdLane *cur, struct pollfd *fds, uint32_t *cnt, uint64_t *wake)
{
	int32_t lfds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t evs[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t dl = 0u;
	uint32_t found = SparkDraftServerPollFds(cur->server, lfds, evs, &dl);
	for ( uint32_t fi = 0u; fi < found; ++fi ) {
		const int16_t mask = (evs[fi] & SPARK_DRAFT_BRIDGE_POLL_READ) ? POLLIN : POLLOUT;
		fds[(*cnt)++] = (struct pollfd){lfds[fi], mask, 0};
	}
	if ( dl && dl < *wake ) *wake = dl;
	if ( cur->answer_pending && cur->answer_due_ns < *wake ) *wake = cur->answer_due_ns;
	if ( cur->waiting && cur->waiting_deadline_ns < *wake ) *wake = cur->waiting_deadline_ns;
	dl = 0u;
	found = SparkTapStreamReaderPollFds(cur->taps, lfds, evs, &dl);
	for ( uint32_t fi = 0u; fi < found; ++fi ) fds[(*cnt)++] = (struct pollfd){lfds[fi], POLLIN, 0};
	if ( dl && dl < *wake ) *wake = dl;
}

static int32_t DraftdWait(DraftdLane *lanes, uint32_t lane_count, int32_t ctrl_fd, uint32_t *ctrl_ready)
{
	struct pollfd fds[DRAFTD_MAX_LANES * (SPARK_DRAFT_SERVER_POLL_FDS + SPARK_TAP_STREAM_READER_POLL_FDS) + 1u];
	uint32_t cnt = 0u;
	*ctrl_ready = 0u;
	if ( ctrl_fd >= 0 ) fds[cnt++] = (struct pollfd){ctrl_fd, POLLIN, 0};
	uint64_t wake = SparkMonotonicNs() + 100u * DRAFTD_NS_PER_MS;
	for ( uint32_t idx = 0u; idx < lane_count; ++idx )
		DraftdAddLanePolls(&lanes[idx], fds, &cnt, &wake);
	const uint64_t now = SparkMonotonicNs();
	const int32_t wait_ms = wake > now ? (int32_t)((wake - now + DRAFTD_NS_PER_MS - 1u) / DRAFTD_NS_PER_MS) : 0;
	const int32_t polled = poll(fds, cnt, wait_ms);
	if ( polled > 0 && ctrl_fd >= 0 && (fds[0].revents & POLLIN) ) *ctrl_ready = 1u;
	return polled;
}

static int32_t DraftdLoadConfig(const char *path, DraftdLane *lanes, uint32_t *count_out, char *ctrl_path)
{
	SparkJsonDocument doc = {0};
	draftd_weightd_socket[0] = '\0';
	ctrl_path[0] = '\0';
	const SparkStatus lrc = SparkJsonLoadFile(path, &doc);
	const int32_t root = lrc == SPARK_STATUS_OK ? SparkJsonGetRootToken(&doc) : -1;
	const int32_t arr = root >= 0 ? SparkJsonFindObjectMember(&doc, root, "lanes") : -1;
	const uint32_t cap = arr >= 0 ? SparkJsonGetArrayElementCount(&doc, arr) : 0u;
	if ( !cap || cap > DRAFTD_MAX_LANES ) {
		fprintf(stderr, "sparkpipe_draftd: %s must be a JSON object whose \"lanes\" array has 1 to %u lanes\n",
			path, DRAFTD_MAX_LANES);
		SparkJsonDocumentDestroy(&doc);
		return 2;
	}
	int32_t res = (!DraftdStr(&doc, root, "weightd_socket", draftd_weightd_socket, DRAFTD_PATH_BYTES) ||
		!DraftdStr(&doc, root, "control_socket", ctrl_path, DRAFTD_PATH_BYTES)) ? 2 : 0;
	for ( int32_t el = SparkJsonGetArrayElementFirst(&doc, arr); el >= 0 && !res;
		el = SparkJsonGetArrayElementNext(&doc, arr, el) ) {
		memset(&lanes[*count_out], 0, sizeof(*lanes));
		if ( DraftdLaneOpen(&doc, el, &lanes[(*count_out)++]) != SPARK_STATUS_OK ) res = 2;
	}
	SparkJsonDocumentDestroy(&doc);
	return res;
}

static int32_t DraftdEventLoop(uint32_t count, int32_t ctrl_fd)
{
	uint32_t ready = 0u;
	while ( !draftd_stop ) {
		if ( DraftdWait(draftd_lanes_arena, count, ctrl_fd, &ready) < 0 && errno != EINTR ) {
			fprintf(stderr, "sparkpipe_draftd: poll failed: %s\n", strerror(errno));
			return 1;
		}
		if ( ready ) DraftdControlServe(ctrl_fd, draftd_lanes_arena, count);
		for ( uint32_t idx = 0u; idx < count; ++idx ) DraftdLaneStep(&draftd_lanes_arena[idx]);
	}
	return 0;
}

static int32_t DraftdServe(const char *path)
{
	char ctrl_path[DRAFTD_PATH_BYTES] = "";
	uint32_t count = 0u, engines = 0u;
	int32_t ctrl_fd = -1, res = DraftdLoadConfig(path, draftd_lanes_arena, &count, ctrl_path);
	for ( uint32_t idx = 0u; idx < count; ++idx ) engines += draftd_lanes_arena[idx].engine;
	if ( !res && engines && !ctrl_path[0] ) {
		fprintf(stderr, "sparkpipe_draftd: engine lanes are activated through "
			"the config's \"control_socket\", which is missing\n");
		res = 2;
	}
	if ( !res && ctrl_path[0] ) {
		ctrl_fd = DraftdControlListen(ctrl_path);
		if ( ctrl_fd < 0 ) res = 2;
	}
	if ( !res ) {
		printf("DRAFTD-READY lanes=%u engines=%u control=%s\n", count, engines, ctrl_path[0] ? ctrl_path : "-");
		fflush(stdout);
		res = DraftdEventLoop(count, ctrl_fd);
	}
	for ( uint32_t idx = 0u; idx < count; ++idx ) {
		if ( draftd_lanes_arena[idx].server ) DraftdReport(&draftd_lanes_arena[idx]);
		DraftdLaneClose(&draftd_lanes_arena[idx]);
	}
	if ( ctrl_fd >= 0 ) {
		close(ctrl_fd);
		unlink(ctrl_path);
	}
	return res;
}

typedef struct {
	uint64_t id[4], frames, rows, end, gaps, overlaps, kinds[4];
	uint32_t ended;
} DraftdSummaryKey;

static int32_t DraftdKeyLess(const DraftdSummaryKey *left, const DraftdSummaryKey *right)
{
	for ( uint32_t idx = 0u; idx < 4u; ++idx )
		if ( left->id[idx] != right->id[idx] ) return left->id[idx] < right->id[idx];
	return 0;
}

static DraftdSummaryKey *DraftdTouchKey(DraftdSummaryKey *keys, uint32_t *count, const SparkTapStreamReaderFrame *fr)
{
	const uint64_t id[4] = {
		fr->header.control_generation, fr->header.request_id,
		fr->header.request_generation, fr->header.sequence_id
	};
	for ( uint32_t idx = 0u; idx < *count; ++idx )
		if ( !memcmp(keys[idx].id, id, sizeof(id)) ) return &keys[idx];
	if ( *count == DRAFTD_SUMMARY_KEYS ) return 0;
	DraftdSummaryKey *key = &keys[(*count)++];
	*key = (DraftdSummaryKey){0};
	memcpy(key->id, id, sizeof(id));
	return key;
}

static void DraftdPrintSummary(DraftdSummaryKey *keys, uint32_t count)
{
	const char *kinds[4] = {"prefill", "decode", "verify", "chain"};
	for ( uint32_t out = 1u; out < count; ++out ) {
		const DraftdSummaryKey cur = keys[out];
		uint32_t pos = out;
		while ( pos && DraftdKeyLess(&cur, &keys[pos - 1u]) ) {
			keys[pos] = keys[pos - 1u];
			pos--;
		}
		keys[pos] = cur;
	}
	for ( uint32_t idx = 0u; idx < count; ++idx ) {
		const DraftdSummaryKey *key = &keys[idx];
		printf("request %" PRIu64 " sequence %" PRIu64 " frames %" PRIu64 " rows %" PRIu64
			" end %" PRIu64 " gaps %" PRIu64 " overlaps %" PRIu64,
			key->id[1], key->id[3], key->frames, key->rows, key->end, key->gaps, key->overlaps);
		for ( uint32_t bit = 0u; bit < 4u; ++bit )
			if ( key->kinds[bit] ) printf(" %s=%" PRIu64, kinds[bit], key->kinds[bit]);
		printf("\n");
	}
}

static int32_t DraftdTapSummary(const char *path)
{
	static DraftdSummaryKey keys[DRAFTD_SUMMARY_KEYS];
	SparkTapStreamReader *reader = 0;
	SparkTapStreamReaderFrame frame;
	uint32_t count = 0u;
	SparkTapStreamReaderConfig cfg = {
		.abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION,
		.descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES,
		.path = path, .max_rows = 1u << 16u, .io_timeout_ms = 2000u
	};
	if ( SparkTapStreamReaderCreate(&cfg, &reader) != SPARK_STATUS_OK ) return 2;
	SparkStatus st = SparkTapStreamReaderAdvance(reader, &frame);
	while ( st == SPARK_STATUS_OK ) {
		DraftdSummaryKey *key = DraftdTouchKey(keys, &count, &frame);
		if ( !key ) {
			fprintf(stderr, "sparkpipe_draftd: %s holds more than %u requests\n", path, DRAFTD_SUMMARY_KEYS);
			SparkTapStreamReaderDestroy(reader);
			return 2;
		}
		key->frames++;
		key->rows += frame.header.row_count;
		for ( uint32_t bit = 0u; bit < 4u; ++bit ) key->kinds[bit] += (frame.header.flags >> bit) & 1u;
		if ( key->ended && frame.header.first_position != key->end )
			*(frame.header.first_position > key->end ? &key->gaps : &key->overlaps) += 1u;
		key->end = frame.header.first_position + frame.header.row_count;
		key->ended = 1u;
		st = SparkTapStreamReaderAdvance(reader, &frame);
	}
	SparkTapStreamReaderDestroy(reader);
	if ( st != SPARK_STATUS_NOT_FOUND ) return 1;
	DraftdPrintSummary(keys, count);
	return 0;
}

int main(int argc, char **argv)
{
	struct sigaction act = {0};
	if ( argc == 3 && !strcmp(argv[1], "--tap-summary") ) return DraftdTapSummary(argv[2]);
	if ( (argc == 4 || argc == 5) && !strcmp(argv[1], "--control") )
		return DraftdControlClient(argv[2], argv[3], argc == 5 ? argv[4] : 0);
	if ( argc != 3 || strcmp(argv[1], "--config") ) {
		fprintf(stderr, "usage: sparkpipe_draftd --config LANES.json | --control SOCKET status | "
			"--control SOCKET activate|deactivate LANE | --tap-summary RECORDING.spt2\n");
		return 2;
	}
	act.sa_handler = DraftdSignal;
	sigaction(SIGTERM, &act, 0);
	sigaction(SIGINT, &act, 0);
	signal(SIGPIPE, SIG_IGN);
	return DraftdServe(argv[2]);
}
