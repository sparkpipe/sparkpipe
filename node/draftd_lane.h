#ifndef SPARKPIPE_NODE_DRAFTD_LANE_H
#define SPARKPIPE_NODE_DRAFTD_LANE_H

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_draft_server.h"
#include "sparkpipe/spark_drafter_module.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_tap_stream_reader.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#define DRAFTD_MAX_LANES 32u
#define DRAFTD_POLL_MS 100
#define DRAFTD_NS_PER_MS UINT64_C(1000000)
#define DRAFTD_REPORT_EVERY 64u
#define DRAFTD_SUMMARY_KEYS 4096u
#define DRAFTD_DEFAULT_MAX_NODES 256u
#define DRAFTD_DEFAULT_IO_TIMEOUT_MS 2000u
#define DRAFTD_DEFAULT_MAX_COMMITTED 1048576u
#define DRAFTD_DEFAULT_TAP_ROWS 2048u
#define DRAFTD_DEFAULT_STREAMS 256u
#define DRAFTD_DEFAULT_WAIT_MS 12u
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#define DRAFTD_PATH_BYTES 512u
#define DRAFTD_CONTROL_LINE_BYTES 256u
#define DRAFTD_CONTROL_REPLY_BYTES 8192u
#define DRAFTD_CONTROL_IO_SECONDS 5
#define DRAFTD_CONTROL_WAIT_SECONDS 900
#define DRAFTD_BIND_TIMEOUT_NS UINT64_C(900000000000)

typedef struct DraftdStream {
	uint64_t rule;
	uint32_t *tokens;
	uint32_t count;
} DraftdStream;

typedef struct DraftdTapSeen {
	uint64_t sequence_id;
	uint64_t end;
} DraftdTapSeen;

typedef struct DraftdReplay {
	float confidence;
	uint32_t capacity;
	uint32_t require_taps;
	uint32_t delay_ms;
	uint32_t count;
	uint32_t arena_cap;
	uint32_t arena_used;
	uint32_t *token_arena;
	DraftdStream *streams;
	uint32_t seen_count;
	DraftdTapSeen seen[DRAFTD_SUMMARY_KEYS];
	uint64_t drafted;
	uint64_t unknown;
	uint64_t unavailable;
	uint64_t waited;
} DraftdReplay;

typedef struct DraftdLane {
	char name[64];
	SparkDraftServer *server;
	SparkTapStreamReader *taps;
	SparkDraftServerConfig server_config;
	SparkTapStreamReaderConfig tap_config;
	char draft_host[128];
	char tap_host[128];
	uint32_t has_taps;
	DraftdReplay replay;
	uint32_t answer_pending;
	uint64_t answer_due_ns;
	uint32_t answer_status;
	uint32_t answer_count;
	SparkDraftBridgeNode *answer_nodes;
	uint32_t max_nodes;
	uint64_t requests_reported;
	uint32_t engine;
	uint32_t active;
	uint32_t wait_ms;
	uint32_t waiting;
	uint64_t waiting_deadline_ns;
	SparkDraftServerRequest waiting_request;
	char module_path[DRAFTD_PATH_BYTES];
	char pack_path[DRAFTD_PATH_BYTES];
	char model[64];
	char revision[128];
	uint64_t context_bytes;
	void *module_library;
	const SparkDrafterModuleInterface *module;
	void *module_state;
	SparkDrafterModuleBind bind;
} DraftdLane;

typedef struct DraftdSummaryKey {
	uint64_t control_generation;
	uint64_t request_id;
	uint64_t request_generation;
	uint64_t sequence_id;
	uint64_t frames;
	uint64_t rows;
	uint64_t end;
	uint32_t ended;
	uint64_t gaps;
	uint64_t overlaps;
	uint64_t kinds[4];
} DraftdSummaryKey;

static char draftd_weightd_socket[DRAFTD_PATH_BYTES];
static volatile sig_atomic_t draftd_stop;

static void *draftd_buf_alloc(size_t count, size_t elem_bytes)
{
	return calloc(count, elem_bytes);
}

static void draftd_buf_free(void *ptr)
{
	free(ptr);
}

static void draftd_on_signal(int32_t signal_number)
{
	(void)signal_number;
	draftd_stop = 1;
}

static uint64_t draftd_rule_key(const SparkRowSampling *rule)
{
	uint32_t inverse = 0u;
	uint32_t nucleus = 0u;
	uint64_t key = rule->seed * UINT64_C(0x9e3779b97f4a7c15);
	memcpy(&inverse, &rule->inverse_temperature, sizeof(inverse));
	memcpy(&nucleus, &rule->nucleus, sizeof(nucleus));
	key ^= ((uint64_t)inverse << 32u) ^ nucleus;
	return key ^ ((uint64_t)rule->top_k << 17u);
}

static uint32_t draftd_starts_with(const uint32_t *tokens, uint32_t count,
	const uint32_t *prefix, uint32_t prefix_count)
{
	if (prefix_count == 0u)
		return 1u;
	if (count < prefix_count || tokens == 0 || prefix == 0)
		return 0u;
	return memcmp(tokens, prefix, (size_t)prefix_count * sizeof(uint32_t)) == 0 ? 1u : 0u;
}

static const DraftdStream *draftd_continuation(const DraftdReplay *replay,
	uint64_t rule, const uint32_t *committed, uint32_t count)
{
	const DraftdStream *best = 0;
	for (uint32_t index = 0u; index < replay->count; ++index) {
		const DraftdStream *stream = &replay->streams[index];
		if (stream->rule != rule || stream->count <= count)
			continue;
		if (best != 0 && stream->count <= best->count)
			continue;
		if (draftd_starts_with(stream->tokens, stream->count, committed, count) != 0u)
			best = stream;
	}
	return best;
}

static void draftd_evict_stream(DraftdReplay *replay, uint32_t idx)
{
	uint32_t drop = replay->streams[idx].count;
	uint32_t off = (uint32_t)(replay->streams[idx].tokens - replay->token_arena);
	uint32_t tail = replay->arena_used - (off + drop);
	if (tail != 0u) {
		memmove(replay->token_arena + off, replay->token_arena + off + drop,
			(size_t)tail * sizeof(uint32_t));
	}
	replay->arena_used -= drop;
	for (uint32_t k = idx + 1u; k < replay->count; ++k) {
		replay->streams[k].tokens -= drop;
		replay->streams[k - 1u] = replay->streams[k];
	}
	replay->count--;
}

static SparkStatus draftd_append_stream(DraftdReplay *replay, uint64_t rule,
	const uint32_t *committed, uint32_t count)
{
	uint32_t *dst;
	if (replay->token_arena == 0 || count > replay->arena_cap)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	while (replay->count > 0u && (replay->count >= replay->capacity ||
		replay->arena_used + count > replay->arena_cap))
		draftd_evict_stream(replay, 0u);
	dst = replay->token_arena + replay->arena_used;
	if (count != 0u)
		memcpy(dst, committed, (size_t)count * sizeof(uint32_t));
	replay->streams[replay->count].rule = rule;
	replay->streams[replay->count].tokens = dst;
	replay->streams[replay->count].count = count;
	replay->arena_used += count;
	replay->count++;
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_update_existing(DraftdReplay *replay, uint64_t rule,
	const uint32_t *committed, uint32_t count, uint32_t *matched)
{
	*matched = 0u;
	for (uint32_t index = 0u; index < replay->count; ++index) {
		DraftdStream *stream = &replay->streams[index];
		if (stream->rule != rule)
			continue;
		if (draftd_starts_with(stream->tokens, stream->count, committed, count) != 0u) {
			*matched = 1u;
			return SPARK_STATUS_OK;
		}
		if (draftd_starts_with(committed, count, stream->tokens, stream->count) != 0u) {
			if (count > replay->arena_cap)
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			draftd_evict_stream(replay, index);
			*matched = 1u;
			return draftd_append_stream(replay, rule, committed, count);
		}
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_learn_stream(DraftdReplay *replay, uint64_t rule,
	const uint32_t *committed, uint32_t count)
{
	uint32_t matched = 0u;
	SparkStatus status;
	if (count != 0u && committed == 0)
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	status = draftd_update_existing(replay, rule, committed, count, &matched);
	if (status != SPARK_STATUS_OK || matched != 0u)
		return status;
	return draftd_append_stream(replay, rule, committed, count);
}

static uint64_t draftd_tap_end(const DraftdReplay *replay, uint64_t sequence_id)
{
	for (uint32_t index = 0u; index < replay->seen_count; ++index) {
		if (replay->seen[index].sequence_id == sequence_id)
			return replay->seen[index].end;
	}
	return 0u;
}

static void draftd_ingest_tap(DraftdReplay *replay,
	const SparkTapStreamReaderFrame *frame)
{
	const uint64_t end = frame->header.first_position + frame->header.row_count;
	uint32_t index;
	for (index = 0u; index < replay->seen_count; ++index) {
		if (replay->seen[index].sequence_id == frame->header.sequence_id)
			break;
	}
	if (index == replay->seen_count) {
		if (replay->seen_count == DRAFTD_SUMMARY_KEYS) {
			memmove(replay->seen, replay->seen + 1u,
				(size_t)(DRAFTD_SUMMARY_KEYS - 1u) * sizeof(replay->seen[0]));
			replay->seen_count--;
			index = replay->seen_count;
		}
		replay->seen[index].sequence_id = frame->header.sequence_id;
		replay->seen[index].end = 0u;
		replay->seen_count++;
	}
	if (frame->header.first_position == 0u ||
		(frame->header.first_position <= replay->seen[index].end &&
			end > replay->seen[index].end))
		replay->seen[index].end = end;
}

static uint32_t draftd_engine_propose(DraftdLane *lane,
	const SparkDraftServerRequest *request)
{
	DraftdReplay *replay = &lane->replay;
	uint32_t count = 0u;
	uint32_t cap = request->node_capacity < lane->max_nodes ?
		request->node_capacity : lane->max_nodes;
	SparkStatus status;
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	lane->answer_count = 0u;
	if (lane->active == 0u) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		return 1u;
	}
	status = lane->module->propose(lane->module_state, request,
		lane->answer_nodes, cap, &count);
	if (status == SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS)
		return 0u;
	if (status == SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		return 1u;
	}
	if (status != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		return 1u;
	}
	if (count > 1u)
		replay->drafted++;
	else
		replay->unknown++;
	lane->answer_count = count;
	return 1u;
}

static void draftd_fill_nodes(DraftdLane *lane,
	const SparkDraftServerRequest *request, const DraftdStream *following,
	uint32_t cap)
{
	const uint32_t source_bit =
		request->speculator_mask & (~request->speculator_mask + 1u);
	uint32_t count = 1u;
	uint32_t depth = following != 0 ?
		following->count - request->committed_token_count : 0u;
	lane->answer_nodes[0].token_id = request->anchor_token_id;
	lane->answer_nodes[0].parent_index = SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX;
	lane->answer_nodes[0].depth = 0u;
	lane->answer_nodes[0].source_bit = source_bit;
	lane->answer_nodes[0].score = 1.0f;
	if (depth > request->depth)
		depth = request->depth;
	if (depth > cap - 1u)
		depth = cap - 1u;
	for (uint32_t index = 0u; index < depth; ++index) {
		uint32_t tok_idx = request->committed_token_count + index;
		lane->answer_nodes[count].token_id = following->tokens[tok_idx];
		lane->answer_nodes[count].parent_index = index;
		lane->answer_nodes[count].depth = index + 1u;
		lane->answer_nodes[count].source_bit = source_bit;
		lane->answer_nodes[count].score = lane->replay.confidence;
		count++;
	}
	if (count > 1u)
		lane->replay.drafted++;
	else
		lane->replay.unknown++;
	lane->answer_count = count;
}

static void draftd_replay_propose(DraftdLane *lane,
	const SparkDraftServerRequest *request)
{
	DraftdReplay *replay = &lane->replay;
	const uint64_t rule = draftd_rule_key(&request->sampling);
	const DraftdStream *following;
	const uint32_t cap = request->node_capacity < lane->max_nodes ?
		request->node_capacity : lane->max_nodes;
	if (cap == 0u || lane->answer_nodes == 0) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_BAD_REQUEST;
		lane->answer_count = 0u;
		return;
	}
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	if (replay->require_taps != 0u &&
		draftd_tap_end(replay, request->sequence_id) < request->position) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		lane->answer_count = 0u;
		return;
	}
	following = draftd_continuation(replay, rule, request->committed_token_ids,
		request->committed_token_count);
	if (draftd_learn_stream(replay, rule, request->committed_token_ids,
		request->committed_token_count) != SPARK_STATUS_OK) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		lane->answer_count = 0u;
		return;
	}
	draftd_fill_nodes(lane, request, following, cap);
}

static void draftd_report_stats(const DraftdLane *lane)
{
	SparkDraftServerStats server;
	SparkTapStreamReaderStats taps;
	SparkDraftServerGetStats(lane->server, &server);
	SparkTapStreamReaderGetStats(lane->taps, &taps);
	printf("DRAFTD-STATS lane=%s connections=%" PRIu64 " requests=%" PRIu64
		" bad=%" PRIu64 " answered=%" PRIu64 " dropped=%" PRIu64
		" drafted=%" PRIu64 " unknown=%" PRIu64 " unavailable=%" PRIu64
		" waited=%" PRIu64 " tap_streams=%" PRIu64 " tap_refused=%" PRIu64
		" tap_frames=%" PRIu64 " tap_rows=%" PRIu64 "\n",
		lane->name, (uint64_t)server.connections, (uint64_t)server.requests,
		(uint64_t)server.bad_requests, (uint64_t)server.answered,
		(uint64_t)server.dropped, (uint64_t)lane->replay.drafted,
		(uint64_t)lane->replay.unknown, (uint64_t)lane->replay.unavailable,
		(uint64_t)lane->replay.waited, (uint64_t)taps.streams,
		(uint64_t)taps.refused, (uint64_t)taps.frames, (uint64_t)taps.rows);
	fflush(stdout);
}

static SparkStatus draftd_copy_opt_str(const SparkJsonDocument *document,
    int32_t object, const char *member, char *text, size_t bytes)
{
    const int32_t token = SparkJsonFindObjectMember(document, object, member);
    uint32_t out_len = 0u;
    if (token < 0)
        return SPARK_STATUS_OK;
    if (bytes == 0u || bytes > UINT32_MAX ||
        SparkJsonDecodeToBuffer(document, token, text, (uint32_t)bytes, &out_len) != SPARK_STATUS_OK ||
        strlen(text) != (size_t)out_len) {
        fprintf(stderr,
            "sparkpipe_draftd: \"%s\" must be a string shorter than %zu bytes\n",
            member, bytes);
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus draftd_copy_req_str(const SparkJsonDocument *document,
	int32_t object, const char *member, char *text, size_t bytes)
{
	if (SparkJsonFindObjectMember(document, object, member) < 0) {
		fprintf(stderr, "sparkpipe_draftd: the lane needs \"%s\"\n", member);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return draftd_copy_opt_str(document, object, member, text, bytes);
}

static SparkStatus draftd_read_uint(const SparkJsonDocument *document,
	int32_t object, const char *member, uint32_t *value, uint32_t fallback)
{
	const int32_t token = SparkJsonFindObjectMember(document, object, member);
	*value = fallback;
	if (token >= 0 &&
		SparkJsonGetUInt32(document, token, value) != SPARK_STATUS_OK) {
		fprintf(stderr,
			"sparkpipe_draftd: \"%s\" must be an unsigned integer\n", member);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_ports_open(DraftdLane *lane)
{
	if (SparkDraftServerCreate(&lane->server_config, &lane->server) !=
		SPARK_STATUS_OK) {
		lane->server = 0;
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: the draft server could not start on %s:%u\n",
			lane->name, lane->draft_host, lane->server_config.port);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (lane->has_taps != 0u &&
		SparkTapStreamReaderCreate(&lane->tap_config, &lane->taps) !=
			SPARK_STATUS_OK) {
		lane->taps = 0;
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: the tap reader could not start on %s:%u\n",
			lane->name, lane->tap_host, lane->tap_config.port);
		SparkDraftServerDestroy(lane->server);
		lane->server = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_check_lane_members(const SparkJsonDocument *doc,
	int32_t object, int32_t taps, int32_t drafter)
{
	static const char *const lane_members[] = {
		"name", "host", "draft_port", "target_model", "max_committed_tokens",
		"max_nodes", "io_timeout_ms", "taps", "drafter"
	};
	static const char *const tap_members[] = {
		"host", "port", "model_tag", "hidden", "entries", "max_rows"
	};
	static const char *const drafter_members[] = {
		"kind", "confidence", "streams", "require_taps", "delay_ms", "module",
		"pack", "model", "revision", "context_bytes", "wait_ms"
	};
	int32_t unknown = -1;
	SparkStatus st = SparkJsonValidateObjectMembersKnown(doc, object,
		lane_members, sizeof(lane_members) / sizeof(lane_members[0]), &unknown);
	if (st == SPARK_STATUS_OK && drafter < 0)
		st = SPARK_STATUS_SCHEMA_ERROR;
	if (st == SPARK_STATUS_OK) {
		st = SparkJsonValidateObjectMembersKnown(doc, drafter, drafter_members,
			sizeof(drafter_members) / sizeof(drafter_members[0]), &unknown);
	}
	if (st == SPARK_STATUS_OK && taps >= 0) {
		st = SparkJsonValidateObjectMembersKnown(doc, taps, tap_members,
			sizeof(tap_members) / sizeof(tap_members[0]), &unknown);
	}
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr,
			"sparkpipe_draftd: a lane has an unknown member or no \"drafter\"\n");
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_read_lane_core(const SparkJsonDocument *doc,
	int32_t object, DraftdLane *lane)
{
	SparkDraftServerConfig *srv = &lane->server_config;
	SparkStatus st = draftd_copy_req_str(doc, object, "name", lane->name,
		sizeof(lane->name));
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_opt_str(doc, object, "host", lane->draft_host,
			sizeof(lane->draft_host));
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_req_str(doc, object, "target_model",
			srv->target_model, sizeof(srv->target_model));
	}
	if (st == SPARK_STATUS_OK)
		st = draftd_read_uint(doc, object, "draft_port", &srv->port, 0u);
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, object, "max_committed_tokens",
			&srv->max_committed_tokens, DRAFTD_DEFAULT_MAX_COMMITTED);
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, object, "max_nodes", &srv->max_nodes,
			DRAFTD_DEFAULT_MAX_NODES);
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, object, "io_timeout_ms",
			&srv->io_timeout_ms, DRAFTD_DEFAULT_IO_TIMEOUT_MS);
	}
	return st;
}

static SparkStatus draftd_read_engine_cfg(const SparkJsonDocument *doc,
	int32_t drafter, DraftdLane *lane)
{
	const int32_t ctx_tok = SparkJsonFindObjectMember(doc, drafter,
		"context_bytes");
	SparkStatus st = draftd_copy_req_str(doc, drafter, "module",
		lane->module_path, sizeof(lane->module_path));
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_req_str(doc, drafter, "pack", lane->pack_path,
			sizeof(lane->pack_path));
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_req_str(doc, drafter, "model", lane->model,
			sizeof(lane->model));
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_req_str(doc, drafter, "revision", lane->revision,
			sizeof(lane->revision));
	}
	if (st != SPARK_STATUS_OK || ctx_tok < 0 ||
		SparkJsonGetUInt64(doc, ctx_tok, &lane->context_bytes) !=
			SPARK_STATUS_OK) {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: an engine drafter names its module, "
			"pack, model, revision and context_bytes\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (draftd_weightd_socket[0] == '\0') {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: an engine drafter needs the config's "
			"\"weightd_socket\"\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_read_drafter_cfg(const SparkJsonDocument *doc,
	int32_t drafter, int32_t taps, DraftdLane *lane, char kind[32])
{
	uint32_t req_taps = 0u;
	int32_t conf_tok = SparkJsonFindObjectMember(doc, drafter, "confidence");
	SparkStatus st = draftd_copy_req_str(doc, drafter, "kind", kind, 32u);
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, drafter, "streams", &lane->replay.capacity,
			DRAFTD_DEFAULT_STREAMS);
	}
	if (st == SPARK_STATUS_OK)
		st = draftd_read_uint(doc, drafter, "require_taps", &req_taps, 0u);
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, drafter, "delay_ms",
			&lane->replay.delay_ms, 0u);
	}
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, drafter, "wait_ms", &lane->wait_ms,
			DRAFTD_DEFAULT_WAIT_MS);
	}
	if (st != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	lane->replay.confidence = 0.9f;
	if (conf_tok >= 0 && (SparkJsonGetFloat(doc, conf_tok,
		&lane->replay.confidence) != SPARK_STATUS_OK ||
		lane->replay.confidence < 0.0f || lane->replay.confidence > 1.0f)) {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: \"confidence\" must be a number in [0, 1]\n",
			lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	lane->engine = strcmp(kind, "engine") == 0 ? 1u : 0u;
	if ((lane->engine == 0u && strcmp(kind, "replay") != 0) ||
		lane->replay.capacity == 0u || req_taps > 1u) {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: the drafter kind must be \"replay\" or "
			"\"engine\", with streams of at least 1 and require_taps 0 or 1\n",
			lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	lane->replay.require_taps = req_taps;
	if (req_taps != 0u && taps < 0) {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s requires taps but has no \"taps\" stream\n",
			lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return lane->engine != 0u ? draftd_read_engine_cfg(doc, drafter, lane) :
		SPARK_STATUS_OK;
}

static SparkStatus draftd_read_tap_cfg(const SparkJsonDocument *doc,
	int32_t taps, DraftdLane *lane)
{
	SparkTapStreamReaderConfig *reader = &lane->tap_config;
	char entries[512] = "";
	uint32_t port = 0u;
	SparkStatus st;
	if (taps < 0)
		return SPARK_STATUS_OK;
	memset(reader, 0, sizeof(*reader));
	reader->abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION;
	reader->descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES;
	reader->io_timeout_ms = lane->server_config.io_timeout_ms;
	st = draftd_copy_opt_str(doc, taps, "host", lane->tap_host,
		sizeof(lane->tap_host));
	if (st == SPARK_STATUS_OK) {
		st = draftd_copy_opt_str(doc, taps, "model_tag", reader->model_tag,
			sizeof(reader->model_tag));
	}
	if (st == SPARK_STATUS_OK)
		st = draftd_copy_req_str(doc, taps, "entries", entries, sizeof(entries));
	if (st == SPARK_STATUS_OK)
		st = draftd_read_uint(doc, taps, "port", &port, 0u);
	if (st == SPARK_STATUS_OK)
		st = draftd_read_uint(doc, taps, "hidden", &reader->hidden, 0u);
	if (st == SPARK_STATUS_OK) {
		st = draftd_read_uint(doc, taps, "max_rows", &reader->max_rows,
			DRAFTD_DEFAULT_TAP_ROWS);
	}
	if (st == SPARK_STATUS_OK) {
		st = SparkTapStreamReaderParseEntries(entries, reader->required,
			SPARK_TAP_STREAM_MAX_ENTRIES, &reader->required_count);
	}
	if (st != SPARK_STATUS_OK) {
		fprintf(stderr,
			"sparkpipe_draftd: lane %s: the \"taps\" object is not valid\n",
			lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	reader->host = lane->tap_host;
	reader->port = port;
	lane->has_taps = 1u;
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_alloc_lane_bufs(DraftdLane *lane)
{
	uint64_t slots = (uint64_t)lane->server_config.max_committed_tokens * 4u;
	if (slots < 1048576u)
		slots = 1048576u;
	if (slots > 16777216u)
		slots = 16777216u;
	lane->replay.arena_cap = lane->engine == 0u ? (uint32_t)slots : 1u;
	lane->replay.token_arena = (uint32_t *)draftd_buf_alloc(
		lane->replay.arena_cap, sizeof(uint32_t));
	lane->replay.streams = (DraftdStream *)draftd_buf_alloc(
		lane->replay.capacity, sizeof(DraftdStream));
	lane->answer_nodes = (SparkDraftBridgeNode *)draftd_buf_alloc(
		lane->max_nodes, sizeof(SparkDraftBridgeNode));
	if (lane->replay.token_arena == 0 || lane->replay.streams == 0 ||
		lane->answer_nodes == 0)
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_lane_open(const SparkJsonDocument *doc,
	int32_t object, DraftdLane *lane)
{
	SparkDraftServerConfig *srv = &lane->server_config;
	char kind[32] = "";
	const int32_t taps = SparkJsonFindObjectMember(doc, object, "taps");
	const int32_t drafter = SparkJsonFindObjectMember(doc, object, "drafter");
	memset(srv, 0, sizeof(*srv));
	snprintf(lane->draft_host, sizeof(lane->draft_host), "%s", "127.0.0.1");
	snprintf(lane->tap_host, sizeof(lane->tap_host), "%s", "0.0.0.0");
	if (draftd_check_lane_members(doc, object, taps, drafter) !=
		SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	srv->abi_version = SPARK_DRAFT_SERVER_ABI_VERSION;
	srv->descriptor_bytes = SPARK_DRAFT_SERVER_CONFIG_BYTES;
	if (draftd_read_lane_core(doc, object, lane) != SPARK_STATUS_OK ||
		draftd_read_drafter_cfg(doc, drafter, taps, lane, kind) !=
			SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	srv->host = lane->draft_host;
	lane->max_nodes = srv->max_nodes;
	if (draftd_alloc_lane_bufs(lane) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (draftd_read_tap_cfg(doc, taps, lane) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (lane->engine != 0u) {
		uint32_t tport = lane->has_taps != 0u ? lane->tap_config.port : 0u;
		printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s "
			"listening=on-activate\n", lane->name, srv->port, tport, kind);
		fflush(stdout);
		return SPARK_STATUS_OK;
	}
	if (draftd_ports_open(lane) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s\n", lane->name,
		SparkDraftServerPort(lane->server),
		SparkTapStreamReaderPort(lane->taps), kind);
	fflush(stdout);
	return SPARK_STATUS_OK;
}

static void draftd_ports_close(DraftdLane *lane)
{
	if (lane->server != 0 && lane->waiting != 0u) {
		lane->replay.unavailable++;
		(void)SparkDraftServerAnswer(lane->server,
			SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE,
			lane->answer_nodes, 0u, 0);
	} else if (lane->server != 0 && lane->answer_pending != 0u) {
		(void)SparkDraftServerAnswer(lane->server, lane->answer_status,
			lane->answer_nodes, lane->answer_count, 0);
	}
	lane->waiting = 0u;
	lane->answer_pending = 0u;
	SparkDraftServerDestroy(lane->server);
	SparkTapStreamReaderDestroy(lane->taps);
	lane->server = 0;
	lane->taps = 0;
}

static void draftd_lane_close(DraftdLane *lane)
{
	SparkDraftServerDestroy(lane->server);
	SparkTapStreamReaderDestroy(lane->taps);
	draftd_buf_free(lane->replay.token_arena);
	draftd_buf_free(lane->replay.streams);
	draftd_buf_free(lane->answer_nodes);
	if (lane->module_state != 0)
		(void)lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	if (lane->module_library != 0)
		(void)dlclose(lane->module_library);
	lane->module_library = 0;
}

static uint32_t draftd_conn_waiting(const DraftdLane *lane)
{
	int32_t fds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t events[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t deadline = 0u;
	struct pollfd poller;
	if (SparkDraftServerPollFds(lane->server, fds, events, &deadline) == 0u)
		return 0u;
	poller.fd = fds[0];
	poller.events = POLLIN;
	poller.revents = 0;
	return poll(&poller, 1u, 0) > 0 && (poller.revents & POLLIN) != 0 ? 1u : 0u;
}

static uint32_t draftd_wait_expired(const DraftdLane *lane)
{
	if (lane->active == 0u || draftd_conn_waiting(lane) != 0u)
		return 1u;
	return SparkMonotonicNs() >= lane->waiting_deadline_ns ? 1u : 0u;
}

static void draftd_engine_wait_step(DraftdLane *lane, uint32_t ingested)
{
	uint32_t expired;
	uint32_t answered = 0u;
	if (lane->waiting == 0u)
		return;
	expired = draftd_wait_expired(lane);
	if (ingested != 0u && expired == 0u)
		answered = draftd_engine_propose(lane, &lane->waiting_request);
	if (answered == 0u && expired != 0u) {
		lane->replay.unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		lane->answer_count = 0u;
		answered = 1u;
	}
	if (answered == 0u)
		return;
	lane->waiting = 0u;
	(void)SparkDraftServerAnswer(lane->server, lane->answer_status,
		lane->answer_nodes, lane->answer_count, 0);
}

static uint32_t draftd_drain_taps(DraftdLane *lane)
{
	SparkTapStreamReaderFrame frame;
	uint32_t ingested = 0u;
	while (lane->taps != 0 &&
		SparkTapStreamReaderAdvance(lane->taps, &frame) == SPARK_STATUS_OK) {
		if (lane->engine == 0u)
			draftd_ingest_tap(&lane->replay, &frame);
		else if (lane->active != 0u &&
			lane->module->ingest(lane->module_state, &frame) != SPARK_STATUS_OK)
			fprintf(stderr,
				"sparkpipe_draftd: lane %s: the drafter module refused a tap frame\n",
				lane->name);
		else if (lane->active != 0u)
			ingested = 1u;
	}
	return ingested;
}

static void draftd_dispatch_requests(DraftdLane *lane)
{
	SparkDraftServerRequest req;
	SparkDraftServerBeginBatch(lane->server);
	while (lane->answer_pending == 0u && lane->waiting == 0u &&
		SparkDraftServerAdvance(lane->server, &req) == SPARK_STATUS_OK) {
		if (lane->engine != 0u && draftd_engine_propose(lane, &req) == 0u) {
			lane->replay.waited++;
			lane->waiting = 1u;
			lane->waiting_request = req;
			lane->waiting_deadline_ns = SparkMonotonicNs() +
				(uint64_t)lane->wait_ms * DRAFTD_NS_PER_MS;
		} else {
			if (lane->engine == 0u)
				draftd_replay_propose(lane, &req);
			if (lane->replay.delay_ms != 0u) {
				lane->answer_pending = 1u;
				lane->answer_due_ns = SparkMonotonicNs() +
					(uint64_t)lane->replay.delay_ms * DRAFTD_NS_PER_MS;
			} else {
				(void)SparkDraftServerAnswer(lane->server, lane->answer_status,
					lane->answer_nodes, lane->answer_count, 0);
			}
		}
	}
	SparkDraftServerFlushBatch(lane->server);
}

static void draftd_lane_step(DraftdLane *lane)
{
	SparkDraftServerStats stats;
	uint32_t ingested;
	if (lane->server == 0)
		return;
	ingested = draftd_drain_taps(lane);
	if (lane->answer_pending != 0u && SparkMonotonicNs() >= lane->answer_due_ns) {
		lane->answer_pending = 0u;
		(void)SparkDraftServerAnswer(lane->server, lane->answer_status,
			lane->answer_nodes, lane->answer_count, 0);
	}
	draftd_engine_wait_step(lane, ingested);
	draftd_dispatch_requests(lane);
	SparkDraftServerGetStats(lane->server, &stats);
	if (stats.requests >= lane->requests_reported + DRAFTD_REPORT_EVERY) {
		lane->requests_reported = stats.requests;
		draftd_report_stats(lane);
	}
}

#endif
