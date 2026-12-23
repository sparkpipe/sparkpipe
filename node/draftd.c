#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_draft_server.h"
#include "sparkpipe/spark_drafter_module.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_json.h"
#include "sparkpipe/spark_tap_stream_reader.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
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
#define DRAFTD_DEFAULT_WAIT_MS 30u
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
	uint64_t sequence_id, end;
} DraftdTapSeen;
typedef struct DraftdReplay {
	float confidence;
	uint32_t capacity, require_taps, delay_ms, count, seen_count;
	DraftdStream *streams;
	DraftdTapSeen seen[DRAFTD_SUMMARY_KEYS];
	uint64_t drafted, unknown, unavailable, waited;
} DraftdReplay;
typedef struct DraftdLane {
	char name[64], draft_host[128], tap_host[128], model[64], revision[128];
	char module_path[DRAFTD_PATH_BYTES], pack_path[DRAFTD_PATH_BYTES];
	SparkDraftServer *server;
	SparkTapStreamReader *taps;
	SparkDraftServerConfig server_config;
	SparkTapStreamReaderConfig tap_config;
	DraftdReplay replay;
	uint32_t has_taps, answer_pending, answer_status, answer_count, max_nodes;
	uint32_t engine, active, wait_ms, waiting;
	uint64_t answer_due_ns, requests_reported, waiting_deadline_ns, context_bytes;
	SparkDraftBridgeNode *answer_nodes;
	SparkDraftServerRequest waiting_request;
	void *module_library, *module_state;
	const SparkDrafterModuleInterface *module;
	SparkDrafterModuleBind bind;
} DraftdLane;
typedef struct DraftdTextField {
	const char *member;
	char *text;
	size_t bytes;
	uint32_t required;
} DraftdTextField;
typedef struct DraftdUIntField {
	const char *member;
	uint32_t *value;
	uint32_t fallback;
} DraftdUIntField;
static char draftd_weightd_socket[DRAFTD_PATH_BYTES];
static volatile sig_atomic_t draftd_stop;
static void DraftdSignal(int32_t signal_number) {
	(void)signal_number;
	draftd_stop = 1;
}
static uint64_t DraftdRuleKey(const SparkRowSampling *rule) {
	uint32_t inverse, nucleus;
	uint64_t key = rule->seed * UINT64_C(0x9e3779b97f4a7c15);
	memcpy(&inverse, &rule->inverse_temperature, sizeof(inverse));
	memcpy(&nucleus, &rule->nucleus, sizeof(nucleus));
	key ^= ((uint64_t)inverse << 32u) ^ nucleus;
	return key ^ ((uint64_t)rule->top_k << 17u);
}
static uint32_t DraftdStartsWith(const uint32_t *tokens, uint32_t count,
	const uint32_t *prefix, uint32_t prefix_count) {
	if (!prefix_count) return 1u;
	if (count < prefix_count || !tokens || !prefix) return 0u;
	return !memcmp(tokens, prefix, (size_t)prefix_count * sizeof(uint32_t)) ? 1u : 0u;
}
static const DraftdStream *DraftdContinuation(const DraftdReplay *replay, uint64_t rule,
	const uint32_t *committed, uint32_t count) {
	const DraftdStream *best = 0;
	for (uint32_t index = 0u; index < replay->count; ++index) {
		const DraftdStream *stream = &replay->streams[index];
		if (stream->rule != rule || stream->count <= count) continue;
		if (best && stream->count <= best->count) continue;
		if (DraftdStartsWith(stream->tokens, stream->count, committed, count)) best = stream;
	}
	return best;
}
static SparkStatus DraftdDupTokens(uint32_t **dst, const uint32_t *committed, uint32_t count) {
	size_t bytes = count ? (size_t)count * sizeof(uint32_t) : sizeof(uint32_t);
	uint32_t *copy = (uint32_t *)realloc(*dst, bytes);
	if (!copy) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (count) memcpy(copy, committed, bytes);
	*dst = copy;
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdLearn(DraftdReplay *replay, uint64_t rule, const uint32_t *committed, uint32_t count) {
	uint32_t *copy = 0;
	if (count && !committed) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	for (uint32_t index = 0u; index < replay->count; ++index) {
		DraftdStream *stream = &replay->streams[index];
		if (stream->rule != rule) continue;
		if (DraftdStartsWith(stream->tokens, stream->count, committed, count)) return SPARK_STATUS_OK;
		if (DraftdStartsWith(committed, count, stream->tokens, stream->count)) {
			if (DraftdDupTokens(&stream->tokens, committed, count) != SPARK_STATUS_OK)
				SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
			stream->count = count;
			return SPARK_STATUS_OK;
		}
	}
	if (DraftdDupTokens(&copy, committed, count) != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (replay->count == replay->capacity) {
		free(replay->streams[0].tokens);
		memmove(replay->streams, replay->streams + 1u, (size_t)(replay->count - 1u) * sizeof(replay->streams[0]));
		replay->count--;
	}
	replay->streams[replay->count++] = (DraftdStream){rule, copy, count};
	return SPARK_STATUS_OK;
}
static uint64_t DraftdTapEnd(const DraftdReplay *replay, uint64_t sequence_id) {
	for (uint32_t index = 0u; index < replay->seen_count; ++index)
		if (replay->seen[index].sequence_id == sequence_id) return replay->seen[index].end;
	return 0u;
}
static void DraftdIngest(DraftdReplay *r, const SparkTapStreamReaderFrame *frame) {
	const SparkTapStreamFrame *h = &frame->header;
	uint64_t end = h->first_position + h->row_count;
	uint32_t i;
	for (i = 0u; i < r->seen_count; ++i)
		if (r->seen[i].sequence_id == h->sequence_id) break;
	if (i == r->seen_count) {
		if (r->seen_count == DRAFTD_SUMMARY_KEYS) {
			memmove(r->seen, r->seen + 1u, (size_t)(DRAFTD_SUMMARY_KEYS - 1u) * sizeof(r->seen[0]));
			i = --r->seen_count;
		}
		r->seen[r->seen_count++] = (DraftdTapSeen){h->sequence_id, 0u};
	}
	if (!h->first_position || (h->first_position <= r->seen[i].end && end > r->seen[i].end)) r->seen[i].end = end;
}
static uint32_t DraftdEnginePropose(DraftdLane *lane, const SparkDraftServerRequest *request) {
	DraftdReplay *replay = &lane->replay;
	uint32_t count = 0u, cap = request->node_capacity < lane->max_nodes ? request->node_capacity : lane->max_nodes;
	SparkStatus status;
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	lane->answer_count = 0u;
	if (!lane->active) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		return 1u;
	}
	status = lane->module->propose(lane->module_state, request, lane->answer_nodes, cap, &count);
	if (status == SPARK_DRAFTER_MODULE_PROPOSE_AWAIT_TAPS) return 0u;
	if (status == SPARK_DRAFTER_MODULE_PROPOSE_NO_CONTEXT) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		return 1u;
	}
	if (status != SPARK_DRAFTER_MODULE_PROPOSE_DRAFTS) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		return 1u;
	}
	if (count > 1u) replay->drafted++;
	else replay->unknown++;
	lane->answer_count = count;
	return 1u;
}
static void DraftdPropose(DraftdLane *lane, const SparkDraftServerRequest *request) {
	DraftdReplay *replay = &lane->replay;
	uint64_t rule = DraftdRuleKey(&request->sampling);
	uint32_t source_bit = request->speculator_mask & (~request->speculator_mask + 1u);
	const DraftdStream *following;
	uint32_t cap = request->node_capacity < lane->max_nodes ? request->node_capacity : lane->max_nodes;
	uint32_t count = 1u, depth;
	lane->answer_count = 0u;
	if (!cap || !lane->answer_nodes) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_BAD_REQUEST;
		return;
	}
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK;
	if (replay->require_taps && DraftdTapEnd(replay, request->sequence_id) < request->position) {
		replay->unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		return;
	}
	following = DraftdContinuation(replay, rule, request->committed_token_ids, request->committed_token_count);
	if (DraftdLearn(replay, rule, request->committed_token_ids, request->committed_token_count) != SPARK_STATUS_OK) {
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_INTERNAL;
		return;
	}
	lane->answer_nodes[0] = (SparkDraftBridgeNode){
		request->anchor_token_id, SPARK_DRAFT_BRIDGE_ROOT_PARENT_INDEX, 0u, source_bit, 1.0f};
	depth = following ? following->count - request->committed_token_count : 0u;
	if (depth > request->depth) depth = request->depth;
	if (depth > cap - 1u) depth = cap - 1u;
	for (uint32_t index = 0u; index < depth; ++index)
		lane->answer_nodes[count++] = (SparkDraftBridgeNode){
			following->tokens[request->committed_token_count + index], index, index + 1u, source_bit, replay->confidence
		};
	if (count > 1u) replay->drafted++;
	else replay->unknown++;
	lane->answer_count = count;
}
static void DraftdReport(const DraftdLane *lane) {
	SparkDraftServerStats server;
	SparkTapStreamReaderStats taps;
	const DraftdReplay *r = &lane->replay;
	SparkDraftServerGetStats(lane->server, &server);
	TapStreamReaderStats(lane->taps, &taps);
	printf("DRAFTD-STATS lane=%s connections=%llu requests=%llu bad=%llu answered=%llu dropped=%llu "
		"drafted=%llu unknown=%llu unavailable=%llu waited=%llu tap_streams=%llu tap_refused=%llu "
		"tap_frames=%llu tap_rows=%llu\n", lane->name, server.connections, server.requests,
		server.bad_requests, server.answered, server.dropped, r->drafted, r->unknown, r->unavailable,
		r->waited, taps.streams, taps.refused, taps.frames, taps.rows);
	fflush(stdout);
}
static SparkStatus DraftdCopyTextField(const SparkJsonDocument *document, int32_t object,
	DraftdTextField *field) {
	char *copy = 0;
	int32_t token = SparkJsonFindObjectMember(document, object, field->member);
	if (token < 0) {
		if (field->required) {
			fprintf(stderr, "sparkpipe_draftd: the lane needs \"%s\"\n", field->member);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
		return SPARK_STATUS_OK;
	}
	if (SparkJsonCopyString(document, token, &copy) != SPARK_STATUS_OK || strlen(copy) >= field->bytes) {
		free(copy);
		fprintf(stderr, "sparkpipe_draftd: \"%s\" must be a string shorter than %zu bytes\n", field->member, field->bytes);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	memcpy(field->text, copy, strlen(copy) + 1u);
	free(copy);
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdCopyTextFields(const SparkJsonDocument *document, int32_t object,
	DraftdTextField *fields, size_t count) {
	for (size_t i = 0u; i < count; ++i)
		if (DraftdCopyTextField(document, object, &fields[i]) != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdUIntFields(const SparkJsonDocument *document, int32_t object,
	DraftdUIntField *fields, size_t count) {
	for (size_t i = 0u; i < count; ++i) {
		int32_t token = SparkJsonFindObjectMember(document, object, fields[i].member);
		*fields[i].value = fields[i].fallback;
		if (token >= 0 && SparkJsonGetUInt32(document, token, fields[i].value) != SPARK_STATUS_OK) {
			fprintf(stderr, "sparkpipe_draftd: \"%s\" must be an unsigned integer\n", fields[i].member);
			SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
		}
	}
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdLanePortsOpen(DraftdLane *lane) {
	if (SparkDraftServerCreate(&lane->server_config, &lane->server) != SPARK_STATUS_OK) {
		lane->server = 0;
		fprintf(stderr, "sparkpipe_draftd: lane %s: the draft server could not start on %s:%u\n",
			lane->name, lane->draft_host, lane->server_config.port);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (lane->has_taps && SparkTapStreamReaderCreate(&lane->tap_config, &lane->taps) != SPARK_STATUS_OK) {
		lane->taps = 0;
		fprintf(stderr, "sparkpipe_draftd: lane %s: the tap reader could not start on %s:%u\n",
			lane->name, lane->tap_host, lane->tap_config.port);
		SparkDraftServerDestroy(lane->server);
		lane->server = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdValidateLaneMembers(const SparkJsonDocument *document, int32_t object,
	int32_t drafter, int32_t taps) {
	static const char *const lane_m[] = {
		"name", "host", "draft_port", "target_model", "max_committed_tokens", "max_nodes",
		"io_timeout_ms", "taps", "drafter"
	};
	static const char *const tap_m[] = {"host", "port", "model_tag", "hidden", "entries", "max_rows"};
	static const char *const drafter_m[] = {
		"kind", "confidence", "streams", "require_taps", "delay_ms", "module", "pack", "model",
		"revision", "context_bytes", "wait_ms"
	};
	int32_t unknown = -1;
	if (drafter < 0 || SparkJsonValidateObjectMembersKnown(document, object, lane_m, 9u, &unknown) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_draftd: a lane has an unknown member or no \"drafter\"\n");
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (SparkJsonValidateObjectMembersKnown(document, drafter, drafter_m, 11u, &unknown) != SPARK_STATUS_OK ||
		(taps >= 0 && SparkJsonValidateObjectMembersKnown(document, taps, tap_m, 6u, &unknown) != SPARK_STATUS_OK)) {
		fprintf(stderr, "sparkpipe_draftd: a lane has an unknown member or no \"drafter\"\n");
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdParseLaneEngine(const SparkJsonDocument *document, int32_t drafter, DraftdLane *lane) {
	int32_t context = SparkJsonFindObjectMember(document, drafter, "context_bytes");
	DraftdTextField fields[] = {
		{"module", lane->module_path, DRAFTD_PATH_BYTES, 1u},
		{"pack", lane->pack_path, DRAFTD_PATH_BYTES, 1u}, {"model", lane->model, 64u, 1u},
		{"revision", lane->revision, 128u, 1u}
	};
	if (DraftdCopyTextFields(document, drafter, fields, 4u) != SPARK_STATUS_OK ||
		context < 0 || SparkJsonGetUInt64(document, context, &lane->context_bytes) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: an engine drafter names its module, pack, model, "
			"revision and context_bytes\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	if (*draftd_weightd_socket == '\0') {
		fprintf(stderr, "sparkpipe_draftd: lane %s: an engine drafter needs the config's \"weightd_socket\"\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdParseLaneTaps(const SparkJsonDocument *document, int32_t taps, DraftdLane *lane) {
	SparkTapStreamReaderConfig *reader = &lane->tap_config;
	char entries[512] = "";
	uint32_t port = 0u;
	DraftdTextField tfields[] = {
		{"host", lane->tap_host, 128u, 0u},
		{"model_tag", reader->model_tag, sizeof(reader->model_tag), 0u}, {"entries", entries, 512u, 1u}
	};
	DraftdUIntField ufields[] = {
		{"port", &port, 0u}, {"hidden", &reader->hidden, 0u}, {"max_rows", &reader->max_rows, DRAFTD_DEFAULT_TAP_ROWS}
	};
	*reader = (SparkTapStreamReaderConfig){
		.abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION, .descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES,
		.io_timeout_ms = lane->server_config.io_timeout_ms
	};
	if (DraftdCopyTextFields(document, taps, tfields, 3u) != SPARK_STATUS_OK ||
		DraftdUIntFields(document, taps, ufields, 3u) != SPARK_STATUS_OK ||
		SparkTapReaderParseEntries(entries, reader->required, SPARK_TAP_STREAM_MAX_ENTRIES,
			&reader->required_count) != SPARK_STATUS_OK) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: the \"taps\" object is not valid\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	reader->host = lane->tap_host;
	reader->port = port;
	lane->has_taps = 1u;
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdParseLaneFields(const SparkJsonDocument *document, int32_t object,
	int32_t drafter, DraftdLane *lane, char kind[32]) {
	SparkDraftServerConfig *server = &lane->server_config;
	DraftdReplay *r = &lane->replay;
	uint32_t require = 0u;
	int32_t conf_tok;
	DraftdTextField obj_txt[] = {
		{"name", lane->name, 64u, 1u}, {"host", lane->draft_host, 128u, 0u},
		{"target_model", server->target_model, sizeof(server->target_model), 1u}
	};
	DraftdUIntField obj_u32[] = {
		{"draft_port", &server->port, 0u},
		{"max_committed_tokens", &server->max_committed_tokens, DRAFTD_DEFAULT_MAX_COMMITTED},
		{"max_nodes", &server->max_nodes, DRAFTD_DEFAULT_MAX_NODES},
		{"io_timeout_ms", &server->io_timeout_ms, DRAFTD_DEFAULT_IO_TIMEOUT_MS}
	};
	DraftdTextField dr_txt[] = {{"kind", kind, 32u, 1u}};
	DraftdUIntField dr_u32[] = {
		{"streams", &r->capacity, DRAFTD_DEFAULT_STREAMS}, {"require_taps", &require, 0u},
		{"delay_ms", &r->delay_ms, 0u}, {"wait_ms", &lane->wait_ms, DRAFTD_DEFAULT_WAIT_MS}
	};
	if (DraftdCopyTextFields(document, object, obj_txt, 3u) != SPARK_STATUS_OK ||
		DraftdUIntFields(document, object, obj_u32, 4u) != SPARK_STATUS_OK ||
		DraftdCopyTextFields(document, drafter, dr_txt, 1u) != SPARK_STATUS_OK ||
		DraftdUIntFields(document, drafter, dr_u32, 4u) != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	r->confidence = 0.9f;
	conf_tok = SparkJsonFindObjectMember(document, drafter, "confidence");
	if (conf_tok >= 0 && (SparkJsonGetFloat(document, conf_tok, &r->confidence) != SPARK_STATUS_OK ||
		!(r->confidence >= 0.0f && r->confidence <= 1.0f))) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: \"confidence\" must be a number in [0, 1]\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	lane->engine = !strcmp(kind, "engine") ? 1u : 0u;
	if ((!lane->engine && strcmp(kind, "replay")) || !r->capacity || require > 1u) {
		fprintf(stderr, "sparkpipe_draftd: lane %s: the drafter kind must be \"replay\" or \"engine\", "
			"with streams of at least 1 and require_taps 0 or 1\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	r->require_taps = require;
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdLaneOpen(const SparkJsonDocument *document, int32_t object, DraftdLane *lane) {
	SparkDraftServerConfig *server = &lane->server_config;
	char kind[32] = "";
	int32_t taps = SparkJsonFindObjectMember(document, object, "taps");
	int32_t drafter = SparkJsonFindObjectMember(document, object, "drafter");
	*server = (SparkDraftServerConfig){
		.abi_version = SPARK_DRAFT_SERVER_ABI_VERSION, .descriptor_bytes = SPARK_DRAFT_SERVER_CONFIG_BYTES
	};
	snprintf(lane->draft_host, 128u, "%s", "127.0.0.1");
	snprintf(lane->tap_host, 128u, "%s", "0.0.0.0");
	if (DraftdValidateLaneMembers(document, object, drafter, taps) != SPARK_STATUS_OK ||
		DraftdParseLaneFields(document, object, drafter, lane, kind) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (lane->engine && DraftdParseLaneEngine(document, drafter, lane) != SPARK_STATUS_OK)
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (lane->replay.require_taps && taps < 0) {
		fprintf(stderr, "sparkpipe_draftd: lane %s requires taps but has no \"taps\" stream\n", lane->name);
		SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	}
	server->host = lane->draft_host;
	lane->max_nodes = server->max_nodes;
	lane->replay.streams = (DraftdStream *)calloc(lane->replay.capacity, sizeof(DraftdStream));
	lane->answer_nodes = (SparkDraftBridgeNode *)calloc(server->max_nodes, sizeof(SparkDraftBridgeNode));
	if (!lane->replay.streams || !lane->answer_nodes) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	if (taps >= 0 && DraftdParseLaneTaps(document, taps, lane) != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
	if (lane->engine) {
		printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s listening=on-activate\n", lane->name, server->port,
			lane->has_taps ? lane->tap_config.port : 0u, kind);
		fflush(stdout);
		return SPARK_STATUS_OK;
	}
	if (DraftdLanePortsOpen(lane) != SPARK_STATUS_OK) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	printf("DRAFTD-READY lane=%s draft=%u taps=%u drafter=%s\n", lane->name, SparkDraftServerPort(lane->server),
		SparkTapStreamReaderPort(lane->taps), kind);
	fflush(stdout);
	return SPARK_STATUS_OK;
}
static void DraftdAnswer(DraftdLane *l) {
	SparkDraftServerAnswer(l->server, l->answer_status, l->answer_nodes, l->answer_count, 0);
}
static void DraftdLanePortsClose(DraftdLane *lane) {
	if (lane->server && lane->waiting) {
		lane->replay.unavailable++;
		SparkDraftServerAnswer(lane->server, SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE, lane->answer_nodes, 0u, 0);
	} else if (lane->server && lane->answer_pending)
		DraftdAnswer(lane);
	lane->waiting = 0u;
	lane->answer_pending = 0u;
	SparkDraftServerDestroy(lane->server);
	SparkTapStreamReaderDestroy(lane->taps);
	lane->server = 0;
	lane->taps = 0;
}
static void DraftdLaneClose(DraftdLane *lane) {
	SparkDraftServerDestroy(lane->server);
	SparkTapStreamReaderDestroy(lane->taps);
	DraftdReplay *r = &lane->replay;
	for (uint32_t i = 0u; i < r->count; ++i) free(r->streams[i].tokens);
	free(r->streams);
	free(lane->answer_nodes);
	if (lane->module_state) lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	if (lane->module_library) dlclose(lane->module_library);
	lane->module_library = 0;
}
static uint32_t DraftdConnectionWaiting(const DraftdLane *lane) {
	int32_t fds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t events[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t deadline = 0u;
	struct pollfd poller;
	if (SparkDraftServerPollFds(lane->server, fds, events, &deadline) == 0u) return 0u;
	poller = (struct pollfd){fds[0], POLLIN, 0};
	return poll(&poller, 1u, 0) > 0 && (poller.revents & POLLIN) ? 1u : 0u;
}
static void DraftdEngineWaitStep(DraftdLane *lane, uint32_t ingested) {
	uint32_t answered = 0u, blocked;
	if (!lane->waiting) return;
	blocked = !lane->active || DraftdConnectionWaiting(lane) ||
		SparkMonotonicNs() >= lane->waiting_deadline_ns;
	if (!blocked && ingested) answered = DraftdEnginePropose(lane, &lane->waiting_request);
	if (!answered && blocked) {
		lane->replay.unavailable++;
		lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
		lane->answer_count = 0u;
		answered = 1u;
	}
	if (!answered) return;
	lane->waiting = 0u;
	DraftdAnswer(lane);
}
static uint32_t DraftdDrainTaps(DraftdLane *lane) {
	SparkTapStreamReaderFrame frame;
	uint32_t ingested = 0u;
	while (lane->taps && SparkTapStreamReaderAdvance(lane->taps, &frame) == SPARK_STATUS_OK) {
		if (!lane->engine) DraftdIngest(&lane->replay, &frame);
		else if (lane->active && lane->module->ingest(lane->module_state, &frame) != SPARK_STATUS_OK)
			fprintf(stderr, "sparkpipe_draftd: lane %s: the drafter module refused a tap frame\n", lane->name);
		else if (lane->active) ingested = 1u;
	}
	return ingested;
}
static void DraftdHandleRequest(DraftdLane *lane, const SparkDraftServerRequest *request) {
	if (lane->engine && DraftdEnginePropose(lane, request) == 0u) {
		lane->replay.waited++;
		lane->waiting = 1u;
		lane->waiting_request = *request;
		lane->waiting_deadline_ns = SparkMonotonicNs() + (uint64_t)lane->wait_ms * DRAFTD_NS_PER_MS;
		return;
	}
	if (!lane->engine) DraftdPropose(lane, request);
	if (lane->replay.delay_ms) {
		lane->answer_pending = 1u;
		lane->answer_due_ns = SparkMonotonicNs() + (uint64_t)lane->replay.delay_ms * DRAFTD_NS_PER_MS;
	} else DraftdAnswer(lane);
}
static void DraftdLaneStep(DraftdLane *lane) {
	SparkDraftServerRequest request;
	SparkDraftServerStats stats;
	uint32_t ingested;
	if (!lane->server) return;
	ingested = DraftdDrainTaps(lane);
	if (lane->answer_pending && SparkMonotonicNs() >= lane->answer_due_ns) {
		lane->answer_pending = 0u;
		DraftdAnswer(lane);
	}
	DraftdEngineWaitStep(lane, ingested);
	SparkDraftServerBeginBatch(lane->server);
	while (!lane->answer_pending && !lane->waiting &&
		SparkDraftServerAdvance(lane->server, &request) == SPARK_STATUS_OK) DraftdHandleRequest(lane, &request);
	SparkDraftServerFlushBatch(lane->server);
	SparkDraftServerGetStats(lane->server, &stats);
	if (stats.requests >= lane->requests_reported + DRAFTD_REPORT_EVERY) {
		lane->requests_reported = stats.requests;
		DraftdReport(lane);
	}
}
static uint32_t DraftdModuleValid(const SparkDrafterModuleInterface *module) {
	if (!module || module->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION) return 0u;
	if (module->descriptor_bytes < sizeof(*module)) return 0u;
	if (!module->open || !module->ingest || !module->propose || !module->close) return 0u;
	return 1u;
}
static SparkStatus DraftdEngineLoad(DraftdLane *lane, char *reply, size_t reply_bytes) {
	SparkDrafterModuleGetInterface get_interface = 0;
	const SparkDrafterModuleInterface *module;
	const char *error;
	void *library;
	if (lane->module_library) return SPARK_STATUS_OK;
	dlerror();
	library = dlopen(lane->module_path, RTLD_NOW | RTLD_LOCAL);
	if (!library) {
		error = dlerror();
		snprintf(reply, reply_bytes, "REFUSED lane=%s cannot load drafter module %s: %s\n", lane->name,
			lane->module_path, error ? error : "unknown loader error");
		SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
	}
	*(void **)(&get_interface) = dlsym(library, SPARK_DRAFTER_MODULE_INTERFACE_SYMBOL);
	module = get_interface ? get_interface() : 0;
	if (DraftdModuleValid(module) == 0u) {
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s drafter module %s speaks drafter ABI %u; sparkpipe_draftd speaks %u\n",
			lane->name, lane->module_path, module ? module->abi_version : 0u, SPARK_DRAFTER_MODULE_ABI_VERSION);
		dlclose(library);
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	lane->module_library = library;
	lane->module = module;
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdPackDigest(const char *pack_path, char digest[72]) {
	char path[DRAFTD_PATH_BYTES + 8u];
	FILE *file;
	int32_t scanned;
	snprintf(path, DRAFTD_PATH_BYTES + 8u, "%s.sha256", pack_path);
	file = fopen(path, "r");
	if (!file) SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
	scanned = fscanf(file, "%64s", digest);
	fclose(file);
	if (scanned != 1 || strlen(digest) != 64u) SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
	return SPARK_STATUS_OK;
}
static SparkStatus DraftdOpenEngineModule(DraftdLane *lane, const char *digest, uint64_t pack_bytes,
	char *reply, size_t reply_bytes) {
	void *state = 0;
	SparkDrafterModuleLane descriptor = {
		.abi_version = SPARK_DRAFTER_MODULE_ABI_VERSION, .descriptor_bytes = (uint32_t)sizeof(descriptor),
		.lane_name = lane->name, .pack_path = lane->pack_path, .model = lane->model, .revision = lane->revision,
		.pack_sha256 = digest, .weightd_socket = draftd_weightd_socket,
		.pack_bytes = pack_bytes, .context_bytes = lane->context_bytes, .timeout_ns = DRAFTD_BIND_TIMEOUT_NS
	};
	SparkStatus status;
	memset(&lane->bind, 0, sizeof(lane->bind));
	status = lane->module->open(&descriptor, &state, &lane->bind);
	lane->bind.text[sizeof(lane->bind.text) - 1u] = '\0';
	if (status != SPARK_STATUS_OK || !state) {
		DraftdLanePortsClose(lane);
		snprintf(reply, reply_bytes, "REFUSED lane=%s %s (%s)\n", lane->name,
			*lane->bind.text != '\0' ? lane->bind.text : "the drafter module did not bind", SparkStatusToString(status));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	lane->module_state = state;
	lane->active = 1u;
	return SPARK_STATUS_OK;
}
static void DraftdEngineActivate(DraftdLane *lane, char *reply, size_t reply_bytes) {
	struct stat info;
	char digest[72];
	if (lane->active) {
		snprintf(reply, reply_bytes, "OK lane=%s already active device_bytes=%llu\n",
			lane->name, lane->bind.device_bytes);
		return;
	}
	if (DraftdEngineLoad(lane, reply, reply_bytes) != SPARK_STATUS_OK) return;
	if (stat(lane->pack_path, &info) || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
		DraftdPackDigest(lane->pack_path, digest) != SPARK_STATUS_OK) {
		snprintf(reply, reply_bytes, "REFUSED lane=%s pack %s or its .sha256 sidecar is missing or unreadable\n",
			lane->name, lane->pack_path);
		return;
	}
	if (DraftdLanePortsOpen(lane) != SPARK_STATUS_OK) {
		snprintf(reply, reply_bytes,
			"REFUSED lane=%s cannot listen on draft port %u and tap port %u; another server holds one of them\n",
			lane->name, lane->server_config.port, lane->has_taps ? lane->tap_config.port : 0u);
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	if (DraftdOpenEngineModule(lane, digest, (uint64_t)info.st_size, reply, reply_bytes) != SPARK_STATUS_OK) return;
	SparkDrafterModuleBind *b = &lane->bind;
	snprintf(reply, reply_bytes, "OK lane=%s device_bytes=%llu bind_s=%.3f first_hold=%u "
		"device_free=%llu device_total=%llu draft_port=%u tap_port=%u\n", lane->name, b->device_bytes,
		(double)b->bind_ns / 1e9, b->first_hold, b->device_free_bytes, b->device_total_bytes,
		SparkDraftServerPort(lane->server), SparkTapStreamReaderPort(lane->taps));
}
static void DraftdEngineDeactivate(DraftdLane *lane, char *reply, size_t reply_bytes) {
	SparkStatus status;
	if (!lane->active) {
		snprintf(reply, reply_bytes, "OK lane=%s already inactive\n", lane->name);
		return;
	}
	status = lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	DraftdReport(lane);
	DraftdLanePortsClose(lane);
	if (status != SPARK_STATUS_OK) {
		snprintf(reply, reply_bytes, "REFUSED lane=%s the drafter module did not release cleanly (%s); "
			"the lane is inactive and its ports are closed\n", lane->name, SparkStatusToString(status));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	snprintf(reply, reply_bytes, "OK lane=%s released device_bytes=%llu and closed its ports\n",
		lane->name, lane->bind.device_bytes);
	memset(&lane->bind, 0, sizeof(lane->bind));
}
static void DraftdControlStatus(const DraftdLane *lanes, uint32_t lane_count, char *reply, size_t reply_bytes) {
	size_t used = (size_t)snprintf(reply, reply_bytes, "OK lanes=%u\n", lane_count);
	for (uint32_t index = 0u; index < lane_count && used < reply_bytes; ++index) {
		const DraftdLane *l = &lanes[index];
		used += (size_t)snprintf(reply + used, reply_bytes - used,
			"lane=%s drafter=%s active=%u device_bytes=%llu bind_s=%.3f unavailable=%llu\n",
			l->name, l->engine ? "engine" : "replay", l->engine ? l->active : 1u,
			l->bind.device_bytes, (double)l->bind.bind_ns / 1e9, l->replay.unavailable);
	}
}
static void DraftdControlCommand(DraftdLane *lanes, uint32_t lane_count, char *line, char *reply, size_t reply_bytes) {
	char *command = strtok(line, " \t\r\n"), *name = strtok(0, " \t\r\n");
	DraftdLane *lane = 0;
	if (command && !strcmp(command, "status")) {
		DraftdControlStatus(lanes, lane_count, reply, reply_bytes);
		return;
	}
	for (uint32_t index = 0u; name && index < lane_count && index < DRAFTD_MAX_LANES; ++index)
		if (!strcmp(lanes[index].name, name)) lane = &lanes[index];
	if (!command || (strcmp(command, "activate") && strcmp(command, "deactivate"))) {
		snprintf(reply, reply_bytes, "REFUSED commands are status, activate LANE and deactivate LANE\n");
		return;
	}
	if (!lane || !lane->engine) {
		snprintf(reply, reply_bytes, "REFUSED lane=%s is not an engine lane of this sparkpipe_draftd\n",
			name ? name : "");
		return;
	}
	if (!strcmp(command, "activate")) DraftdEngineActivate(lane, reply, reply_bytes);
	else DraftdEngineDeactivate(lane, reply, reply_bytes);
	printf("DRAFTD-CONTROL %s", reply);
	fflush(stdout);
}
static int32_t DraftdControlListen(const char *path) {
	struct sockaddr_un address = {.sun_family = AF_UNIX};
	struct stat info;
	int32_t fd, ok;
	if (strlen(path) >= sizeof(address.sun_path)) {
		fprintf(stderr, "sparkpipe_draftd: control_socket %s is longer than a socket path\n", path);
		return -1;
	}
	memcpy(address.sun_path, path, strlen(path) + 1u);
	if (!lstat(path, &info)) {
		if (!S_ISSOCK(info.st_mode) || info.st_uid != geteuid()) {
			fprintf(stderr, "sparkpipe_draftd: refusing to replace control socket %s not owned by uid %u\n",
				path, (uint32_t)geteuid());
			return -1;
		}
		unlink(path);
	}
	fd = socket(AF_UNIX, SOCK_STREAM, 0);
	ok = fd >= 0 && !fcntl(fd, F_SETFD, FD_CLOEXEC) &&
		!bind(fd, (const struct sockaddr *)&address, sizeof(address));
	if (ok) ok = !chmod(path, 0600) && !listen(fd, 4) &&
			!fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
	if (!ok) {
		fprintf(stderr, "sparkpipe_draftd: the control socket %s does not listen: %s\n", path, strerror(errno));
		if (fd >= 0) close(fd);
		return -1;
	}
	return fd;
}
static void DraftdControlTimeouts(int32_t fd, int32_t seconds) {
	struct timeval timeout = {seconds, 0};
	setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
	setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}
static size_t DraftdControlRead(int32_t fd, char *buffer, size_t capacity, int32_t stop_on_newline) {
	size_t used = 0u;
	ssize_t got;
	while (used + 1u < capacity) {
		got = read(fd, buffer + used, capacity - 1u - used);
		if (got < 0 && errno == EINTR) continue;
		if (got <= 0) break;
		used += (size_t)got;
		if (stop_on_newline && memchr(buffer, '\n', used)) break;
	}
	buffer[used] = '\0';
	return used;
}
static int32_t DraftdControlSendAll(int32_t fd, const char *data, size_t length) {
	for (size_t sent = 0u; sent < length;) {
		ssize_t got = send(fd, data + sent, length - sent, MSG_NOSIGNAL);
		if (got < 0 && errno == EINTR) continue;
		if (got <= 0) return 0;
		sent += (size_t)got;
	}
	return 1;
}
static void DraftdControlServe(int32_t listen_fd, DraftdLane *lanes, uint32_t lane_count) {
	char line[DRAFTD_CONTROL_LINE_BYTES], reply[DRAFTD_CONTROL_REPLY_BYTES];
	int32_t fd = accept(listen_fd, 0, 0);
	if (fd < 0) return;
	fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
	DraftdControlTimeouts(fd, DRAFTD_CONTROL_IO_SECONDS);
	DraftdControlRead(fd, line, DRAFTD_CONTROL_LINE_BYTES, 1);
	DraftdControlCommand(lanes, lane_count, line, reply, DRAFTD_CONTROL_REPLY_BYTES);
	DraftdControlSendAll(fd, reply, strlen(reply));
	close(fd);
}
static int32_t DraftdControlClient(const char *path, const char *command, const char *lane) {
	struct sockaddr_un address = {.sun_family = AF_UNIX};
	char request[DRAFTD_CONTROL_LINE_BYTES], reply[DRAFTD_CONTROL_REPLY_BYTES];
	size_t used;
	int32_t fd, req_len;
	req_len = snprintf(request, DRAFTD_CONTROL_LINE_BYTES, "%s%s%s\n", command, lane ? " " : "", lane ? lane : "");
	if (strlen(path) >= sizeof(address.sun_path) || req_len < 0 || (size_t)req_len >= DRAFTD_CONTROL_LINE_BYTES) {
		fprintf(stderr, "sparkpipe_draftd: the control socket path or the command is too long\n");
		return 2;
	}
	memcpy(address.sun_path, path, strlen(path) + 1u);
	fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) ||
		connect(fd, (const struct sockaddr *)&address, sizeof(address))) {
		fprintf(stderr, "sparkpipe_draftd: no sparkpipe_draftd answers on %s: %s\n", path, strerror(errno));
		if (fd >= 0) close(fd);
		return 1;
	}
	DraftdControlTimeouts(fd, DRAFTD_CONTROL_WAIT_SECONDS);
	if (DraftdControlSendAll(fd, request, strlen(request)) == 0) {
		fprintf(stderr, "sparkpipe_draftd: the control request did not send: %s\n", strerror(errno));
		close(fd);
		return 1;
	}
	used = DraftdControlRead(fd, reply, DRAFTD_CONTROL_REPLY_BYTES, 0);
	close(fd);
	fputs(reply, stdout);
	if (!used) {
		fprintf(stderr, "sparkpipe_draftd: no control reply from %s within %d s\n", path, DRAFTD_CONTROL_WAIT_SECONDS);
		return 1;
	}
	return !strncmp(reply, "OK", sizeof("OK") - 1u) ? 0 : 1;
}
static void DraftdCollectLaneFds(const DraftdLane *lane, struct pollfd *fds, uint32_t *count, uint64_t *wake) {
	int32_t lane_fds[SPARK_DRAFT_SERVER_POLL_FDS];
	uint32_t events[SPARK_DRAFT_SERVER_POLL_FDS];
	uint64_t deadline = 0u;
	uint32_t found = SparkDraftServerPollFds(lane->server, lane_fds, events, &deadline);
	for (uint32_t fd = 0u; fd < found; ++fd) {
		int16_t ev = (int16_t)((events[fd] & SPARK_DRAFT_BRIDGE_POLL_READ) ? POLLIN : POLLOUT);
		fds[(*count)++] = (struct pollfd){lane_fds[fd], ev, 0};
	}
	if (deadline && deadline < *wake) *wake = deadline;
	if (lane->answer_pending && lane->answer_due_ns < *wake) *wake = lane->answer_due_ns;
	if (lane->waiting && lane->waiting_deadline_ns < *wake) *wake = lane->waiting_deadline_ns;
	deadline = 0u;
	found = SparkTapReaderPollFds(lane->taps, lane_fds, events, &deadline);
	for (uint32_t fd = 0u; fd < found; ++fd) fds[(*count)++] = (struct pollfd){lane_fds[fd], POLLIN, 0};
	if (deadline && deadline < *wake) *wake = deadline;
}
static int32_t DraftdWait(DraftdLane *lanes, uint32_t lane_count, int32_t control_fd, uint32_t *control_ready) {
	struct pollfd fds[DRAFTD_MAX_LANES * (SPARK_DRAFT_SERVER_POLL_FDS + SPARK_TAP_STREAM_READER_POLL_FDS) + 1u];
	uint32_t count = 0u;
	uint64_t wake = SparkMonotonicNs() + (uint64_t)DRAFTD_POLL_MS * DRAFTD_NS_PER_MS, now;
	int32_t polled, timeout_ms;
	*control_ready = 0u;
	if (control_fd >= 0) fds[count++] = (struct pollfd){control_fd, POLLIN, 0};
	for (uint32_t index = 0u; index < lane_count; ++index)
		DraftdCollectLaneFds(&lanes[index], fds, &count, &wake);
	now = SparkMonotonicNs();
	timeout_ms = wake > now ? (int32_t)((wake - now + DRAFTD_NS_PER_MS - 1u) / DRAFTD_NS_PER_MS) : 0;
	polled = poll(fds, count, timeout_ms);
	if (polled > 0 && control_fd >= 0 && (fds[0].revents & POLLIN)) *control_ready = 1u;
	return polled;
}
static int32_t DraftdLoadConfig(const char *path, char control_path[DRAFTD_PATH_BYTES],
	DraftdLane **lanes_out, uint32_t *lane_count_out) {
	SparkJsonDocument document;
	int32_t root = -1, array = -1, element, result = 0;
	uint32_t lane_capacity = 0u, lane_count = 0u;
	DraftdTextField root_txt[] = {
		{"weightd_socket", draftd_weightd_socket, DRAFTD_PATH_BYTES, 0u},
		{"control_socket", control_path, DRAFTD_PATH_BYTES, 0u}
	};
	memset(&document, 0, sizeof(document));
	if (SparkJsonLoadFile(path, &document) == SPARK_STATUS_OK) root = SparkJsonGetRootToken(&document);
	if (root >= 0) array = SparkJsonFindObjectMember(&document, root, "lanes");
	if (array >= 0) lane_capacity = SparkJsonGetArrayElementCount(&document, array);
	if (!lane_capacity || lane_capacity > DRAFTD_MAX_LANES) {
		fprintf(stderr, "sparkpipe_draftd: %s must be a JSON object whose \"lanes\" array has 1 to %u lanes\n",
			path, DRAFTD_MAX_LANES);
		SparkJsonDocumentDestroy(&document);
		return 2;
	}
	if (DraftdCopyTextFields(&document, root, root_txt, 2u) != SPARK_STATUS_OK) {
		SparkJsonDocumentDestroy(&document);
		return 2;
	}
	*lanes_out = (DraftdLane *)calloc(lane_capacity, sizeof(DraftdLane));
	if (!*lanes_out) {
		fprintf(stderr, "sparkpipe_draftd: out of memory allocating %u lanes\n", lane_capacity);
		SparkJsonDocumentDestroy(&document);
		return 1;
	}
	for (element = SparkJsonGetArrayElementFirst(&document, array); element >= 0 && !result;
		element = SparkJsonGetArrayElementNext(&document, array, element))
		if (DraftdLaneOpen(&document, element, &(*lanes_out)[lane_count++]) != SPARK_STATUS_OK) result = 2;
	SparkJsonDocumentDestroy(&document);
	*lane_count_out = lane_count;
	return result;
}
static int32_t DraftdServeLoop(DraftdLane *lanes, uint32_t lane_count, int32_t control_fd) {
	uint32_t control_ready = 0u;
	while (!draftd_stop) {
		if (DraftdWait(lanes, lane_count, control_fd, &control_ready) < 0 && errno != EINTR) {
			fprintf(stderr, "sparkpipe_draftd: poll failed: %s\n", strerror(errno));
			return 1;
		}
		if (control_ready) DraftdControlServe(control_fd, lanes, lane_count);
		for (uint32_t index = 0u; index < lane_count; ++index) DraftdLaneStep(&lanes[index]);
	}
	return 0;
}
static void DraftdServeCleanup(DraftdLane *lanes, uint32_t lane_count, int32_t control_fd, const char *control_path) {
	for (uint32_t index = 0u; index < lane_count; ++index) {
		if (lanes[index].server) DraftdReport(&lanes[index]);
		DraftdLaneClose(&lanes[index]);
	}
	free(lanes);
	if (control_fd >= 0) {
		close(control_fd);
		unlink(control_path);
	}
}
static int32_t DraftdServe(const char *path) {
	DraftdLane *lanes = 0;
	char control_path[DRAFTD_PATH_BYTES] = "";
	uint32_t lane_count = 0u, engines = 0u;
	int32_t result = DraftdLoadConfig(path, control_path, &lanes, &lane_count), control_fd = -1;
	if (!lanes) return result;
	for (uint32_t index = 0u; index < lane_count; ++index) engines += lanes[index].engine;
	if (!result && engines && *control_path == '\0') {
		fprintf(stderr, "sparkpipe_draftd: engine lanes are activated through the config's \"control_socket\", "
			"which is missing\n");
		result = 2;
	}
	if (!result && *control_path != '\0') {
		control_fd = DraftdControlListen(control_path);
		if (control_fd < 0) result = 2;
	}
	if (!result) {
		printf("DRAFTD-READY lanes=%u engines=%u control=%s\n",
			lane_count, engines, *control_path != '\0' ? control_path : "-");
		fflush(stdout);
		result = DraftdServeLoop(lanes, lane_count, control_fd);
	}
	DraftdServeCleanup(lanes, lane_count, control_fd, control_path);
	return result;
}
typedef struct DraftdSummaryKey {
	uint64_t control_generation, request_id, request_generation, sequence_id;
	uint64_t frames, rows, end, gaps, overlaps, kinds[4];
	uint32_t ended;
} DraftdSummaryKey;
static int32_t DraftdSummaryOrder(const void *left, const void *right) {
	const DraftdSummaryKey *a = (const DraftdSummaryKey *)left, *b = (const DraftdSummaryKey *)right;
	uint64_t ka[4] = {a->control_generation, a->request_id, a->request_generation, a->sequence_id};
	uint64_t kb[4] = {b->control_generation, b->request_id, b->request_generation, b->sequence_id};
	for (uint32_t index = 0u; index < 4u; ++index)
		if (ka[index] != kb[index]) return ka[index] < kb[index] ? -1 : 1;
	return 0;
}
static DraftdSummaryKey *DraftdFindSummaryKey(DraftdSummaryKey *keys, uint32_t *key_count,
	const SparkTapStreamFrame *hdr) {
	for (uint32_t i = 0u; i < *key_count; ++i) {
		DraftdSummaryKey *k = &keys[i];
		if (k->control_generation != hdr->control_generation || k->request_id != hdr->request_id) continue;
		if (k->request_generation == hdr->request_generation && k->sequence_id == hdr->sequence_id) return k;
	}
	if (*key_count == DRAFTD_SUMMARY_KEYS) return 0;
	DraftdSummaryKey *key = &keys[(*key_count)++];
	*key = (DraftdSummaryKey){
		.control_generation = hdr->control_generation, .request_id = hdr->request_id,
		.request_generation = hdr->request_generation, .sequence_id = hdr->sequence_id
	};
	return key;
}
static void DraftdRecordSummaryFrame(DraftdSummaryKey *key, const SparkTapStreamFrame *hdr) {
	key->frames++;
	key->rows += hdr->row_count;
	for (uint32_t bit = 0u; bit < 4u; ++bit) key->kinds[bit] += (hdr->flags >> bit) & 1u;
	if (key->ended && hdr->first_position != key->end) {
		if (hdr->first_position > key->end) key->gaps++;
		else key->overlaps++;
	}
	key->end = hdr->first_position + hdr->row_count;
	key->ended = 1u;
}
static int32_t DraftdTapSummary(const char *path) {
	static DraftdSummaryKey keys[DRAFTD_SUMMARY_KEYS];
	static const char *const kinds[4] = {"prefill", "decode", "verify", "chain"};
	SparkTapStreamReaderConfig config = {
		.abi_version = SPARK_TAP_STREAM_READER_ABI_VERSION, .descriptor_bytes = SPARK_TAP_STREAM_READER_CONFIG_BYTES,
		.path = path, .max_rows = 1u << 16u, .io_timeout_ms = DRAFTD_DEFAULT_IO_TIMEOUT_MS
	};
	SparkTapStreamReader *reader = 0;
	SparkTapStreamReaderFrame frame;
	SparkStatus status;
	uint32_t key_count = 0u;
	if (SparkTapStreamReaderCreate(&config, &reader) != SPARK_STATUS_OK) return 2;
	for (;;) {
		status = SparkTapStreamReaderAdvance(reader, &frame);
		if (status != SPARK_STATUS_OK) break;
		DraftdSummaryKey *key = DraftdFindSummaryKey(keys, &key_count, &frame.header);
		if (!key) {
			fprintf(stderr, "sparkpipe_draftd: %s holds more than %u requests\n", path, DRAFTD_SUMMARY_KEYS);
			SparkTapStreamReaderDestroy(reader);
			return 2;
		}
		DraftdRecordSummaryFrame(key, &frame.header);
	}
	SparkTapStreamReaderDestroy(reader);
	if (status != SPARK_STATUS_NOT_FOUND) return 1;
	qsort(keys, key_count, sizeof(keys[0]), DraftdSummaryOrder);
	for (uint32_t index = 0u; index < key_count; ++index) {
		const DraftdSummaryKey *k = &keys[index];
		printf("request %llu sequence %llu frames %llu rows %llu end %llu gaps %llu overlaps %llu",
			k->request_id, k->sequence_id, k->frames, k->rows, k->end, k->gaps, k->overlaps);
		for (uint32_t bit = 0u; bit < 4u; ++bit)
			if (k->kinds[bit]) printf(" %s=%llu", kinds[bit], k->kinds[bit]);
		printf("\n");
	}
	return 0;
}
int main(int argc, char **argv) {
	struct sigaction action = {.sa_handler = DraftdSignal};
	if (argc == 3 && !strcmp(argv[1], "--tap-summary")) return DraftdTapSummary(argv[2]);
	if ((argc == 4 || argc == 5) && !strcmp(argv[1], "--control"))
		return DraftdControlClient(argv[2], argv[3], argc == 5 ? argv[4] : 0);
	if (argc != 3 || strcmp(argv[1], "--config")) {
		fprintf(stderr, "usage: sparkpipe_draftd --config LANES.json | --control SOCKET status | "
			"--control SOCKET activate|deactivate LANE | --tap-summary RECORDING.spt2\n");
		return 2;
	}
	sigaction(SIGTERM, &action, 0);
	sigaction(SIGINT, &action, 0);
	signal(SIGPIPE, SIG_IGN);
	return DraftdServe(argv[2]);
}
