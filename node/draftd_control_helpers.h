#ifndef SPARKPIPE_NODE_DRAFTD_CONTROL_HELPERS_H
#define SPARKPIPE_NODE_DRAFTD_CONTROL_HELPERS_H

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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#define DRAFTD_MAX_LANES 32u
#define DRAFTD_MAX_STREAMS 1024u
#define DRAFTD_MAX_NODES 4096u
#define DRAFTD_LANE_TOKEN_SLAB 1048576u
#define DRAFTD_NS_PER_MS 1000000ULL
#define DRAFTD_SUMMARY_KEYS 4096u
#define DRAFTD_PATH_BYTES 512u
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

typedef struct {
	uint64_t rule;
	uint32_t offset;
	uint32_t count;
} DraftdStream;

typedef struct {
	uint64_t sequence_id;
	uint64_t end;
} DraftdTapSeen;

typedef struct {
	float confidence;
	uint32_t capacity, require_taps, delay_ms, count, slab_used, seen_count;
	DraftdStream streams[DRAFTD_MAX_STREAMS + 1u];
	uint32_t *token_slab;
	uint32_t slab_capacity;
	DraftdTapSeen seen[DRAFTD_SUMMARY_KEYS];
	uint64_t drafted, unknown, unavailable, waited;
} DraftdReplay;

typedef struct {
	char name[64], draft_host[128], tap_host[128];
	SparkDraftServer *server;
	SparkTapStreamReader *taps;
	SparkDraftServerConfig server_config;
	SparkTapStreamReaderConfig tap_config;
	DraftdReplay replay;
	uint32_t has_taps, answer_pending, answer_status, answer_count, max_nodes;
	uint32_t engine, active, wait_ms, waiting;
	uint64_t answer_due_ns, requests_reported, waiting_deadline_ns, context_bytes;
	SparkDraftBridgeNode answer_nodes[DRAFTD_MAX_NODES];
	SparkDraftServerRequest waiting_request;
	char module_path[DRAFTD_PATH_BYTES], pack_path[DRAFTD_PATH_BYTES];
	char model[64], revision[128];
	void *module_library, *module_state;
	const SparkDrafterModuleInterface *module;
	SparkDrafterModuleBind bind;
} DraftdLane;

static char draftd_weightd_socket[DRAFTD_PATH_BYTES];
static DraftdLane draftd_lanes_arena[DRAFTD_MAX_LANES];
static volatile sig_atomic_t draftd_stop;

static void DraftdSignal(int32_t sig)
{
	(void)sig;
	draftd_stop = 1;
}

static int32_t DraftdHexVal(char ch)
{
	const int32_t lo = (uint8_t)ch | 32;
	return (uint32_t)(ch - '0') < 10u ? ch - '0' : ((uint32_t)(lo - 'a') < 6u ? lo - 87 : -1);
}

static int32_t DraftdUnescapeOne(const char *src, size_t rem, char *out_ch, size_t *adv)
{
	static const char esc_in[] = "\"\\/bfnrt", esc_out[] = "\"\\/\b\f\n\r\t";
	const char *hit = (rem && src[0]) ? strchr(esc_in, src[0]) : 0;
	if ( hit ) {
		*out_ch = esc_out[hit - esc_in];
		*adv = 1u;
		return 0;
	}
	if ( rem < 5u || src[0] != 'u' || src[1] != '0' || src[2] != '0' ) return -1;
	const int32_t hi = DraftdHexVal(src[3]), lo = DraftdHexVal(src[4]);
	if ( (hi | lo) < 0 || hi > 7 ) return -1;
	*out_ch = (char)((hi << 4) | lo);
	*adv = 5u;
	return 0;
}

static int32_t DraftdFailStr(const char *member, size_t bytes)
{
	fprintf(stderr, "sparkpipe_draftd: \"%s\" must be a string shorter than %zu bytes\n", member, bytes);
	return 0;
}

static int32_t DraftdStr(const SparkJsonDocument *doc, int32_t obj,
	const char *spec, char *text, size_t bytes)
{
	const int32_t req = spec[0] == '*';
	const char *member = spec + req;
	const int32_t tok = SparkJsonFindObjectMember(doc, obj, member);
	if ( tok < 0 ) {
		if ( req ) fprintf(stderr, "sparkpipe_draftd: the lane needs \"%s\"\n", member);
		return !req;
	}
	if ( !bytes || !SparkJsonTokenIsType(doc, tok, SPARK_JSON_TOKEN_STRING) )
		return DraftdFailStr(member, bytes);
	const size_t st = (size_t)doc->tokens[tok].start, en = (size_t)doc->tokens[tok].end;
	const char *src = doc->text + st;
	size_t len = en >= st ? (en - st) : 0u, out_pos = 0u;
	if ( len >= 2u && src[0] == '"' && src[len - 1u] == '"' ) {
		src++;
		len -= 2u;
	}
	for ( size_t pos = 0u; pos < len; ) {
		char ch = src[pos++];
		size_t adv = 0u;
		if ( ch == '\\' && DraftdUnescapeOne(src + pos, len - pos, &ch, &adv) )
			return DraftdFailStr(member, bytes);
		pos += adv;
		if ( out_pos + 1u >= bytes ) return DraftdFailStr(member, bytes);
		text[out_pos++] = ch;
	}
	text[out_pos] = '\0';
	return 1;
}

static int32_t DraftdUInt(const SparkJsonDocument *doc, int32_t obj,
	const char *member, uint32_t *val, uint32_t fb)
{
	const int32_t tok = SparkJsonFindObjectMember(doc, obj, member);
	*val = fb;
	if ( tok >= 0 && SparkJsonGetUInt32(doc, tok, val) != SPARK_STATUS_OK ) {
		fprintf(stderr, "sparkpipe_draftd: \"%s\" must be an unsigned integer\n", member);
		return 0;
	}
	return 1;
}

static uint32_t DraftdMarkUnavail(DraftdLane *lane)
{
	lane->replay.unavailable++;
	lane->answer_status = SPARK_DRAFT_BRIDGE_SERVER_STATUS_UNAVAILABLE;
	lane->answer_count = 0u;
	return 1u;
}

static void DraftdSendAnswer(DraftdLane *lane)
{
	SparkDraftServerAnswer(lane->server, lane->answer_status, lane->answer_nodes, lane->answer_count, 0);
}

static void DraftdReport(const DraftdLane *lane)
{
	SparkDraftServerStats srv;
	SparkTapStreamReaderStats taps;
	const DraftdReplay *rep = &lane->replay;
	SparkDraftServerGetStats(lane->server, &srv);
	SparkTapStreamReaderGetStats(lane->taps, &taps);
	printf("DRAFTD-STATS lane=%s connections=%" PRIu64 " requests=%" PRIu64 " bad=%" PRIu64 " answered=%" PRIu64
		" dropped=%" PRIu64 " drafted=%" PRIu64 " unknown=%" PRIu64 " unavailable=%" PRIu64 " waited=%" PRIu64
		" tap_streams=%" PRIu64 " tap_refused=%" PRIu64 " tap_frames=%" PRIu64 " tap_rows=%" PRIu64 "\n",
		lane->name, srv.connections, srv.requests, srv.bad_requests, srv.answered, srv.dropped,
		rep->drafted, rep->unknown, rep->unavailable, rep->waited,
		taps.streams, taps.refused, taps.frames, taps.rows);
	fflush(stdout);
}

static SparkStatus DraftdLanePortsOpen(DraftdLane *lane)
{
	if ( SparkDraftServerCreate(&lane->server_config, &lane->server) != SPARK_STATUS_OK ) {
		lane->server = 0;
		fprintf(stderr, "sparkpipe_draftd: lane %s: the draft server could not start on %s:%u\n",
			lane->name, lane->draft_host, lane->server_config.port);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( lane->has_taps && SparkTapStreamReaderCreate(&lane->tap_config, &lane->taps) != SPARK_STATUS_OK ) {
		lane->taps = 0;
		fprintf(stderr, "sparkpipe_draftd: lane %s: the tap reader could not start on %s:%u\n",
			lane->name, lane->tap_host, lane->tap_config.port);
		SparkDraftServerDestroy(lane->server);
		lane->server = 0;
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

static SparkStatus draftd_replay_slab_alloc(DraftdReplay *rep, uint32_t max_tokens)
{
	const uint32_t cap = max_tokens > DRAFTD_LANE_TOKEN_SLAB ? max_tokens : DRAFTD_LANE_TOKEN_SLAB;
	if ( cap > UINT32_MAX - 1u ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	rep->token_slab = (uint32_t *)calloc((size_t)cap + 1u, sizeof(*rep->token_slab));
	if ( !rep->token_slab ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	rep->slab_capacity = cap;
	return SPARK_STATUS_OK;
}

static void draftd_replay_slab_free(DraftdReplay *rep)
{
	free(rep->token_slab);
	rep->token_slab = 0;
	rep->slab_capacity = 0u;
	rep->count = 0u;
	rep->slab_used = 0u;
}

static void DraftdLanePortsClose(DraftdLane *lane)
{
	if ( lane->server && lane->waiting ) {
		DraftdMarkUnavail(lane);
		DraftdSendAnswer(lane);
	} else if ( lane->server && lane->answer_pending ) {
		DraftdSendAnswer(lane);
	}
	lane->waiting = 0u;
	lane->answer_pending = 0u;
	SparkDraftServerDestroy(lane->server);
	SparkTapStreamReaderDestroy(lane->taps);
	lane->server = 0;
	lane->taps = 0;
}

static void DraftdLaneClose(DraftdLane *lane)
{
	DraftdLanePortsClose(lane);
	draftd_replay_slab_free(&lane->replay);
	if ( lane->module_state ) lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	if ( lane->module_library ) dlclose(lane->module_library);
	lane->module_library = 0;
}

static SparkStatus DraftdEngineLoad(DraftdLane *lane, char *reply, size_t cap)
{
	SparkDrafterModuleGetInterface get_if = 0;
	if ( lane->module_library ) return SPARK_STATUS_OK;
	dlerror();
	void *lib = dlopen(lane->module_path, RTLD_NOW | RTLD_LOCAL);
	if ( !lib ) {
		const char *err = dlerror();
		snprintf(reply, cap, "REFUSED lane=%s cannot load drafter module %s: %s\n",
			lane->name, lane->module_path, err ? err : "unknown loader error");
		SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
	}
	*(void **)(&get_if) = dlsym(lib, SPARK_DRAFTER_MODULE_INTERFACE_SYMBOL);
	const SparkDrafterModuleInterface *mod = get_if ? get_if() : 0;
	int32_t bad = !mod || mod->abi_version != SPARK_DRAFTER_MODULE_ABI_VERSION || mod->descriptor_bytes < sizeof(*mod);
	if ( bad || !mod->open || !mod->ingest || !mod->propose ) bad = 1;
	if ( bad || !mod->close ) {
		snprintf(reply, cap, "REFUSED lane=%s drafter module %s speaks drafter ABI %u; sparkpipe_draftd speaks %u\n",
			lane->name, lane->module_path, mod ? mod->abi_version : 0u, SPARK_DRAFTER_MODULE_ABI_VERSION);
		dlclose(lib);
		SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
	}
	lane->module_library = lib;
	lane->module = mod;
	return SPARK_STATUS_OK;
}

static int32_t DraftdPackDigest(const char *pack_path, char digest[72])
{
	char path[DRAFTD_PATH_BYTES + 8u];
	snprintf(path, sizeof(path), "%s.sha256", pack_path);
	FILE *file = fopen(path, "r");
	if ( !file ) return 0;
	const int32_t scanned = fscanf(file, "%64s", digest);
	fclose(file);
	return scanned == 1 && strlen(digest) == 64u;
}

static void DraftdEngineActivate(DraftdLane *lane, char *reply, size_t cap)
{
	struct stat info;
	char digest[72];
	void *state = 0;
	SparkDrafterModuleBind *bnd = &lane->bind;
	if ( lane->active ) {
		snprintf(reply, cap, "OK lane=%s already active device_bytes=%" PRIu64 "\n", lane->name, bnd->device_bytes);
		return;
	}
	if ( DraftdEngineLoad(lane, reply, cap) != SPARK_STATUS_OK ) return;
	if ( stat(lane->pack_path, &info) || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
		!DraftdPackDigest(lane->pack_path, digest) ) {
		snprintf(reply, cap, "REFUSED lane=%s pack %s or its .sha256 sidecar is missing or unreadable\n",
			lane->name, lane->pack_path);
		return;
	}
	if ( DraftdLanePortsOpen(lane) != SPARK_STATUS_OK ) {
		snprintf(reply, cap, "REFUSED lane=%s cannot listen on draft port %u and tap port %u; "
			"another server holds one of them\n",
			lane->name, lane->server_config.port, lane->has_taps ? lane->tap_config.port : 0u);
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	SparkDrafterModuleLane desc = {
		.abi_version = SPARK_DRAFTER_MODULE_ABI_VERSION, .descriptor_bytes = sizeof(desc),
		.lane_name = lane->name, .pack_path = lane->pack_path, .model = lane->model, .revision = lane->revision,
		.pack_sha256 = digest, .weightd_socket = draftd_weightd_socket, .pack_bytes = (uint64_t)info.st_size,
		.context_bytes = lane->context_bytes, .timeout_ns = 900000000000ULL
	};
	*bnd = (SparkDrafterModuleBind){0};
	const SparkStatus st = lane->module->open(&desc, &state, bnd);
	bnd->text[sizeof(bnd->text) - 1u] = '\0';
	if ( st != SPARK_STATUS_OK || !state ) {
		DraftdLanePortsClose(lane);
		snprintf(reply, cap, "REFUSED lane=%s %s (%s)\n", lane->name,
			bnd->text[0] ? bnd->text : "the drafter module did not bind", SparkStatusToString(st));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	lane->module_state = state;
	lane->active = 1u;
	snprintf(reply, cap, "OK lane=%s device_bytes=%" PRIu64 " bind_s=%.3f first_hold=%u "
		"device_free=%" PRIu64 " device_total=%" PRIu64 " draft_port=%u tap_port=%u\n",
		lane->name, bnd->device_bytes, (double)bnd->bind_ns / 1e9, bnd->first_hold, bnd->device_free_bytes,
		bnd->device_total_bytes, SparkDraftServerPort(lane->server), SparkTapStreamReaderPort(lane->taps));
}

static void DraftdEngineDeactivate(DraftdLane *lane, char *reply, size_t cap)
{
	if ( !lane->active ) {
		snprintf(reply, cap, "OK lane=%s already inactive\n", lane->name);
		return;
	}
	const SparkStatus st = lane->module->close(lane->module_state);
	lane->module_state = 0;
	lane->active = 0u;
	DraftdReport(lane);
	DraftdLanePortsClose(lane);
	if ( st != SPARK_STATUS_OK ) {
		snprintf(reply, cap, "REFUSED lane=%s the drafter module did not release cleanly (%s); "
			"the lane is inactive and its ports are closed\n", lane->name, SparkStatusToString(st));
		fprintf(stderr, "sparkpipe_draftd: %s", reply);
		return;
	}
	snprintf(reply, cap, "OK lane=%s released device_bytes=%" PRIu64 " and closed its ports\n",
		lane->name, lane->bind.device_bytes);
	lane->bind = (SparkDrafterModuleBind){0};
}

static void DraftdControlStatus(const DraftdLane *lanes, uint32_t count, char *reply, size_t cap)
{
	size_t used = (size_t)snprintf(reply, cap, "OK lanes=%u\n", count);
	for ( uint32_t idx = 0u; idx < count && used < cap; ++idx ) {
		const DraftdLane *cur = &lanes[idx];
		used += (size_t)snprintf(reply + used, cap - used,
			"lane=%s drafter=%s active=%u device_bytes=%" PRIu64 " bind_s=%.3f unavailable=%" PRIu64 "\n",
			cur->name, cur->engine ? "engine" : "replay", cur->engine ? cur->active : 1u,
			cur->bind.device_bytes, (double)cur->bind.bind_ns / 1e9, cur->replay.unavailable);
	}
}

static void DraftdControlCommand(DraftdLane *lanes, uint32_t count, char *line, char *reply, size_t cap)
{
	const char *cmd = strtok(line, " \t\r\n"), *name = strtok(0, " \t\r\n");
	if ( cmd && !strcmp(cmd, "status") ) {
		DraftdControlStatus(lanes, count, reply, cap);
		return;
	}
	if ( !cmd || (strcmp(cmd, "activate") && strcmp(cmd, "deactivate")) ) {
		snprintf(reply, cap, "REFUSED commands are status, activate LANE and deactivate LANE\n");
		return;
	}
	DraftdLane *lane = 0;
	for ( uint32_t idx = 0u; name && idx < count; ++idx )
		if ( !strcmp(lanes[idx].name, name) ) lane = &lanes[idx];
	if ( !lane || !lane->engine ) {
		snprintf(reply, cap, "REFUSED lane=%s is not an engine lane of this sparkpipe_draftd\n", name ? name : "");
		return;
	}
	if ( !strcmp(cmd, "activate") ) DraftdEngineActivate(lane, reply, cap);
	else DraftdEngineDeactivate(lane, reply, cap);
	printf("DRAFTD-CONTROL %s", reply);
	fflush(stdout);
}

static int32_t DraftdControlListen(const char *path)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	struct stat info;
	if ( strlen(path) >= sizeof(addr.sun_path) ) {
		fprintf(stderr, "sparkpipe_draftd: control_socket %s is longer than a socket path\n", path);
		return -1;
	}
	memcpy(addr.sun_path, path, strlen(path) + 1u);
	if ( !lstat(path, &info) ) {
		if ( !S_ISSOCK(info.st_mode) || info.st_uid != geteuid() ) {
			fprintf(stderr, "sparkpipe_draftd: refusing to replace control socket %s not owned by uid %u\n",
				path, (uint32_t)geteuid());
			return -1;
		}
		unlink(path);
	}
	const int32_t sfd = socket(AF_UNIX, SOCK_STREAM, 0);
	int32_t bad = sfd < 0 || fcntl(sfd, F_SETFD, FD_CLOEXEC) || bind(sfd, (struct sockaddr *)&addr, sizeof(addr));
	if ( bad || chmod(path, 0600) || listen(sfd, 64) || fcntl(sfd, F_SETFL, fcntl(sfd, F_GETFL) | O_NONBLOCK) ) {
		fprintf(stderr, "sparkpipe_draftd: the control socket %s does not listen: %s\n", path, strerror(errno));
		if ( sfd >= 0 ) close(sfd);
		return -1;
	}
	return sfd;
}

static void DraftdControlTimeouts(int32_t sfd, int32_t seconds)
{
	struct timeval tv = {.tv_sec = seconds, .tv_usec = 0};
	setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	setsockopt(sfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static size_t DraftdControlRead(int32_t sfd, char *buf, size_t cap, int32_t stop_nl)
{
	size_t used = 0u;
	while ( used + 1u < cap ) {
		const ssize_t got = read(sfd, buf + used, cap - 1u - used);
		if ( got < 0 && errno == EINTR ) continue;
		if ( got <= 0 ) break;
		used += (size_t)got;
		if ( stop_nl && memchr(buf, '\n', used) ) break;
	}
	buf[used] = '\0';
	return used;
}

static int32_t DraftdControlSendAll(int32_t sfd, const char *data, size_t len)
{
	for ( size_t sent = 0u; sent < len; ) {
		const ssize_t got = send(sfd, data + sent, len - sent, MSG_NOSIGNAL);
		if ( got < 0 && errno == EINTR ) continue;
		if ( got <= 0 ) return 0;
		sent += (size_t)got;
	}
	return 1;
}

static void DraftdControlServe(int32_t lfd, DraftdLane *lanes, uint32_t count)
{
	char line[256], reply[8192];
	const int32_t cfd = accept(lfd, 0, 0);
	if ( cfd < 0 ) return;
	fcntl(cfd, F_SETFL, fcntl(cfd, F_GETFL) & ~O_NONBLOCK);
	DraftdControlTimeouts(cfd, 5);
	DraftdControlRead(cfd, line, sizeof(line), 1);
	DraftdControlCommand(lanes, count, line, reply, sizeof(reply));
	DraftdControlSendAll(cfd, reply, strlen(reply));
	close(cfd);
}

static int32_t DraftdControlClient(const char *path, const char *cmd, const char *lane)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	char req[256], reply[8192];
	const int32_t rlen = snprintf(req, sizeof(req), "%s%s%s\n", cmd, lane ? " " : "", lane ? lane : "");
	if ( strlen(path) >= sizeof(addr.sun_path) || rlen < 0 || (size_t)rlen >= sizeof(req) ) {
		fprintf(stderr, "sparkpipe_draftd: the control socket path or the command is too long\n");
		return 2;
	}
	memcpy(addr.sun_path, path, strlen(path) + 1u);
	const int32_t sfd = socket(AF_UNIX, SOCK_STREAM, 0);
	if ( sfd < 0 || fcntl(sfd, F_SETFD, FD_CLOEXEC) ||
		connect(sfd, (const struct sockaddr *)&addr, sizeof(addr)) ) {
		fprintf(stderr, "sparkpipe_draftd: no sparkpipe_draftd answers on %s: %s\n", path, strerror(errno));
		if ( sfd >= 0 ) close(sfd);
		return 1;
	}
	DraftdControlTimeouts(sfd, 900);
	if ( !DraftdControlSendAll(sfd, req, strlen(req)) ) {
		fprintf(stderr, "sparkpipe_draftd: the control request did not send: %s\n", strerror(errno));
		close(sfd);
		return 1;
	}
	const size_t used = DraftdControlRead(sfd, reply, sizeof(reply), 0);
	close(sfd);
	fputs(reply, stdout);
	if ( !used ) {
		fprintf(stderr, "sparkpipe_draftd: no control reply from %s within 900 s\n", path);
		return 1;
	}
	return !strncmp(reply, "OK", sizeof("OK") - 1u) ? 0 : 1;
}

#endif
