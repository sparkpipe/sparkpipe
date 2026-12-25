#include "model_api_comp_helpers.h"

static int32_t api_parse_identity(const char *text, SparkModelServingCacheIdentity *identity)
{
	uint32_t index;
	if (text == 0 || strlen(text) != 2u * sizeof(identity->sha256))
		return 0;
	for (index = 0u; index < sizeof(identity->sha256); index++) {
		uint32_t byte = 0u;
		if (strspn(text + 2u * index, "0123456789abcdefABCDEF") < 2u ||
			sscanf(text + 2u * index, "%2" SCNx32, &byte) != 1)
			return 0;
		identity->sha256[index] = (uint8_t)byte;
	}
	return 1;
}

typedef struct ApiCacheReq {
	uint32_t *tokens;
	uint32_t token_count;
	uint32_t by_identity;
	SparkModelServingCacheIdentity identity;
} ApiCacheReq;

static void api_cache_req_free(ApiCacheReq *cr)
{
	free(cr->tokens);
	cr->tokens = 0;
}

static int32_t api_parse_cache_req_alloc(
	int32_t fd, char *body, uint32_t body_len, ApiCacheReq *cr)
{
	SparkJsonDocument doc;
	char *id_text = 0;
	int32_t root;
	int32_t m;
	memset(&doc, 0, sizeof(doc));
	memset(cr, 0, sizeof(*cr));
	if (SparkJsonParseText(body, body_len, &doc) != SPARK_STATUS_OK) {
		send_response(fd, 400, "{\"error\":\"invalid json\"}");
		return 0;
	}
	root = SparkJsonGetRootToken(&doc);
	if (root >= 0)
		cr->token_count = parse_token_array(&doc, root, "prompt_token_ids", &cr->tokens);
	m = root >= 0 ? SparkJsonFindObjectMember(&doc, root, "identity") : -1;
	if (m >= 0 && cr->tokens == 0 && SparkJsonTokenIsType(&doc, m, SPARK_JSON_TOKEN_STRING) &&
		SparkJsonCopyString(&doc, m, &id_text) == SPARK_STATUS_OK) {
		int32_t tc_m = SparkJsonFindObjectMember(&doc, root, "token_count");
		if (api_parse_identity(id_text, &cr->identity) != 0 &&
			SparkJsonGetUInt32(&doc, tc_m, &cr->token_count) == SPARK_STATUS_OK &&
			cr->token_count != 0u)
			cr->by_identity = 1u;
	}
	free(id_text);
	SparkJsonDocumentDestroy(&doc);
	if ((cr->tokens == 0) == (cr->by_identity == 0u)) {
		api_cache_req_free(cr);
		send_response(fd, 400,
			"{\"error\":{\"message\":\"send prompt_token_ids, or identity (64 hex digits) "
			"with token_count\",\"type\":\"invalid_request_error\","
			"\"code\":\"invalid_request\"}}");
		return 0;
	}
	return 1;
}

static uint32_t api_run_cache_probe(const ApiCacheReq *cr, SparkModelBatchCacheState *state)
{
	uint32_t st;
	while (Probe.stage != API_PROBE_DONE && S.running != 0 &&
		api_now_ms() < Probe.deadline_ms + API_CACHE_STATE_GRACE_MS) {
		struct timespec until;
		clock_gettime(CLOCK_REALTIME, &until);
		until.tv_nsec += (int32_t)API_CACHE_STATE_SLICE_MS * 1000000;
		if (until.tv_nsec >= 1000000000) {
			until.tv_sec += 1;
			until.tv_nsec -= 1000000000;
		}
		(void)pthread_cond_timedwait(&Probe.cond, &Probe.mutex, &until);
		if (Probe.stage != API_PROBE_DONE)
			api_wake_worker();
	}
	(void)cr;
	*state = Probe.state;
	if (Probe.stage == API_PROBE_DONE)
		st = Probe.status;
	else if (Probe.stage == API_PROBE_WAITING)
		st = (uint32_t)SPARK_STATUS_PENDING;
	else
		st = (uint32_t)SPARK_STATUS_IO_ERROR;
	Probe.tokens = 0;
	Probe.stage = Probe.stage == API_PROBE_WAITING ? API_PROBE_ABANDONED : API_PROBE_IDLE;
	return st;
}

static void handle_cache_state(int32_t fd, char *body, uint32_t body_len)
{
	ApiCacheReq cr;
	SparkModelBatchCacheState state;
	char response[768];
	char hex[2u * sizeof(state.identity.sha256) + 1u];
	uint32_t status;
	uint32_t i;
	if (!api_parse_cache_req_alloc(fd, body, body_len, &cr))
		return;
	pthread_mutex_lock(&Probe.mutex);
	if (Probe.stage != API_PROBE_IDLE) {
		pthread_mutex_unlock(&Probe.mutex);
		api_cache_req_free(&cr);
		send_response(fd, 429,
			"{\"error\":{\"message\":\"another cache state request is running; try again\","
			"\"type\":\"rate_limit_error\",\"code\":\"busy\"}}");
		return;
	}
	Probe.tokens = cr.tokens;
	Probe.token_count = cr.token_count;
	Probe.by_identity = cr.by_identity;
	Probe.identity = cr.identity;
	Probe.deadline_ms = api_now_ms() + API_CACHE_STATE_WAIT_MS;
	Probe.stage = API_PROBE_ASKED;
	pthread_mutex_unlock(&Probe.mutex);
	api_wake_worker();
	pthread_mutex_lock(&Probe.mutex);
	status = api_run_cache_probe(&cr, &state);
	pthread_mutex_unlock(&Probe.mutex);
	api_wake_worker();
	api_cache_req_free(&cr);
	if (status != (uint32_t)SPARK_STATUS_OK && status != (uint32_t)SPARK_STATUS_PENDING) {
		(void)snprintf(response, sizeof(response),
			"{\"error\":{\"message\":\"the cache state could not be read: %s\","
			"\"type\":\"server_error\",\"code\":\"cache_state_unavailable\"}}",
			SparkStatusToString((SparkStatus)status));
		send_response(fd, status == (uint32_t)SPARK_STATUS_BUSY ? 429 : 503, response);
		return;
	}
	for (i = 0u; i < sizeof(state.identity.sha256); i++)
		(void)snprintf(hex + 2u * i, 3u, "%02x", state.identity.sha256[i]);
	(void)snprintf(response, sizeof(response),
		"{\"object\":\"cache.state\",\"complete\":%s,\"prompt_tokens\":%u,"
		"\"matched_tokens\":%u,\"resume_tokens\":%u,\"probed_tokens\":%u,"
		"\"identity\":\"%s\",\"ranks\":%u,\"ranks_reported\":%u,\"ranks_failed\":%u,"
		"\"held_tokens\":%u,\"resident_tokens\":%u,\"saved_tokens\":%u,"
		"\"state_tokens\":%u,\"read_tokens\":%u,\"block_tokens\":%u,"
		"\"checkpoint_tokens\":%u,\"boot\":\"%s\",\"artifact\":\"%.16s\"}",
		status == (uint32_t)SPARK_STATUS_OK ? "true" : "false",
		state.prompt_token_count, state.matched_token_count, state.resume_token_count,
		state.probed_token_count, state.probed_token_count != 0u ? hex : "",
		state.rank_count, state.reported_rank_count, state.failed_rank_count,
		state.held_token_count, state.resident_token_count, state.saved_token_count,
		state.state_token_count, state.read_token_count,
		state.cache_block_token_count, state.cache_checkpoint_token_count,
		ApiBootId, api_artifact());
	send_response(fd, 200, response);
}

static void api_init_binary_sha256(const char *argv0)
{
	if (SparkSha256File("/proc/self/exe", ApiBinarySha256) == SPARK_STATUS_OK)
		return;
	if (argv0 == 0 || argv0[0] == '\0' ||
		SparkSha256File(argv0, ApiBinarySha256) != SPARK_STATUS_OK)
		ApiBinarySha256[0] = '\0';
}

static const char *api_env_or(const char *a, const char *b, const char *fallback)
{
	const char *v = a != 0 ? getenv(a) : 0;
	if (v != 0 && v[0] != '\0')
		return v;
	v = b != 0 ? getenv(b) : 0;
	return (v != 0 && v[0] != '\0') ? v : fallback;
}

static const char *api_escape_value(char *dst, size_t cap, const char *src)
{
	size_t len = 0u;
	if (src == 0 || !SparkJsonAppendEscaped(dst, cap, &len, src, strlen(src)))
		dst[0] = '\0';
	return dst;
}

static uint32_t api_health_json(char *b, size_t cap)
{
	char commit_esc[96];
	char sha_esc[96];
	char backend_esc[96];
	char provider_esc[96];
	uint32_t ranks = __atomic_load_n(&S.health_rank_count, __ATOMIC_ACQUIRE);
	uint32_t write_alert = __atomic_load_n(&S.health_write_alert_rank, __ATOMIC_ACQUIRE);
	uint32_t connected = __atomic_load_n(&S.health_connected_rank_count, __ATOMIC_ACQUIRE);
	uint32_t missing = __atomic_load_n(&S.health_missing_rank, __ATOMIC_ACQUIRE);
	uint32_t failed = __atomic_load_n(&S.health_failed_status, __ATOMIC_ACQUIRE);
	uint32_t eager = __atomic_load_n(&S.health_degraded_rank, __ATOMIC_ACQUIRE);
	uint32_t bad_fail = (failed != 0u && failed != (uint32_t)SPARK_STATUS_IO_ERROR) ? 1u : 0u;
	uint32_t degraded = (connected < ranks || eager != UINT32_MAX || bad_fail != 0u) ? 1u : 0u;
	const char *sha = ApiBinarySha256[0] != '\0' ? ApiBinarySha256 : api_artifact();
	const char *backend = api_env_or(
		"SPARKPIPE_DEVICE_BACKEND", "SPARKPIPE_DEVICE", SPARK_BUILD_BACKEND);
	const char *provider = api_env_or(
		"SPARKPIPE_KERNEL_PROVIDER", 0, SPARK_BUILD_KERNEL_PROVIDER);
	uint64_t idle = api_now_ms() - __atomic_load_n(&S.last_activity_ms, __ATOMIC_ACQUIRE);
	(void)snprintf(b, cap,
		"{\"status\":\"%s\",\"served\":%" PRIu64 ",\"tokenizer\":%s,\"ranks\":%u,"
		"\"connected_ranks\":%u,\"missing_rank\":%" PRId32 ",\"degraded_rank\":%" PRId32 ","
		"\"degraded_path\":\"%s\",\"engine_status\":\"%s\",\"live_requests\":%u,"
		"\"idle_ms\":%" PRIu64 ",\"kv_write_alert_rank\":%" PRId32 ","
		"\"kv_capacity_tokens\":%" PRIu64 ",\"kv_capacity_max_tokens\":%" PRIu64 ","
		"\"commit\":\"%s\",\"binary_sha256\":\"%s\",\"backend\":\"%s\","
		"\"kernel_provider\":\"%s\"}",
		degraded != 0u ? "degraded" : "ok",
		__atomic_load_n(&S.served, __ATOMIC_ACQUIRE),
		HaveSidecar ? "true" : "false", ranks, connected,
		missing != UINT32_MAX ? (int32_t)missing : -1,
		eager != UINT32_MAX ? (int32_t)eager : -1,
		eager != UINT32_MAX ? "eager" : "none",
		SparkStatusToString((SparkStatus)failed),
		__atomic_load_n(&S.health_live_requests, __ATOMIC_ACQUIRE), idle,
		write_alert != UINT32_MAX ? (int32_t)write_alert : -1,
		__atomic_load_n(&S.health_kv_capacity_tokens, __ATOMIC_ACQUIRE),
		__atomic_load_n(&S.health_kv_capacity_max_tokens, __ATOMIC_ACQUIRE),
		api_escape_value(commit_esc, sizeof(commit_esc), SPARK_BUILD_COMMIT),
		api_escape_value(sha_esc, sizeof(sha_esc), sha),
		api_escape_value(backend_esc, sizeof(backend_esc), backend),
		api_escape_value(provider_esc, sizeof(provider_esc), provider));
	return degraded;
}

static void api_send_models_reply(int32_t fd)
{
	const SparkModelServingAdapterDescriptor *ad =
		api_engines_ready() ? api_adapter_desc() : 0;
	char b[1024];
	char id[512];
	size_t id_len = 0u;
	if (ad == 0 || ad->model_id == 0 ||
		!SparkJsonAppendEscaped(id, sizeof(id), &id_len, ad->model_id, strlen(ad->model_id))) {
		api_bringup_json(b, sizeof(b));
		send_response(fd, 503, b);
		return;
	}
	(void)snprintf(b, sizeof(b),
		"{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
		"\"owned_by\":\"sparkpipe\",\"max_model_len\":%u,\"served\":%" PRIu64 "}]}",
		id, __atomic_load_n(&S.context_limit, __ATOMIC_ACQUIRE),
		__atomic_load_n(&S.served, __ATOMIC_ACQUIRE));
	send_response(fd, 200, b);
}

static int32_t api_is_engine_post(const char *path)
{
	if (strcmp(path, "/v1/completions") == 0 || strcmp(path, "/v1/chat/completions") == 0)
		return 1;
	return strcmp(path, "/v1/cache/state") == 0 ? 1 : 0;
}

static int32_t api_dispatch_get(int32_t fd, const char *path)
{
	if (strcmp(path, "/health/live") == 0) {
		send_response(fd, 200, api_engines_ready()
			? "{\"status\":\"live\",\"ready\":true}"
			: "{\"status\":\"live\",\"ready\":false}");
		return 1;
	}
	if (strcmp(path, "/health") == 0) {
		char b[1024];
		if (api_engines_ready() == 0) {
			api_bringup_json(b, 256u);
			send_response(fd, 503, b);
		} else {
			uint32_t deg = api_health_json(b, sizeof(b));
			send_response(fd, deg != 0u ? 503 : 200, b);
		}
		return 1;
	}
	if (strcmp(path, "/v1/models") == 0) {
		api_send_models_reply(fd);
		return 1;
	}
	return 0;
}

static void api_dispatch_http(int32_t fd, const ApiHttpReq *req)
{
	if (strcmp(req->method, "GET") == 0 && api_dispatch_get(fd, req->path))
		return;
	if (strcmp(req->method, "POST") == 0 && api_is_engine_post(req->path)) {
		if (api_engines_ready() == 0) {
			char b[256];
			api_bringup_json(b, sizeof(b));
			send_response(fd, 503, b);
			return;
		}
		if (strcmp(req->path, "/v1/cache/state") == 0)
			handle_cache_state(fd, req->body, req->body_len);
		else
			handle_completion(fd, req->body, req->body_len,
				strcmp(req->path, "/v1/chat/completions") == 0);
		return;
	}
	send_response(fd, 404, "{\"error\":\"not found\"}");
}

static void *api_connection(void *arg)
{
	int32_t fd = (int32_t)(intptr_t)arg;
	int32_t on = 1;
	struct timeval io_timeout = {API_IO_TIMEOUT_SECONDS, 0};
	ApiHttpReq req;
	(void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));
	api_quickack(fd);
	if (!api_read_http_req(fd, &req)) {
		send_response(fd, 400, "{\"error\":\"bad request\"}");
	} else {
		api_dispatch_http(fd, &req);
		api_http_buf_free(&req);
	}
	close(fd);
	(void)__atomic_sub_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL);
	return 0;
}

static SparkModelBatchEngineConfiguration ApiEngineConfiguration;
static pthread_t ApiWorker;

static void api_seed_submission_ids(void)
{
	char seq_path[1024];
	uint64_t session = SparkModelBatchEngineSessionFingerprint(S.engine);
	uint64_t saved_session = 0u;
	uint64_t saved_id = 0u;
	uint64_t seeded = 1000000u;
	uint64_t peeked;
	const char *note = "rebased — new engine session";
	FILE *seq_in;
	FILE *seq_out;
	(void)snprintf(seq_path, sizeof(seq_path), "%s/api_submission.seq", S.runtime_root);
	seq_in = fopen(seq_path, "r");
	if (seq_in != 0) {
		uint64_t fs = 0u;
		uint64_t fi = 0u;
		if (fscanf(seq_in, "%" SCNu64 " %" SCNu64, &fs, &fi) == 2 ||
			fscanf(seq_in, "%" SCNu64, &fi) == 1) {
			saved_session = fs;
			saved_id = fi;
		}
		(void)fclose(seq_in);
	}
	if (saved_session == session && saved_id >= 1000000u &&
		saved_id < SparkTpChainIdCapacity(4u, 6946816u) - 10001u)
		seeded = saved_id + 10001u;
	SparkModelBatchEngineSeedSubmissionId(S.engine, seeded);
	peeked = SparkModelBatchEnginePeekSubmissionId(S.engine);
	seq_out = fopen(seq_path, "w");
	if (seq_out != 0) {
		(void)fprintf(seq_out, "%" PRIu64 " %" PRIu64 "\n", session, peeked);
		(void)fclose(seq_out);
	}
	if (peeked != seeded)
		note = "above the highest submission the ranks have accepted";
	else if (seeded != 1000000u)
		note = "continued within engine session, crash window skipped";
	api_logf("submission_id_seeded next=%" PRIu64 " session=%" PRIu64 " (%s)",
		peeked, session, note);
}

static uint32_t api_connect_engine_loop(void)
{
	uint32_t attempt = 0u;
	uint32_t pause_ms = 10u;
	uint64_t last_log_ms = 0u;
	for (;;) {
		SparkStatus st;
		uint64_t elapsed_ms;
		struct timespec nap;
		attempt++;
		S.bringup_attempts = attempt;
		S.bringup_phase = "connecting";
		st = SparkModelBatchEngineConnect(&ApiEngineConfiguration, &S.engine);
		if (st == SPARK_STATUS_OK)
			return attempt;
		S.bringup_status = (uint32_t)st;
		elapsed_ms = api_now_ms() - S.bringup_started_ms;
		if (attempt <= 3u || elapsed_ms >= last_log_ms + 5000u) {
			last_log_ms = elapsed_ms;
			api_logf("engine_connect_failed attempt=%u status=%s elapsed_ms=%" PRIu64
				"; retrying in %ums", attempt, SparkStatusToString(st), elapsed_ms, pause_ms);
		}
		nap.tv_sec = (time_t)(pause_ms / 1000u);
		nap.tv_nsec = (int32_t)(pause_ms % 1000u) * 1000000;
		(void)nanosleep(&nap, 0);
		if (pause_ms < 25u) {
			pause_ms *= 2u;
			if (pause_ms > 25u)
				pause_ms = 25u;
		}
	}
}

static void *api_bringup(void *argument)
{
	uint32_t attempt;
	uint32_t waited = 0u;
	(void)argument;
	attempt = api_connect_engine_loop();
	S.bringup_phase = "waiting_ranks";
	while (SparkModelBatchEngineAllRanksReady(S.engine) == 0u) {
		struct timespec nap = {0, 5000000};
		if ((waited % 1000u) == 0u)
			api_logf("engine_ranks_waiting elapsed_ms=%" PRIu64
				": not every rank is connected and helloed on one generation yet",
				api_now_ms() - S.bringup_started_ms);
		waited++;
		(void)nanosleep(&nap, 0);
	}
	api_logf("engine_connected attempts=%u elapsed_ms=%" PRIu64 " all_ranks_ready=1",
		attempt, api_now_ms() - S.bringup_started_ms);
	api_seed_submission_ids();
	S.running = 1;
	S.health_missing_rank = UINT32_MAX;
	S.health_degraded_rank = UINT32_MAX;
	S.health_write_alert_rank = UINT32_MAX;
	if (pthread_create(&ApiWorker, 0, api_worker, 0) != 0) {
		api_logf("api_exit reason=worker_create_failed");
		_exit(1);
	}
	S.bringup_phase = "ready";
	__atomic_store_n(&S.ready, 1, __ATOMIC_RELEASE);
	api_logf("model_api ready boot_pid=%" PRId32
		" sessions=queued-on-engine (single session, worker-driven)", (int32_t)getpid());
	return 0;
}

static int32_t api_failf(const char *format, ...)
{
	va_list args;
	va_start(args, format);
	vfprintf(stderr, format, args);
	va_end(args);
	return 1;
}

static uint32_t api_parse_concurrent_prefill_rows(uint32_t max_rows)
{
	const char *conc_env = getenv("SPARKPIPE_CONCURRENT_PREFILL_ROWS");
	char *conc_end = 0;
	uint64_t conc_raw;
	if (conc_env == 0 || conc_env[0] == '\0')
		return 0u;
	conc_raw = (uint64_t)strtoull(conc_env, &conc_end, 10);
	if (conc_end == conc_env || *conc_end != '\0') {
		fprintf(stderr, "model_api: invalid SPARKPIPE_CONCURRENT_PREFILL_ROWS=%s\n", conc_env);
		exit(1);
	}
	return (conc_raw == 0u || conc_raw >= (uint64_t)max_rows) ? max_rows : (uint32_t)conc_raw;
}

#include "model_api_cli_helpers.h"

int main(int argc, char **argv)
{
	static const char *peer_indexes[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX];
	ApiCliArgs a;
	SparkModelResidentDeployment dep;
	SparkModelBatchEngineConfiguration cfg;
	pthread_t bringup;
	int32_t srv;
	if (api_parse_cli_args(&a, (int32_t)argc, argv) != 0)
		return 1;
	if (api_load_quant_arm(a.quant_arm_path) != 0)
		return 1;
	api_init_boot((int32_t)argc, argv);
	if (api_resolve_roots(&a, peer_indexes) != 0)
		return 1;
	S.runtime_root = a.root;
	S.seq_saved_ms = 0u;
	SparkModelResidentDeploymentReset(&dep);
	if (SparkModelResidentDeploymentLoad(a.dep_path, &dep) != SPARK_STATUS_OK)
		return api_failf("model_api: deployment load failed\n");
	api_init_engine_cfg(&cfg, &dep, &a, peer_indexes);
	if (dep.eos_token_count == 0u ||
		dep.eos_token_count > SPARK_MODEL_BATCH_ENGINE_MAX_STOP_TOKEN_COUNT)
		return api_failf("model_api: required model EOS metadata missing or invalid\n");
	if (api_load_sidecar(&dep, a.root) != 0 || api_init_chat_template(&dep) != 0)
		return 1;
	signal(SIGPIPE, SIG_IGN);
	fprintf(stderr, "model_api: open files limit %" PRIu64 "\n", api_raise_open_files());
	signal(SIGALRM, api_stop_bound_signal);
	signal(SIGTERM, api_term_signal);
	signal(SIGINT, api_term_signal);
	pthread_mutex_init(&S.queue_mutex, 0);
	if (api_init_wake_pipe() != 0)
		return 1;
	srv = api_open_listener(a.port_s);
	if (srv < 0)
		return 1;
	api_logf("model_api listening port=%s boot_pid=%" PRId32, a.port_s, (int32_t)getpid());
	ApiEngineConfiguration = cfg;
	S.bringup_started_ms = api_now_ms();
	if (pthread_create(&bringup, 0, api_bringup, 0) != 0) {
		api_logf("engine bringup thread create failed");
		return 1;
	}
	api_serve_loop(srv);
	S.running = 0;
	(void)SparkModelBatchEngineDestroy(S.engine);
	return 0;
}
