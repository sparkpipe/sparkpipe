#ifndef MODEL_API_CLI_HELPERS_H
#define MODEL_API_CLI_HELPERS_H
#include <inttypes.h>
#include <stdint.h>
typedef struct {
	const char *dep_path;
	const char *root;
	const char *port_s;
	const char *quant_arm_path;
	const char *peer_roots[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX];
	uint32_t peer_count;
} ApiCliArgs;
static int32_t api_cli_interval(const char *s)
{
	char *end = 0;
	uint64_t v = strtoull(s, &end, 10);
	if (!end || *end != '\0' || v > API_MAX_PROMPT_TOKENS)
		return api_failf("model_api: invalid --prefix-checkpoint-interval\n");
	S.prefix_checkpoint_interval = v;
	return 1;
}
static int32_t api_parse_flag(ApiCliArgs *a, const char *flag, const char *val)
{
	if (!strcmp(flag, "--deployment")) {
		a->dep_path = val;
		return 1;
	}
	if (!strcmp(flag, "--runtime-root")) {
		a->root = val;
		return 1;
	}
	if (!strcmp(flag, "--peer-runtime-root")) {
		if (a->peer_count == SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX) {
			api_failf("model_api: more than %u --peer-runtime-root values\n",
				SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX);
			return -1;
		}
		a->peer_roots[a->peer_count++] = val;
		return 1;
	}
	if (!strcmp(flag, "--port")) {
		a->port_s = val;
		return 1;
	}
	if (!strcmp(flag, "--quant-arm")) {
		a->quant_arm_path = val;
		return 1;
	}
	if (!strcmp(flag, "--prefix-checkpoint-interval"))
		return api_cli_interval(val) == 1 ? 1 : -1;
	return 0;
}
static int32_t api_parse_cli_args(ApiCliArgs *a, int32_t argc, char **argv)
{
	a->dep_path = 0;
	a->root = 0;
	a->port_s = "8080";
	a->quant_arm_path = 0;
	a->peer_count = 0u;
	for (int32_t i = 1; i + 1 < argc; i++) {
		int32_t rc = api_parse_flag(a, argv[i], argv[i + 1]);
		if (rc < 0) return 1;
		if (rc > 0) i++;
	}
	if (!a->dep_path || !a->root)
		return api_failf("usage: %s --deployment PATH --runtime-root PATH\n", argv[0]);
	return 0;
}
static int32_t api_load_quant_arm(const char *path)
{
	char err[512];
	if (!path) return 0;
	if (SparkQuantArmLoadFile(path, &QuantArm, err, sizeof(err)) != SPARK_STATUS_OK)
		return api_failf("model_api: --quant-arm %s REFUSED: %s\n", path, err);
	HaveQuantArm = 1;
	return 0;
}
static int32_t api_resolve_roots(ApiCliArgs *a, const char **peer_indexes)
{
	static char resolved_root[4096], index_path[4200];
	static char peer_store[SPARK_MODEL_BATCH_ENGINE_PEER_INDEX_MAX][4200];
	if (realpath(a->root, resolved_root) == 0)
		return api_failf("model_api: --runtime-root %s cannot be resolved errno=%d\n", a->root, errno);
	a->root = resolved_root;
	snprintf(index_path, sizeof index_path, "%s/prefix_index.spi", resolved_root);
	S.prefix_index_path = index_path;
	for (uint32_t p = 0u; p < a->peer_count; p++) {
		char rp[4096];
		if (realpath(a->peer_roots[p], rp) == 0)
			return api_failf("model_api: --peer-runtime-root %s cannot be resolved errno=%d\n",
				a->peer_roots[p], errno);
		snprintf(peer_store[p], sizeof(peer_store[p]), "%s/prefix_index.spi", rp);
		peer_indexes[p] = peer_store[p];
	}
	api_logf("api_start pid=%" PRId32 " deployment=%s runtime_root=%s",
		getpid(), a->dep_path, a->root);
	return 0;
}
static void api_init_engine_cfg(
	SparkModelBatchEngineConfiguration *cfg,
	SparkModelResidentDeployment *dep,
	const ApiCliArgs *a,
	const char **peer_indexes)
{
	uint32_t max_sh = dep->max_shared_input_row_count;
	uint64_t bud = dep->request_inflight_budget_ms * UINT64_C(1000000);
	memset(cfg, 0, sizeof(*cfg));
	cfg->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	cfg->descriptor_bytes = sizeof(*cfg);
	cfg->deployment = dep;
	cfg->runtime_root = a->root;
	cfg->prefix_index_path = S.prefix_index_path;
	cfg->peer_prefix_index_paths = a->peer_count ? peer_indexes : 0;
	cfg->peer_prefix_index_count = a->peer_count;
	cfg->request_capacity = 128;
	cfg->max_context_tokens = api_context_limit(dep);
	S.context_limit = cfg->max_context_tokens;
	api_logf("api_context_limit max_context_tokens=%u deployment_max_sequence_positions=%u",
		cfg->max_context_tokens, dep->max_sequence_positions);
	cfg->max_prefill_rows_per_submission = dep->runtime_limits.max_input_row_count;
	cfg->max_concurrent_prefill_rows = api_parse_concurrent_prefill_rows(cfg->max_prefill_rows_per_submission);
	ApiOutputVocabulary = dep->runtime_limits.output_vocabulary;
	if (!max_sh) max_sh = dep->runtime_limits.max_input_row_count;
	api_logf("api_prefill_rows max=%u concurrent=%u dep=%u shared=%u",
		cfg->max_prefill_rows_per_submission, cfg->max_concurrent_prefill_rows,
		dep->runtime_limits.max_input_row_count, max_sh);
	cfg->connect_timeout_ms = 30000;
	cfg->maximum_messages_per_rank_per_progress = 8;
	cfg->inflight_budget_ns = dep->request_inflight_budget_ms
		? bud : SPARK_MODEL_BATCH_ENGINE_DEFAULT_INFLIGHT_BUDGET_NS;
	cfg->event_function = api_event;
	cfg->event_context = 0;
}
static int32_t api_load_sidecar(const SparkModelResidentDeployment *dep, const char *root)
{
	char asset_path[SPARK_MODEL_RESIDENT_DEPLOYMENT_PATH_BYTES], actual_sha256[SPARK_SHA256_HEX_BYTES];
	SparkTokenizerSidecarConfiguration sc;
	uint32_t mismatch = 0u;
	uint64_t vocab;
	if (!dep->tokenizer_asset_path) {
		fprintf(stderr, "model_api: no tokenizer in deployment; text prompts will be rejected\n");
		return 0;
	}
	if (SparkResolveRuntimePath(root, dep->tokenizer_asset_path, asset_path,
		sizeof(asset_path)) != SPARK_STATUS_OK)
		return api_failf("model_api: invalid tokenizer asset path %s\n", dep->tokenizer_asset_path);
	memset(&sc, 0, sizeof(sc));
	sc.abi_version = SPARK_TOKENIZER_SIDECAR_ABI_VERSION;
	sc.descriptor_bytes = SPARK_TOKENIZER_SIDECAR_CONFIGURATION_DESCRIPTOR_BYTES;
	sc.asset_path = asset_path;
	sc.format = SPARK_TOKENIZER_SIDECAR_FORMAT_AUTO;
	if (SparkTokenizerSidecarLoad(&Sidecar, &sc) != SPARK_STATUS_OK)
		return api_failf("model_api: tokenizer sidecar load FAILED for %s\n", asset_path);
	vocab = Sidecar.tokenizer.maximum_token_id + 1u;
	if (vocab != dep->tokenizer_vocabulary_size) mismatch |= 1u;
	if (SparkSha256File(asset_path, actual_sha256) != SPARK_STATUS_OK ||
		strcmp(actual_sha256, dep->tokenizer_asset_sha256) != 0)
		mismatch |= 2u;
	if (mismatch)
		return api_failf("model_api: tokenizer %s mismatch (%u) vocab=%u actual=%" PRIu64 "\n",
			asset_path, mismatch, dep->tokenizer_vocabulary_size, vocab);
	HaveSidecar = 1;
	TextPromptPrefixCount = dep->tokenizer_text_prompt_prefix_count;
	memcpy(TextPromptPrefix, dep->tokenizer_text_prompt_prefix_ids,
		TextPromptPrefixCount * sizeof(uint32_t));
	fprintf(stderr, "model_api: tokenizer sidecar ready format=%u vocab=%" PRIu64 " asset=%s\n",
		Sidecar.format, vocab, asset_path);
	return 0;
}
static int32_t api_init_chat_template(SparkModelResidentDeployment *dep)
{
	const char *unres = 0;
	if (!dep->chat_template.declared) {
		fprintf(stderr, "model_api: no chat_template in deployment; messages rejected\n");
		return 0;
	}
	if (!HaveSidecar || SparkChatTemplateResolveStops(&dep->chat_template, Sidecar.tokenizer.special_tokens,
		Sidecar.tokenizer.special_token_count, ChatStopTokens, &ChatStopTokenCount, &unres) != SPARK_STATUS_OK)
		return api_failf("model_api: chat_template stop unresolved (%s)\n", unres ? unres : "no tokenizer");
	ChatTemplate = &dep->chat_template;
	fprintf(stderr, "model_api: chat_template declared stop_markers=%u\n", ChatStopTokenCount);
	return 0;
}
static int32_t api_init_wake_pipe(void)
{
	int32_t ok = pipe(S.wake_fds) == 0 ? 1 : 0;
	if (ok && fcntl(S.wake_fds[0], F_SETFL, O_NONBLOCK) < 0) ok = 0;
	if (ok && fcntl(S.wake_fds[1], F_SETFL, O_NONBLOCK) < 0) ok = 0;
	if (ok && fcntl(S.wake_fds[0], F_SETFD, FD_CLOEXEC) < 0) ok = 0;
	if (ok && fcntl(S.wake_fds[1], F_SETFD, FD_CLOEXEC) < 0) ok = 0;
	if (!ok) {
		api_logf("worker wake pipe failed errno=%d", errno);
		return 1;
	}
	return 0;
}
static int32_t api_open_listener(const char *port_s)
{
	struct sockaddr_in addr;
	char *end = 0;
	int32_t on = 1, srv;
	errno = 0;
	uint64_t port = strtoull(port_s, &end, 10);
	if (errno || end == port_s || *end != '\0') {
		api_failf("model_api: invalid --port %s (expected 1..65535)\n", port_s);
		return -1;
	}
	if (port < 1u || port > 65535u) {
		api_failf("model_api: invalid --port %s (expected 1..65535)\n", port_s);
		return -1;
	}
	srv = socket(AF_INET, SOCK_STREAM, 0);
	if (srv < 0) {
		api_failf("model_api: socket failed: %s\n", strerror(errno));
		return -1;
	}
	setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = htons((uint16_t)port);
	if (bind(srv, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(srv, SOMAXCONN) != 0) {
		fprintf(stderr, "model_api: listen %s: %s\n", port_s, strerror(errno));
		close(srv);
		return -1;
	}
	return srv;
}
static void api_serve_loop(int32_t srv)
{
	for (;;) {
		int32_t cfd = api_accept(srv);
		uint64_t served, next_id;
		uint64_t q;
		pthread_t t;
		if (__atomic_add_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL) > API_MAX_CONNECTIONS) {
			(void)__atomic_sub_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL);
			send_response(cfd, 503, "{\"error\":\"too many connections\"}");
			close(cfd);
			continue;
		}
		ApiSessionsAccepted++;
		served = __atomic_load_n(&S.served, __ATOMIC_ACQUIRE);
		next_id = __atomic_load_n(&S.next_id, __ATOMIC_ACQUIRE);
		q = next_id >= served ? next_id - served : 0u;
		api_logf("session_accepted n=%u fd=%d queued_behind=%" PRIu64 " served=%" PRIu64,
			ApiSessionsAccepted, cfd, q, served);
		if (pthread_create(&t, 0, api_connection, (void *)(intptr_t)cfd) == 0)
			pthread_detach(t);
		else {
			(void)__atomic_sub_fetch(&ApiActiveConnections, 1u, __ATOMIC_ACQ_REL);
			close(cfd);
		}
	}
}
static int32_t api_init_slab_pools(void)
{
	int32_t ok = api_slab_pool_init(&ApiHttpJumboPool) & api_slab_pool_init(&ApiStreamPool);
	ok &= api_slab_pool_init(&ApiTokBasePool) & api_slab_pool_init(&ApiPromptTextPool);
	return ok & api_slab_pool_init(&ApiJsonTokPool) & api_slab_pool_init(&ApiToolArgsPool);
}
static void api_init_boot(int32_t argc, char **argv)
{
	int32_t pid = getpid();
	snprintf(ApiBootTag, sizeof(ApiBootTag), "%" PRId32, pid);
	snprintf(ApiBootId, sizeof(ApiBootId), "%" PRId32 "-%" PRId64, pid, (int64_t)time(0));
	if (!api_init_slab_pools()) {
		fprintf(stderr, "model_api: slab pool mmap failed\n");
		exit(1);
	}
	api_init_binary_sha256(argc > 0 ? argv[0] : 0);
}
#endif
