#ifndef MODEL_API_HTTP_HELPERS_H
#define MODEL_API_HTTP_HELPERS_H

#include "model_api_worker.h"

#define API_HAS_STREAM_POOL 1
#define API_JUMBO_SLOTS 16u
#define API_JUMBO_BYTES (API_MAX_BODY + API_MAX_HEADER + 1u)
#define API_STREAM_SLOTS 32u
#define API_STREAM_SLAB_BYTES 524288u

typedef struct ApiHttpReq {
	char method[8];
	char path[128];
	char *buf;
	size_t buf_cap, total, header_end;
	char *body;
	uint32_t body_len;
	int32_t jumbo_slot;
	char inline_buf[API_MAX_HEADER + 1u];
} ApiHttpReq;

static char ApiHttpJumboPool[API_JUMBO_SLOTS][API_JUMBO_BYTES];
static uint32_t ApiHttpJumboBusy;
static char ApiStreamPool[API_STREAM_SLOTS][API_STREAM_SLAB_BYTES];
static uint32_t ApiStreamBusy;



typedef struct ApiStream {
	char *pending;
	char *piece;
	char *escaped;
	char *event;
	uint32_t pending_bytes, pending_capacity, piece_capacity, sent_tokens, cached_tokens, matched_tokens;
	uint64_t restore_wait_ns, background_wait_ns;
	uint32_t first;
	size_t escaped_capacity, event_capacity;
} ApiStream;

typedef struct ApiStreamSlice {
	int32_t fd, chat_format;
	uint32_t first_token;
	const uint32_t *tokens;
	uint32_t count;
	const ApiRequest *req;
	const ApiRequest *finished;
} ApiStreamSlice;

typedef struct ApiUsageCounts {
	uint32_t prompt, output, cached, matched;
	uint64_t restore_wait_ns, background_wait_ns;
} ApiUsageCounts;

static int32_t send_all(int32_t fd, const char *data, size_t len)
{
	size_t off = 0u;
	while (off < len) {
		ssize_t n = SparkIoSend(fd, data + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return 0;
		off += (size_t)n;
	}
	return 1;
}

static uint32_t api_context_limit(const SparkModelResidentDeployment *deployment)
{
	uint32_t limit = API_MAX_PROMPT_TOKENS + API_MAX_OUTPUT_TOKENS;
	if (deployment->max_sequence_positions && deployment->max_sequence_positions < limit)
		limit = deployment->max_sequence_positions;
	return limit;
}

static int32_t api_fit_context(uint32_t prompt_len, uint32_t *max_tokens)
{
	uint32_t limit = __atomic_load_n(&S.context_limit, __ATOMIC_ACQUIRE);
	if (prompt_len >= limit)
		return 0;
	if (*max_tokens > limit - prompt_len)
		*max_tokens = limit - prompt_len;
	return 1;
}

static const char *api_http_status_text(int32_t code)
{
	if (code == 200)
		return "OK";
	if (code == 408)
		return "Request Timeout";
	if (code == 503)
		return "Service Unavailable";
	return "Error";
}

static void send_response(int32_t fd, int32_t code, const char *body)
{
	char hdr[224];
	int32_t n = snprintf(hdr, sizeof(hdr),
		"HTTP/1.1 %" PRId32 " %s\r\nContent-Type: application/json\r\n"
		"Content-Length: %zu\r\n%sConnection: close\r\n\r\n",
		code, api_http_status_text(code), strlen(body),
		code == 503 ? "Retry-After: 5\r\n" : "");
	if (n > 0)
		send_all(fd, hdr, (size_t)n);
	send_all(fd, body, strlen(body));
}

static int32_t api_engines_ready(void)
{
	return __atomic_load_n(&S.ready, __ATOMIC_ACQUIRE);
}

static void api_bringup_json(char *buffer, size_t bytes)
{
	const char *phase = S.bringup_phase ? S.bringup_phase : "starting";
	const char *last = S.bringup_status ? SparkStatusToString((SparkStatus)S.bringup_status) : "none";
	uint64_t elapsed = api_now_ms() - S.bringup_started_ms;
	snprintf(buffer, bytes,
		"{\"status\":\"starting\",\"phase\":\"%s\",\"attempts\":%u,"
		"\"last_status\":\"%s\",\"elapsed_ms\":%" PRIu64 ",\"tokenizer\":%s}",
		phase, S.bringup_attempts, last, elapsed, HaveSidecar ? "true" : "false");
}

static void api_quickack(int32_t fd)
{
#ifdef TCP_QUICKACK
	int32_t on = 1;
	setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &on, sizeof(on));
#else
	fd;
#endif
}

static void api_http_buf_free(ApiHttpReq *req)
{
	if (req->jumbo_slot >= 0)
		api_pool_slot_release(&ApiHttpJumboBusy, req->jumbo_slot);
	req->jumbo_slot = -1;
	req->buf = 0;
}

static int32_t api_http_buf_grow_alloc(ApiHttpReq *req, size_t need)
{
	int32_t slot;
	if (need <= req->buf_cap)
		return 1;
	if (need > API_JUMBO_BYTES)
		return 0;
	slot = api_pool_slot_claim(&ApiHttpJumboBusy, API_JUMBO_SLOTS);
	if (slot < 0)
		return 0;
	memcpy(ApiHttpJumboPool[slot], req->buf, req->total + 1u);
	req->buf = ApiHttpJumboPool[slot];
	req->buf_cap = API_JUMBO_BYTES;
	req->jumbo_slot = slot;
	return 1;
}

static int32_t api_step_deadline(int32_t fd, uint64_t deadline_ms)
{
	uint64_t now = api_now_ms();
	if (now >= deadline_ms) {
		errno = ETIMEDOUT;
		return 0;
	}
	api_set_sock_timeout(fd, deadline_ms - now);
	return 1;
}

static int32_t api_http_recv_headers(int32_t fd, ApiHttpReq *req, uint64_t deadline_ms)
{
	while (req->total < req->buf_cap - 1u) {
		ssize_t n;
		if (!api_step_deadline(fd, deadline_ms))
			return 0;
		n = recv(fd, req->buf + req->total, req->buf_cap - 1u - req->total, 0);
		char *end;
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return 0;
		req->total += (size_t)n;
		req->buf[req->total] = '\0';
		end = strstr(req->buf, "\r\n\r\n");
		if (end ) {
			req->header_end = (size_t)(end - req->buf) + 4u;
			return 1;
		}
		if (req->total >= API_MAX_HEADER)
			return 0;
		api_quickack(fd);
	}
	return 0;
}

static int32_t api_http_parse_start_line(ApiHttpReq *req)
{
	char *sp1 = strchr(req->buf, ' ');
	char *sp2 = sp1 ? strchr(sp1 + 1, ' ') : 0;
	size_t ml, pl;
	if (!sp1 || !sp2)
		return 0;
	ml = (size_t)(sp1 - req->buf);
	if (ml >= sizeof(req->method))
		ml = sizeof(req->method) - 1u;
	memcpy(req->method, req->buf, ml);
	req->method[ml] = '\0';
	pl = (size_t)(sp2 - sp1 - 1);
	if (pl >= sizeof(req->path))
		pl = sizeof(req->path) - 1u;
	memcpy(req->path, sp1 + 1, pl);
	req->path[pl] = '\0';
	return 1;
}

static const char *api_skip_hspace(const char *p)
{
	while (*p == ' ' || *p == '\t')
		p++;
	return p;
}

static int32_t api_http_parse_cl_digits(const char *digits, uint32_t *out_len)
{
	char *end = 0;
	uint64_t value;
	const char *tail;
	digits = api_skip_hspace(digits);
	if (*digits < '0' || *digits > '9')
		return 0;
	errno = 0;
	value = (uint64_t)strtoull(digits, &end, 10);
	if (errno || !end || value > API_MAX_BODY)
		return 0;
	tail = api_skip_hspace(end);
	if (tail[0] != '\r' || tail[1] != '\n')
		return 0;
	*out_len = (uint32_t)value;
	return 1;
}

static int32_t api_http_parse_length(ApiHttpReq *req)
{
	char saved = req->buf[req->header_end];
	char *cl;
	int32_t ok = 1;
	req->buf[req->header_end] = '\0';
	if (strcasestr(req->buf, "\r\ntransfer-encoding:") != 0)
		ok = 0;
	cl = ok ? strcasestr(req->buf, "\r\ncontent-length:") : 0;
	if (cl && strcasestr(cl + 2, "\r\ncontent-length:") != 0)
		ok = 0;
	if (ok && cl )
		ok = api_http_parse_cl_digits(cl + 17, &req->body_len);
	req->buf[req->header_end] = saved;
	if (!ok || req->body_len > API_MAX_BODY)
		return 0;
	if (req->header_end + (size_t)req->body_len > API_MAX_BODY + 8192u - 1u)
		return 0;
	return 1;
}

static int32_t api_http_recv_body(int32_t fd, ApiHttpReq *req, uint64_t deadline_ms)
{
	size_t target = req->header_end + (size_t)req->body_len;
	if (!req->body_len) {
		req->buf[req->header_end] = '\0';
		req->body = req->buf + req->header_end;
		return 1;
	}
	if (!api_http_buf_grow_alloc(req, target + 1u))
		return 0;
	while (req->total < target) {
		ssize_t n;
		if (!api_step_deadline(fd, deadline_ms))
			return 0;
		api_quickack(fd);
		n = recv(fd, req->buf + req->total, target - req->total, 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return 0;
		req->total += (size_t)n;
	}
	req->buf[target] = '\0';
	req->body = req->buf + req->header_end;
	return 1;
}

static int32_t api_read_http_req(int32_t fd, ApiHttpReq *req)
{
	uint64_t deadline_ms = api_now_ms() + api_io_timeout_ms();
	memset(req, 0, offsetof(ApiHttpReq, inline_buf));
	req->buf = req->inline_buf;
	req->buf_cap = sizeof(req->inline_buf);
	req->jumbo_slot = -1;
	req->inline_buf[0] = '\0';
	if (!api_http_recv_headers(fd, req, deadline_ms) ||
		!api_http_parse_start_line(req) ||
		!api_http_parse_length(req) ||
		!api_http_recv_body(fd, req, deadline_ms)) {
		api_http_buf_free(req);
		return 0;
	}
	api_set_sock_timeout(fd, api_io_timeout_ms());
	return 1;
}

static uint32_t *api_token_buf_alloc(uint32_t count)
{
	return malloc((size_t)count * sizeof(uint32_t));
}

#define api_token_buf_free free

static uint32_t parse_token_array(
	SparkJsonDocument *doc, int32_t root, const char *name, uint32_t **out)
{
	int32_t m = SparkJsonFindObjectMember(doc, root, name);
	int32_t e;
	uint32_t count, i;
	uint32_t *tokens;
	if (m < 0 || !SparkJsonTokenIsType(doc, m, SPARK_JSON_TOKEN_ARRAY))
		return 0u;
	count = (uint32_t)SparkJsonGetArrayElementCount(doc, m);
	if (!count || count > API_MAX_PROMPT_TOKENS)
		return 0u;
	tokens = api_token_buf_alloc(count);
	if (!tokens)
		return 0u;
	e = SparkJsonGetArrayElementFirst(doc, m);
	for (i = 0u; i < count; i++) {
		uint32_t v;
		if (e < 0 || SparkJsonGetUInt32(doc, e, &v) != SPARK_STATUS_OK ||
			v >= ApiOutputVocabulary) {
			api_token_buf_free(tokens);
			return 0u;
		}
		tokens[i] = v;
		e = SparkJsonGetArrayElementNext(doc, m, e);
	}
	*out = tokens;
	return count;
}

static void send_tokenizer_unavailable(int32_t fd)
{
	send_response(fd, 400,
		"{\"error\":{\"message\":\"deployment has no tokenizer sidecar: "
		"text prompts require a \\\"tokenizer\\\":{\\\"path\\\":...} entry in "
		"the deployment config (asset shipped beside the pack); use "
		"prompt_token_ids or deploy a tokenizer\","
		"\"type\":\"invalid_request_error\","
		"\"code\":\"tokenizer_unavailable\"}}");
}

static int32_t api_parse_cache_points(
	const SparkJsonDocument *doc, int32_t member, ApiOptions *options)
{
	int32_t el;
	if (member < 0)
		return 1;
	if (!SparkJsonTokenIsType(doc, member, SPARK_JSON_TOKEN_ARRAY))
		return 0;
	if ((uint32_t)SparkJsonGetArrayElementCount(doc, member) >
		SPARK_MODEL_BATCH_ENGINE_MAX_CACHE_POINTS)
		return 0;
	options->explicit_cache_points = 1u;
	el = SparkJsonGetArrayElementFirst(doc, member);
	for (options->cache_point_count = 0u; el >= 0;
		el = SparkJsonGetArrayElementNext(doc, member, el)) {
		uint32_t pt = 0u;
		if (SparkJsonGetUInt32(doc, el, &pt) != SPARK_STATUS_OK || !pt)
			return 0;
		if (options->cache_point_count &&
			pt <= options->cache_points[options->cache_point_count - 1u])
			return 0;
		options->cache_points[options->cache_point_count++] = pt;
	}
	return 1;
}

static int32_t api_parse_temp_top_p(
	const SparkJsonDocument *doc, int32_t root, ApiOptions *options)
{
	int32_t m = SparkJsonFindObjectMember(doc, root, "temperature");
	if (m >= 0 && (SparkJsonGetFloat(doc, m, &options->temperature) != SPARK_STATUS_OK ||
		SparkSamplingTemperatureValid(options->temperature) == 0u))
		return 0;
	m = SparkJsonFindObjectMember(doc, root, "seed");
	options->seeded = m >= 0 ? 1u : 0u;
	if (m >= 0 && SparkJsonGetUInt64(doc, m, &options->seed) != SPARK_STATUS_OK)
		return 0;
	m = SparkJsonFindObjectMember(doc, root, "top_p");
	if (m >= 0 && (SparkJsonGetFloat(doc, m, &options->top_p) != SPARK_STATUS_OK ||
		SparkSamplingTopPValid(options->top_p) == 0u))
		return 0;
	return 1;
}

static int32_t api_parse_sampling_options(
	const SparkJsonDocument *doc, int32_t root, ApiOptions *options)
{
	int32_t m;
	uint32_t top_alt = 0u;
	bool spec = true;
	if (!api_parse_temp_top_p(doc, root, options))
		return 0;
	m = SparkJsonFindObjectMember(doc, root, "top_k");
	if (m >= 0 && (SparkJsonGetUInt32(doc, m, &options->top_k) != SPARK_STATUS_OK ||
		options->top_k > SPARK_SAMPLING_MAX_TOP_K))
		return 0;
	m = SparkJsonFindObjectMember(doc, root, "logprobs");
	if (m >= 0 && (SparkJsonGetUInt32(doc, m, &top_alt) != SPARK_STATUS_OK ||
		top_alt > SPARK_SAMPLING_MAX_TOP_LOGPROBS))
		return 0;
	options->logprobs = m >= 0 ? top_alt + 1u : 0u;
	m = SparkJsonFindObjectMember(doc, root, "speculation");
	if (m >= 0 && SparkJsonGetBoolean(doc, m, &spec) != SPARK_STATUS_OK)
		return 0;
	options->drafts_disabled = (m >= 0 && !spec) ? 1u : 0u;
	if (!api_parse_cache_points(doc, SparkJsonFindObjectMember(doc, root, "cache_points"), options))
		return 0;
	if (options->temperature == 0.0f) {
		options->top_p = 1.0f;
		options->top_k = 0u;
	}
	return 1;
}

static int32_t api_parse_serving_options(
	const SparkJsonDocument *doc, int32_t root, ApiOptions *options)
{
	int32_t m;
	bool flag = false;
	memset(options, 0, sizeof(*options));
	options->top_p = 1.0f;
	options->priority = SPARK_MODEL_BATCH_PRIORITY_INTERACTIVE;
	if (root < 0)
		return 1;
	m = SparkJsonFindObjectMember(doc, root, "stream");
	if (m >= 0 && SparkJsonGetBoolean(doc, m, &flag) != SPARK_STATUS_OK)
		return 0;
	options->stream = (m >= 0 && flag) ? 1u : 0u;
	m = SparkJsonFindObjectMember(doc, root, "priority");
	if (m >= 0 && SparkJsonGetUInt32(doc, m, &options->priority) != SPARK_STATUS_OK)
		return 0;
	m = SparkJsonFindObjectMember(doc, root, "deadline_ms");
	if (m >= 0 && (SparkJsonGetUInt32(doc, m, &options->deadline_ms) != SPARK_STATUS_OK ||
		!options->deadline_ms))
		return 0;
	return api_parse_sampling_options(doc, root, options);
}

static int32_t api_resolve_seed(ApiOptions *options)
{
	if (options->temperature == 0.0f) {
		options->seed = 0u;
		return 1;
	}
	if (options->seeded )
		return 1;
#if defined(__APPLE__)
	return getentropy(&options->seed, sizeof(options->seed)) == 0;
#else
	return getrandom(&options->seed, sizeof(options->seed), 0) ==
		(ssize_t)sizeof(options->seed);
#endif
}

_Static_assert(
	SPARK_MODEL_RESIDENT_CHAT_TEMPLATE_MAX_STOP_MARKERS <= API_MAX_STOP_TOKENS,
	"a chat template's stop markers fit a request's stop list");
_Static_assert(
	API_MAX_STOP_TOKENS <= SPARK_MODEL_BATCH_ENGINE_MAX_REQUEST_STOP_TOKEN_COUNT,
	"a request's stop list fits the engine's per-request stops");

static const char *api_artifact(void)
{
	const SparkModelServingAdapterDescriptor *adapter = api_adapter_desc();
	return api_identity(adapter ? adapter->artifact_sha256 : 0);
}

static void api_usage_counts_json(char *buf, size_t cap, const ApiUsageCounts *u)
{
	uint32_t matched = u->matched > u->cached ? u->matched : u->cached;
	snprintf(buf, cap,
		",\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
		"\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
		"\"cache\":{\"matched_tokens\":%u,\"resumed_tokens\":%u,\"restore_ms\":%.3f,"
		"\"background_wait_ms\":%.3f,\"boot\":\"%s\",\"artifact\":\"%.16s\"}",
		u->prompt, u->output, u->prompt + u->output, u->cached, matched, u->cached,
		(double)u->restore_wait_ns / 1e6, (double)u->background_wait_ns / 1e6,
		ApiBootId, api_artifact());
}

static void api_usage_json(char *buf, size_t cap, const ApiRequest *req)
{
	ApiUsageCounts u = {req->prompt_count, req->output_token_count,
		req->cached_prompt_token_count, req->matched_prompt_token_count,
		req->restore_wait_ns, req->background_wait_ns};
	api_usage_counts_json(buf, cap, &u);
}

static uint32_t api_client_gone(int32_t fd)
{
	char probe;
	ssize_t r = recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
	if (!r)
		return 1u;
	return (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK) ? 1u : 0u;
}

static void api_abandon(ApiRequest *req, uint32_t status, uint32_t deadline_expired)
{
	pthread_mutex_lock(&S.queue_mutex);
	pthread_mutex_lock(&req->mutex);
	req->cancel_pending = 1u;
	req->deadline_expired = deadline_expired;
	if (!req->status)
		req->status = status;
	req->done = 1;
	pthread_mutex_unlock(&req->mutex);
	pthread_mutex_unlock(&S.queue_mutex);
	api_wake_worker();
}

static uint32_t api_ready(const ApiRequest *req, uint32_t sent, uint32_t mode)
{
	if (req->done )
		return 1u;
	if (mode == API_WAIT_TOKENS && req->published_token_count != sent)
		return 1u;
	return (mode == API_WAIT_ADMISSION && req->submitted ) ? 1u : 0u;
}

#if defined(__APPLE__)
#define API_COND_CLOCK CLOCK_REALTIME
#else
#define API_COND_CLOCK CLOCK_MONOTONIC
#endif

static int32_t api_cond_init(pthread_cond_t *cond)
{
#if defined(__APPLE__)
	return (int32_t)pthread_cond_init(cond, 0);
#else
	pthread_condattr_t attr;
	int32_t rc;
	if (pthread_condattr_init(&attr) != 0)
		return -1;
	rc = (int32_t)pthread_condattr_setclock(&attr, API_COND_CLOCK);
	if (rc == 0)
		rc = (int32_t)pthread_cond_init(cond, &attr);
	(void)pthread_condattr_destroy(&attr);
	return rc;
#endif
}

static void api_cond_deadline_ms(uint64_t slice_ms, struct timespec *until)
{
	clock_gettime(API_COND_CLOCK, until);
	until->tv_sec += (time_t)(slice_ms / 1000u);
	until->tv_nsec += (int32_t)(slice_ms % 1000u) * 1000000;
	if (until->tv_nsec >= 1000000000) {
		until->tv_sec += 1;
		until->tv_nsec -= 1000000000;
	}
}

static void api_wait_slice(ApiRequest *req, uint32_t sent, uint32_t mode, uint64_t now_ms)
{
	struct timespec until;
	uint64_t slice = API_WAIT_SLICE_MS;
	if (req->deadline_ms && req->deadline_ms - now_ms < slice)
		slice = req->deadline_ms - now_ms;
	api_cond_deadline_ms(slice, &until);
	pthread_mutex_lock(&req->mutex);
	if (api_ready(req, sent, mode) == 0u)
		pthread_cond_timedwait(&req->cond, &req->mutex, &until);
	pthread_mutex_unlock(&req->mutex);
}

static void api_await(int32_t fd, ApiRequest *req, uint32_t sent, uint32_t mode)
{
	for (;;) {
		uint64_t now_ms;
		if (api_ready(req, sent, mode) != 0u || !S.running)
			return;
		if (api_client_gone(fd) != 0u) {
			api_abandon(req, SPARK_STATUS_IO_ERROR, 0u);
			return;
		}
		now_ms = api_now_ms();
		if (req->deadline_ms && now_ms >= req->deadline_ms) {
			api_abandon(req, SPARK_STATUS_BUSY, 1u);
			return;
		}
		api_wait_slice(req, sent, mode, now_ms);
	}
}

static uint32_t api_utf8_lead_len(uint8_t lead)
{
	if ((lead & 0xf8u) == 0xf0u)
		return 4u;
	if ((lead & 0xf0u) == 0xe0u)
		return 3u;
	return (lead & 0xe0u) == 0xc0u ? 2u : 1u;
}

static uint32_t api_utf8_complete(const char *text, uint32_t length)
{
	uint32_t start = length, need;
	while (start > 0u && length - start < API_UTF8_MAX_SEQUENCE &&
		((uint8_t)text[start - 1u] & 0xc0u) == 0x80u) {
		start--;
	}
	if (!start)
		return length;
	need = api_utf8_lead_len((uint8_t)text[start - 1u]);
	return (start - 1u + need > length) ? start - 1u : length;
}

static size_t api_logprobs_json_capacity(const ApiRequest *req, uint32_t token_count)
{
	if (!req->logprob_count)
		return 0u;
	return (size_t)token_count * ((size_t)req->logprob_count * 36u + 4u) + 32u;
}

typedef struct ApiJsonBuf {
	char *out;
	size_t cap, len;
} ApiJsonBuf;

static int32_t api_append_one_logprob(
	ApiJsonBuf *jb, const SparkSamplingLogprob *e, uint32_t tok, uint32_t idx, uint32_t width)
{
	char val[24] = "null";
	int32_t w;
	if (isfinite(e->logprob))
		snprintf(val, sizeof(val), "%.9g", (double)e->logprob);
	w = snprintf(jb->out + jb->len, jb->cap - jb->len, "%s%s[%u,%s]%s",
		(!idx && tok) ? "," : "", !idx ? "[" : ",", e->token, val,
		(idx + 1u == width) ? "]" : "");
	if (w < 0 || (size_t)w >= jb->cap - jb->len)
		return 0;
	jb->len += (size_t)w;
	return 1;
}

static int32_t api_logprobs_json(
	ApiJsonBuf *jb, const ApiRequest *req, uint32_t first, uint32_t token_count)
{
	uint32_t tok, idx;
	int32_t w;
	if (!req->logprob_count)
		return 1;
	w = snprintf(jb->out + jb->len, jb->cap - jb->len, ",\"token_logprobs\":[");
	if (w < 0 || (size_t)w >= jb->cap - jb->len)
		return 0;
	jb->len += (size_t)w;
	for (tok = 0u; tok < token_count; tok++) {
		for (idx = 0u; idx < req->logprob_count; idx++) {
			const SparkSamplingLogprob *e =
				&req->logprobs[(size_t)(first + tok) * req->logprob_count + idx];
			if (!api_append_one_logprob(jb, e, tok, idx, req->logprob_count))
				return 0;
		}
	}
	if (jb->len + 2u > jb->cap)
		return 0;
	jb->out[jb->len++] = ']';
	jb->out[jb->len] = '\0';
	return 1;
}

static int32_t api_stream_open(int32_t fd, ApiStream *stream, const ApiRequest *req)
{
	static const char headers[] =
		"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
		"Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
	uint64_t piece64 = (uint64_t)(HaveSidecar ? Sidecar.maximum_token_text_bytes : 0u) + 1u;
	uint64_t pend64 = (uint64_t)API_STREAM_BATCH_TOKENS * piece64 + API_UTF8_MAX_SEQUENCE;
	memset(stream, 0, sizeof(*stream));
	if (piece64 > UINT32_MAX || pend64 > UINT32_MAX || pend64 > (SIZE_MAX - 8u) / 6u)
		return 0;
	stream->first = 1u;
	stream->piece_capacity = (uint32_t)piece64;
	stream->pending_capacity = (uint32_t)pend64;
	stream->escaped_capacity = (size_t)stream->pending_capacity * 6u + 8u;
	stream->event_capacity = stream->escaped_capacity +
		(size_t)API_STREAM_BATCH_TOKENS * 12u +
		api_logprobs_json_capacity(req, API_STREAM_BATCH_TOKENS) + 512u + API_CACHE_JSON_BYTES;
	{
		size_t tot = (size_t)stream->pending_capacity + stream->piece_capacity +
			stream->escaped_capacity + stream->event_capacity;
		int32_t slot = tot <= API_STREAM_SLAB_BYTES
			? api_pool_slot_claim(&ApiStreamBusy, API_STREAM_SLOTS) : -1;
		if (slot < 0)
			return 0;
		stream->pending = ApiStreamPool[slot];
		stream->piece = stream->pending + stream->pending_capacity;
		stream->escaped = stream->piece + stream->piece_capacity;
		stream->event = stream->escaped + stream->escaped_capacity;
	}
	stream->escaped[0] = '\0';
	return send_all(fd, headers, sizeof(headers) - 1u);
}

static void api_stream_bufs_free(ApiStream *stream)
{
	uintptr_t base = (uintptr_t)&ApiStreamPool[0][0], p = (uintptr_t)stream->pending;
	if (p >= base && p - base < sizeof(ApiStreamPool))
		api_pool_slot_release(&ApiStreamBusy, (int32_t)((p - base) / API_STREAM_SLAB_BYTES));
	stream->pending = 0;
}

static uint32_t api_stream_take(ApiRequest *req, ApiStream *stream, uint32_t *tokens)
{
	uint32_t count;
	pthread_mutex_lock(&S.queue_mutex);
	count = req->published_token_count - stream->sent_tokens;
	if (count > API_STREAM_BATCH_TOKENS)
		count = API_STREAM_BATCH_TOKENS;
	memcpy(tokens, req->output_token_ids + stream->sent_tokens,
		(size_t)count * sizeof(uint32_t));
	stream->sent_tokens += count;
	stream->cached_tokens = req->cached_prompt_token_count;
	stream->matched_tokens = req->matched_prompt_token_count;
	stream->restore_wait_ns = req->restore_wait_ns;
	stream->background_wait_ns = req->background_wait_ns;
	pthread_mutex_unlock(&S.queue_mutex);
	return count;
}

static int32_t api_stream_text(
	ApiStream *stream, const uint32_t *tokens, uint32_t count, uint32_t flush)
{
	uint32_t index, bytes = 0u, ready;
	size_t escaped_length = 0u;
	stream->escaped[0] = '\0';
	if (!HaveSidecar)
		return 1;
	for (index = 0u; index < count; index++) {
		SparkStatus st = SparkTokenizerSidecarDecodeText(
			&Sidecar, tokens + index, 1u, 0, 0u, 0u,
			stream->piece, stream->piece_capacity, &bytes);
		if (st != SPARK_STATUS_OK || stream->pending_bytes + bytes > stream->pending_capacity)
			return 0;
		memcpy(stream->pending + stream->pending_bytes, stream->piece, bytes);
		stream->pending_bytes += bytes;
	}
	ready = flush ? stream->pending_bytes
		: api_utf8_complete(stream->pending, stream->pending_bytes);
	if (!SparkJsonAppendEscaped(
		stream->escaped, stream->escaped_capacity, &escaped_length, stream->pending, ready))
		return 0;
	memmove(stream->pending, stream->pending + ready, stream->pending_bytes - ready);
	stream->pending_bytes -= ready;
	return 1;
}

static int32_t api_stream_event(ApiStream *stream, const ApiStreamSlice *sl)
{
	char usage[API_USAGE_JSON_BYTES];
	char reason[24];
	ApiJsonBuf jb;
	uint32_t i;
	int32_t w;
	usage[0] = '\0';
	if (sl->finished ) {
		snprintf(reason, sizeof(reason), "\"%s\"", api_finish_reason(sl->finished));
		api_usage_json(usage, sizeof(usage), sl->finished);
	} else {
		snprintf(reason, sizeof(reason), "null");
		if (stream->first ) {
			ApiUsageCounts u = {sl->req->prompt_count, stream->sent_tokens,
				stream->cached_tokens, stream->matched_tokens,
				stream->restore_wait_ns, stream->background_wait_ns};
			api_usage_counts_json(usage, sizeof(usage), &u);
		}
	}
	if (sl->chat_format)
		w = snprintf(stream->event, stream->event_capacity,
			"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,"
			"\"delta\":{%s\"content\":\"%s\"},\"finish_reason\":%s}]%s,\"tokens\":[",
			stream->first ? "\"role\":\"assistant\"," : "", stream->escaped, reason, usage);
	else
		w = snprintf(stream->event, stream->event_capacity,
			"data: {\"object\":\"text_completion\",\"choices\":[{\"index\":0,"
			"\"text\":\"%s\",\"finish_reason\":%s}]%s,\"tokens\":[",
			stream->escaped, reason, usage);
	if (w < 0 || (size_t)w >= stream->event_capacity)
		return 0;
	jb.out = stream->event;
	jb.cap = stream->event_capacity;
	jb.len = (size_t)w;
	for (i = 0u; i < sl->count && jb.len + 16u < jb.cap; i++)
		jb.len += (size_t)snprintf(jb.out + jb.len, jb.cap - jb.len,
			"%s%u", i ? "," : "", sl->tokens[i]);
	if (i != sl->count || jb.len + 8u > jb.cap)
		return 0;
	jb.out[jb.len++] = ']';
	if (!api_logprobs_json(&jb, sl->req, sl->first_token, sl->count) || jb.len + 8u > jb.cap)
		return 0;
	memcpy(jb.out + jb.len, API_STREAM_EVENT_END, sizeof(API_STREAM_EVENT_END) - 1u);
	stream->first = 0u;
	return send_all(sl->fd, jb.out, jb.len + sizeof(API_STREAM_EVENT_END) - 1u);
}

#endif
