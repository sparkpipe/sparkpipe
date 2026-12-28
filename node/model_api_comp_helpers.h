#ifndef MODEL_API_COMP_HELPERS_H
#define MODEL_API_COMP_HELPERS_H

#include "model_api_tok_cache.h"

static void api_put_err(
	char *b, size_t cap, const char *etype, const char *ecode, const char *msg)
{
	snprintf(b, cap, "{\"error\":{\"message\":\"%s\",\"type\":\"%s\",\"code\":\"%s\"}}",
		msg, etype, ecode);
}

static int32_t api_failure_unsupported(
	const ApiRequest *req, uint32_t caps, char *b, size_t cap)
{
	if (req->logprob_count && (caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_LOGPROBS) == 0u)
		api_put_err(b, cap, "invalid_request_error", "logprobs_unsupported",
			"this deployment does not return logprobs");
	else if (req->temperature != 0.0f && (caps & SPARK_MODEL_SERVING_ADAPTER_CAPABILITY_SAMPLING) != 0u)
		api_put_err(b, cap, "invalid_request_error", "truncation_unsupported",
			"this deployment samples with temperature only; send top_p 1 and top_k 0");
	else
		api_put_err(b, cap, "invalid_request_error", "sampling_unsupported",
			"this deployment decodes greedily only; send temperature 0");
	return 400;
}

static int32_t api_failure(const ApiRequest *req, char *b, size_t cap)
{
	const SparkModelServingAdapterDescriptor *ad = api_adapter_desc();
	uint32_t caps = ad ? ad->capability_flags : 0u;
	uint32_t missing = __atomic_load_n(&S.health_missing_rank, __ATOMIC_ACQUIRE);
	uint32_t expired = (req->deadline_expired ||
		(req->status && req->deadline_ms && api_now_ms() >= req->deadline_ms)) ? 1u : 0u;
	if (expired && missing != UINT32_MAX) {
		snprintf(b, cap,
			"{\"error\":{\"message\":\"deadline exceeded while rank %u is disconnected\","
			"\"type\":\"timeout\",\"code\":\"deadline_exceeded\",\"missing_rank\":%u}}",
			missing, missing);
		return 504;
	}
	if (expired) {
		api_put_err(b, cap, "timeout", "deadline_exceeded", "deadline exceeded");
		return 504;
	}
	if (req->engine_latched) {
		snprintf(b, cap,
			"{\"error\":{\"message\":\"the engine latched %s; restart or reset the deployment's ranks\","
			"\"type\":\"server_error\",\"code\":\"engine_failed\"}}",
			SparkStatusToString((SparkStatus)req->status));
		return 503;
	}
	if (!req->submitted && req->status == (uint32_t)SPARK_STATUS_CAPACITY_EXCEEDED) {
		api_put_err(b, cap, "invalid_request_error", "context_length_exceeded",
			"prompt plus max_tokens exceeds the deployment's context or KV capacity");
		return 400;
	}
	if (!req->submitted && req->status == (uint32_t)SPARK_STATUS_UNSUPPORTED)
		return api_failure_unsupported(req, caps, b, cap);
	snprintf(b, cap, "{\"error\":{\"message\":\"model status %u\",\"type\":\"model_error\",\"code\":%u}}",
		req->status, req->status);
	return 500;
}

#include "model_api_tools.h"

static void api_stream_close(
	int32_t fd, const ApiRequest *req, ApiStream *stream, int32_t chat_format, int32_t alive)
{
	static const char done[] = "data: [DONE]\n\n";
	char error[224];
	char event[240];
	if (alive && (req->deadline_expired || req->status )) {
		api_failure(req, error, sizeof(error));
		snprintf(event, sizeof(event), "data: %s\n\n", error);
		alive = send_all(fd, event, strlen(event));
	} else if (alive ) {
		ApiStreamSlice sl = {fd, chat_format, stream->sent_tokens, 0, 0u, req, req};
		alive = api_stream_text(stream, 0, 0u, 1u) && api_stream_event(stream, &sl);
	}
	if (alive )
		send_all(fd, done, sizeof(done) - 1u);
	api_stream_bufs_free(stream);
}

typedef struct ApiCompBuffers {
	char *text;
	char *escaped;
	char *response;
	char *logprobs;
	uint32_t text_cap;
	size_t esc_cap, resp_cap, lp_cap;
} ApiCompBuffers;

static SparkStatus api_comp_buf_alloc(ApiCompBuffers *b, const ApiRequest *req)
{
	ApiJsonBuf jb;
	memset(b, 0, sizeof(*b));
	b->text_cap = 1u;
	if (HaveSidecar) {
		uint64_t cap64 = (uint64_t)req->output_token_count * Sidecar.maximum_token_text_bytes + 1u;
		if (cap64 > UINT32_MAX || cap64 > (SIZE_MAX - 8u) / 6u)
			return SPARK_STATUS_CAPACITY_EXCEEDED;
		b->text_cap = (uint32_t)cap64;
	}
	b->esc_cap = (size_t)b->text_cap * 6u + 8u;
	b->lp_cap = api_logprobs_json_capacity(req, req->output_token_count) + 1u;
	b->resp_cap = (size_t)req->tokens_json_len + b->esc_cap + b->lp_cap + 384u + API_CACHE_JSON_BYTES;
	b->text = malloc(b->text_cap);
	b->escaped = malloc(b->esc_cap);
	b->response = malloc(b->resp_cap);
	b->logprobs = malloc(b->lp_cap);
	if (!b->text || !b->escaped || !b->response || !b->logprobs)
		return SPARK_STATUS_INTERNAL_ERROR;
	b->logprobs[0] = '\0';
	jb = (ApiJsonBuf){b->logprobs, b->lp_cap, 0u};
	if (!api_logprobs_json(&jb, req, 0u, req->output_token_count))
		return SPARK_STATUS_INTERNAL_ERROR;
	return SPARK_STATUS_OK;
}

static void api_comp_buf_free(ApiCompBuffers *b)
{
	free(b->text);
	free(b->escaped);
	free(b->response);
	free(b->logprobs);
}

static SparkStatus api_format_tool_comp_alloc(
	ApiCompBuffers *b, ApiRequest *req, uint32_t text_bytes, const char *usage)
{
	ApiParsedTools pt;
	char *msg = 0;
	size_t need;
	if (!api_tool_parse_alloc(req->tool_schema, b->text, text_bytes, &pt))
		return SPARK_STATUS_NOT_FOUND;
	req->tool_called = 1u;
	if (!api_build_tool_msg_alloc(req->id, b->text, &pt, &msg)) {
		api_parsed_tools_free(&pt);
		return SPARK_STATUS_INTERNAL_ERROR;
	}
	api_parsed_tools_free(&pt);
	need = strlen(msg) + strlen(usage) + (size_t)req->tokens_json_len + b->lp_cap + 256u;
	if (need > b->resp_cap) {
		char *grown = realloc(b->response, need);
		if (!grown) {
			api_ptr_free(msg);
			return SPARK_STATUS_INTERNAL_ERROR;
		}
		b->response = grown;
		b->resp_cap = need;
	}
	snprintf(b->response, b->resp_cap,
		"{\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":%s,"
		"\"finish_reason\":\"tool_calls\"}]%s,\"tokens\":[%s]%s,\"status\":0}",
		msg, usage, req->tokens_json, b->logprobs);
	api_ptr_free(msg);
	return SPARK_STATUS_OK;
}

static void api_send_completion(int32_t fd, ApiRequest *req, int32_t chat_format)
{
	ApiCompBuffers b;
	uint32_t text_bytes = 0u;
	size_t esc_len = 0u;
	char usage[API_USAGE_JSON_BYTES];
	SparkStatus st = api_comp_buf_alloc(&b, req);
	SparkStatus tool_st = SPARK_STATUS_NOT_FOUND;
	if (st == SPARK_STATUS_OK && HaveSidecar)
		st = SparkTokenizerSidecarDecodeText(&Sidecar, req->output_token_ids,
			req->output_token_count, 0, 0u, 0u, b.text, b.text_cap, &text_bytes);
	if (st == SPARK_STATUS_OK &&
		!SparkJsonAppendEscaped(b.escaped, b.esc_cap, &esc_len, b.text, text_bytes))
		st = SPARK_STATUS_INTERNAL_ERROR;
	api_usage_json(usage, sizeof(usage), req);
	if (st == SPARK_STATUS_OK && HaveSidecar && chat_format && req->tool_parse_enabled )
		tool_st = api_format_tool_comp_alloc(&b, req, text_bytes, usage);
	if (tool_st == SPARK_STATUS_INTERNAL_ERROR)
		st = SPARK_STATUS_INTERNAL_ERROR;
	if (st == SPARK_STATUS_OK && !HaveSidecar)
		snprintf(b.response, b.resp_cap,
			"{\"object\":\"text_completion\",\"tokens\":[%s]%s,\"finish_reason\":\"%s\"%s,"
			"\"status\":0}", req->tokens_json, b.logprobs, api_finish_reason(req), usage);
	else if (st == SPARK_STATUS_OK && tool_st != SPARK_STATUS_OK)
		snprintf(b.response, b.resp_cap,
			"{\"object\":\"%s\",\"choices\":[{\"index\":0,%s\"%s\"%s,"
			"\"finish_reason\":\"%s\"}]%s,\"tokens\":[%s]%s,\"status\":0}",
			chat_format ? "chat.completion" : "text_completion",
			chat_format ? "\"message\":{\"role\":\"assistant\",\"content\":" : "\"text\":",
			b.escaped, chat_format ? "}" : "",
			api_finish_reason(req), usage, req->tokens_json, b.logprobs);
	if (st == SPARK_STATUS_OK) {
		send_response(fd, 200, b.response);
		api_logf("request_done fd=%" PRId32 " id=%" PRIu64 " status=%u output_tokens=%u ms=%" PRIu64,
			fd, req->id, req->status, req->output_token_count, api_now_ms() - req->started_ms);
	} else {
		char err[160];
		snprintf(err, sizeof(err),
			"{\"error\":{\"message\":\"tokenizer sidecar failed to decode the completion "
			"(status %u)\",\"type\":\"model_error\",\"code\":%u}}", (uint32_t)st, (uint32_t)st);
		send_response(fd, 500, err);
	}
	api_comp_buf_free(&b);
}

static void api_release_request(ApiRequest *req)
{
	pthread_mutex_lock(&S.queue_mutex);
	if (req->inflight || (req->cancel_pending && req->submitted)) {
		req->orphaned = 1;
		pthread_mutex_unlock(&S.queue_mutex);
		api_wake_worker();
		return;
	}
	api_queue_unlink(req);
	pthread_mutex_unlock(&S.queue_mutex);
	api_log_request_measurements(req);
	api_request_destroy(req);
}

static void api_stream(int32_t fd, ApiRequest *req, int32_t chat_format)
{
	ApiStream stream;
	uint32_t tokens[API_STREAM_BATCH_TOKENS];
	char error[224];
	int32_t alive;
	api_await(fd, req, 0u, API_WAIT_ADMISSION);
	if (!req->done && !req->submitted)
		api_abandon(req, SPARK_STATUS_INTERNAL_ERROR, 0u);
	if (req->deadline_expired || req->status ) {
		send_response(fd, api_failure(req, error, sizeof(error)), error);
		return;
	}
	alive = api_stream_open(fd, &stream, req);
	while (alive ) {
		uint32_t first_token, count;
		api_await(fd, req, stream.sent_tokens, API_WAIT_TOKENS);
		first_token = stream.sent_tokens;
		count = api_stream_take(req, &stream, tokens);
		if (!count && (req->done || !S.running))
			break;
		if (count ) {
			ApiStreamSlice sl = {fd, chat_format, first_token, tokens, count, req, 0};
			alive = api_stream_text(&stream, tokens, count, 0u) &&
				api_stream_event(&stream, &sl);
		}
	}
	if (!req->done)
		api_abandon(req, alive ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_IO_ERROR, 0u);
	api_stream_close(fd, req, &stream, chat_format, alive);
}

static int32_t api_parse_chat_thinking(const SparkJsonDocument *doc, int32_t root, bool *thinking)
{
	static const char *const kwargs_members[] = {"enable_thinking"};
	int32_t kwargs = root >= 0 ? SparkJsonFindObjectMember(doc, root, "chat_template_kwargs") : -1;
	*thinking = false;
	if (kwargs < 0)
		return 1;
	if (SparkJsonValidateObjectMembersExact(doc, kwargs, kwargs_members, 1u) != SPARK_STATUS_OK)
		return 0;
	return SparkJsonGetBoolean(
		doc, SparkJsonFindObjectMember(doc, kwargs, "enable_thinking"), thinking) == SPARK_STATUS_OK;
}

static void api_prompt_input_free(ApiPromptInput *in)
{
	free(in->prompt);
	free(in->text);
	in->prompt = 0;
	in->text = 0;
}

static int32_t api_parse_prompt_fields(
	SparkJsonDocument *doc, int32_t root, ApiPromptInput *in)
{
	int32_t pm;
	if (root < 0)
		return 1;
	if (SparkJsonFindObjectMember(doc, root, "prompt_token_ids") >= 0) {
		in->prompt_len = parse_token_array(doc, root, "prompt_token_ids", &in->prompt);
		if (!in->prompt_len) {
			SparkJsonDocumentDestroy(doc);
			send_response(in->fd, 400,
				"{\"error\":{\"message\":\"prompt_token_ids must be a non-empty array "
				"of valid token ids\",\"type\":\"invalid_request_error\","
				"\"code\":\"invalid_prompt_token_ids\"}}");
			return 0;
		}
	}
	pm = SparkJsonFindObjectMember(doc, root, "prompt");
	if (pm >= 0 && (!SparkJsonTokenIsType(doc, pm, SPARK_JSON_TOKEN_STRING) ||
		SparkJsonCopyStringBytes(doc, pm, &in->text, &in->bytes) != SPARK_STATUS_OK)) {
		SparkJsonDocumentDestroy(doc);
		api_prompt_input_free(in);
		send_response(in->fd, 400,
			"{\"error\":{\"message\":\"prompt must be a string\","
			"\"type\":\"invalid_request_error\",\"code\":\"invalid_prompt\"}}");
		return 0;
	}
	return 1;
}

static int32_t api_render_chat_if_needed(
	SparkJsonDocument *doc, int32_t root, bool thinking, ApiPromptInput *in)
{
	char *chat_text = 0;
	uint32_t chat_bytes = 0u;
	SparkChatTemplateOutcome out;
	if (in->text || in->prompt || root < 0)
		return 1;
	out = SparkChatTemplateRenderWithSuffix(
		ChatTemplate, doc, root, thinking, &chat_text, &chat_bytes, &in->suffix_off);
	if (out == SPARK_CHAT_TEMPLATE_RENDERED) {
		in->text = chat_text;
		in->bytes = chat_bytes;
		in->chat = 1u;
		return 1;
	}
	if (out == SPARK_CHAT_TEMPLATE_NOT_CHAT)
		return 1;
	{
		char error_body[512];
		SparkJsonDocumentDestroy(doc);
		snprintf(error_body, sizeof(error_body),
			"{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\","
			"\"code\":\"%s\"}}",
			SparkChatTemplateOutcomeMessage(out), SparkChatTemplateOutcomeCode(out));
		send_response(in->fd, out == SPARK_CHAT_TEMPLATE_OUT_OF_MEMORY ? 500 : 400, error_body);
		return 0;
	}
}

static int32_t api_parse_stops_inline(
	const SparkJsonDocument *doc, int32_t root, uint32_t *stops_out, uint32_t *count_out)
{
	int32_t sm = root >= 0 ? SparkJsonFindObjectMember(doc, root, "stop_token_ids") : -1, e;
	uint32_t n, i;
	*count_out = 0u;
	if (sm < 0)
		return 1;
	if (!SparkJsonTokenIsType(doc, sm, SPARK_JSON_TOKEN_ARRAY))
		return 0;
	n = SparkJsonGetArrayElementCount(doc, sm);
	if (n > API_MAX_STOP_TOKENS)
		return 0;
	for (i = 0u, e = SparkJsonGetArrayElementFirst(doc, sm); i < n; ++i) {
		if (e < 0 || SparkJsonGetUInt32(doc, e, &stops_out[i]) != SPARK_STATUS_OK ||
			stops_out[i] >= ApiOutputVocabulary)
			return 0;
		e = SparkJsonGetArrayElementNext(doc, sm, e);
	}
	*count_out = n;
	return 1;
}

static void api_merge_chat_stops(uint32_t chat_request, uint32_t *stops, uint32_t *stop_count)
{
	uint32_t m;
	if (!chat_request)
		return;
	for (m = 0u; m < ChatStopTokenCount; ++m) {
		uint32_t present = 0u, i;
		for (i = 0u; i < *stop_count; ++i)
			present |= (stops[i] == ChatStopTokens[m]) ? 1u : 0u;
		if (!present && *stop_count < API_MAX_STOP_TOKENS)
			stops[(*stop_count)++] = ChatStopTokens[m];
	}
}

typedef struct ApiParsedComp {
	ApiPromptInput in;
	ApiOptions opt;
	ApiToolSchema *tool_schema;
	uint32_t stops[API_MAX_STOP_TOKENS];
	uint32_t stop_count, max_tokens;
} ApiParsedComp;

static void api_parsed_comp_free(ApiParsedComp *pc)
{
	api_prompt_input_free(&pc->in);
	free(pc->tool_schema);
	pc->tool_schema = 0;
}

static int32_t api_find_max_tokens_tok(const SparkJsonDocument *doc, int32_t root)
{
	int32_t mt = root >= 0 ? SparkJsonFindObjectMember(doc, root, "max_tokens") : -1;
	if (spark_json_tok_is_null(doc, mt))
		mt = -1;
	if (mt < 0 && root >= 0)
		mt = SparkJsonFindObjectMember(doc, root, "max_completion_tokens");
	return spark_json_tok_is_null(doc, mt) ? -1 : mt;
}

static int32_t api_parse_max_tokens_opt(const SparkJsonDocument *doc, int32_t root, ApiParsedComp *pc)
{
	int32_t mt = api_find_max_tokens_tok(doc, root);
	if (mt < 0) {
		if (pc->tool_schema )
			pc->max_tokens = 1024u;
		return 1;
	}
	if (SparkJsonGetUInt32(doc, mt, &pc->max_tokens) != SPARK_STATUS_OK)
		return 0;
	return (pc->max_tokens >= 1u && pc->max_tokens <= API_MAX_OUTPUT_TOKENS);
}

static int32_t api_fail_comp_free(
	SparkJsonDocument *doc, ApiParsedComp *pc, const char *ecode, const char *msg)
{
	int32_t code = (ecode && !strcmp(ecode, "seed_unavailable")) ? 500 : 400;
	char buf[512];
	if (doc)
		SparkJsonDocumentDestroy(doc);
	api_parsed_comp_free(pc);
	if (msg) {
		if (ecode)
			api_put_err(buf, sizeof(buf), code == 500 ? "server_error" : "invalid_request_error", ecode, msg);
		send_response(pc->in.fd, code, ecode ? buf : msg);
	}
	return 0;
}

static int32_t api_parse_comp_doc_alloc(char *body, uint32_t body_len, ApiParsedComp *pc)
{
	SparkJsonDocument doc;
	int32_t root;
	bool thinking = false;
	memset(&doc, 0, sizeof(doc));
	if (SparkJsonParseText(body, body_len, &doc) != SPARK_STATUS_OK)
		return api_fail_comp_free(0, pc, 0, "{\"error\":\"invalid json\"}");
	root = SparkJsonGetRootToken(&doc);
	if (!api_parse_prompt_fields(&doc, root, &pc->in))
		return 0;
	if (!api_parse_chat_thinking(&doc, root, &thinking) ||
		((pc->in.text || pc->in.prompt) &&
			SparkJsonFindObjectMember(&doc, root, "chat_template_kwargs") >= 0))
		return api_fail_comp_free(&doc, pc, "invalid_option",
			"chat_template_kwargs applies only to messages and must be exactly {\\\"enable_thinking\\\": boolean}");
	if (!api_render_chat_if_needed(&doc, root, thinking, &pc->in))
		return 0;
	pc->tool_schema = pc->in.chat ? api_tool_schema_parse_alloc(&doc, root) : 0;
	if (!api_parse_stops_inline(&doc, root, pc->stops, &pc->stop_count))
		return api_fail_comp_free(&doc, pc, "invalid_stop_token_ids",
			"stop_token_ids must be an array of at most 16 token ids");
	api_merge_chat_stops(pc->in.chat, pc->stops, &pc->stop_count);
	if (!api_parse_max_tokens_opt(&doc, root, pc))
		return api_fail_comp_free(&doc, pc, 0,
			"{\"error\":{\"message\":\"max_tokens must be an integer from 1 to 131072\","
			"\"type\":\"invalid_request_error\"}}");
	if (!api_parse_serving_options(&doc, root, &pc->opt))
		return api_fail_comp_free(&doc, pc, "invalid_option",
			"stream must be a boolean; priority, deadline_ms and seed must be unsigned integers, "
			"deadline_ms nonzero; temperature must be 0 or between 0.0001 and 2; top_p must be above 0 "
			"and at most 1; top_k must be an unsigned integer of at most 1048576; logprobs must be an "
			"unsigned integer of at most 20");
	SparkJsonDocumentDestroy(&doc);
	return 1;
}

static int32_t api_prepare_comp_prompt(ApiParsedComp *pc)
{
	if (pc->in.text && pc->in.prompt)
		return api_fail_comp_free(0, pc, "ambiguous_prompt",
			"prompt and prompt_token_ids are mutually exclusive");
	if (pc->in.text && !HaveSidecar) {
		send_tokenizer_unavailable(pc->in.fd);
		return api_fail_comp_free(0, pc, 0, 0);
	}
	if (pc->in.text && !api_encode_prompt_alloc(&pc->in, &pc->opt))
		return api_fail_comp_free(0, pc, 0, 0);
	api_maybe_add_periodic_pts(pc->in.prompt_len, &pc->opt);
	if (!pc->in.prompt_len)
		return api_fail_comp_free(0, pc, 0, "{\"error\":\"prompt_token_ids required\"}");
	if (!api_fit_context(pc->in.prompt_len, &pc->max_tokens)) {
		char msg[160];
		snprintf(msg, sizeof(msg),
			"the prompt has %u tokens and this deployment serves %u positions, so no output fits",
			pc->in.prompt_len, __atomic_load_n(&S.context_limit, __ATOMIC_ACQUIRE));
		return api_fail_comp_free(0, pc, "context_length_exceeded", msg);
	}
	if (!api_resolve_seed(&pc->opt))
		return api_fail_comp_free(0, pc, "seed_unavailable", "no entropy for a sampling seed");
	return 1;
}

static int32_t api_req_buffers_alloc(ApiRequest *req, const ApiParsedComp *pc)
{
	int32_t ok = 1;
	req->output_token_ids = malloc((size_t)pc->max_tokens * sizeof(uint32_t));
	req->token_ready_ns = malloc((size_t)pc->max_tokens * sizeof(uint64_t));
	req->tokens_json_capacity =
		(size_t)pc->max_tokens * API_TOKEN_TEXT_BYTES + API_TOKEN_TEXT_BYTES;
	req->tokens_json = malloc(req->tokens_json_capacity);
	if (pc->opt.logprobs )
		req->logprobs = malloc(
			(size_t)pc->max_tokens * pc->opt.logprobs * sizeof(req->logprobs[0]));
	if (pc->stop_count )
		req->stop_tokens = malloc((size_t)pc->stop_count * sizeof(uint32_t));
	if (!req->output_token_ids || !req->token_ready_ns || !req->tokens_json)
		ok = 0;
	if ((pc->opt.logprobs && !req->logprobs) ||
		(pc->stop_count && !req->stop_tokens))
		ok = 0;
	return ok;
}

static ApiRequest *api_request_create(ApiParsedComp *pc)
{
	ApiRequest *req = calloc(1u, sizeof(*req));
	if (!req)
		return 0;
	pthread_mutex_init(&req->mutex, 0);
	pthread_cond_init(&req->cond, 0);
	if (!api_req_buffers_alloc(req, pc)) {
		api_request_destroy(req);
		return 0;
	}
	req->tokens_json[0] = '\0';
	req->started_ms = api_now_ms();
	if (pc->stop_count )
		memcpy(req->stop_tokens, pc->stops, (size_t)pc->stop_count * sizeof(uint32_t));
	req->stop_token_count = pc->stop_count;
	req->stream = pc->opt.stream;
	req->priority = pc->opt.priority;
	req->deadline_ms = pc->opt.deadline_ms ? req->started_ms + pc->opt.deadline_ms : 0u;
	req->temperature = pc->opt.temperature;
	req->seed = pc->opt.seed;
	req->top_p = pc->opt.top_p;
	req->top_k = pc->opt.top_k;
	req->logprob_count = pc->opt.logprobs;
	req->drafts_disabled = pc->opt.drafts_disabled;
	req->cache_point_count = pc->opt.cache_point_count;
	memcpy(req->cache_points, pc->opt.cache_points, sizeof(req->cache_points));
	req->cache_point_min_advance = pc->opt.cache_point_min_advance;
	req->tool_schema = pc->tool_schema;
	req->tool_parse_enabled = pc->tool_schema ? pc->tool_schema->parse_enabled : 0u;
	req->prompt_tokens = pc->in.prompt;
	req->prompt_count = pc->in.prompt_len;
	req->max_tokens = pc->max_tokens;
	pc->in.prompt = 0;
	pc->tool_schema = 0;
	return req;
}

static void handle_completion(int32_t fd, char *body, uint32_t body_len, int32_t chat_format)
{
	ApiParsedComp pc;
	ApiRequest *req;
	memset(&pc, 0, sizeof(pc));
	pc.in.fd = fd;
	pc.max_tokens = 32u;
	if (!api_parse_comp_doc_alloc(body, body_len, &pc) || !api_prepare_comp_prompt(&pc))
		return;
	req = api_request_create(&pc);
	if (!req) {
		api_parsed_comp_free(&pc);
		send_response(fd, 500, "{\"error\":\"oom\"}");
		return;
	}
	pthread_mutex_lock(&S.queue_mutex);
	req->id = __atomic_add_fetch(&S.next_id, 1u, __ATOMIC_ACQ_REL) + 100000u;
	if (S.queue_tail )
		S.queue_tail->next = req;
	else
		S.queue_head = req;
	S.queue_tail = req;
	pthread_mutex_unlock(&S.queue_mutex);
	api_wake_worker();
	if (pc.opt.stream ) {
		if (chat_format && req->tool_parse_enabled )
			api_stream_with_tools_alloc(fd, req);
		else
			api_stream(fd, req, chat_format);
		api_release_request(req);
		return;
	}
	api_await(fd, req, 0u, API_WAIT_DONE);
	if (!req->done)
		api_abandon(req, SPARK_STATUS_INTERNAL_ERROR, 0u);
	if (!req->deadline_expired && !req->status) {
		api_send_completion(fd, req, chat_format);
	} else {
		char err[224];
		send_response(fd, api_failure(req, err, sizeof(err)), err);
	}
	api_release_request(req);
}

#endif
