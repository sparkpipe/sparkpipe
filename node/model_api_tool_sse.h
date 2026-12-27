#ifndef MODEL_API_TOOL_SSE_H
#define MODEL_API_TOOL_SSE_H

static int32_t api_send_sse_delta_alloc(
	ApiToolSseState *st, const char *delta_inner, const char *reason, const char *usage)
{
	ApiDynBuf ev = {0, 0u, 0u};
	int32_t ok = api_dyn_push_cstr(&ev,
		"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{");
	if (ok != 0 && st->first_ev != 0u)
		ok = api_dyn_push_cstr(&ev,
			delta_inner[0] != '\0' ? "\"role\":\"assistant\"," : "\"role\":\"assistant\"");
	ok = ok != 0 && api_dyn_push_cstr(&ev, delta_inner) &&
		api_dyn_push_cstr(&ev, "},\"finish_reason\":") &&
		api_dyn_push_cstr(&ev, reason) &&
		api_dyn_push_cstr(&ev, "}]") &&
		api_dyn_push_cstr(&ev, usage) &&
		api_dyn_push_cstr(&ev, ",\"tokens\":[]}\n\n");
	if (ok != 0) {
		st->first_ev = 0u;
		ok = send_all(st->fd, ev.bytes, ev.length);
	}
	api_dyn_buf_free(&ev);
	return ok;
}

static int32_t api_send_sse_content_alloc(
	ApiToolSseState *st, const char *s, size_t n, const char *usage)
{
	ApiDynBuf delta = {0, 0u, 0u};
	int32_t ok;
	if (n == 0u)
		return 1;
	ok = api_dyn_push_cstr(&delta, "\"content\":\"") &&
		api_dyn_push_escaped(&delta, s, n) &&
		api_dyn_push_cstr(&delta, "\"") &&
		api_send_sse_delta_alloc(st, delta.bytes, "null", usage);
	api_dyn_buf_free(&delta);
	return ok;
}

static int32_t api_emit_sse_calls_alloc(
	ApiToolSseState *st, const char *raw, const ApiParsedTools *pt)
{
	char usage[API_USAGE_JSON_BYTES];
	uint32_t i;
	st->req->tool_called = 1u;
	usage[0] = '\0';
	if (st->first_ev != 0u)
		api_usage_json(usage, sizeof(usage), st->req);
	if (pt->prefix_bytes > 0u &&
		!api_send_sse_content_alloc(st, raw, pt->prefix_bytes, usage))
		return 0;
	for (i = 0u; i < pt->call_count; i++) {
		ApiDynBuf delta = {0, 0u, 0u};
		int32_t ok;
		usage[0] = '\0';
		if (st->first_ev != 0u)
			api_usage_json(usage, sizeof(usage), st->req);
		ok = api_dyn_push_cstr(&delta, "\"content\":null,\"tool_calls\":[") &&
			api_append_one_tool_call(&delta, st->req->id, i, &pt->calls[i], 1) &&
			api_dyn_push_cstr(&delta, "]") &&
			api_send_sse_delta_alloc(st, delta.bytes, "null", usage);
		api_dyn_buf_free(&delta);
		if (ok == 0)
			return 0;
	}
	api_usage_json(usage, sizeof(usage), st->req);
	return api_send_sse_delta_alloc(st, "", "\"tool_calls\"", usage);
}

static int32_t api_flush_plain_prefix_alloc(ApiToolSseState *st)
{
	size_t ready;
	size_t scan;
	char usage[API_USAGE_JSON_BYTES];
	if (st->hold_tag != 0u || st->raw.length <= st->emitted)
		return 1;
	ready = st->emitted + api_utf8_complete(
		st->raw.bytes + st->emitted, (uint32_t)(st->raw.length - st->emitted));
	if (st->emitted == 0u) {
		scan = 0u;
		while (scan < ready && api_is_ws(st->raw.bytes[scan]))
			scan++;
		if (scan == ready)
			return 1;
	}
	for (scan = st->emitted; scan < ready; scan++) {
		if (st->raw.bytes[scan] == '<') {
			st->hold_tag = 1u;
			ready = scan;
			break;
		}
	}
	if (ready <= st->emitted)
		return 1;
	usage[0] = '\0';
	if (st->first_ev != 0u) {
		ApiUsageCounts u = {st->req->prompt_count, st->stream.sent_tokens,
			st->stream.cached_tokens, st->stream.matched_tokens,
			st->stream.restore_wait_ns, st->stream.background_wait_ns};
		api_usage_counts_json(usage, sizeof(usage), &u);
	}
	if (!api_send_sse_content_alloc(st, st->raw.bytes + st->emitted, ready - st->emitted, usage))
		return 0;
	st->emitted = ready;
	return 1;
}

static int32_t api_finish_tool_stream_alloc(ApiToolSseState *st)
{
	static const char done[] = "data: [DONE]\n\n";
	ApiParsedTools pt;
	char usage[API_USAGE_JSON_BYTES];
	char reason[24];
	const char *rem = st->raw.bytes != 0 ? st->raw.bytes + st->emitted : "";
	size_t rem_len = st->raw.length > st->emitted ? st->raw.length - st->emitted : 0u;
	int32_t ok;
	if (rem_len > 0u && api_tool_parse_alloc(st->req->tool_schema, rem, (uint32_t)rem_len, &pt)) {
		ok = api_emit_sse_calls_alloc(st, rem, &pt);
		api_parsed_tools_free(&pt);
		return ok != 0 && send_all(st->fd, done, sizeof(done) - 1u);
	}
	usage[0] = '\0';
	if (st->first_ev != 0u)
		api_usage_json(usage, sizeof(usage), st->req);
	ok = api_send_sse_content_alloc(st, rem, rem_len, usage);
	api_usage_json(usage, sizeof(usage), st->req);
	(void)snprintf(reason, sizeof(reason), "\"%s\"", api_finish_reason(st->req));
	return ok != 0 &&
		api_send_sse_delta_alloc(st, "", reason, usage) &&
		send_all(st->fd, done, sizeof(done) - 1u);
}

static void api_stream_close_bufs(ApiToolSseState *st)
{
	api_arena_release(st->stream.pending);
	api_arena_release(st->stream.piece);
	api_arena_release(st->stream.escaped);
	api_arena_release(st->stream.event);
	api_dyn_buf_free(&st->raw);
}

static int32_t api_decode_batch_into_raw(ApiToolSseState *st, const uint32_t *tokens, uint32_t count)
{
	uint32_t i;
	for (i = 0u; HaveSidecar && i < count; i++) {
		uint32_t bytes = 0u;
		if (SparkTokenizerSidecarDecodeText(&Sidecar, tokens + i, 1u, 0, 0u, 0u,
			st->stream.piece, st->stream.piece_capacity, &bytes) != SPARK_STATUS_OK ||
			!api_dyn_push_bytes(&st->raw, st->stream.piece, bytes))
			return 0;
	}
	return api_flush_plain_prefix_alloc(st);
}

static void api_stream_with_tools_alloc(int32_t fd, ApiRequest *req)
{
	ApiToolSseState st;
	uint32_t tokens[API_STREAM_BATCH_TOKENS];
	char error[224];
	int32_t alive;
	memset(&st, 0, sizeof(st));
	st.fd = fd;
	st.req = req;
	st.first_ev = 1u;
	api_await(fd, req, 0u, API_WAIT_ADMISSION);
	if (req->done == 0 && req->submitted == 0)
		api_abandon(req, SPARK_STATUS_INTERNAL_ERROR, 0u);
	if (req->deadline_expired != 0u || req->status != 0u) {
		send_response(fd, api_failure(req, error, sizeof(error)), error);
		return;
	}
	alive = api_stream_open(fd, &st.stream, req);
	while (alive != 0) {
		uint32_t count;
		api_await(fd, req, st.stream.sent_tokens, API_WAIT_TOKENS);
		count = api_stream_take(req, &st.stream, tokens);
		if (count == 0u && (req->done != 0 || S.running == 0))
			break;
		alive = api_decode_batch_into_raw(&st, tokens, count);
	}
	if (req->done == 0)
		api_abandon(req, alive != 0 ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_IO_ERROR, 0u);
	if (alive != 0 && (req->deadline_expired != 0u || req->status != 0u)) {
		char ev[240];
		(void)api_failure(req, error, sizeof(error));
		(void)snprintf(ev, sizeof(ev), "data: %s\n\n", error);
		(void)send_all(fd, ev, strlen(ev));
	} else if (alive != 0) {
		(void)api_finish_tool_stream_alloc(&st);
	}
	api_stream_close_bufs(&st);
}

#endif
