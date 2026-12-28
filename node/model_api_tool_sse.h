#ifndef MODEL_API_TOOL_SSE_H
#define MODEL_API_TOOL_SSE_H

static int32_t api_send_sse_delta_alloc(
	ApiToolSseState *st, const char *delta_inner, const char *reason, const char *usage)
{
	char sbuf[16384];
	const char *role = "";
	if (st->first_ev)
		role = delta_inner[0] ? "\"role\":\"assistant\"," : "\"role\":\"assistant\"";
	int32_t n = snprintf(sbuf, sizeof(sbuf),
		"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{%s%s},"
		"\"finish_reason\":%s}]%s,\"tokens\":[]}\n\n", role, delta_inner, reason, usage);
	if (n > 0 && (size_t)n < sizeof(sbuf)) {
		st->first_ev = 0u;
		return send_all(st->fd, sbuf, (size_t)n);
	}
	return 0;
}

static int32_t api_send_sse_content_alloc(
	ApiToolSseState *st, const char *s, size_t n, const char *usage)
{
	ApiLocalBuf delta;
	if (!n)
		return 1;
	delta.len = 0u;
	return api_lbuf_push_cstr_alloc(&delta, "\"content\":\"") &&
		api_lbuf_push_esc_alloc(&delta, s, n) &&
		api_lbuf_push_cstr_alloc(&delta, "\"") &&
		api_send_sse_delta_alloc(st, delta.buf, "null", usage);
}

static int32_t api_emit_sse_calls_alloc(
	ApiToolSseState *st, const char *raw, const ApiParsedTools *pt)
{
	char usage[API_USAGE_JSON_BYTES];
	uint32_t i;
	st->req->tool_called = 1u;
	usage[0] = '\0';
	if (st->first_ev )
		api_usage_json(usage, sizeof(usage), st->req);
	if (pt->prefix_bytes > 0u &&
		!api_send_sse_content_alloc(st, raw, pt->prefix_bytes, usage))
		return 0;
	for (i = 0u; i < pt->call_count; i++) {
		ApiDynBuf delta = {0, 0u, 0u};
		int32_t ok;
		usage[0] = '\0';
		if (st->first_ev )
			api_usage_json(usage, sizeof(usage), st->req);
		ok = api_dyn_push_cstr(&delta, "\"content\":null,\"tool_calls\":[") &&
			api_append_one_tool_call(&delta, st->req->id, i, &pt->calls[i], 1) &&
			api_dyn_push_cstr(&delta, "]") &&
			api_send_sse_delta_alloc(st, delta.bytes, "null", usage);
		api_dyn_buf_free(&delta);
		if (!ok)
			return 0;
	}
	api_usage_json(usage, sizeof(usage), st->req);
	return api_send_sse_delta_alloc(st, "", "\"tool_calls\"", usage);
}

static int32_t api_flush_plain_prefix_alloc(ApiToolSseState *st)
{
	size_t ready, scan;
	char usage[API_USAGE_JSON_BYTES];
	if (st->hold_tag || st->raw.length <= st->emitted)
		return 1;
	ready = st->emitted + api_utf8_complete(
		st->raw.bytes + st->emitted, (uint32_t)(st->raw.length - st->emitted));
	if (!st->emitted) {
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
	if (st->first_ev ) {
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
	const char *rem = st->raw.bytes ? st->raw.bytes + st->emitted : "";
	size_t rem_len = st->raw.length > st->emitted ? st->raw.length - st->emitted : 0u;
	int32_t ok;
	if (rem_len > 0u && api_tool_parse_alloc(st->req->tool_schema, rem, (uint32_t)rem_len, &pt)) {
		ok = api_emit_sse_calls_alloc(st, rem, &pt);
		api_parsed_tools_free(&pt);
		return ok && send_all(st->fd, done, sizeof(done) - 1u);
	}
	usage[0] = '\0';
	if (st->first_ev )
		api_usage_json(usage, sizeof(usage), st->req);
	ok = api_send_sse_content_alloc(st, rem, rem_len, usage);
	api_usage_json(usage, sizeof(usage), st->req);
	snprintf(reason, sizeof(reason), "\"%s\"", api_finish_reason(st->req));
	return ok &&
		api_send_sse_delta_alloc(st, "", reason, usage) &&
		send_all(st->fd, done, sizeof(done) - 1u);
}

static void api_stream_close_bufs(ApiToolSseState *st)
{
#ifdef API_HAS_STREAM_POOL
	api_stream_bufs_free(&st->stream);
#else
	free(st->stream.pending);
	free(st->stream.piece);
	free(st->stream.escaped);
	free(st->stream.event);
#endif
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
	if (!req->done && !req->submitted)
		api_abandon(req, SPARK_STATUS_INTERNAL_ERROR, 0u);
	if (req->deadline_expired || req->status ) {
		send_response(fd, api_failure(req, error, sizeof(error)), error);
		return;
	}
	alive = api_stream_open(fd, &st.stream, req);
	while (alive ) {
		uint32_t count;
		api_await(fd, req, st.stream.sent_tokens, API_WAIT_TOKENS);
		count = api_stream_take(req, &st.stream, tokens);
		if (!count && (req->done || !S.running))
			break;
		alive = api_decode_batch_into_raw(&st, tokens, count);
	}
	if (!req->done)
		api_abandon(req, alive ? SPARK_STATUS_INTERNAL_ERROR : SPARK_STATUS_IO_ERROR, 0u);
	if (alive && (req->deadline_expired || req->status )) {
		char ev[240];
		api_failure(req, error, sizeof(error));
		snprintf(ev, sizeof(ev), "data: %s\n\n", error);
		send_all(fd, ev, strlen(ev));
	} else if (alive ) {
		api_finish_tool_stream_alloc(&st);
	}
	api_stream_close_bufs(&st);
}

#endif
