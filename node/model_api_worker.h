#ifndef MODEL_API_WORKER_H
#define MODEL_API_WORKER_H

#include "model_api_types.h"

static void api_logf(const char *format, ...)
{
	va_list args;
	flockfile(stderr);
	fprintf(stderr, "model_api[%s] ", ApiBootTag);
	va_start(args, format);
	vfprintf(stderr, format, args);
	va_end(args);
	fputc('\n', stderr);
	fflush(stderr);
	funlockfile(stderr);
}

static uint64_t api_now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static uint64_t api_raise_open_files(void)
{
	struct rlimit limit;
	if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
		return 0u;
	if (limit.rlim_cur < limit.rlim_max) {
		struct rlimit raised = limit;
		raised.rlim_cur = limit.rlim_max;
		if (setrlimit(RLIMIT_NOFILE, &raised) != 0 && limit.rlim_max == RLIM_INFINITY) {
			raised.rlim_cur = (rlim_t)1048576u;
			while (raised.rlim_cur > limit.rlim_cur && setrlimit(RLIMIT_NOFILE, &raised) != 0)
				raised.rlim_cur /= 2u;
		}
	}
	if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
		return 0u;
	return (uint64_t)limit.rlim_cur;
}

static uint64_t api_io_timeout_ms(void)
{
	const char *env = getenv("SPARKPIPE_API_IO_TIMEOUT_MS");
	char *end = 0;
	uint64_t v;
	if (!env || env[0] == '\0')
		return (uint64_t)API_IO_TIMEOUT_SECONDS * 1000u;
	v = (uint64_t)strtoull(env, &end, 10);
	if (end == env || *end != '\0' || v < 20u)
		return (uint64_t)API_IO_TIMEOUT_SECONDS * 1000u;
	return v > 300000u ? 300000u : v;
}

static void api_set_sock_timeout(int32_t fd, uint64_t ms)
{
	uint64_t clamped = ms ? ms : 1u;
	struct timeval tv;
	tv.tv_sec = (time_t)(clamped / 1000u);
	tv.tv_usec = (suseconds_t)((clamped % 1000u) * 1000u);
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void api_cfg_client_sock(int32_t fd)
{
	int32_t on = 1;
	(void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
	api_set_sock_timeout(fd, api_io_timeout_ms());
}

static int32_t api_accept(int32_t srv)
{
	static uint32_t starved;
	for (;;) {
		int32_t cfd = (int32_t)accept(srv, 0, 0);
		struct timespec pause = {0, (int32_t)API_ACCEPT_BACKOFF_MS * 1000000};
		if (cfd >= 0) {
			api_cfg_client_sock(cfd);
			if (starved)
				api_logf("accept recovered after %u retries", starved);
			starved = 0u;
			return cfd;
		}
		if (errno == EINTR || errno == ECONNABORTED)
			continue;
		if (starved++ == 0u)
			api_logf("accept failed: %s; the API retries every %u ms and keeps serving "
				"the connections it holds", strerror(errno), API_ACCEPT_BACKOFF_MS);
		nanosleep(&pause, 0);
	}
}

static void api_term_signal(int32_t signal_number)
{
	const char line[] = "model_api api_exit reason=signal\n";
	uint8_t value = 1u;
	ssize_t written;
	(void)signal_number;
	if (!api_worker_started || api_stop_requested) {
		written = write(2, line, sizeof(line) - 1u);
		(void)written;
		_exit(0);
	}
	api_stop_requested = 1;
	alarm(API_STOP_BOUND_SECONDS);
	written = write(S.wake_fds[1], &value, sizeof(value));
	(void)written;
}

static void api_stop_bound_signal(int32_t signal_number)
{
	const char line[] =
		"model_api api_exit reason=signal drained=0 bound=1: "
		"the worker was still inside an engine call when the stop bound expired\n";
	ssize_t written;
	(void)signal_number;
	written = write(2, line, sizeof(line) - 1u);
	(void)written;
	_exit(0);
}

static const char *api_finish_reason(const ApiRequest *req)
{
	if (req->tool_called)
		return "tool_calls";
	return req->output_token_count >= req->max_tokens ? "length" : "stop";
}

static const char *api_identity(const char *value)
{
	return value ? value : "";
}

static const SparkModelServingAdapterDescriptor *api_adapter_desc(void)
{
	return S.engine ? SparkModelBatchEngineGetAdapterDescriptor(S.engine) : 0;
}

static void api_log_request_header(
	const ApiRequest *req, const SparkModelServingAdapterDescriptor *ad, const char *sha)
{
	uint64_t fp = S.engine ? SparkModelBatchEngineSessionFingerprint(S.engine) : 0u;
	const char *reason = (!req->status && !req->deadline_expired)
		? api_finish_reason(req) : "error";
	fprintf(stderr,
		"{\"event\":\"request_measurements\",\"boot_pid\":%" PRId32 ",\"request_id\":%" PRIu64
		",\"status\":%u,\"engine_completed\":%u,\"accepted_ns\":%" PRIu64
		",\"first_dispatch_ns\":%" PRIu64 ",\"stale_prefix_recomputes\":%u"
		",\"prompt_tokens\":%u,\"cached_prompt_tokens\":%u,\"matched_prompt_tokens\":%u"
		",\"restore_wait_ns\":%" PRIu64 ",\"background_wait_ns\":%" PRIu64
		",\"prompt_sha256\":\"%s\",\"adapter_id\":\"%s\",\"model_id\":\"%s\""
		",\"model_revision\":\"%s\",\"driver_program\":\"%s\""
		",\"driver_artifact_sha256\":\"%s\",\"session_fingerprint\":%" PRIu64
		",\"priority\":%u,\"deadline_expired\":%u,\"stream\":%u,\"temperature\":%.9g"
		",\"seed\":%" PRIu64 ",\"top_p\":%.9g,\"top_k\":%u,\"logprobs\":%u"
		",\"finish_reason\":\"%s\",\"tokens\":[",
		(int32_t)getpid(), req->id, req->status, req->engine_completed,
		req->accepted_ns, req->first_dispatch_ns, req->stale_prefix_recompute_count,
		req->prompt_count, req->cached_prompt_token_count, req->matched_prompt_token_count,
		req->restore_wait_ns, req->background_wait_ns, sha,
		api_identity(ad ? ad->adapter_id : 0),
		api_identity(ad ? ad->model_id : 0),
		api_identity(ad ? ad->model_revision : 0),
		api_identity(ad ? ad->driver_program_name : 0),
		api_identity(ad ? ad->artifact_sha256 : 0), fp,
		req->priority, req->deadline_expired, req->stream, (double)req->temperature,
		req->seed, (double)req->top_p, req->top_k, req->logprob_count, reason);
}

static void api_log_request_measurements(const ApiRequest *request)
{
	const SparkModelServingAdapterDescriptor *adapter = api_adapter_desc();
	char prompt_sha256[SPARK_SHA256_HEX_BYTES];
	size_t prompt_bytes = (size_t)request->prompt_count * sizeof(uint32_t);
	uint32_t index;
	if (SparkSha256Bytes(request->prompt_tokens, prompt_bytes, prompt_sha256) != SPARK_STATUS_OK)
		prompt_sha256[0] = '\0';
	flockfile(stderr);
	api_log_request_header(request, adapter, prompt_sha256);
	for (index = 0u; index < request->output_token_count; index++) {
		fprintf(stderr, "%s[%u,%" PRIu64 "]", !index ? "" : ",",
			request->output_token_ids[index], request->token_ready_ns[index]);
	}
	fputs("]", stderr);
	if (HaveQuantArm) {
		fprintf(stderr,
			",\"arm_id\":\"%s\",\"arm_digest\":\"%s\",\"arm_kv\":\"%s\",\"pack_set_sha256\":\"%s\"",
			QuantArm.arm_id, QuantArm.arm_digest, QuantArm.kv_text, QuantArm.pack_set_sha256);
	}
	fputs("}\n", stderr);
	funlockfile(stderr);
}

static void api_request_destroy(ApiRequest *req)
{
	pthread_mutex_destroy(&req->mutex);
	pthread_cond_destroy(&req->cond);
	free(req->stop_tokens);
	free(req->prompt_tokens);
	free(req->output_token_ids);
	free(req->token_ready_ns);
	free(req->tokens_json);
	free(req->logprobs);
	free(req->tool_schema);
	free(req);
}

static void api_refresh_queue_tail(void)
{
	ApiRequest *pred = S.queue_head;
	S.queue_tail = 0;
	while (pred) {
		S.queue_tail = pred;
		pred = pred->next;
	}
}

static void api_queue_unlink(ApiRequest *req)
{
	ApiRequest **pp = &S.queue_head;
	while (*pp && *pp != req)
		pp = &(*pp)->next;
	if (*pp == 0)
		return;
	*pp = req->next;
	if (S.queue_tail == req)
		api_refresh_queue_tail();
	req->next = 0;
}

static void api_log_engine_measurements(void);

static void api_record_event_token(ApiRequest *r, const SparkModelBatchEvent *ev)
{
	int32_t is_stop = (ev->flags & SPARK_MODEL_BATCH_EVENT_FLAG_STOP_TOKEN) != 0u ? 1 : 0;
	if (is_stop || r->output_token_count >= r->max_tokens)
		return;
	if (r->tokens_json_len + API_TOKEN_TEXT_BYTES >= r->tokens_json_capacity)
		return;
	r->tokens_json_len += (uint32_t)snprintf(
		r->tokens_json + r->tokens_json_len,
		r->tokens_json_capacity - r->tokens_json_len,
		"%s%u", r->tokens_json_len ? "," : "", ev->token_id);
	r->token_ready_ns[r->output_token_count] = ev->monotonic_ns;
	if (r->logprob_count) {
		size_t off = (size_t)r->output_token_count * r->logprob_count;
		memcpy(r->logprobs + off, ev->logprobs, (size_t)r->logprob_count * sizeof(r->logprobs[0]));
	}
	r->output_token_ids[r->output_token_count++] = ev->token_id;
	if (!S.batching_events) {
		pthread_mutex_lock(&r->mutex);
		r->published_token_count = r->output_token_count;
		pthread_cond_signal(&r->cond);
		pthread_mutex_unlock(&r->mutex);
	}
}

static void api_record_event_terminal(ApiRequest *r, const SparkModelBatchEvent *ev)
{
	pthread_mutex_lock(&r->mutex);
	r->published_token_count = r->output_token_count;
	r->status = ev->status;
	r->engine_completed = ev->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED ? 1u : 0u;
	r->done = 1;
	if (!r->served_counted) {
		r->served_counted = 1u;
		(void)__atomic_add_fetch(&S.served, 1u, __ATOMIC_RELEASE);
	}
	pthread_cond_signal(&r->cond);
	pthread_mutex_unlock(&r->mutex);
}

static void api_event(void *ctx, const SparkModelBatchEvent *ev)
{
	ApiRequest *r;
	int32_t terminal;
	(void)ctx;
	if (!ev)
		return;
	terminal = (ev->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_COMPLETED ||
		ev->kind == SPARK_MODEL_BATCH_EVENT_ERROR) ? 1 : 0;
	if (terminal)
		api_log_engine_measurements();
	__atomic_store_n(&S.last_activity_ms, api_now_ms(), __ATOMIC_RELEASE);
	pthread_mutex_lock(&S.queue_mutex);
	for (r = S.queue_head; r; r = r->next) {
		if (r->id != ev->request_id)
			continue;
		r->cached_prompt_token_count = ev->cached_prompt_token_count;
		r->matched_prompt_token_count = ev->matched_prompt_token_count;
		r->restore_wait_ns = ev->restore_wait_ns;
		r->background_wait_ns = ev->background_wait_ns;
		r->first_dispatch_ns = ev->first_dispatch_ns;
		r->stale_prefix_recompute_count = ev->stale_prefix_recompute_count;
		if (ev->kind == SPARK_MODEL_BATCH_EVENT_REQUEST_ACCEPTED)
			r->accepted_ns = ev->monotonic_ns;
		if (ev->kind == SPARK_MODEL_BATCH_EVENT_TOKEN)
			api_record_event_token(r, ev);
		if (terminal)
			api_record_event_terminal(r, ev);
		break;
	}
	pthread_mutex_unlock(&S.queue_mutex);
}

static void api_orphan_cancel_after_submit(ApiRequest *r)
{
	SparkModelBatchRequestHandle orphan_handle = 0;
	pthread_mutex_lock(&S.queue_mutex);
	if (r->orphaned)
		orphan_handle = r->handle;
	pthread_mutex_unlock(&S.queue_mutex);
	if (orphan_handle)
		(void)SparkModelBatchEngineCancel(S.engine, orphan_handle);
}

static void api_wake_worker(void)
{
	uint8_t value = 1u;
	ssize_t written;
	do {
		written = write(S.wake_fds[1], &value, sizeof(value));
	} while (written < 0 && errno == EINTR);
	if (written != (ssize_t)sizeof(value) && errno != EAGAIN && errno != EWOULDBLOCK) {
		api_logf("worker wake failed errno=%d", errno);
		_exit(1);
	}
}

static void api_drain_worker_wake(void)
{
	uint8_t values[64];
	ssize_t received;
	do {
		received = read(S.wake_fds[0], values, sizeof(values));
	} while (received > 0 || (received < 0 && errno == EINTR));
}

static void api_cancel_queued(void)
{
	for (;;) {
		ApiRequest *request;
		SparkModelBatchRequestHandle handle;
		pthread_mutex_lock(&S.queue_mutex);
		for (request = S.queue_head; request; request = request->next) {
			if (request->cancel_pending && request->submitted)
				break;
		}
		if (!request) {
			pthread_mutex_unlock(&S.queue_mutex);
			return;
		}
		handle = request->handle;
		request->cancel_pending = 0u;
		request->inflight = 1;
		pthread_mutex_unlock(&S.queue_mutex);
		(void)SparkModelBatchEngineCancel(S.engine, handle);
		pthread_mutex_lock(&S.queue_mutex);
		request->inflight = 0;
		pthread_mutex_unlock(&S.queue_mutex);
	}
}

static uint32_t api_before(const ApiRequest *a, const ApiRequest *b)
{
	uint64_t da = a->deadline_ms ? a->deadline_ms : UINT64_MAX;
	uint64_t db = b->deadline_ms ? b->deadline_ms : UINT64_MAX;
	if (a->priority != b->priority)
		return a->priority > b->priority ? 1u : 0u;
	if (da != db)
		return da < db ? 1u : 0u;
	return a->id < b->id ? 1u : 0u;
}

static uint32_t api_req_selectable(const ApiRequest *r)
{
	return (!r->done && !r->submitted && !r->inflight) ? 1u : 0u;
}

static uint32_t api_pick_pending(ApiRequest **pending, uint32_t capacity)
{
	uint32_t count = 0u;
	while (count < capacity) {
		ApiRequest *best = 0;
		ApiRequest *req;
		for (req = S.queue_head; req; req = req->next) {
			if (api_req_selectable(req) != 0u && (!best || api_before(req, best) != 0u))
				best = req;
		}
		if (!best)
			break;
		best->inflight = 1;
		pending[count++] = best;
	}
	return count;
}

static void api_reap_orphans(void)
{
	ApiRequest *victim;
	ApiRequest *next;
	ApiRequest *reaped = 0;
	pthread_mutex_lock(&S.queue_mutex);
	for (victim = S.queue_head; victim; victim = next) {
		int32_t waiting_cancel;
		next = victim->next;
		waiting_cancel = (victim->cancel_pending && victim->submitted) ? 1 : 0;
		if (!victim->orphaned || victim->inflight || waiting_cancel)
			continue;
		api_queue_unlink(victim);
		victim->next = reaped;
		reaped = victim;
	}
	pthread_mutex_unlock(&S.queue_mutex);
	for (victim = reaped; victim; victim = next) {
		next = victim->next;
		api_log_request_measurements(victim);
		api_request_destroy(victim);
	}
}

static void api_fill_submit_req(SparkModelBatchSubmitRequest *sub, const ApiRequest *r)
{
	memset(sub, 0, sizeof(*sub));
	sub->abi_version = SPARK_MODEL_BATCH_ENGINE_ABI_VERSION;
	sub->descriptor_bytes = (uint32_t)sizeof(*sub);
	sub->request_id = r->id;
	sub->sequence_id = r->id;
	sub->priority = r->priority;
	sub->deadline_ns = r->deadline_ms ? r->deadline_ms * UINT64_C(1000000) : 0u;
	sub->temperature = r->temperature;
	sub->seed = r->seed;
	sub->top_p = r->top_p;
	sub->top_k = r->top_k;
	sub->logprobs = r->logprob_count;
	sub->drafts_disabled = r->drafts_disabled;
	sub->cache_point_count = r->cache_point_count;
	memcpy(sub->cache_points, r->cache_points, sizeof(sub->cache_points));
	sub->cache_point_min_advance = r->cache_point_min_advance;
	sub->stop_token_count = r->stop_token_count;
	sub->stop_token_ids = r->stop_tokens;
	sub->output_token_budget = r->max_tokens;
	sub->prompt_token_ids = r->prompt_tokens;
	sub->prompt_token_count = r->prompt_count;
}

static uint32_t api_submit(ApiRequest *r)
{
	SparkModelBatchSubmitRequest sub;
	SparkModelBatchRequestHandle h = 0;
	SparkStatus st;
	api_fill_submit_req(&sub, r);
	st = SparkModelBatchEngineReopenAdmission(S.engine);
	r->engine_latched = st != SPARK_STATUS_OK ? 1u : 0u;
	if (st == SPARK_STATUS_OK)
		st = SparkModelBatchEngineSubmit(S.engine, &sub, &h);
	pthread_mutex_lock(&S.queue_mutex);
	if (st == SPARK_STATUS_OK) {
		r->submitted = 1;
		r->handle = h;
	} else if (st != SPARK_STATUS_BUSY) {
		r->status = (uint32_t)st;
		r->done = 1;
	}
	pthread_mutex_lock(&r->mutex);
	pthread_cond_signal(&r->cond);
	pthread_mutex_unlock(&r->mutex);
	pthread_mutex_unlock(&S.queue_mutex);
	api_orphan_cancel_after_submit(r);
	return st == SPARK_STATUS_BUSY ? 1u : 0u;
}

static uint32_t api_submit_pending(void)
{
	ApiRequest *pending[API_MAX_INFLIGHT];
	uint32_t count;
	uint32_t index;
	uint32_t busy = 0u;
	pthread_mutex_lock(&S.queue_mutex);
	count = api_pick_pending(pending, API_MAX_INFLIGHT);
	pthread_mutex_unlock(&S.queue_mutex);
	for (index = 0u; index < count; index++) {
		if (!pending[index]->done && !busy)
			busy = api_submit(pending[index]);
		pthread_mutex_lock(&S.queue_mutex);
		pending[index]->inflight = 0;
		pthread_mutex_unlock(&S.queue_mutex);
	}
	return busy;
}

static void api_write_seq_atomic(const char *root, uint64_t session, uint64_t next_sub)
{
	char seq_path[1024];
	char tmp_path[1024];
	char buf[64];
	int32_t len, fd, sync_ok, off = 0;
	if (snprintf(seq_path, sizeof(seq_path), "%s/api_submission.seq", root) >= (int32_t)sizeof(seq_path) ||
		snprintf(tmp_path, sizeof(tmp_path), "%s/.api_submission.seq.tmp.%" PRId32,
			root, (int32_t)getpid()) >= (int32_t)sizeof(tmp_path))
		return;
	len = snprintf(buf, sizeof(buf), "%" PRIu64 " %" PRIu64 "\n", session, next_sub);
	if (len <= 0 || len >= (int32_t)sizeof(buf))
		return;
	fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
	if (fd < 0)
		return;
	while (off < len) {
		ssize_t n = write(fd, buf + off, (size_t)(len - off));
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			close(fd);
			remove(tmp_path);
			return;
		}
		off += (int32_t)n;
	}
	sync_ok = fsync(fd) == 0;
	if (close(fd) != 0 || !sync_ok || rename(tmp_path, seq_path) != 0)
		remove(tmp_path);
}

static void api_save_sequence(void)
{
	uint64_t now_ms = api_now_ms();
	if (now_ms - S.seq_saved_ms < API_SEQUENCE_SAVE_MS)
		return;
	api_write_seq_atomic(S.runtime_root,
		SparkModelBatchEngineSessionFingerprint(S.engine),
		SparkModelBatchEnginePeekSubmissionId(S.engine));
	S.seq_saved_ms = now_ms;
}

static int32_t api_poll_timeout(uint32_t busy)
{
	uint64_t deadline_ns = SparkModelBatchEngineNextProgressNs(S.engine);
	uint64_t deadline_ms = deadline_ns / UINT64_C(1000000) +
		(deadline_ns % UINT64_C(1000000) != 0u ? 1u : 0u);
	uint64_t save_ms = S.seq_saved_ms + API_SEQUENCE_SAVE_MS;
	uint64_t now_ms = api_now_ms();
	int32_t timeout_ms;
	if (!deadline_ms || save_ms < deadline_ms)
		deadline_ms = save_ms;
	if (deadline_ms > now_ms + API_HEALTH_REFRESH_MS)
		deadline_ms = now_ms + API_HEALTH_REFRESH_MS;
	timeout_ms = deadline_ms <= now_ms ? 0 : (int32_t)(deadline_ms - now_ms);
	return (busy && timeout_ms > API_BUSY_RETRY_MS) ? API_BUSY_RETRY_MS : timeout_ms;
}

static void api_poll_engine(uint32_t busy)
{
	SparkModelResidentClientPollDescriptor fds[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS];
	struct pollfd pfds[SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS + 1u];
	uint32_t count = 0u;
	uint32_t index;
	SparkStatus status = SparkModelBatchEngineGetPollDescriptors(
		S.engine, fds, SPARK_MODEL_BATCH_ENGINE_MAX_POLL_DESCRIPTORS, &count);
	if (status != SPARK_STATUS_OK) {
		api_logf("worker poll descriptors failed status=%u", (uint32_t)status);
		_exit(1);
	}
	for (index = 0u; index < count; index++) {
		int16_t rd = (fds[index].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_READ) != 0u ? POLLIN : 0;
		int16_t wr = (fds[index].events & SPARK_MODEL_RESIDENT_CLIENT_POLL_WRITE) != 0u ? POLLOUT : 0;
		pfds[index].fd = fds[index].fd;
		pfds[index].events = (int16_t)(rd | wr);
		pfds[index].revents = 0;
	}
	pfds[count].fd = S.wake_fds[0];
	pfds[count].events = POLLIN;
	pfds[count].revents = 0;
	if (poll(pfds, (nfds_t)count + 1u, api_poll_timeout(busy)) < 0 && errno != EINTR) {
		api_logf("worker poll failed errno=%d", errno);
		_exit(1);
	}
}

static void api_log_engine_measurements(void)
{
	static uint64_t logged_terminals;
	static uint64_t logged_rejections;
	SparkModelBatchEngineView v;
	uint64_t terminals;
	if (!S.engine || SparkModelBatchEngineGetView(S.engine, &v) != SPARK_STATUS_OK)
		return;
	terminals = v.completed_request_count + v.cancelled_request_count;
	if (terminals == logged_terminals && v.rejected_lane_count == logged_rejections)
		return;
	logged_terminals = terminals;
	logged_rejections = v.rejected_lane_count;
	flockfile(stderr);
	fprintf(stderr,
		"{\"event\":\"engine_measurements\",\"boot_pid\":%" PRId32 ",\"completed\":%" PRIu64
		",\"cancelled\":%" PRIu64 ",\"first_tokens\":%" PRIu64 ",\"queue_ns_total\":%" PRIu64
		",\"prefill_ns_total\":%" PRIu64 ",\"ttft_ns_total\":%" PRIu64
		",\"ttft_ns_maximum\":%" PRIu64 ",\"prefix_hits\":%" PRIu64
		",\"prefix_misses\":%" PRIu64 ",\"prefix_hit_tokens\":%" PRIu64
		",\"stale_prefix_recomputes\":%" PRIu64 ",\"stale_prefix_isolations\":%" PRIu64
		",\"rejected_lanes\":%" PRIu64 ",\"rejected_waves_busy\":%" PRIu64
		",\"rejected_waves_not_found\":%" PRIu64
		",\"rejected_waves_validation_failed\":%" PRIu64
		",\"rejected_waves_io_error\":%" PRIu64 ",\"prefix_index_saves\":%" PRIu64
		",\"prefix_index_save_failures\":%" PRIu64 ",\"prefix_index_write_ns\":%" PRIu64
		",\"prefix_index_write_ns_max\":%" PRIu64 ",\"prefix_index_export_ns_max\":%" PRIu64
		",\"prefix_index_loaded\":%" PRIu64 ",\"prefix_index_refused\":%" PRIu64
		",\"prefix_index_reimported\":%" PRIu64 ",\"verify_lanes\":%" PRIu64
		",\"draft_tokens\":%" PRIu64 ",\"accepted_draft_tokens\":%" PRIu64
		",\"tree_frames\":%" PRIu64 ",\"tree_branch_frames\":%" PRIu64
		",\"tree_branch_accepted\":%" PRIu64 "}\n",
		(int32_t)getpid(), v.completed_request_count, v.cancelled_request_count,
		v.first_token_count, v.queue_ns_total, v.prefill_ns_total, v.ttft_ns_total,
		v.ttft_ns_maximum, v.prefix_hit_count, v.prefix_miss_count,
		v.prefix_hit_token_count, v.stale_prefix_recompute_count,
		v.stale_prefix_isolation_count, v.rejected_lane_count,
		v.rejected_submission_count_by_status[SPARK_STATUS_BUSY],
		v.rejected_submission_count_by_status[SPARK_STATUS_NOT_FOUND],
		v.rejected_submission_count_by_status[SPARK_STATUS_VALIDATION_FAILED],
		v.rejected_submission_count_by_status[SPARK_STATUS_IO_ERROR],
		v.prefix_index_save_count, v.prefix_index_save_failure_count,
		v.prefix_index_write_ns_total, v.prefix_index_write_ns_maximum,
		v.prefix_index_export_ns_maximum, v.prefix_index_loaded_record_count,
		v.prefix_index_refused_count, v.prefix_index_reimported_record_count,
		v.speculative_verify_lane_count, v.speculative_draft_token_count,
		v.speculative_accepted_token_count, v.speculative_tree_frame_count,
		v.speculative_tree_branch_frame_count, v.speculative_tree_branch_accepted_count);
	fflush(stderr);
	funlockfile(stderr);
}

static uint64_t api_per_page(uint64_t total, uint64_t pages)
{
	return pages ? total / pages : 0u;
}

static void api_emit_kv_store_report(uint32_t rank, const SparkModelResidentStatusReport *rep)
{
	const SparkModelDriverKvStoreCounters *kv = &rep->adapter_snapshot.kv_store;
	fprintf(stderr,
		"{\"event\":\"kv_store_report\",\"boot_pid\":%" PRId32 ",\"rank\":%u,\"stage\":%u"
		",\"residentd_pid\":%u,\"client_generation\":%" PRIu64 ",\"status\":%u"
		",\"generation\":%" PRIu64 ",\"attached\":%u,\"save_count\":%" PRIu64
		",\"save_pages\":%" PRIu64 ",\"save_ns\":%" PRIu64 ",\"save_ns_per_page\":%" PRIu64
		",\"save_failures\":%" PRIu64 ",\"save_deferred\":%" PRIu64
		",\"restore_count\":%" PRIu64 ",\"restore_pages\":%" PRIu64
		",\"restore_ns\":%" PRIu64 ",\"restore_ns_per_page\":%" PRIu64
		",\"restore_misses\":%" PRIu64 ",\"restore_corrupt\":%" PRIu64
		",\"restore_read_errors\":%" PRIu64 ",\"restore_failures\":%" PRIu64
		",\"store_used_bytes\":%" PRIu64 ",\"store_maximum_bytes\":%" PRIu64
		",\"store_files\":%" PRIu64 ",\"store_foreign_layout_files\":%" PRIu64
		",\"store_checksum_failures\":%" PRIu64 ",\"store_removed_temporaries\":%" PRIu64
		",\"store_evictions\":%" PRIu64 ",\"store_write_failures\":%" PRIu64
		",\"store_queue_full\":%" PRIu64 ",\"store_queued\":%" PRIu64
		",\"store_failed_status\":%u,\"pool_resident_pages\":%" PRIu64
		",\"pool_physical_pages\":%" PRIu64 ",\"pool_logical_pages\":%" PRIu64
		",\"pool_retained_pages\":%" PRIu64 ",\"pool_evicted_entries\":%" PRIu64
		",\"pool_resident_evictions\":%" PRIu64 ",\"spill_write_bytes\":%" PRIu64
		",\"spill_read_bytes\":%" PRIu64 ",\"spill_digest_mismatches\":%" PRIu64
		",\"spill_read_errors\":%" PRIu64 ",\"pool_device_bytes\":%" PRIu64
		",\"pool_generation\":%" PRIu64 ",\"pool_reattached\":%" PRIu64
		",\"pool_adopted_pages\":%" PRIu64 ",\"write_bytes\":%" PRIu64
		",\"write_bytes_this_hour\":%" PRIu64 ",\"write_bytes_previous_hour\":%" PRIu64
		",\"write_alerts\":%" PRIu64 ",\"write_alerting\":%" PRIu64 "}\n",
		(int32_t)getpid(), rank, rep->stage_index, rep->residentd_pid,
		rep->client_generation, rep->status, rep->generation, kv->attached,
		kv->save_count, kv->save_page_count, kv->save_ns,
		api_per_page(kv->save_ns, kv->save_page_count), kv->save_failure_count,
		kv->save_deferred_count, kv->restore_count, kv->restore_page_count,
		kv->restore_ns, api_per_page(kv->restore_ns, kv->restore_page_count),
		kv->restore_miss_count, kv->restore_corrupt_count,
		kv->restore_read_error_count, kv->restore_failure_count,
		kv->store_used_bytes, kv->store_maximum_bytes, kv->store_file_count,
		kv->store_foreign_layout_file_count, kv->store_checksum_failure_count,
		kv->store_removed_temporary_count, kv->store_eviction_count,
		kv->store_write_failure_count, kv->store_queue_full_count,
		kv->store_queued_count, kv->store_failed_status, kv->pool_resident_pages,
		kv->pool_physical_pages, kv->pool_logical_pages, kv->pool_retained_pages,
		kv->pool_evicted_entries, kv->pool_resident_evictions, kv->spill_write_bytes,
		kv->spill_read_bytes, kv->spill_digest_mismatches, kv->spill_read_errors,
		kv->pool_device_bytes, kv->pool_generation, kv->pool_reattached,
		kv->pool_adopted_pages, kv->write_bytes, kv->write_bytes_this_hour,
		kv->write_bytes_previous_hour, kv->write_alerts, kv->write_alerting);
}

static void api_maybe_log_rank_kv(
	uint32_t rank, const SparkModelResidentStatusReport *rep,
	SparkModelResidentStatusReport *logged)
{
	int32_t same_client = (rep->residentd_pid == logged->residentd_pid &&
		rep->client_generation == logged->client_generation) ? 1 : 0;
	if (same_client && rep->generation == logged->generation)
		return;
	if (same_client && memcmp(&rep->adapter_snapshot.kv_store,
		&logged->adapter_snapshot.kv_store, sizeof(rep->adapter_snapshot.kv_store)) == 0) {
		logged->generation = rep->generation;
		return;
	}
	*logged = *rep;
	api_emit_kv_store_report(rank, rep);
}

static void api_store_health_view(
	const SparkModelBatchEngineView *view, uint64_t pages, uint32_t degraded, uint32_t write_alert)
{
	uint64_t cap_pages = pages == UINT64_MAX ? 0u : pages;
	uint64_t max_tok = (uint64_t)view->kv_physical_page_capacity * view->cache_block_token_count;
	__atomic_store_n(&S.health_kv_capacity_tokens,
		cap_pages * view->cache_block_token_count, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_kv_capacity_max_tokens, max_tok, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_rank_count, view->pipeline.rank_count, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_connected_rank_count,
		view->pipeline.connected_rank_count, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_missing_rank,
		view->pipeline.first_disconnected_rank, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_failed_status, view->failed_status, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_live_requests, view->live_request_count, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_degraded_rank, degraded, __ATOMIC_RELEASE);
	__atomic_store_n(&S.health_write_alert_rank, write_alert, __ATOMIC_RELEASE);
	if (view->context_limit &&
		view->context_limit != __atomic_load_n(&S.context_limit, __ATOMIC_ACQUIRE)) {
		__atomic_store_n(&S.context_limit, view->context_limit, __ATOMIC_RELEASE);
		api_logf("api_context_limit max_context_tokens=%u source=engine", view->context_limit);
	}
}

static void api_publish_health_and_status(void)
{
	static SparkModelResidentStatusReport logged[SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT];
	SparkModelBatchEngineView view;
	uint64_t pages = UINT64_MAX;
	uint32_t degraded = UINT32_MAX;
	uint32_t write_alert = UINT32_MAX;
	uint32_t rank;
	if (!S.engine || SparkModelBatchEngineGetView(S.engine, &view) != SPARK_STATUS_OK)
		return;
	for (rank = 0u; rank < SPARK_MODEL_RESIDENT_DEPLOYMENT_MAX_NODE_COUNT; rank++) {
		SparkModelResidentStatusReport rep;
		uint32_t eager;
		if (SparkModelBatchEngineGetRankStatus(S.engine, rank, &rep) != SPARK_STATUS_OK)
			break;
		if (!rep.generation)
			continue;
		if (rep.adapter_snapshot.kv_store.pool_physical_pages < pages)
			pages = rep.adapter_snapshot.kv_store.pool_physical_pages;
		eager = rep.adapter_snapshot.degraded_flags & SPARK_MODEL_DRIVER_DEGRADED_EAGER_PATH;
		if (degraded == UINT32_MAX && eager)
			degraded = rank;
		if (write_alert == UINT32_MAX && rep.adapter_snapshot.kv_store.write_alerting)
			write_alert = rank;
		api_maybe_log_rank_kv(rank, &rep, &logged[rank]);
	}
	api_store_health_view(&view, pages, degraded, write_alert);
}

static void api_progress_engine(void)
{
	ApiRequest *r;
	S.batching_events = 1u;
	(void)SparkModelBatchEngineProgress(S.engine, 4u);
	S.batching_events = 0u;
	pthread_mutex_lock(&S.queue_mutex);
	for (r = S.queue_head; r; r = r->next) {
		if (r->published_token_count != r->output_token_count) {
			pthread_mutex_lock(&r->mutex);
			r->published_token_count = r->output_token_count;
			pthread_cond_signal(&r->cond);
			pthread_mutex_unlock(&r->mutex);
		}
	}
	pthread_mutex_unlock(&S.queue_mutex);
}

static void api_stop(void)
{
	uint64_t deadline_ms = api_now_ms() + API_STOP_DRAIN_MS;
	SparkStatus status = SparkModelBatchEngineBeginShutdown(S.engine);
	api_logf("api_stop reason=signal: admission closed, %s",
		status == SPARK_STATUS_OK ? "no live requests" : "cancelling the live requests");
	for (;;) {
		status = SparkModelBatchEngineBeginShutdown(S.engine);
		if (status == SPARK_STATUS_OK)
			status = SparkModelBatchEngineDestroy(S.engine);
		if (status == SPARK_STATUS_OK) {
			api_logf("api_exit reason=signal drained=1");
			_exit(0);
		}
		if (api_now_ms() >= deadline_ms) {
			api_logf("api_exit reason=signal drained=0 drain_timeout_ms=%u status=%s: "
				"live work did not finish, so the prefix index keeps its last save",
				API_STOP_DRAIN_MS, SparkStatusToString(status));
			_exit(0);
		}
		api_drain_worker_wake();
		api_progress_engine();
		api_poll_engine(1u);
	}
}

static void api_cache_probe_poll(void)
{
	SparkStatus status = SparkModelBatchEngineCacheStatePoll(S.engine, &Probe.state);
	if (status == SPARK_STATUS_PENDING && api_now_ms() < Probe.deadline_ms)
		return;
	if (status == SPARK_STATUS_PENDING)
		SparkModelBatchEngineCacheStateEnd(S.engine);
	Probe.status = (uint32_t)status;
	Probe.stage = API_PROBE_DONE;
}

static void api_cache_probe_step(void)
{
	pthread_mutex_lock(&Probe.mutex);
	if (Probe.stage == API_PROBE_ABANDONED) {
		SparkModelBatchEngineCacheStateEnd(S.engine);
		Probe.stage = API_PROBE_IDLE;
	}
	if (Probe.stage == API_PROBE_ASKED) {
		const uint32_t *toks = Probe.by_identity ? 0 : Probe.tokens;
		const SparkModelServingCacheIdentity *idp = Probe.by_identity ? &Probe.identity : 0;
		SparkStatus st = SparkModelBatchEngineCacheStateBegin(
			S.engine, toks, Probe.token_count, idp, &Probe.state);
		Probe.status = (uint32_t)st;
		Probe.stage = st == SPARK_STATUS_PENDING ? API_PROBE_WAITING : API_PROBE_DONE;
	}
	if (Probe.stage == API_PROBE_WAITING)
		api_cache_probe_poll();
	if (Probe.stage == API_PROBE_DONE)
		pthread_cond_broadcast(&Probe.cond);
	pthread_mutex_unlock(&Probe.mutex);
}

static void *api_worker(void *arg)
{
	(void)arg;
	api_worker_started = 1;
	while (S.running) {
		uint32_t busy;
		if (api_stop_requested)
			api_stop();
		api_drain_worker_wake();
		api_cancel_queued();
		api_reap_orphans();
		busy = api_submit_pending();
		api_progress_engine();
		api_cache_probe_step();
		api_publish_health_and_status();
		api_log_engine_measurements();
		api_save_sequence();
		api_poll_engine(busy);
	}
	return 0;
}

#endif
