#ifndef SPARKPIPE_STAGE_SERVING_TAPS_H
#define SPARKPIPE_STAGE_SERVING_TAPS_H

#include "stage_serving_types.h"

typedef struct StageServingTapView {
	const SparkModelServingSubmission *submission;
	uint32_t rows, active, steps;
	const uint32_t *kept;
} StageServingTapView;

typedef struct StageServingTapPart {
	const StageServingTapView *view;
	const uint16_t *base;
	const uint32_t *order, *tokens;
	uint64_t stride;
	uint32_t seq_idx, begin, count, off, part;
} StageServingTapPart;

static int32_t StageServingTapParseAddr(const char *ep, struct sockaddr_in *addr)
{
	char host[64], *end = 0;
	const char *col = strrchr(ep, ':');
	if (!col || col == ep || (size_t)(col - ep) >= sizeof(host))
		return -1;
	memcpy(host, ep, (size_t)(col - ep));
	host[col - ep] = '\0';
	errno = 0;
	uint64_t port = strtoull(col + 1, &end, 10);
	memset(addr, 0, sizeof(*addr));
	addr->sin_family = AF_INET;
	addr->sin_port = htons((uint16_t)port);
	if (errno || end == col + 1 || *end)
		return -1;
	return (!port || port > 65535u || inet_pton(AF_INET, host, &addr->sin_addr) != 1) ? -1 : 0;
}

static int32_t StageServingTapConfigureFd(int32_t fd, int32_t flags)
{
	struct timeval tv = {
		STAGE_SERVING_TAP_SEND_TIMEOUT_MS / 1000,
		(STAGE_SERVING_TAP_SEND_TIMEOUT_MS % 1000) * 1000
	};
	int32_t on = 1, buf = STAGE_SERVING_TAP_SEND_BUFFER_BYTES;
	if (fcntl(fd, F_SETFL, flags) || setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)))
		return -1;
	if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) ||
		setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf)))
		return -1;
#ifdef SO_NOSIGPIPE
	if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)))
		return -1;
#endif
	return 0;
}

static int32_t StageServingTapWaitConnect(int32_t fd, int32_t timeout_ms)
{
	struct pollfd pfd = { .fd = fd, .events = POLLOUT };
	int32_t rdy, err = 0;
	socklen_t len = sizeof(err);
	if (errno != EINPROGRESS)
		return -1;
	do {
		rdy = poll(&pfd, 1u, timeout_ms);
	} while (rdy < 0 && errno == EINTR);
	if (rdy != 1 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len))
		return -1;
	return err ? -1 : 0;
}

static int32_t StageServingTapConnect(const char *ep, int32_t timeout_ms)
{
	struct sockaddr_in addr;
	if (StageServingTapParseAddr(ep, &addr))
		return -1;
	int32_t fd = socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	int32_t fl = fcntl(fd, F_GETFL, 0);
	if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK)) {
		close(fd);
		return -1;
	}
	if ((connect(fd, (const struct sockaddr *)&addr, sizeof(addr)) &&
		StageServingTapWaitConnect(fd, timeout_ms)) || StageServingTapConfigureFd(fd, fl)) {
		close(fd);
		return -1;
	}
	return fd;
}

static int32_t StageServingTapSend(int32_t fd, const uint8_t *data, size_t bytes)
{
	while (bytes) {
		ssize_t n = send(fd, data, bytes, STAGE_SERVING_TAP_SEND_FLAGS);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return -1;
		data += n;
		bytes -= (size_t)n;
	}
	return 0;
}

static void *StageServingTapWorker(void *arg)
{
	SparkStageServingState *s = arg;
	pthread_mutex_lock(&s->tap_lock);
	while (!s->tap_thread_stop) {
		while (!s->tap_async_bytes && !s->tap_thread_stop)
			pthread_cond_wait(&s->tap_cond, &s->tap_lock);
		if (s->tap_async_bytes) {
			size_t n = s->tap_async_bytes;
			int32_t fd = s->tap_socket;
			const uint8_t *buf = s->tap_async_buf;
			pthread_mutex_unlock(&s->tap_lock);
			int32_t rc = fd >= 0 ? StageServingTapSend(fd, buf, n) : -1;
			pthread_mutex_lock(&s->tap_lock);
			if (rc)
				s->tap_async_failed = 1u;
			s->tap_async_bytes = 0u;
			pthread_cond_broadcast(&s->tap_cond);
		}
	}
	pthread_mutex_unlock(&s->tap_lock);
	return 0;
}

static int32_t StageServingTapWait(SparkStageServingState *s)
{
	if (!s->tap_thread_live)
		return 0;
	pthread_mutex_lock(&s->tap_lock);
	while (s->tap_async_bytes)
		pthread_cond_wait(&s->tap_cond, &s->tap_lock);
	uint32_t fail = s->tap_async_failed;
	s->tap_async_failed = 0u;
	pthread_mutex_unlock(&s->tap_lock);
	return fail ? -1 : 0;
}

static int32_t StageServingTapFlush(SparkStageServingState *s)
{
	if (s->tap_socket < 0 || !s->tap_buffered) {
		s->tap_buffered = 0u;
		return 0;
	}
	if (!s->tap_thread_live || s->tap_buffered < 4096u) {
		int32_t rc = StageServingTapWait(s) ? -1 : StageServingTapSend(s->tap_socket, s->tap_buffer, s->tap_buffered);
		s->tap_buffered = 0u;
		return rc;
	}
	pthread_mutex_lock(&s->tap_lock);
	while (s->tap_async_bytes)
		pthread_cond_wait(&s->tap_cond, &s->tap_lock);
	uint32_t fail = s->tap_async_failed;
	s->tap_async_failed = 0u;
	if (!fail) {
		uint8_t *tb = s->tap_buffer;
		size_t tc = s->tap_cap;
		s->tap_buffer = s->tap_async_buf;
		s->tap_cap = s->tap_async_cap;
		s->tap_async_buf = tb;
		s->tap_async_cap = tc;
		s->tap_async_bytes = s->tap_buffered;
		pthread_cond_signal(&s->tap_cond);
	}
	s->tap_buffered = 0u;
	pthread_mutex_unlock(&s->tap_lock);
	return fail ? -1 : 0;
}

static int32_t StageServingTapWrite(SparkStageServingState *s, const void *data, size_t bytes)
{
	size_t cap = s->tap_cap ? s->tap_cap : (s->tap_buffer ? STAGE_SERVING_TAP_BUFFER_BYTES : 0u);
	if (s->tap_socket < 0)
		return fwrite(data, 1u, bytes, s->tap_out) == bytes ? 0 : -1;
	if (s->tap_buffered + bytes > cap) {
		if (StageServingTapFlush(s))
			return -1;
		if (bytes > cap)
			return StageServingTapWait(s) ? -1 : StageServingTapSend(s->tap_socket, data, bytes);
	}
	memcpy(s->tap_buffer + s->tap_buffered, data, bytes);
	s->tap_buffered += bytes;
	return 0;
}

static uint32_t StageServingTapOpen(const SparkStageServingState *s)
{
	return (s->tap_out || s->tap_socket >= 0) ? 1u : 0u;
}

static const char *StageServingTapName(const SparkStageServingState *s)
{
	return s->tap_file ? s->tap_file : (s->tap_stream ? s->tap_stream : "");
}

static void StageServingTapClose(SparkStageServingState *s)
{
	StageServingTapWait(s);
	if (s->tap_out)
		fclose(s->tap_out);
	if (s->tap_socket >= 0)
		close(s->tap_socket);
	s->tap_out = 0;
	s->tap_socket = -1;
	s->tap_buffered = 0u;
}

static void StageServingTapStreamDrop(SparkStageServingState *s)
{
	StageServingTapClose(s);
	s->tap_stream_down = 1u;
	s->tap_retry_ns = SparkMonotonicNs() + STAGE_SERVING_TAP_RETRY_NS;
}

static void StageServingTapSpawnThread(SparkStageServingState *s)
{
	if (s->tap_thread_live || pthread_mutex_init(&s->tap_lock, 0))
		return;
	if (pthread_cond_init(&s->tap_cond, 0)) {
		pthread_mutex_destroy(&s->tap_lock);
		return;
	}
	if (!pthread_create(&s->tap_thread, 0, StageServingTapWorker, s)) {
		s->tap_thread_live = 1u;
		return;
	}
	pthread_cond_destroy(&s->tap_cond);
	pthread_mutex_destroy(&s->tap_lock);
}

static uint32_t StageServingTapStreamConnect(SparkStageServingState *s, int32_t timeout_ms)
{
	int32_t ok = 0;
	s->tap_socket = StageServingTapConnect(s->tap_stream, timeout_ms);
	s->tap_buffered = 0u;
	if (s->tap_socket >= 0 && !StageServingTapWrite(s, &s->tap_hello, sizeof(s->tap_hello)))
		ok = (!StageServingTapFlush(s) && !StageServingTapWait(s)) ? 1 : 0;
	if (!ok) {
		if (!s->tap_stream_down)
			ServingLog(s, "tap stream unreachable; serving continues without taps");
		StageServingTapStreamDrop(s);
		return 0u;
	}
	StageServingTapSpawnThread(s);
	if (s->tap_stream_down)
		ServingLog(s, "tap stream connected again");
	s->tap_stream_down = 0u;
	return 1u;
}

static SparkStatus StageServingBuildTapHello(SparkStageServingState *s, SparkTapStreamHello *h)
{
	*h = (SparkTapStreamHello){
		.magic = SPARK_TAP_STREAM_MAGIC, .version = SPARK_TAP_STREAM_VERSION,
		.kind = SPARK_TAP_STREAM_KIND_HELLO, .header_bytes = sizeof(*h),
		.dtype = SPARK_TAP_STREAM_DTYPE_BF16, .entry_count = s->tap_count,
		.tap_rank = s->tap_rank, .tp_degree = s->runner_config.tp_degree
	};
	strncpy(h->model_tag, s->model->module_tag, sizeof(h->model_tag) - 1u);
	if (SparkStageRunnerPackIdentity(&s->runner, h->pack_identity, sizeof(h->pack_identity)))
		memset(h->pack_identity, 0, sizeof(h->pack_identity));
	if (SparkStageRunnerTapShape(&s->runner, &h->hidden, &h->total_layers))
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for (uint32_t i = 0u; i < s->tap_count; ++i) {
		h->entries[i].form = s->tap_entries[i].form;
		h->entries[i].layer = s->tap_entries[i].layer;
	}
	h->fingerprint = SparkTapStreamFingerprint(h);
	s->tap_fingerprint = h->fingerprint;
	s->tap_hello = *h;
	return SPARK_STATUS_OK;
}

static SparkStatus stage_serving_open_taps(SparkStageServingState *s)
{
	if (!s->tap_count)
		return SPARK_STATUS_OK;
	uint32_t cap = s->runner_config.tp_rank == s->tap_rank ? 1u : 0u;
	SparkTapStreamHello h;
	SparkStatus st = SparkStageRunnerSetTaps(&s->runner, s->tap_entries, s->tap_count, cap);
	if (st || !cap)
		return st;
	st = StageServingBuildTapHello(s, &h);
	if (st)
		return st;
	if (s->tap_stream) {
		s->tap_buffer = calloc(1u, STAGE_SERVING_TAP_BUFFER_BYTES);
		s->tap_async_buf = calloc(1u, STAGE_SERVING_TAP_BUFFER_BYTES);
		if (!s->tap_buffer || !s->tap_async_buf)
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		s->tap_cap = STAGE_SERVING_TAP_BUFFER_BYTES;
		s->tap_async_cap = STAGE_SERVING_TAP_BUFFER_BYTES;
		StageServingTapStreamConnect(s, STAGE_SERVING_TAP_CONNECT_MS);
	} else {
		s->tap_out = fopen(s->tap_file, "wb");
		if (!s->tap_out || setvbuf(s->tap_out, 0, _IOFBF, 16u << 20) || fwrite(&h, sizeof(h), 1u, s->tap_out) != 1u) {
			ServingLog(s, "tap file cannot be written");
			StageServingTapClose(s);
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	s->tap_written = sizeof(h);
	return SPARK_STATUS_OK;
}

static uint32_t StageServingTapFlags(const StageServingTapView *v, uint32_t chain)
{
	if (v->submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL)
		return SPARK_TAP_STREAM_FLAG_PREFILL;
	if (v->kept)
		return SPARK_TAP_STREAM_FLAG_VERIFY;
	return chain ? (SPARK_TAP_STREAM_FLAG_DECODE | SPARK_TAP_STREAM_FLAG_CHAIN) : SPARK_TAP_STREAM_FLAG_DECODE;
}

static uint32_t StageServingTapTailTok(const SparkStageServingState *s, const StageServingTapView *v,
	const uint32_t *order, uint32_t begin, uint32_t count)
{
	if (!s->runner.owns_final_head)
		return SPARK_TAP_STREAM_NO_TOKEN;
	const uint32_t *comp = StageServingWords(&s->tokens_host);
	return v->steps > 1u ? comp[(v->steps - 1u) * v->rows + order[begin]] : comp[order[begin + count - 1u]];
}

static void StageServingTapWriteRows(SparkStageServingState *s, const StageServingTapPart *p,
	uint32_t chain, uint32_t first_row, uint64_t row_bytes)
{
	uint64_t stride = p->stride;
	for (uint32_t k = 0u; k < p->part && !s->tap_full; ++k) {
		const uint16_t *row = chain
			? SparkStageRunnerTapRows(&s->runner, p->off + k, p->view->rows, &stride) + (uint64_t)first_row * stride
			: p->base + (uint64_t)p->order[p->begin + p->off + k] * stride;
		if (StageServingTapWrite(s, row, (size_t)row_bytes))
			s->tap_full = 1u;
	}
}

static int32_t StageServingTapFailWrite(SparkStageServingState *s)
{
	fprintf(stderr, "%s adapter: tap %s write failed\n", s->model->module_tag, StageServingTapName(s));
	if (s->tap_stream) {
		s->tap_full = 0u;
		StageServingTapStreamDrop(s);
	} else {
		StageServingTapClose(s);
	}
	return -1;
}

static int32_t StageServingTapEmitPart(SparkStageServingState *s, const StageServingTapPart *p)
{
	const SparkModelServingSubmission *sub = p->view->submission;
	uint32_t first_row = p->order[p->begin], chain = p->view->steps > 1u ? 1u : 0u;
	uint64_t row_bytes = p->stride * 2u;
	uint64_t bytes = sizeof(SparkTapStreamFrame) + (uint64_t)p->part * (4u + row_bytes);
	if (s->tap_socket < 0 && s->tap_written + bytes > s->tap_file_max_bytes) {
		s->tap_full = 1u;
		return -1;
	}
	uint32_t tail = p->off + p->part >= p->count
		? StageServingTapTailTok(s, p->view, p->order, p->begin, p->count) : SPARK_TAP_STREAM_NO_TOKEN;
	SparkTapStreamFrame f = {
		.magic = SPARK_TAP_STREAM_MAGIC, .version = SPARK_TAP_STREAM_VERSION,
		.kind = SPARK_TAP_STREAM_KIND_FRAME, .header_bytes = sizeof(f),
		.fingerprint = s->tap_fingerprint, .control_generation = sub->control_generation,
		.request_id = sub->lanes[p->seq_idx].request_id,
		.request_generation = sub->lanes[p->seq_idx].request_generation,
		.sequence_id = sub->lanes[p->seq_idx].sequence_id,
		.first_position = StageServingPosHost(s)[first_row] + p->off,
		.serial = s->tap_serial++, .row_count = p->part,
		.flags = StageServingTapFlags(p->view, chain), .tail_token = tail,
		.entry_count = s->tap_count, .payload_bytes = bytes - sizeof(f)
	};
	if (StageServingTapWrite(s, &f, sizeof(f)) || StageServingTapWrite(s, p->tokens + p->off, (size_t)p->part * 4u))
		s->tap_full = 1u;
	StageServingTapWriteRows(s, p, chain, first_row, row_bytes);
	if (s->tap_full)
		return StageServingTapFailWrite(s);
	s->tap_written += bytes;
	return 0;
}

static void StageServingTapFillTokens(const SparkStageServingState *s, const StageServingTapView *v,
	const uint32_t *order, uint32_t begin, uint32_t *tokens)
{
	const uint32_t *comp = StageServingWords(&s->tokens_host);
	uint32_t first = order[begin];
	for (uint32_t k = 0u; k < v->steps && k < SPARK_STAGE_SERVING_MAX_ROWS; ++k)
		tokens[k] = !k ? v->submission->token_ids[first] : comp[(k - 1u) * v->rows + first];
}

static uint32_t StageServingTapSkipRows(const SparkStageServingState *s, const StageServingTapView *v,
	const uint32_t *order, uint32_t idx, uint32_t listed)
{
	if (v->steps > 1u)
		return 0u;
	const uint32_t *runs = StageServingRunsHost(s);
	uint32_t prefill = (!v->kept && v->submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL) ? 1u : 0u;
	uint32_t valid = prefill ? SparkStageRunnerTapFirstRow(&s->runner) : 0u, skip = 0u;
	while (skip < listed && order[runs[idx] + skip] < valid)
		skip++;
	if (s->tap_window && listed - skip > s->tap_window)
		skip = listed - s->tap_window;
	return skip;
}

static int32_t StageServingTapEmitSeq(SparkStageServingState *s, const StageServingTapView *v,
	const uint32_t *order, uint32_t idx, uint32_t *tokens)
{
	const uint32_t *runs = StageServingRunsHost(s);
	uint32_t rcnt = v->kept ? v->kept[idx] : runs[idx + 1u] - runs[idx];
	uint32_t listed = v->steps > 1u ? v->steps : rcnt;
	uint32_t skip = StageServingTapSkipRows(s, v, order, idx, listed);
	uint32_t count = listed - skip, begin = runs[idx] + skip;
	uint64_t stride = 0u;
	const uint16_t *base = SparkStageRunnerTapRows(&s->runner, 0u, v->rows, &stride);
	if (!base || !count)
		return 0;
	if (v->steps > 1u) {
		StageServingTapFillTokens(s, v, order, begin, tokens);
	} else {
		for (uint32_t k = 0u; k < count; ++k)
			tokens[k] = v->submission->token_ids[order[begin + k]];
	}
	uint32_t cap = s->tap_stream ? STAGE_SERVING_TAP_STREAM_ROWS : count;
	for (uint32_t off = 0u; off < count;) {
		uint32_t part = count - off > cap ? cap : count - off;
		StageServingTapPart p = { v, base, order, tokens, stride, idx, begin, count, off, part };
		if (StageServingTapEmitPart(s, &p))
			return -1;
		off += part;
	}
	return 0;
}

static void StageServingTapEmitView(SparkStageServingState *s, const StageServingTapView *v)
{
	const uint32_t *order = (s->tree_frame && v->kept) ? s->path_rows : StageServingOrderHost(s);
	if (s->tap_socket >= 0 && StageServingTapWait(s)) {
		StageServingTapStreamDrop(s);
		return;
	}
	for (uint32_t i = 0u; i < v->active && StageServingTapOpen(s); ++i) {
		if (StageServingTapEmitSeq(s, v, order, i, s->tap_tokens))
			return;
	}
	if (s->tap_socket >= 0 && StageServingTapFlush(s))
		StageServingTapStreamDrop(s);
}

#endif
