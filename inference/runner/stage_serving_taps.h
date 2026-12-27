#ifndef SPARKPIPE_STAGE_SERVING_TAPS_H
#define SPARKPIPE_STAGE_SERVING_TAPS_H

#include "stage_serving_types.h"

typedef struct StageServingTapView {
	const SparkModelServingSubmission *submission;
	uint32_t rows;
	uint32_t active;
	uint32_t steps;
	const uint32_t *kept;
} StageServingTapView;

static int32_t StageServingTapParseAddr(const char *endpoint, struct sockaddr_in *address)
{
	char host[64];
	char *end = 0;
	const char *colon = strrchr(endpoint, ':');
	uint64_t port;
	if ( colon == 0 || colon == endpoint || (size_t)(colon - endpoint) >= sizeof(host) )
		return -1;
	memcpy(host, endpoint, (size_t)(colon - endpoint));
	host[colon - endpoint] = '\0';
	errno = 0;
	port = (uint64_t)strtoull(colon + 1, &end, 10);
	memset(address, 0, sizeof(*address));
	address->sin_family = AF_INET;
	address->sin_port = htons((uint16_t)port);
	if ( errno != 0 || end == colon + 1 || *end != '\0' )
		return -1;
	if ( port == 0u || port > 65535u || inet_pton(AF_INET, host, &address->sin_addr) != 1 )
		return -1;
	return 0;
}

static int32_t StageServingTapConfigureFd(int32_t fd, int32_t flags)
{
	struct timeval timeout = {
		STAGE_SERVING_TAP_SEND_TIMEOUT_MS / 1000,
		(STAGE_SERVING_TAP_SEND_TIMEOUT_MS % 1000) * 1000
	};
	int32_t enabled = 1;
	int32_t buffer = STAGE_SERVING_TAP_SEND_BUFFER_BYTES;
	if ( fcntl(fd, F_SETFL, flags) != 0 )
		return -1;
	if ( setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, (socklen_t)sizeof(enabled)) != 0 )
		return -1;
	if ( setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, (socklen_t)sizeof(timeout)) != 0 )
		return -1;
	if ( setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buffer, (socklen_t)sizeof(buffer)) != 0 )
		return -1;
#ifdef SO_NOSIGPIPE
	if ( setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, (socklen_t)sizeof(enabled)) != 0 )
		return -1;
#endif
	return 0;
}

static int32_t StageServingTapWaitConnect(int32_t fd, int32_t timeout_ms)
{
	struct pollfd descriptor = { .fd = fd, .events = POLLOUT };
	int32_t ready;
	int32_t error = 0;
	socklen_t error_bytes = (socklen_t)sizeof(error);
	if ( errno != EINPROGRESS )
		return -1;
	do {
		ready = poll(&descriptor, 1u, timeout_ms);
	} while ( ready < 0 && errno == EINTR );
	if ( ready != 1 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &error_bytes) != 0 )
		return -1;
	return error == 0 ? 0 : -1;
}

static int32_t StageServingTapConnect(const char *endpoint, int32_t timeout_ms)
{
	struct sockaddr_in address;
	int32_t fd;
	int32_t flags;
	if ( StageServingTapParseAddr(endpoint, &address) != 0 )
		return -1;
	fd = socket(AF_INET, SOCK_STREAM, 0);
	if ( fd < 0 )
		return -1;
	flags = fcntl(fd, F_GETFL, 0);
	if ( flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0 ) {
		(void)close(fd);
		return -1;
	}
	if ( connect(fd, (const struct sockaddr *)&address, (socklen_t)sizeof(address)) != 0 &&
		StageServingTapWaitConnect(fd, timeout_ms) != 0 ) {
		(void)close(fd);
		return -1;
	}
	if ( StageServingTapConfigureFd(fd, flags) != 0 ) {
		(void)close(fd);
		return -1;
	}
	return fd;
}

static int32_t StageServingTapSend(int32_t fd, const uint8_t *data, size_t bytes)
{
	while ( bytes != 0u ) {
		const ssize_t sent = send(fd, data, bytes, STAGE_SERVING_TAP_SEND_FLAGS);
		if ( sent < 0 && errno == EINTR )
			continue;
		if ( sent <= 0 )
			return -1;
		data += sent;
		bytes -= (size_t)sent;
	}
	return 0;
}

static void *StageServingTapWorker(void *arg)
{
	SparkStageServingState *s = (SparkStageServingState *)arg;
	pthread_mutex_lock(&s->tap_lock);
	while ( s->tap_thread_stop == 0u ) {
		while ( s->tap_async_bytes == 0u && s->tap_thread_stop == 0u )
			pthread_cond_wait(&s->tap_cond, &s->tap_lock);
		if ( s->tap_async_bytes != 0u ) {
			const size_t n = s->tap_async_bytes;
			const int32_t fd = s->tap_socket;
			const uint8_t *buf = s->tap_async_buf;
			pthread_mutex_unlock(&s->tap_lock);
			const int32_t rc = fd >= 0 ? StageServingTapSend(fd, buf, n) : -1;
			pthread_mutex_lock(&s->tap_lock);
			if ( rc != 0 )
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
	uint32_t failed;
	if ( s->tap_thread_live == 0u )
		return 0;
	pthread_mutex_lock(&s->tap_lock);
	while ( s->tap_async_bytes != 0u )
		pthread_cond_wait(&s->tap_cond, &s->tap_lock);
	failed = s->tap_async_failed;
	s->tap_async_failed = 0u;
	pthread_mutex_unlock(&s->tap_lock);
	return failed != 0u ? -1 : 0;
}

static int32_t StageServingTapFlush(SparkStageServingState *state)
{
	uint32_t failed;
	if ( state->tap_socket < 0 || state->tap_buffered == 0u ) {
		state->tap_buffered = 0u;
		return 0;
	}
	if ( state->tap_thread_live == 0u || state->tap_buffered < 4096u ) {
		const int32_t rc = StageServingTapWait(state) != 0
			? -1
			: StageServingTapSend(state->tap_socket, state->tap_buffer, state->tap_buffered);
		state->tap_buffered = 0u;
		return rc;
	}
	pthread_mutex_lock(&state->tap_lock);
	while ( state->tap_async_bytes != 0u )
		pthread_cond_wait(&state->tap_cond, &state->tap_lock);
	failed = state->tap_async_failed;
	state->tap_async_failed = 0u;
	if ( failed == 0u ) {
		uint8_t *tb = state->tap_buffer;
		const size_t tc = state->tap_cap;
		state->tap_buffer = state->tap_async_buf;
		state->tap_cap = state->tap_async_cap;
		state->tap_async_buf = tb;
		state->tap_async_cap = tc;
		state->tap_async_bytes = state->tap_buffered;
		pthread_cond_signal(&state->tap_cond);
	}
	state->tap_buffered = 0u;
	pthread_mutex_unlock(&state->tap_lock);
	return failed != 0u ? -1 : 0;
}

static int32_t StageServingTapWrite(SparkStageServingState *state, const void *data, size_t bytes)
{
	if ( state->tap_socket < 0 )
		return fwrite(data, 1u, bytes, state->tap_out) == bytes ? 0 : -1;
	if ( state->tap_buffered + bytes > state->tap_cap ) {
		if ( StageServingTapFlush(state) != 0 )
			return -1;
		if ( bytes > state->tap_cap )
			return StageServingTapWait(state) != 0
				? -1 : StageServingTapSend(state->tap_socket, (const uint8_t *)data, bytes);
	}
	memcpy(state->tap_buffer + state->tap_buffered, data, bytes);
	state->tap_buffered += bytes;
	return 0;
}

static uint32_t StageServingTapOpen(const SparkStageServingState *s)
{
	return s->tap_out != 0 || s->tap_socket >= 0 ? 1u : 0u;
}

static const char *StageServingTapName(const SparkStageServingState *s)
{
	if ( s->tap_file != 0 )
		return s->tap_file;
	return s->tap_stream != 0 ? s->tap_stream : "";
}

static void StageServingTapClose(SparkStageServingState *state)
{
	(void)StageServingTapWait(state);
	if ( state->tap_out != 0 )
		(void)fclose(state->tap_out);
	if ( state->tap_socket >= 0 )
		(void)close(state->tap_socket);
	state->tap_out = 0;
	state->tap_socket = -1;
	state->tap_buffered = 0u;
}

static void StageServingTapStreamDrop(SparkStageServingState *state)
{
	StageServingTapClose(state);
	state->tap_stream_down = 1u;
	state->tap_retry_ns = SparkMonotonicNs() + STAGE_SERVING_TAP_RETRY_NS;
}

static void StageServingTapSpawnThread(SparkStageServingState *state)
{
	if ( state->tap_thread_live != 0u || pthread_mutex_init(&state->tap_lock, 0) != 0 )
		return;
	if ( pthread_cond_init(&state->tap_cond, 0) != 0 ) {
		pthread_mutex_destroy(&state->tap_lock);
		return;
	}
	if ( pthread_create(&state->tap_thread, 0, StageServingTapWorker, state) == 0 ) {
		state->tap_thread_live = 1u;
		return;
	}
	pthread_cond_destroy(&state->tap_cond);
	pthread_mutex_destroy(&state->tap_lock);
}

static uint32_t StageServingTapStreamConnect(SparkStageServingState *state, int32_t timeout_ms)
{
	int32_t ok = 0;
	state->tap_socket = StageServingTapConnect(state->tap_stream, timeout_ms);
	state->tap_buffered = 0u;
	if ( state->tap_socket >= 0 &&
		StageServingTapWrite(state, &state->tap_hello, sizeof(state->tap_hello)) == 0 )
		ok = StageServingTapFlush(state) == 0 && StageServingTapWait(state) == 0 ? 1 : 0;
	if ( ok == 0 ) {
		if ( state->tap_stream_down == 0u ) {
			const uint64_t retry_s = (uint64_t)(STAGE_SERVING_TAP_RETRY_NS / 1000000000ull);
			fprintf(stderr, "%s adapter: tap stream %s is unreachable (%s); "
				"serving continues without taps and retries every %" PRIu64 " s\n",
				state->model->module_tag, state->tap_stream, strerror(errno), retry_s);
		}
		StageServingTapStreamDrop(state);
		return 0u;
	}
	StageServingTapSpawnThread(state);
	if ( state->tap_stream_down != 0u )
		fprintf(stderr, "%s adapter: tap stream %s connected again\n",
			state->model->module_tag, state->tap_stream);
	state->tap_stream_down = 0u;
	return 1u;
}

static SparkStatus StageServingBuildTapHello(SparkStageServingState *state, SparkTapStreamHello *hello)
{
	*hello = (SparkTapStreamHello){
		.magic = SPARK_TAP_STREAM_MAGIC, .version = SPARK_TAP_STREAM_VERSION,
		.kind = SPARK_TAP_STREAM_KIND_HELLO, .header_bytes = (uint32_t)sizeof(*hello),
		.dtype = SPARK_TAP_STREAM_DTYPE_BF16, .entry_count = state->tap_count,
		.tap_rank = state->tap_rank, .tp_degree = state->runner_config.tp_degree
	};
	strncpy(hello->model_tag, state->model->module_tag, sizeof(hello->model_tag) - 1u);
	if ( SparkStageRunnerPackIdentity(&state->runner,
		hello->pack_identity, sizeof(hello->pack_identity)) != SPARK_STATUS_OK )
		memset(hello->pack_identity, 0, sizeof(hello->pack_identity));
	if ( SparkStageRunnerTapShape(&state->runner, &hello->hidden, &hello->total_layers) != SPARK_STATUS_OK )
		SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
	for ( uint32_t index = 0u; index < state->tap_count; ++index ) {
		hello->entries[index].form = state->tap_entries[index].form;
		hello->entries[index].layer = state->tap_entries[index].layer;
	}
	hello->fingerprint = SparkTapStreamFingerprint(hello);
	state->tap_fingerprint = hello->fingerprint;
	state->tap_hello = *hello;
	return SPARK_STATUS_OK;
}

static SparkStatus StageServingOpenTaps(SparkStageServingState *state)
{
	const uint32_t capture = state->runner_config.tp_rank == state->tap_rank ? 1u : 0u;
	SparkTapStreamHello hello;
	SparkStatus status;
	if ( state->tap_count == 0u )
		return SPARK_STATUS_OK;
	status = SparkStageRunnerSetTaps(&state->runner, state->tap_entries, state->tap_count, capture);
	if ( status != SPARK_STATUS_OK || capture == 0u )
		return status;
	status = StageServingBuildTapHello(state, &hello);
	if ( status != SPARK_STATUS_OK )
		return status;
	if ( state->tap_stream != 0 ) {
		state->tap_buffer = (uint8_t *)stage_serving_alloc_zero(1u, STAGE_SERVING_TAP_BUFFER_BYTES);
		state->tap_async_buf = (uint8_t *)stage_serving_alloc_zero(1u, STAGE_SERVING_TAP_BUFFER_BYTES);
		if ( state->tap_buffer == 0 || state->tap_async_buf == 0 )
			SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
		state->tap_cap = STAGE_SERVING_TAP_BUFFER_BYTES;
		state->tap_async_cap = STAGE_SERVING_TAP_BUFFER_BYTES;
		(void)StageServingTapStreamConnect(state, STAGE_SERVING_TAP_CONNECT_MS);
	} else {
		state->tap_out = fopen(state->tap_file, "wb");
		if ( state->tap_out == 0 || setvbuf(state->tap_out, 0, _IOFBF, 16u << 20) != 0 ||
			fwrite(&hello, sizeof(hello), 1u, state->tap_out) != 1u ) {
			fprintf(stderr, "%s adapter: tap file %s cannot be written: %s\n",
				state->model->module_tag, state->tap_file, strerror(errno));
			StageServingTapClose(state);
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
	}
	state->tap_written = sizeof(hello);
	fprintf(stderr, "%s adapter: taps entries=%u rank=%u %s=%s max_bytes=%" PRIu64 " fingerprint=%016" PRIx64 "\n",
		state->model->module_tag, state->tap_count, state->tap_rank,
		state->tap_stream != 0 ? "stream" : "file", StageServingTapName(state),
		state->tap_file_max_bytes, state->tap_fingerprint);
	return SPARK_STATUS_OK;
}

static uint32_t StageServingTapFlags(const StageServingTapView *v, uint32_t chain)
{
	if ( v->submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL )
		return SPARK_TAP_STREAM_FLAG_PREFILL;
	if ( v->kept != 0 )
		return SPARK_TAP_STREAM_FLAG_VERIFY;
	if ( chain != 0u )
		return SPARK_TAP_STREAM_FLAG_DECODE | SPARK_TAP_STREAM_FLAG_CHAIN;
	return SPARK_TAP_STREAM_FLAG_DECODE;
}

static uint32_t StageServingTapTailTok(const SparkStageServingState *state, const StageServingTapView *v,
	const uint32_t *order, uint32_t begin, uint32_t count)
{
	const uint32_t *completed = StageServingWords(&state->tokens_host);
	if ( state->runner.owns_final_head == 0u )
		return SPARK_TAP_STREAM_NO_TOKEN;
	if ( v->steps > 1u )
		return completed[(v->steps - 1u) * v->rows + order[begin]];
	return completed[order[begin + count - 1u]];
}

typedef struct StageServingTapPart {
	const StageServingTapView *view;
	const uint16_t *base;
	const uint32_t *order;
	const uint32_t *tokens;
	uint64_t stride;
	uint32_t seq_idx;
	uint32_t begin;
	uint32_t count;
	uint32_t off;
	uint32_t part;
} StageServingTapPart;

static void StageServingTapWriteRows(SparkStageServingState *state, const StageServingTapPart *p,
	uint32_t chain, uint32_t first_row, uint64_t row_bytes)
{
	uint64_t stride = p->stride;
	for ( uint32_t k = 0u; k < p->part && state->tap_full == 0u; ++k ) {
		const uint16_t *row = chain != 0u
			? SparkStageRunnerTapRows(&state->runner, p->off + k, p->view->rows, &stride) +
				(uint64_t)first_row * stride
			: p->base + (uint64_t)p->order[p->begin + p->off + k] * stride;
		if ( StageServingTapWrite(state, row, (size_t)row_bytes) != 0 )
			state->tap_full = 1u;
	}
}

static int32_t StageServingTapFailWrite(SparkStageServingState *state)
{
	fprintf(stderr, "%s adapter: tap %s write failed: %s\n",
		state->model->module_tag, StageServingTapName(state), strerror(errno));
	if ( state->tap_stream != 0 ) {
		state->tap_full = 0u;
		StageServingTapStreamDrop(state);
	} else {
		StageServingTapClose(state);
	}
	return -1;
}

static int32_t StageServingTapEmitPart(SparkStageServingState *state, const StageServingTapPart *p)
{
	const SparkModelServingSubmission *sub = p->view->submission;
	const uint32_t first_row = p->order[p->begin];
	const uint32_t chain = p->view->steps > 1u ? 1u : 0u;
	const uint64_t row_bytes = p->stride * sizeof(uint16_t);
	const uint64_t bytes = sizeof(SparkTapStreamFrame) + (uint64_t)p->part * (sizeof(uint32_t) + row_bytes);
	if ( state->tap_socket < 0 && state->tap_written + bytes > state->tap_file_max_bytes ) {
		if ( state->tap_full == 0u )
			fprintf(stderr, "%s adapter: tap file %s reached %" PRIu64 " bytes; later frames are not written\n",
				state->model->module_tag, state->tap_file, state->tap_written);
		state->tap_full = 1u;
		return -1;
	}
	const uint32_t tail = p->off + p->part >= p->count
		? StageServingTapTailTok(state, p->view, p->order, p->begin, p->count)
		: SPARK_TAP_STREAM_NO_TOKEN;
	const SparkTapStreamFrame frame = {
		.magic = SPARK_TAP_STREAM_MAGIC, .version = SPARK_TAP_STREAM_VERSION,
		.kind = SPARK_TAP_STREAM_KIND_FRAME, .header_bytes = (uint32_t)sizeof(frame),
		.fingerprint = state->tap_fingerprint, .control_generation = sub->control_generation,
		.request_id = sub->lanes[p->seq_idx].request_id,
		.request_generation = sub->lanes[p->seq_idx].request_generation,
		.sequence_id = sub->lanes[p->seq_idx].sequence_id,
		.first_position = StageServingPosHost(state)[first_row] + p->off,
		.serial = state->tap_serial++, .row_count = p->part,
		.flags = StageServingTapFlags(p->view, chain), .tail_token = tail,
		.entry_count = state->tap_count, .payload_bytes = bytes - sizeof(frame)
	};
	if ( StageServingTapWrite(state, &frame, sizeof(frame)) != 0 ||
		StageServingTapWrite(state, p->tokens + p->off, (size_t)p->part * sizeof(uint32_t)) != 0 )
		state->tap_full = 1u;
	StageServingTapWriteRows(state, p, chain, first_row, row_bytes);
	if ( state->tap_full != 0u )
		return StageServingTapFailWrite(state);
	state->tap_written += bytes;
	return 0;
}

static void StageServingTapFillTokens(const SparkStageServingState *state, const StageServingTapView *v,
	const uint32_t *order, uint32_t begin, uint32_t *tokens)
{
	const uint32_t *completed = StageServingWords(&state->tokens_host);
	const uint32_t first_row = order[begin];
	for ( uint32_t k = 0u; k < v->steps && k < SPARK_STAGE_SERVING_MAX_ROWS; ++k ) {
		tokens[k] = k == 0u
			? v->submission->token_ids[first_row]
			: completed[(k - 1u) * v->rows + first_row];
	}
}

static uint32_t StageServingTapSkipRows(const SparkStageServingState *state, const StageServingTapView *v,
	const uint32_t *order, uint32_t s, uint32_t listed)
{
	const uint32_t *runs = StageServingRunsHost(state);
	if ( v->steps > 1u )
		return 0u;
	const uint32_t is_prefill = v->kept == 0 &&
		v->submission->work_kind == SPARK_MODEL_SERVING_WORK_KIND_PREFILL ? 1u : 0u;
	const uint32_t valid = is_prefill != 0u ? SparkStageRunnerTapFirstRow(&state->runner) : 0u;
	uint32_t skip = 0u;
	while ( skip < listed && order[runs[s] + skip] < valid )
		skip++;
	if ( state->tap_window != 0u && listed - skip > state->tap_window )
		skip = listed - state->tap_window;
	return skip;
}

static int32_t StageServingTapEmitSeq(SparkStageServingState *state, const StageServingTapView *v,
	const uint32_t *order, uint32_t s, uint32_t *tokens)
{
	const uint32_t *runs = StageServingRunsHost(state);
	const uint32_t run_count = v->kept != 0 ? v->kept[s] : runs[s + 1u] - runs[s];
	const uint32_t listed = v->steps > 1u ? v->steps : run_count;
	const uint32_t skip = StageServingTapSkipRows(state, v, order, s, listed);
	const uint32_t count = listed - skip;
	const uint32_t begin = runs[s] + skip;
	uint64_t stride = 0u;
	const uint16_t *base = SparkStageRunnerTapRows(&state->runner, 0u, v->rows, &stride);
	if ( base == 0 || count == 0u )
		return 0;
	if ( v->steps > 1u ) {
		StageServingTapFillTokens(state, v, order, begin, tokens);
	} else {
		for ( uint32_t k = 0u; k < count; ++k )
			tokens[k] = v->submission->token_ids[order[begin + k]];
	}
	const uint32_t cap = state->tap_stream != 0 ? STAGE_SERVING_TAP_STREAM_ROWS : count;
	for ( uint32_t off = 0u; off < count; ) {
		const uint32_t part = count - off > cap ? cap : count - off;
		const StageServingTapPart p = { v, base, order, tokens, stride, s, begin, count, off, part };
		if ( StageServingTapEmitPart(state, &p) != 0 )
			return -1;
		off += part;
	}
	return 0;
}

static void StageServingTapEmitView(SparkStageServingState *state, const StageServingTapView *v)
{
	const uint32_t use_path = state->tree_frame != 0u && v->kept != 0 ? 1u : 0u;
	const uint32_t *order = use_path != 0u ? state->path_rows : StageServingOrderHost(state);
	uint32_t tokens[SPARK_STAGE_SERVING_MAX_ROWS];
	if ( state->tap_socket >= 0 && StageServingTapWait(state) != 0 ) {
		fprintf(stderr, "%s adapter: tap stream %s send failed after %" PRIu64 " bytes; "
			"taps pause and the stream reconnects\n",
			state->model->module_tag, state->tap_stream, state->tap_written);
		StageServingTapStreamDrop(state);
		return;
	}
	for ( uint32_t s = 0u; s < v->active && StageServingTapOpen(state) != 0u; ++s ) {
		if ( StageServingTapEmitSeq(state, v, order, s, tokens) != 0 )
			return;
	}
	if ( state->tap_socket >= 0 && StageServingTapFlush(state) != 0 ) {
		fprintf(stderr, "%s adapter: tap stream %s send failed after %" PRIu64 " bytes: %s; "
			"taps pause and the stream reconnects\n",
			state->model->module_tag, state->tap_stream, state->tap_written, strerror(errno));
		StageServingTapStreamDrop(state);
	}
}

#endif
