#pragma once

static int32_t StageServingTapSend(int32_t fd, const uint8_t *data, size_t bytes)
{
	while (bytes != 0u) {
		const ssize_t sent = send(fd, data, bytes, STAGE_SERVING_TAP_SEND_FLAGS);
		if (sent < 0 && errno == EINTR) {
			continue;
		}
		if (sent <= 0) {
			return -1;
		}
		data += (size_t)sent;
		bytes -= (size_t)sent;
	}
	return 0;
}

static void *StageServingTapWorker(void *arg)
{
	SparkStageServingState *state = (SparkStageServingState *)arg;
	pthread_mutex_lock(&state->tap_lock);
	while (state->tap_thread_stop == 0u) {
		while (state->tap_async_bytes == 0u && state->tap_thread_stop == 0u) {
			pthread_cond_wait(&state->tap_cond, &state->tap_lock);
		}
		if (state->tap_async_bytes != 0u) {
			const size_t nbytes = state->tap_async_bytes;
			const int32_t fd = (int32_t)state->tap_socket;
			const uint8_t *buf = state->tap_async_buf;
			pthread_mutex_unlock(&state->tap_lock);
			const int32_t rc = fd >= 0 ? StageServingTapSend(fd, buf, nbytes) : -1;
			pthread_mutex_lock(&state->tap_lock);
			if (rc != 0) {
				state->tap_async_failed = 1u;
			}
			state->tap_async_bytes = 0u;
			pthread_cond_broadcast(&state->tap_cond);
		}
	}
	pthread_mutex_unlock(&state->tap_lock);
	return 0;
}

static int32_t StageServingTapWait(SparkStageServingState *state)
{
	if (state->tap_thread_live == 0u) {
		return 0;
	}
	pthread_mutex_lock(&state->tap_lock);
	while (state->tap_async_bytes != 0u) {
		pthread_cond_wait(&state->tap_cond, &state->tap_lock);
	}
	const uint32_t failed = state->tap_async_failed;
	state->tap_async_failed = 0u;
	pthread_mutex_unlock(&state->tap_lock);
	return failed != 0u ? -1 : 0;
}

static int32_t StageServingTapSwapAsync(SparkStageServingState *state)
{
	pthread_mutex_lock(&state->tap_lock);
	while (state->tap_async_bytes != 0u) {
		pthread_cond_wait(&state->tap_cond, &state->tap_lock);
	}
	const uint32_t failed = state->tap_async_failed;
	state->tap_async_failed = 0u;
	if (failed == 0u) {
		uint8_t *prev_buf = state->tap_buffer;
		const size_t prev_cap = state->tap_cap;
		state->tap_buffer = state->tap_async_buf;
		state->tap_cap = state->tap_async_cap;
		state->tap_async_buf = prev_buf;
		state->tap_async_cap = prev_cap;
		state->tap_async_bytes = state->tap_buffered;
		pthread_cond_signal(&state->tap_cond);
	}
	state->tap_buffered = 0u;
	pthread_mutex_unlock(&state->tap_lock);
	return failed != 0u ? -1 : 0;
}

static int32_t StageServingTapFlush(SparkStageServingState *state)
{
	if (state->tap_socket < 0 || state->tap_buffered == 0u) {
		state->tap_buffered = 0u;
		return 0;
	}
	if (state->tap_thread_live == 0u || state->tap_buffered < 4096u) {
		const int32_t rc = StageServingTapWait(state) != 0
			? -1
			: StageServingTapSend((int32_t)state->tap_socket, state->tap_buffer, state->tap_buffered);
		state->tap_buffered = 0u;
		return rc;
	}
	return StageServingTapSwapAsync(state);
}
