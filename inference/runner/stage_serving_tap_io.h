static int32_t StageServingTapSend(int32_t fd, const uint8_t *data, size_t bytes)
{
	while (bytes != 0u) {
		const ssize_t n = send(fd, data, bytes, MSG_NOSIGNAL);
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n <= 0) {
			return -1;
		}
		data += (size_t)n;
		bytes -= (size_t)n;
	}
	return 0;
}

static void *StageServingTapWorker(void *arg)
{
	SparkStageServingState *s = (SparkStageServingState *)arg;
	pthread_mutex_lock(&s->tap_lock);
	for (;;) {
		while (s->tap_worker_pending == 0u && s->tap_worker_stop == 0u) {
			pthread_cond_wait(&s->tap_cond, &s->tap_lock);
		}
		if (s->tap_worker_pending != 0u) {
			const uint32_t bytes = s->tap_worker_bytes;
			const int32_t fd = s->tap_socket;
			s->tap_worker_pending = 0u;
			pthread_mutex_unlock(&s->tap_lock);
			if (fd < 0 || StageServingTapSend(fd, s->tap_worker_buffer, bytes) != 0) {
				pthread_mutex_lock(&s->tap_lock);
				s->tap_worker_failed = 1u;
				pthread_cond_broadcast(&s->tap_done);
				continue;
			}
			pthread_mutex_lock(&s->tap_lock);
			pthread_cond_broadcast(&s->tap_done);
			continue;
		}
		if (s->tap_worker_stop != 0u) {
			break;
		}
	}
	pthread_mutex_unlock(&s->tap_lock);
	return 0;
}

static int32_t StageServingTapWait(SparkStageServingState *s)
{
	uint32_t failed;
	if (s->tap_thread_live == 0u) {
		return 0;
	}
	pthread_mutex_lock(&s->tap_lock);
	while (s->tap_worker_pending != 0u) {
		pthread_cond_wait(&s->tap_done, &s->tap_lock);
	}
	failed = s->tap_worker_failed;
	pthread_mutex_unlock(&s->tap_lock);
	return failed != 0u ? -1 : 0;
}

static int32_t StageServingTapFlush(SparkStageServingState *state)
{
	uint32_t failed;
	if (state->tap_socket < 0 || state->tap_buffered == 0u) {
		state->tap_buffered = 0u;
		return 0;
	}
	if (state->tap_thread_live == 0u) {
		const int32_t rc = StageServingTapSend(state->tap_socket, state->tap_buffer, state->tap_buffered);
		state->tap_buffered = 0u;
		return rc;
	}
	pthread_mutex_lock(&state->tap_lock);
	while (state->tap_worker_pending != 0u) {
		pthread_cond_wait(&state->tap_done, &state->tap_lock);
	}
	if (state->tap_worker_failed == 0u) {
		uint8_t *swap = state->tap_buffer;
		state->tap_buffer = state->tap_worker_buffer;
		state->tap_worker_buffer = swap;
		state->tap_worker_bytes = state->tap_buffered;
		state->tap_worker_pending = 1u;
		pthread_cond_signal(&state->tap_cond);
	}
	failed = state->tap_worker_failed;
	state->tap_buffered = 0u;
	pthread_mutex_unlock(&state->tap_lock);
	return failed != 0u ? -1 : 0;
}
