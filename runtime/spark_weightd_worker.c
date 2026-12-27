#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "sparkpipe/spark_weightd_worker.h"
#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_weightd_device.h"
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>

typedef struct SparkWeightdWork {
	SparkWeightdWorkFunction function;
	void *context;
} SparkWeightdWork;

struct SparkWeightdWorker {
	pthread_t thread;
	pthread_mutex_t mutex;
	pthread_cond_t work_ready;
	pthread_cond_t idle_changed;
	SparkDeviceInstance instance;
	SparkStatus startup;
	uint32_t ready;
	uint32_t stop;
	uint32_t active;
	uint32_t head;
	uint32_t count;
	SparkWeightdWork jobs[SPARK_WEIGHTD_WORK_QUEUE_CAPACITY];
};

static void *worker_main(void *argument)
{
	SparkWeightdWorker *worker = argument;
	SparkStatus status = SparkDeviceThreadBind(worker->instance) == SPARK_STATUS_OK
		? SPARK_STATUS_OK : SPARK_STATUS_TARGET_MISMATCH;
	pthread_mutex_lock(&worker->mutex);
	worker->startup = status;
	worker->ready = 1u;
	pthread_cond_broadcast(&worker->idle_changed);
	while (status == SPARK_STATUS_OK && worker->stop == 0u) {
		SparkWeightdWork job;
		while (worker->count == 0u && worker->stop == 0u) {
			pthread_cond_wait(&worker->work_ready, &worker->mutex);
		}
		if (worker->stop != 0u) {
			break;
		}
		job = worker->jobs[worker->head];
		worker->head = (worker->head + 1u) % SPARK_WEIGHTD_WORK_QUEUE_CAPACITY;
		worker->count--;
		worker->active = 1u;
		pthread_mutex_unlock(&worker->mutex);
		job.function(job.context);
		pthread_mutex_lock(&worker->mutex);
		worker->active = 0u;
		if (worker->count == 0u) {
			pthread_cond_broadcast(&worker->idle_changed);
		}
	}
	pthread_mutex_unlock(&worker->mutex);
	return 0;
}

static void worker_free(SparkWeightdWorker *worker)
{
	pthread_cond_destroy(&worker->idle_changed);
	pthread_cond_destroy(&worker->work_ready);
	pthread_mutex_destroy(&worker->mutex);
	free(worker);
}

static SparkWeightdWorker *worker_create_state(void)
{
	return calloc(1u, sizeof(SparkWeightdWorker));
}

static SparkStatus worker_init_sync(SparkWeightdWorker *worker)
{
	if (pthread_mutex_init(&worker->mutex, 0) != 0) {
		free(worker);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (pthread_cond_init(&worker->work_ready, 0) != 0) {
		pthread_mutex_destroy(&worker->mutex);
		free(worker);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (pthread_cond_init(&worker->idle_changed, 0) != 0) {
		pthread_cond_destroy(&worker->work_ready);
		pthread_mutex_destroy(&worker->mutex);
		free(worker);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdWorkerCreate(SparkWeightdWorker **out)
{
	SparkWeightdWorker *worker;
	SparkStatus status;
	SparkDeviceInstance instance = 0u;
	if (out == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	*out = 0;
	if (SparkWeightdDeviceOpen() != SPARK_STATUS_OK ||
		SparkDeviceThreadInstance(&instance) != SPARK_STATUS_OK) {
		SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	}
	worker = worker_create_state();
	if (worker == 0) {
		SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	}
	worker->instance = instance;
	status = worker_init_sync(worker);
	if (status != SPARK_STATUS_OK) {
		SPARK_RETURN(status);
	}
	if (pthread_create(&worker->thread, 0, worker_main, worker) != 0) {
		worker_free(worker);
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	pthread_mutex_lock(&worker->mutex);
	while (worker->ready == 0u) {
		pthread_cond_wait(&worker->idle_changed, &worker->mutex);
	}
	status = worker->startup;
	pthread_mutex_unlock(&worker->mutex);
	if (status != SPARK_STATUS_OK) {
		pthread_join(worker->thread, 0);
		worker_free(worker);
		SPARK_RETURN(status);
	}
	*out = worker;
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdWorkerSubmit(
	SparkWeightdWorker *worker,
	SparkWeightdWorkFunction function,
	void *context)
{
	uint32_t tail;
	if (worker == 0 || function == 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	pthread_mutex_lock(&worker->mutex);
	if (worker->stop != 0u || worker->count == SPARK_WEIGHTD_WORK_QUEUE_CAPACITY) {
		pthread_mutex_unlock(&worker->mutex);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	tail = (worker->head + worker->count) % SPARK_WEIGHTD_WORK_QUEUE_CAPACITY;
	worker->jobs[tail].function = function;
	worker->jobs[tail].context = context;
	worker->count++;
	pthread_cond_signal(&worker->work_ready);
	pthread_mutex_unlock(&worker->mutex);
	return SPARK_STATUS_OK;
}

static SparkStatus worker_wait_step(
	SparkWeightdWorker *worker,
	uint64_t start,
	uint64_t timeout_ns)
{
	struct timespec wall;
	struct timespec deadline;
	uint64_t current = SparkMonotonicNs();
	uint64_t remaining;
	uint64_t target_ns;
	int32_t wait_error;
	if (current == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if (current < start || (current - start) >= timeout_ns) {
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	remaining = timeout_ns - (current - start);
	if (clock_gettime(CLOCK_REALTIME, &wall) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	target_ns = (uint64_t)wall.tv_nsec + (remaining % UINT64_C(1000000000));
	deadline.tv_sec = wall.tv_sec + (time_t)(remaining / UINT64_C(1000000000)) +
		(time_t)(target_ns / UINT64_C(1000000000));
	deadline.tv_nsec = (int64_t)(target_ns % UINT64_C(1000000000));
	wait_error = (int32_t)pthread_cond_timedwait(&worker->idle_changed, &worker->mutex, &deadline);
	if (wait_error == ETIMEDOUT) {
		if (worker->count == 0u && worker->active == 0u) {
			return SPARK_STATUS_OK;
		}
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	if (wait_error != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdWorkerWaitIdle(SparkWeightdWorker *worker, uint64_t timeout_nanoseconds)
{
	uint64_t start;
	if (worker == 0 || pthread_equal(pthread_self(), worker->thread) != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	start = SparkMonotonicNs();
	if (start == 0u) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	pthread_mutex_lock(&worker->mutex);
	while (worker->count != 0u || worker->active != 0u) {
		SparkStatus status = worker_wait_step(worker, start, timeout_nanoseconds);
		if (status != SPARK_STATUS_OK) {
			pthread_mutex_unlock(&worker->mutex);
			SPARK_RETURN(status);
		}
	}
	pthread_mutex_unlock(&worker->mutex);
	return SPARK_STATUS_OK;
}

SparkStatus SparkWeightdWorkerDestroy(SparkWeightdWorker *worker)
{
	if (worker == 0 || pthread_equal(pthread_self(), worker->thread) != 0) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	pthread_mutex_lock(&worker->mutex);
	if (worker->count != 0u || worker->active != 0u) {
		pthread_mutex_unlock(&worker->mutex);
		SPARK_FAIL(SPARK_STATUS_BUSY);
	}
	worker->stop = 1u;
	pthread_cond_signal(&worker->work_ready);
	pthread_mutex_unlock(&worker->mutex);
	if (pthread_join(worker->thread, 0) != 0) {
		SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	worker_free(worker);
	return SPARK_STATUS_OK;
}
