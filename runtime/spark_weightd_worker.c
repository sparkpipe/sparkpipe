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
	pthread_cond_t work_ready,idle_changed;
	SparkDeviceInstance instance;
	SparkStatus startup;
	uint32_t ready,stop,active,head,count;
	SparkWeightdWork jobs[SPARK_WEIGHTD_WORK_QUEUE_CAPACITY];
};

static void *worker_main(void *argument) {
	SparkWeightdWorker *worker = argument;
	SparkWeightdWork job;
	SparkStatus status;
	status = SparkDeviceThreadBind(worker->instance) == SPARK_STATUS_OK ? SPARK_STATUS_OK : SPARK_STATUS_TARGET_MISMATCH; pthread_mutex_lock(&worker->mutex);
	worker->startup = status; worker->ready = 1u; pthread_cond_broadcast(&worker->idle_changed);
	while ( status == SPARK_STATUS_OK && worker->stop == 0u ) {
		while ( worker->count == 0u && worker->stop == 0u ) pthread_cond_wait(&worker->work_ready,&worker->mutex);
		if ( worker->stop != 0u ) break;
		job = worker->jobs[worker->head]; worker->head = ((worker->head + 1u) % SPARK_WEIGHTD_WORK_QUEUE_CAPACITY); worker->count--; worker->active = 1u;
		pthread_mutex_unlock(&worker->mutex); job.function(job.context); pthread_mutex_lock(&worker->mutex); worker->active = 0u;
		if ( worker->count == 0u ) pthread_cond_broadcast(&worker->idle_changed);
	}
	pthread_mutex_unlock(&worker->mutex);
	return(0);
}

static void worker_free(SparkWeightdWorker *worker) {
	pthread_cond_destroy(&worker->idle_changed); pthread_cond_destroy(&worker->work_ready); pthread_mutex_destroy(&worker->mutex); free(worker);
}

SparkStatus SparkWeightdWorkerCreate(SparkWeightdWorker **out) {
	SparkWeightdWorker *worker;
	SparkStatus status;
	SparkDeviceInstance instance = 0u;
	if ( out == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	*out = 0;
	if ( SparkWeightdDeviceOpen() != SPARK_STATUS_OK || SparkDeviceThreadInstance(&instance) != SPARK_STATUS_OK ) SPARK_FAIL(SPARK_STATUS_TARGET_MISMATCH);
	worker = calloc(1u,sizeof(*worker));
	if ( worker == 0 ) SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
	worker->instance = instance;
	if ( pthread_mutex_init(&worker->mutex,0) != 0 ) { free(worker); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	if ( pthread_cond_init(&worker->work_ready,0) != 0 ) {
		pthread_mutex_destroy(&worker->mutex); free(worker); SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( pthread_cond_init(&worker->idle_changed,0) != 0 ) {
		pthread_cond_destroy(&worker->work_ready); pthread_mutex_destroy(&worker->mutex); free(worker); SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	}
	if ( pthread_create(&worker->thread,0,worker_main,worker) != 0 ) { worker_free(worker); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	pthread_mutex_lock(&worker->mutex);
	while ( worker->ready == 0u ) pthread_cond_wait(&worker->idle_changed,&worker->mutex);
	status = worker->startup; pthread_mutex_unlock(&worker->mutex);
	if ( status != SPARK_STATUS_OK ) {
		pthread_join(worker->thread,0); worker_free(worker); SPARK_RETURN(status);
	}
	*out = worker;
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdWorkerSubmit(SparkWeightdWorker *worker,SparkWeightdWorkFunction function,void *context) {
	uint32_t tail;
	if ( worker == 0 || function == 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&worker->mutex);
	if ( worker->stop != 0u || worker->count == SPARK_WEIGHTD_WORK_QUEUE_CAPACITY ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_BUSY); }
	tail = ((worker->head + worker->count) % SPARK_WEIGHTD_WORK_QUEUE_CAPACITY); worker->jobs[tail].function = function; worker->jobs[tail].context = context;
	worker->count++; pthread_cond_signal(&worker->work_ready); pthread_mutex_unlock(&worker->mutex);
	return(SPARK_STATUS_OK);
}

SparkStatus SparkWeightdWorkerWaitIdle(SparkWeightdWorker *worker,uint64_t timeout_nanoseconds) {
	struct timespec wall,deadline;
	uint64_t start,current,remaining,target_ns;
	if ( worker == 0 || pthread_equal(pthread_self(),worker->thread) != 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	start = SparkMonotonicNs();
	if ( start == 0u ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	pthread_mutex_lock(&worker->mutex);
	for (;;) {
		int wait_error;
		if ( worker->count == 0u && worker->active == 0u ) { pthread_mutex_unlock(&worker->mutex); return(SPARK_STATUS_OK); }
		current = SparkMonotonicNs();
		if ( current == 0u ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
		if ( current < start || (current - start) >= timeout_nanoseconds ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_BUSY); }
		remaining = (timeout_nanoseconds - (current - start));
		if ( clock_gettime(CLOCK_REALTIME,&wall) != 0 ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
		target_ns = (uint64_t)wall.tv_nsec + (remaining % UINT64_C(1000000000));
		deadline.tv_sec = wall.tv_sec + (time_t)(remaining / UINT64_C(1000000000)) + (time_t)(target_ns / UINT64_C(1000000000));
		deadline.tv_nsec = (long)(target_ns % UINT64_C(1000000000)); wait_error = pthread_cond_timedwait(&worker->idle_changed,&worker->mutex,&deadline);
		if ( wait_error == ETIMEDOUT ) {
			if ( worker->count == 0u && worker->active == 0u ) { pthread_mutex_unlock(&worker->mutex); return(SPARK_STATUS_OK); }
			pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		if ( wait_error != 0 ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_IO_ERROR); }
	}
}

SparkStatus SparkWeightdWorkerDestroy(SparkWeightdWorker *worker) {
	if ( worker == 0 || pthread_equal(pthread_self(),worker->thread) != 0 ) SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	pthread_mutex_lock(&worker->mutex);
	if ( worker->count != 0u || worker->active != 0u ) { pthread_mutex_unlock(&worker->mutex); SPARK_FAIL(SPARK_STATUS_BUSY); }
	worker->stop = 1u; pthread_cond_signal(&worker->work_ready); pthread_mutex_unlock(&worker->mutex);
	if ( pthread_join(worker->thread,0) != 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
	worker_free(worker);
	return(SPARK_STATUS_OK);
}
