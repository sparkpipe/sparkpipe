#include <inttypes.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "inference/runner/device_collective.h"

#define LOCAL_COLLECTIVE_POOL_CAP 256u
#define LOCAL_EXCHANGE_SIG \
	void *context, uint32_t rank, SparkDeviceQueue *queue, SparkDeviceRange source, \
	uint64_t source_stride, uint64_t bytes, SparkDeviceRange lanes

typedef struct LocalCollective
{
	_Atomic uint32_t in_use;
	_Atomic uint32_t arrived;
	_Atomic uint32_t generation;
	_Atomic uint32_t aborted;
	uint32_t degree;
	SparkDeviceRange published[SPARK_DEVICE_COLLECTIVE_MAX_RANKS];
} LocalCollective;

static LocalCollective s_local_pool[LOCAL_COLLECTIVE_POOL_CAP];

static void LocalWakeAll(_Atomic uint32_t *word)
{
#ifdef __linux__
	(void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, INT32_MAX, 0, 0, 0);
#else
	(void)word;
#endif
}

static void LocalWaitWord(_Atomic uint32_t *word, uint32_t expected)
{
#ifdef __linux__
	(void)syscall(SYS_futex, (uint32_t *)word, FUTEX_WAIT | FUTEX_PRIVATE_FLAG, expected, 0, 0, 0);
#else
	if ( atomic_load_explicit(word, memory_order_acquire) == expected )
		sched_yield();
#endif
}

static SparkStatus LocalBarrier(LocalCollective *local)
{
	const uint32_t generation = atomic_load_explicit(&local->generation, memory_order_acquire);
	if ( atomic_load_explicit(&local->aborted, memory_order_acquire) != 0u )
		return SPARK_STATUS_IO_ERROR;
	if ( atomic_fetch_add_explicit(&local->arrived, 1u, memory_order_acq_rel) + 1u == local->degree )
	{
		atomic_store_explicit(&local->arrived, 0u, memory_order_release);
		atomic_fetch_add_explicit(&local->generation, 1u, memory_order_acq_rel);
		LocalWakeAll(&local->generation);
		return atomic_load_explicit(&local->aborted, memory_order_acquire) != 0u
			? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
	}
	while ( atomic_load_explicit(&local->aborted, memory_order_acquire) == 0u &&
			atomic_load_explicit(&local->generation, memory_order_acquire) == generation )
		LocalWaitWord(&local->generation, generation);
	return atomic_load_explicit(&local->aborted, memory_order_acquire) != 0u
		? SPARK_STATUS_IO_ERROR : SPARK_STATUS_OK;
}

static void LocalAbort(void *context)
{
	LocalCollective *local = (LocalCollective *)context;
	atomic_store_explicit(&local->aborted, 1u, memory_order_release);
	atomic_fetch_add_explicit(&local->generation, 1u, memory_order_acq_rel);
	LocalWakeAll(&local->generation);
}

static SparkStatus LocalExchange(LOCAL_EXCHANGE_SIG)
{
	LocalCollective *local = (LocalCollective *)context;
	SparkStatus status = (rank < local->degree && bytes != 0u)
		? SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER)
		: SPARK_STATUS_INVALID_ARGUMENT;
	if ( status != SPARK_STATUS_OK )
	{
		fprintf(stderr, "device_collective: rank %u cannot enter the exchange (status %" PRId32 ")\n",
			rank, (int32_t)status);
		LocalAbort(local);
		return status;
	}
	local->published[rank] = source;
	status = LocalBarrier(local);
	for ( uint32_t peer = 0u; status == SPARK_STATUS_OK && peer < local->degree; peer++ )
	{
		SparkDeviceRange from = local->published[peer];
		SparkDeviceRange to = lanes;
		from.offset += (uint64_t)rank * source_stride;
		to.offset += (uint64_t)peer * bytes;
		status = SparkDeviceCopy(queue, to, from, bytes);
	}
	if ( status == SPARK_STATUS_OK )
		status = SparkDeviceQueueWait(queue, SPARK_DEVICE_WAIT_FOREVER);
	if ( status != SPARK_STATUS_OK )
	{
		LocalAbort(local);
		return status;
	}
	return LocalBarrier(local);
}

static LocalCollective *local_alloc_slot(uint32_t degree)
{
	for ( uint32_t i = 0u; i < LOCAL_COLLECTIVE_POOL_CAP; ++i )
	{
		uint32_t expected = 0u;
		if ( atomic_compare_exchange_strong_explicit(
				&s_local_pool[i].in_use, &expected, 1u,
				memory_order_acq_rel, memory_order_relaxed) )
		{
			atomic_store_explicit(&s_local_pool[i].arrived, 0u, memory_order_relaxed);
			atomic_store_explicit(&s_local_pool[i].generation, 0u, memory_order_relaxed);
			atomic_store_explicit(&s_local_pool[i].aborted, 0u, memory_order_relaxed);
			s_local_pool[i].degree = degree;
			memset(s_local_pool[i].published, 0, sizeof(s_local_pool[i].published));
			return &s_local_pool[i];
		}
	}
	return 0;
}

SparkStatus SparkDeviceCollectiveLocalCreate(SparkDeviceCollective *collective, uint32_t degree)
{
	memset(collective, 0, sizeof(*collective));
	if ( degree < 2u || degree > SPARK_DEVICE_COLLECTIVE_MAX_RANKS )
		return SPARK_STATUS_INVALID_ARGUMENT;
	LocalCollective *local = local_alloc_slot(degree);
	if ( local == 0 )
		return SPARK_STATUS_CAPACITY_EXCEEDED;
	collective->context = local;
	collective->degree = degree;
	collective->exchange = LocalExchange;
	collective->abort = LocalAbort;
	return SPARK_STATUS_OK;
}

void SparkDeviceCollectiveLocalDestroy(SparkDeviceCollective *collective)
{
	LocalCollective *local = (LocalCollective *)collective->context;
	if ( local != 0 )
		atomic_store_explicit(&local->in_use, 0u, memory_order_release);
	memset(collective, 0, sizeof(*collective));
}
