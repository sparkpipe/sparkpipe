#include "cuda_runtime_api.h"
#include "cuda.h"
#include "sparkpipe/spark_tp_mesh_round_control.h"
#include "sparkpipe/spark_tp_device_collective.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint32_t cuda_capture_depth;

#define CUDA_STUB_ALLOC_MAGIC UINT32_C(0x53545542)
#define CUDA_STUB_MAX_TRACKED 4096

typedef struct cuda_stub_alloc_header
{
    uint32_t magic;
    uint32_t tracked;
    uint64_t bytes;
    uint32_t pinned;
    uint32_t reserved;
} cuda_stub_alloc_header;

static void *cuda_stub_tracked[CUDA_STUB_MAX_TRACKED];
static uint32_t cuda_stub_tracked_count;
static uint32_t cuda_stub_alloc_calls;
static int32_t cuda_stub_fail_alloc_at = -1;
static uint32_t cuda_stub_host_map_calls;
static int32_t cuda_stub_fail_host_map_at = -1;
static uint32_t cuda_stub_export_calls;
static uint32_t cuda_stub_fail_export_at;
static pthread_mutex_t cuda_stub_ledger_mutex = PTHREAD_MUTEX_INITIALIZER;

CUresult cuCtxSetCurrent(CUcontext ctx)
{
    return ctx != 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuCtxGetCurrent(CUcontext *pctx)
{
    static uint8_t context;
    if (pctx == 0)
        return CUDA_ERROR_INVALID_VALUE;
    *pctx = (CUcontext)&context;
    return CUDA_SUCCESS;
}

static void cuda_stub_ledger_lock(void)
{
    (void)pthread_mutex_lock(&cuda_stub_ledger_mutex);
}

static void cuda_stub_ledger_unlock(void)
{
    (void)pthread_mutex_unlock(&cuda_stub_ledger_mutex);
}

static cudaError_t cuda_stub_alloc_kind(void **pointer, size_t bytes, uint32_t pinned);

static cudaError_t cuda_stub_alloc(void **pointer, size_t bytes)
{
    return cuda_stub_alloc_kind(pointer, bytes, 1u);
}

static cudaError_t cuda_stub_alloc_kind(void **pointer, size_t bytes, uint32_t pinned)
{
    cuda_stub_alloc_header *header;
    cudaError_t result;
    cuda_stub_ledger_lock();
    cuda_stub_alloc_calls++;
    if (pointer == 0 || bytes == 0u || cuda_stub_alloc_calls ==
        (uint32_t)cuda_stub_fail_alloc_at)
    {
        cuda_stub_ledger_unlock();
        return cudaErrorMemoryAllocation;
    }
    header = (cuda_stub_alloc_header *)malloc(bytes + sizeof(*header));
    if (header == 0)
    {
        cuda_stub_ledger_unlock();
        return cudaErrorMemoryAllocation;
    }
    header->magic = CUDA_STUB_ALLOC_MAGIC;
    header->bytes = bytes;
    header->pinned = pinned;
    header->reserved = 0u;
    if (cuda_stub_tracked_count < CUDA_STUB_MAX_TRACKED)
    {
        header->tracked = 1u;
        cuda_stub_tracked[cuda_stub_tracked_count++] = header + 1;
    }
    else
    {
        header->tracked = 0u;
    }
    *pointer = header + 1;
    result = cudaSuccess;
    cuda_stub_ledger_unlock();
    return result;
}

static cudaError_t cuda_stub_free(void *pointer)
{
    cuda_stub_alloc_header *header;
    uint32_t index;
    cudaError_t result;
    if (pointer == 0)
    {
        return cudaSuccess;
    }
    cuda_stub_ledger_lock();
    header = ((cuda_stub_alloc_header *)pointer) - 1;
    if (header->magic != CUDA_STUB_ALLOC_MAGIC)
    {
        cuda_stub_ledger_unlock();
        return cudaErrorInvalidValue;
    }
    header->magic = 0u;
    if (header->tracked != 0u)
    {
        for (index = 0u; index < cuda_stub_tracked_count; index++)
        {
            if (cuda_stub_tracked[index] == pointer)
            {
                cuda_stub_tracked[index] =
                    cuda_stub_tracked[--cuda_stub_tracked_count];
                break;
            }
        }
    }
    result = cudaSuccess;
    cuda_stub_ledger_unlock();
    free(header);
    return result;
}

void spark_stub_cuda_reset_faults(void)
{
    cuda_stub_ledger_lock();
    while (cuda_stub_tracked_count != 0u)
    {
        void *pointer = cuda_stub_tracked[0];
        cuda_stub_alloc_header *header =
            ((cuda_stub_alloc_header *)pointer) - 1;
        header->magic = 0u;
        cuda_stub_tracked[0] = cuda_stub_tracked[--cuda_stub_tracked_count];
        free(header);
    }
    cuda_stub_alloc_calls = 0u;
    cuda_stub_fail_alloc_at = -1;
    cuda_stub_host_map_calls = 0u;
    cuda_stub_fail_host_map_at = -1;
    cuda_stub_export_calls = 0u;
    cuda_stub_fail_export_at = 0u;
    cuda_stub_ledger_unlock();
}

void spark_stub_cuda_fail_alloc_call(uint32_t one_based_call_index)
{
    cuda_stub_fail_alloc_at = (int32_t)one_based_call_index;
}

void spark_stub_cuda_fail_next_alloc(void)
{
    cuda_stub_ledger_lock();
    cuda_stub_fail_alloc_at = (int32_t)(cuda_stub_alloc_calls + 1u);
    cuda_stub_ledger_unlock();
}

void spark_stub_cuda_fail_alloc_after(uint32_t calls)
{
    cuda_stub_ledger_lock();
    cuda_stub_fail_alloc_at = (int32_t)(cuda_stub_alloc_calls + calls);
    cuda_stub_ledger_unlock();
}

void spark_stub_cuda_fail_export_after(uint32_t calls)
{
    cuda_stub_fail_export_at = cuda_stub_export_calls + calls;
}

void spark_stub_cuda_fail_host_map_call(uint32_t one_based_call_index)
{
    cuda_stub_fail_host_map_at = (int32_t)one_based_call_index;
}

uint32_t spark_stub_cuda_outstanding_allocs(void)
{
    uint32_t outstanding;
    cuda_stub_ledger_lock();
    outstanding = cuda_stub_tracked_count;
    cuda_stub_ledger_unlock();
    return outstanding;
}

static void *cuda_stub_host_registered[CUDA_STUB_MAX_TRACKED];
static size_t cuda_stub_host_registered_bytes[CUDA_STUB_MAX_TRACKED];
static uint32_t cuda_stub_host_registered_count;
static int cuda_stub_discrete = -1;

typedef struct cuda_stub_pending
{
    unsigned char *destination;
    const unsigned char *source;
    unsigned char *staged;
    size_t bytes;
    int value;
    uint32_t fill;
} cuda_stub_pending;

static cuda_stub_pending *cuda_stub_pending_ops;
static size_t cuda_stub_pending_count, cuda_stub_pending_capacity;
static pthread_mutex_t cuda_stub_pending_mutex = PTHREAD_MUTEX_INITIALIZER;
static void *cuda_stub_streams[CUDA_STUB_MAX_TRACKED];
static uint32_t cuda_stub_stream_count;

void spark_stub_cuda_discrete_ordering(uint32_t enabled)
{
    cuda_stub_discrete = enabled != 0u ? 1 : 0;
}

static uint32_t cuda_stub_discrete_on(void)
{
    if (cuda_stub_discrete < 0)
    {
        const char *mode = getenv("SPARK_STUB_CUDA_DISCRETE");
        cuda_stub_discrete = mode != 0 && mode[0] == '1' ? 1 : 0;
    }
    return cuda_stub_discrete > 0 ? 1u : 0u;
}

static uint32_t cuda_stub_pinned(const void *pointer)
{
    uintptr_t address = (uintptr_t)pointer;
    uint32_t index, pinned = 0u;
    cuda_stub_ledger_lock();
    for (index = 0u; pinned == 0u && index < cuda_stub_tracked_count; index++)
    {
        const cuda_stub_alloc_header *header = ((const cuda_stub_alloc_header *)cuda_stub_tracked[index]) - 1;
        uintptr_t first = (uintptr_t)cuda_stub_tracked[index];
        if (header->pinned != 0u && address >= first && address < first + header->bytes)
            pinned = 1u;
    }
    for (index = 0u; pinned == 0u && index < cuda_stub_host_registered_count; index++)
    {
        uintptr_t first = (uintptr_t)cuda_stub_host_registered[index];
        if (address >= first && address < first + cuda_stub_host_registered_bytes[index])
            pinned = 1u;
    }
    cuda_stub_ledger_unlock();
    return pinned;
}

static uint32_t cuda_stub_stream_blocking(cudaStream_t stream)
{
    uint32_t index, blocking = 0u;
    if (stream == 0)
        return 1u;
    cuda_stub_ledger_lock();
    for (index = 0u; index < cuda_stub_stream_count; index++)
        if (cuda_stub_streams[index] == (void *)stream)
            blocking = (*(unsigned int *)stream & cudaStreamNonBlocking) == 0u ? 1u : 0u;
    cuda_stub_ledger_unlock();
    return blocking;
}

static cudaError_t cuda_stub_pend(void *destination, const void *source, size_t bytes, int value, uint32_t fill, uint32_t stage)
{
    cuda_stub_pending op;
    if (destination == 0 || (fill == 0u && source == 0 && bytes != 0u))
        return cudaErrorMemoryAllocation;
    op.destination = (unsigned char *)destination;
    op.source = (const unsigned char *)source;
    op.staged = 0;
    op.bytes = bytes;
    op.value = value;
    op.fill = fill;
    if (fill == 0u && stage != 0u)
    {
        op.staged = (unsigned char *)malloc(bytes != 0u ? bytes : 1u);
        if (op.staged == 0)
            return cudaErrorMemoryAllocation;
        memcpy(op.staged, source, bytes);
    }
    pthread_mutex_lock(&cuda_stub_pending_mutex);
    if (cuda_stub_pending_count == cuda_stub_pending_capacity)
    {
        size_t capacity = cuda_stub_pending_capacity != 0u ? 2u * cuda_stub_pending_capacity : 64u;
        cuda_stub_pending *grown = (cuda_stub_pending *)realloc(cuda_stub_pending_ops, capacity * sizeof(*grown));
        if (grown == 0)
        {
            pthread_mutex_unlock(&cuda_stub_pending_mutex);
            free(op.staged);
            return cudaErrorMemoryAllocation;
        }
        cuda_stub_pending_ops = grown;
        cuda_stub_pending_capacity = capacity;
    }
    cuda_stub_pending_ops[cuda_stub_pending_count++] = op;
    pthread_mutex_unlock(&cuda_stub_pending_mutex);
    return cudaSuccess;
}

static void cuda_stub_land(void)
{
    size_t index;
    pthread_mutex_lock(&cuda_stub_pending_mutex);
    for (index = 0u; index < cuda_stub_pending_count; index++)
    {
        cuda_stub_pending *op = &cuda_stub_pending_ops[index];
        if (op->fill != 0u)
            memset(op->destination, op->value, op->bytes);
        else
            memmove(op->destination, op->staged != 0 ? op->staged : op->source, op->bytes);
        free(op->staged);
    }
    cuda_stub_pending_count = 0u;
    pthread_mutex_unlock(&cuda_stub_pending_mutex);
}

__attribute__((destructor)) static void cuda_stub_release_pending(void)
{
    size_t index;
    pthread_mutex_lock(&cuda_stub_pending_mutex);
    for (index = 0u; index < cuda_stub_pending_count; index++)
        free(cuda_stub_pending_ops[index].staged);
    free(cuda_stub_pending_ops);
    cuda_stub_pending_ops = 0;
    cuda_stub_pending_count = 0u;
    cuda_stub_pending_capacity = 0u;
    pthread_mutex_unlock(&cuda_stub_pending_mutex);
}

uint32_t spark_stub_cuda_pending_ops(void)
{
    size_t count;
    pthread_mutex_lock(&cuda_stub_pending_mutex);
    count = cuda_stub_pending_count;
    pthread_mutex_unlock(&cuda_stub_pending_mutex);
    return (uint32_t)count;
}

cudaError_t cudaMalloc(void **pointer, size_t bytes)
{
    cudaError_t error = cuda_stub_alloc_kind(pointer, bytes, 0u);
    if (error == cudaSuccess && cuda_stub_discrete_on() != 0u)
        memset(*pointer, 0xa5, bytes);
    return error;
}

cudaError_t cudaFree(void *pointer)
{
    return cuda_stub_free(pointer);
}

cudaError_t cudaMemset(void *pointer, int value, size_t bytes)
{
    if (pointer == 0 && bytes != 0u)
    {
        return cudaErrorMemoryAllocation;
    }
    if (cuda_stub_discrete_on() != 0u && cuda_stub_pinned(pointer) == 0u)
        return cuda_stub_pend(pointer, 0, bytes, value, 1u, 0u);
    memset(pointer, value, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(
    void *pointer,
    int value,
    size_t bytes,
    cudaStream_t stream)
{
    if (pointer == 0 && bytes != 0u)
        return cudaErrorMemoryAllocation;
    if (cuda_stub_discrete_on() != 0u)
    {
        if (stream == 0)
            return cuda_stub_pend(pointer, 0, bytes, value, 1u, 0u);
        if (cuda_stub_stream_blocking(stream) != 0u)
            cuda_stub_land();
    }
    memset(pointer, value, bytes);
    return cudaSuccess;
}

static uint32_t cuda_stub_sync_copy_calls;
static uint32_t cuda_stub_async_copy_calls;
static uint32_t cuda_stub_stream_wait_calls;
static cudaStream_t cuda_stub_last_wait_stream;
static cudaEvent_t cuda_stub_last_wait_event;
static spark_stub_cuda_copy_hook_t cuda_stub_copy_hook;
static void *cuda_stub_copy_hook_context;

void spark_stub_cuda_set_copy_hook(spark_stub_cuda_copy_hook_t hook, void *context)
{
    __atomic_store_n(&cuda_stub_copy_hook_context, context, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_copy_hook, hook, __ATOMIC_SEQ_CST);
}

uint32_t spark_stub_cuda_sync_copy_calls(void)
{
    return __atomic_load_n(&cuda_stub_sync_copy_calls, __ATOMIC_SEQ_CST);
}

uint32_t spark_stub_cuda_async_copy_calls(void)
{
    return __atomic_load_n(&cuda_stub_async_copy_calls, __ATOMIC_SEQ_CST);
}

void spark_stub_cuda_reset_copy_calls(void)
{
    __atomic_store_n(&cuda_stub_sync_copy_calls, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_async_copy_calls, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_stream_wait_calls, 0u, __ATOMIC_SEQ_CST);
}

uint32_t spark_stub_cuda_stream_wait_calls(void)
{
    return __atomic_load_n(&cuda_stub_stream_wait_calls, __ATOMIC_SEQ_CST);
}

cudaStream_t spark_stub_cuda_last_wait_stream(void)
{
    return __atomic_load_n(&cuda_stub_last_wait_stream, __ATOMIC_SEQ_CST);
}

cudaEvent_t spark_stub_cuda_last_wait_event(void)
{
    return __atomic_load_n(&cuda_stub_last_wait_event, __ATOMIC_SEQ_CST);
}

static void cuda_stub_count_copy(uint32_t asynchronous, cudaMemcpyKind kind, cudaStream_t stream)
{
    spark_stub_cuda_copy_hook_t hook;

    if (asynchronous != 0u)
        __atomic_fetch_add(&cuda_stub_async_copy_calls, 1u, __ATOMIC_SEQ_CST);
    else
        __atomic_fetch_add(&cuda_stub_sync_copy_calls, 1u, __ATOMIC_SEQ_CST);
    hook = __atomic_load_n(&cuda_stub_copy_hook, __ATOMIC_SEQ_CST);
    if (hook != 0)
        hook(__atomic_load_n(&cuda_stub_copy_hook_context, __ATOMIC_SEQ_CST), asynchronous, kind, stream);
}

static cudaError_t cuda_stub_copy(
    void *destination,
    const void *source,
    size_t bytes)
{
    if ((destination == 0 || source == 0) && bytes != 0u)
    {
        return cudaErrorMemoryAllocation;
    }
    memcpy(destination, source, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemcpy(
    void *destination,
    const void *source,
    size_t bytes,
    cudaMemcpyKind kind)
{
    cuda_stub_count_copy(0u, kind, 0);
    if (cuda_stub_discrete_on() != 0u)
    {
        if (kind == cudaMemcpyHostToDevice && cuda_stub_pinned(source) == 0u)
            return cuda_stub_pend(destination, source, bytes, 0, 0u, 1u);
        if (kind == cudaMemcpyDeviceToDevice)
            return cuda_stub_pend(destination, source, bytes, 0, 0u, 0u);
        cuda_stub_land();
    }
    return cuda_stub_copy(destination, source, bytes);
}

cudaError_t cudaMemcpyAsync(
    void *destination,
    const void *source,
    size_t bytes,
    cudaMemcpyKind kind,
    cudaStream_t stream)
{
    cuda_stub_count_copy(1u, kind, stream);
    if (cuda_stub_discrete_on() != 0u)
    {
        if (stream == 0)
            return cuda_stub_pend(destination, source, bytes, 0, 0u, kind == cudaMemcpyHostToDevice ? 1u : 0u);
        if (cuda_stub_stream_blocking(stream) != 0u)
            cuda_stub_land();
    }
    return cuda_stub_copy(destination, source, bytes);
}

cudaError_t cudaMemcpy2DAsync(
    void *destination,
    size_t destination_pitch,
    const void *source,
    size_t source_pitch,
    size_t width,
    size_t height,
    cudaMemcpyKind kind,
    cudaStream_t stream)
{
    size_t row_index;

    cuda_stub_count_copy(1u, kind, stream);
    if ((destination == 0 || source == 0) && width != 0u && height != 0u)
    {
        return cudaErrorMemoryAllocation;
    }
    for (row_index = 0u; row_index < height; ++row_index)
    {
        memcpy(
            (unsigned char *)destination + row_index * destination_pitch,
            (const unsigned char *)source + row_index * source_pitch,
            width);
    }
    return cudaSuccess;
}

cudaError_t cudaStreamCreate(cudaStream_t *stream)
{
    if (stream == 0)
    {
        return cudaErrorMemoryAllocation;
    }
    *stream = calloc(1u, sizeof(unsigned int));
    if (*stream == 0)
        return cudaErrorMemoryAllocation;
    cuda_stub_ledger_lock();
    if (cuda_stub_stream_count < CUDA_STUB_MAX_TRACKED)
        cuda_stub_streams[cuda_stub_stream_count++] = (void *)*stream;
    cuda_stub_ledger_unlock();
    return cudaSuccess;
}

cudaError_t cudaStreamCreateWithFlags(
    cudaStream_t *stream,
    unsigned int flags)
{
    cudaError_t error = cudaStreamCreate(stream);

    if (error == cudaSuccess)
        *(unsigned int *)*stream = flags;
    return error;
}

cudaError_t cudaStreamCreateWithPriority(
    cudaStream_t *stream,
    unsigned int flags,
    int priority)
{
    (void)priority;
    return cudaStreamCreateWithFlags(stream, flags);
}

cudaError_t cudaDeviceGetStreamPriorityRange(
    int *least_priority,
    int *greatest_priority)
{
    if (least_priority != 0)
        *least_priority = 0;
    if (greatest_priority != 0)
        *greatest_priority = -1;
    return cudaSuccess;
}

unsigned int spark_stub_cuda_stream_flags(cudaStream_t stream)
{
    return stream != 0 ? *(unsigned int *)stream : 0u;
}

cudaError_t cudaStreamDestroy(cudaStream_t stream)
{
    uint32_t index;
    cuda_stub_ledger_lock();
    for (index = 0u; index < cuda_stub_stream_count; index++)
        if (cuda_stub_streams[index] == (void *)stream)
        {
            cuda_stub_streams[index] = cuda_stub_streams[--cuda_stub_stream_count];
            break;
        }
    cuda_stub_ledger_unlock();
    free(stream);
    return cudaSuccess;
}

cudaError_t cuda_stub_stream_query_result;
uint32_t cuda_stub_stream_query_calls;

cudaError_t cudaStreamQuery(cudaStream_t stream)
{
    (void)stream;
    __atomic_add_fetch(&cuda_stub_stream_query_calls, 1u, __ATOMIC_RELAXED);
    return cuda_stub_stream_query_result;
}

uint32_t cuda_stub_stream_sync_calls;
static spark_stub_cuda_sync_hook_t cuda_stub_sync_hook;
static void *cuda_stub_sync_hook_context;

void spark_stub_cuda_set_sync_hook(spark_stub_cuda_sync_hook_t hook, void *context)
{
    __atomic_store_n(&cuda_stub_sync_hook_context, context, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_sync_hook, hook, __ATOMIC_SEQ_CST);
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream)
{
    spark_stub_cuda_sync_hook_t hook = __atomic_load_n(&cuda_stub_sync_hook, __ATOMIC_SEQ_CST);
    cuda_stub_stream_sync_calls++;
    if (cuda_stub_discrete_on() != 0u && cuda_stub_stream_blocking(stream) != 0u)
        cuda_stub_land();
    if (hook != 0)
        hook(__atomic_load_n(&cuda_stub_sync_hook_context, __ATOMIC_SEQ_CST), stream);
    return cudaSuccess;
}

cudaError_t cudaStreamWaitEvent(
    cudaStream_t stream,
    cudaEvent_t event,
    unsigned int flags)
{
    (void)flags;
    __atomic_fetch_add(&cuda_stub_stream_wait_calls, 1u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_last_wait_stream, stream, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cuda_stub_last_wait_event, event, __ATOMIC_SEQ_CST);
    return event != 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaDeviceSynchronize(void)
{
    if (cuda_stub_discrete_on() != 0u)
        cuda_stub_land();
    return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t *event)
{
    return cudaEventCreateWithFlags(event,cudaEventDefault);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags)
{
    (void)flags;
    if (event == 0)
    {
        return cudaErrorMemoryAllocation;
    }
    *event = malloc(1u);
    return *event != 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}

static uint32_t cuda_stub_destroy_count,cuda_stub_destroy_fail_at;

void spark_stub_cuda_fail_event_destroy_after(uint32_t calls)
{
    cuda_stub_destroy_fail_at = cuda_stub_destroy_count + calls;
}

cudaError_t cudaEventDestroy(cudaEvent_t event)
{
    cuda_stub_destroy_count++;
    if (cuda_stub_destroy_count == cuda_stub_destroy_fail_at)
        return cudaErrorInvalidValue;
    free(event);
    return cudaSuccess;
}

static uint32_t cuda_stub_event_pending;
static uint32_t cuda_stub_event_pending_queries;
static uint32_t cuda_stub_event_queries;
static uint32_t cuda_stub_event_record_failure;

void spark_stub_cuda_event_pending(uint32_t pending)
{
    cuda_stub_event_pending = pending;
}

void spark_stub_cuda_event_pending_queries(uint32_t queries)
{
    cuda_stub_event_pending_queries = queries;
}

uint32_t spark_stub_cuda_event_queries(void)
{
    return cuda_stub_event_queries;
}

void spark_stub_cuda_event_record_failure(uint32_t failure)
{
    cuda_stub_event_record_failure = failure;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
    (void)stream;
    if (cuda_stub_event_record_failure != 0u)
        return cudaErrorInvalidValue;
    return event != 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags)
{
    (void)flags;
    return cudaEventRecord(event, stream);
}

cudaError_t cudaEventQuery(cudaEvent_t event)
{
    cuda_stub_event_queries++;
    if (event != 0 && cuda_stub_event_pending != 0u)
        return cudaErrorNotReady;
    if (event != 0 && cuda_stub_event_pending_queries != 0u)
    {
        cuda_stub_event_pending_queries--;
        return cudaErrorNotReady;
    }
    return event != 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventElapsedTime(float *milliseconds, cudaEvent_t start,
    cudaEvent_t stop)
{
    if (milliseconds == 0 || start == 0 || stop == 0)
        return cudaErrorInvalidValue;
    *milliseconds = 0.0f;
    return cudaSuccess;
}

cudaError_t cudaEventSynchronize(cudaEvent_t event)
{
    return event != 0 ? cudaSuccess : cudaErrorInvalidValue;
}

uint32_t cuda_stub_host_register_calls;
uint32_t cuda_stub_host_register_flags;
uint32_t cuda_stub_host_unregister_calls;
int cuda_stub_host_register_result;
int cuda_stub_host_unregister_result;

uint32_t spark_stub_cuda_host_registered(void *address)
{
    uint32_t index,found = 0u;
    cuda_stub_ledger_lock();
    for ( index = 0u; index < cuda_stub_host_registered_count; index++ )
        if ( cuda_stub_host_registered[index] == address )
            found = 1u;
    cuda_stub_ledger_unlock();
    return found;
}

cudaError_t cudaHostRegister(void *address,size_t bytes,unsigned int flags)
{
    uint32_t index;
    uintptr_t first = (uintptr_t)address;
    cudaError_t result;
    cuda_stub_ledger_lock();
    cuda_stub_host_register_calls++;
    cuda_stub_host_register_flags = flags;
    result = cuda_stub_host_register_result;
    if ( result == cudaSuccess && (address == 0 || bytes == 0u ||
            bytes > UINTPTR_MAX - first || cuda_stub_host_registered_count == CUDA_STUB_MAX_TRACKED) )
        result = cudaErrorInvalidValue;
    for ( index = 0u; result == cudaSuccess && index < cuda_stub_host_registered_count; index++ )
    {
        uintptr_t registered = (uintptr_t)cuda_stub_host_registered[index];
        if ( first < registered + cuda_stub_host_registered_bytes[index] && registered < first + bytes )
            result = cudaErrorHostMemoryAlreadyRegistered;
    }
    if ( result == cudaSuccess )
    {
        cuda_stub_host_registered[cuda_stub_host_registered_count] = address;
        cuda_stub_host_registered_bytes[cuda_stub_host_registered_count++] = bytes;
    }
    cuda_stub_ledger_unlock();
    return result;
}

cudaError_t cudaHostUnregister(void *address)
{
    uint32_t index;
    cudaError_t result;
    cuda_stub_ledger_lock();
    cuda_stub_host_unregister_calls++;
    result = cuda_stub_host_unregister_result;
    for ( index = 0u; index < cuda_stub_host_registered_count; index++ )
        if ( cuda_stub_host_registered[index] == address )
            break;
    if ( result == cudaSuccess && index == cuda_stub_host_registered_count )
        result = cudaErrorHostMemoryNotRegistered;
    if ( result == cudaSuccess )
    {
        cuda_stub_host_registered[index] = cuda_stub_host_registered[--cuda_stub_host_registered_count];
        cuda_stub_host_registered_bytes[index] = cuda_stub_host_registered_bytes[cuda_stub_host_registered_count];
    }
    cuda_stub_ledger_unlock();
    return result;
}


cudaError_t cudaLaunchHostFunc(
    cudaStream_t stream,
    cudaHostFn_t function,
    void *user_data)
{
    (void)stream;
    if (function == 0)
    {
        return cudaErrorMemoryAllocation;
    }
    if (cuda_capture_depth == 0u)
    {
        function(user_data);
    }
    return cudaSuccess;
}

cudaError_t cudaStreamBeginCapture(
    cudaStream_t stream,
    cudaStreamCaptureMode mode)
{
    (void)stream;
    (void)mode;
    cuda_capture_depth += 1u;
    return cudaSuccess;
}

cudaError_t cudaStreamEndCapture(
    cudaStream_t stream,
    cudaGraph_t *graph)
{
    (void)stream;
    if (cuda_capture_depth == 0u)
    {
        return cudaErrorInvalidValue;
    }
    cuda_capture_depth -= 1u;
    if (graph == 0)
    {
        return cudaErrorMemoryAllocation;
    }
    *graph = malloc(1u);
    return *graph != 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaGraphInstantiate(
    cudaGraphExec_t *graph_exec,
    cudaGraph_t graph,
    ...)
{
    (void)graph;
    if (graph_exec == 0)
    {
        return cudaErrorMemoryAllocation;
    }
    *graph_exec = malloc(1u);
    return *graph_exec != 0 ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaGraphUpload(
    cudaGraphExec_t graph_exec,
    cudaStream_t stream)
{
    (void)graph_exec;
    (void)stream;
    return cudaSuccess;
}

cudaError_t cudaGraphLaunch(
    cudaGraphExec_t graph_exec,
    cudaStream_t stream)
{
    (void)graph_exec;
    (void)stream;
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graph_exec)
{
    free(graph_exec);
    return cudaSuccess;
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph)
{
    free(graph);
    return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream,enum cudaStreamCaptureStatus *status,unsigned long long *id,cudaGraph_t *graph,
    const cudaGraphNode_t **dependencies,const cudaGraphEdgeData **edges,size_t *count)
{
    (void)stream;
    (void)id;
    (void)graph;
    (void)edges;
    if (status != 0)
    {
        *status = cuda_capture_depth != 0u ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    }
    if (dependencies != 0)
    {
        *dependencies = 0;
    }
    if (count != 0)
    {
        *count = 0u;
    }
    return cudaSuccess;
}

cudaError_t cudaFuncGetParamInfo(const void *function,size_t index,size_t *offset,size_t *bytes)
{
    (void)function;
    (void)index;
    (void)offset;
    (void)bytes;
    return cudaErrorInvalidValue;
}

cudaError_t cudaFuncGetName(const char **name,const void *function)
{
    (void)function;
    if (name != 0)
    {
        *name = "stub";
    }
    return cudaSuccess;
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph,cudaGraphNode_t *nodes,size_t *count)
{
    (void)graph;
    (void)nodes;
    if (count != 0)
    {
        *count = 0u;
    }
    return cudaSuccess;
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node,enum cudaGraphNodeType *type)
{
    (void)node;
    (void)type;
    return cudaErrorInvalidValue;
}

cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node,struct cudaKernelNodeParams *params)
{
    (void)node;
    (void)params;
    return cudaErrorInvalidValue;
}

cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec,cudaGraphNode_t node,const struct cudaKernelNodeParams *params)
{
    (void)exec;
    (void)node;
    (void)params;
    return cudaErrorInvalidValue;
}

cudaError_t cudaHostAlloc(
    void **pointer,
    size_t bytes,
    unsigned int flags)
{
    (void)flags;
    return cuda_stub_alloc(pointer, bytes);
}

cudaError_t cudaFreeHost(void *pointer)
{
    return cuda_stub_free(pointer);
}

cudaError_t cudaHostGetDevicePointer(
    void **device_pointer,
    void *host_pointer,
    unsigned int flags)
{
    (void)flags;
    cuda_stub_host_map_calls++;
    if (device_pointer == 0 || host_pointer == 0 ||
        cuda_stub_host_map_calls == (uint32_t)cuda_stub_fail_host_map_at)
    {
        return cudaErrorMemoryAllocation;
    }
    *device_pointer = host_pointer;
    return cudaSuccess;
}

const char *cudaGetErrorString(cudaError_t error)
{
    return error == cudaSuccess ? "cudaSuccess" : "cudaTestError";
}

cudaError_t cudaGetLastError(void)
{
    return cudaSuccess;
}

int cuda_stub_pageable_coherent = 1;

cudaError_t cudaDeviceGetAttribute(int *value,int attribute,int device)
{
    if ( value == 0 || device != 0 )
        return cudaErrorInvalidValue;
    *value = attribute == 88 || attribute == 100 ? cuda_stub_pageable_coherent : 0;
    return cudaSuccess;
}

cudaError_t cudaMallocManaged(void **pointer, size_t bytes, unsigned int flags)
{
    (void)flags;
    return cuda_stub_alloc(pointer, bytes);
}

cudaError_t cudaGetDeviceCount(int *count)
{
    if (count == 0)
    {
        return cudaErrorInvalidValue;
    }
    *count = 1;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device)
{
    return device == 0 ? cudaSuccess : cudaErrorInvalidDevice;
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
    const uint64_t total = (uint64_t)1 << 36;
    uint64_t used = 0u;
    uint32_t index;
    if (free_bytes == 0 || total_bytes == 0)
        return cudaErrorInvalidValue;
    cuda_stub_ledger_lock();
    for (index = 0u; index < cuda_stub_tracked_count; index++)
    {
        const cuda_stub_alloc_header *header = ((const cuda_stub_alloc_header *)cuda_stub_tracked[index]) - 1;
        if (header->pinned == 0u)
            used += header->bytes;
    }
    cuda_stub_ledger_unlock();
    *total_bytes = (size_t)total;
    *free_bytes = (size_t)(used < total ? total - used : 0u);
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *properties, int device)
{
    if (properties == 0 || device != 0)
    {
        return cudaErrorInvalidValue;
    }
    memset(properties, 0, sizeof(*properties));
    strcpy(properties->name, "cuda stub");
    properties->totalGlobalMem = (size_t)1 << 36;
    properties->warpSize = 32;
    properties->multiProcessorCount = 48;
    properties->major = 12;
    properties->minor = 1;
    properties->integrated = cuda_stub_discrete_on() != 0u ? 0 : 1;
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int *device)
{
    if (device == 0)
    {
        return cudaErrorInvalidValue;
    }
    *device = 0;
    return cudaSuccess;
}



#define CUDA_STUB_VMM_MAGIC UINT32_C(0x564D4D31)
#define CUDA_STUB_RESERVATION_MAGIC UINT32_C(0x564D4D32)
#define CUDA_STUB_VMM_MAPPED_MAX 4096

typedef struct cuda_stub_vmm_phys
{
    uint32_t magic;
    uint32_t mapped_count;
    uint64_t bytes;
    CUmemAllocationProp prop;
    struct cuda_stub_vmm_backing *backing;
} cuda_stub_vmm_phys;

#define CUDA_STUB_BACKING_MAGIC UINT32_C(0x564D4D42)

typedef struct cuda_stub_vmm_backing
{
    uint32_t magic;
    uint32_t refs;
    uint64_t bytes;
    int fd;
    uint8_t *data;
} cuda_stub_vmm_backing;

static size_t cuda_stub_page_bytes(void)
{
    long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t)page : (size_t)4096u;
}

static int cuda_stub_page_aligned(CUdeviceptr pointer, uint64_t bytes)
{
    size_t page = cuda_stub_page_bytes();
    return (pointer % page) == 0u && (bytes % page) == 0u;
}

static uint8_t *cuda_stub_backing_data(cuda_stub_vmm_backing *backing)
{
    return backing->data;
}

#define CUDA_STUB_SHARE_MAGIC UINT32_C(0x53505846)
#define CUDA_STUB_SHARE_VERSION 4u

static uint32_t cuda_stub_host_share = 1u;

typedef struct cuda_stub_share_header
{
    uint32_t magic;
    uint32_t version;
    uint64_t bytes;
    uint64_t process;
    uint64_t backing;
    uint32_t location;
    uint32_t reserved;
} cuda_stub_share_header;

static cuda_stub_vmm_backing *cuda_stub_backing_create(uint64_t bytes)
{
    cuda_stub_vmm_backing *backing = (cuda_stub_vmm_backing *)calloc(1u, sizeof(*backing));
    const char *tmp_dir = getenv("TMPDIR");
    char path[1024];
    void *data;
    if (backing == 0)
        return 0;
    if (tmp_dir == 0 || tmp_dir[0] == '\0')
        tmp_dir = "/tmp";
    snprintf(path, sizeof(path), "%s/sp_cuda_stub_phys.XXXXXX", tmp_dir);
    backing->fd = mkstemp(path);
    if (backing->fd < 0)
    {
        free(backing);
        return 0;
    }
    (void)unlink(path);
    (void)fcntl(backing->fd, F_SETFD, FD_CLOEXEC);
    if (ftruncate(backing->fd, (off_t)(bytes + sizeof(cuda_stub_share_header))) != 0 ||
        (data = mmap(0, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, backing->fd, 0)) == MAP_FAILED)
    {
        (void)close(backing->fd);
        free(backing);
        return 0;
    }
    backing->data = (uint8_t *)data;
    backing->magic = CUDA_STUB_BACKING_MAGIC;
    backing->refs = 1u;
    backing->bytes = bytes;
    return backing;
}

static cuda_stub_vmm_backing *cuda_stub_backing_adopt(int fd, uint64_t bytes)
{
    cuda_stub_vmm_backing *backing = (cuda_stub_vmm_backing *)calloc(1u, sizeof(*backing));
    void *data;
    if (backing == 0)
        return 0;
    backing->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (backing->fd < 0)
    {
        free(backing);
        return 0;
    }
    data = mmap(0, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, backing->fd, 0);
    if (data == MAP_FAILED)
    {
        (void)close(backing->fd);
        free(backing);
        return 0;
    }
    backing->data = (uint8_t *)data;
    backing->magic = CUDA_STUB_BACKING_MAGIC;
    backing->refs = 1u;
    backing->bytes = bytes;
    return backing;
}

static void cuda_stub_backing_release(cuda_stub_vmm_backing *backing)
{
    if (__atomic_sub_fetch(&backing->refs, 1u, __ATOMIC_ACQ_REL) == 0u)
    {
        backing->magic = 0u;
        (void)munmap(backing->data, (size_t)backing->bytes);
        (void)close(backing->fd);
        free(backing);
    }
}

typedef struct cuda_stub_vmm_reservation
{
    uint32_t magic;
    uint32_t mapped_count;
    CUdeviceptr va_base;
    uint64_t va_region;
    uint64_t bytes;
    uint64_t mapped_bytes;
    unsigned int granted_access;
    struct
    {
        CUdeviceptr pointer;
        size_t bytes;
        cuda_stub_vmm_phys *phys;
    } mappings[CUDA_STUB_VMM_MAPPED_MAX];
} cuda_stub_vmm_reservation;

static cuda_stub_vmm_reservation *cuda_stub_vmm_reservation_at(
    void *user_pointer)
{
    cuda_stub_alloc_header *header =
        ((cuda_stub_alloc_header *)user_pointer) - 1;
    cuda_stub_vmm_reservation *reservation;
    if (header->magic != CUDA_STUB_ALLOC_MAGIC ||
        header->bytes < sizeof(cuda_stub_vmm_reservation))
    {
        return 0;
    }
    reservation = (cuda_stub_vmm_reservation *)user_pointer;
    return reservation->magic == CUDA_STUB_RESERVATION_MAGIC ? reservation : 0;
}

static cuda_stub_vmm_reservation *cuda_stub_vmm_reservation_for_va(
    CUdeviceptr pointer)
{
    uint32_t index;
    cuda_stub_vmm_reservation *found = 0;
    cuda_stub_ledger_lock();
    for (index = 0u; index < cuda_stub_tracked_count; index++)
    {
        cuda_stub_vmm_reservation *reservation = cuda_stub_vmm_reservation_at(
            cuda_stub_tracked[index]);
        if (reservation != 0 &&
            reservation->va_base <= pointer &&
            pointer < reservation->va_base + reservation->bytes)
        {
            found = reservation;
            break;
        }
    }
    cuda_stub_ledger_unlock();
    return found;
}

CUresult cuMemGetAllocationGranularity(size_t *granularity,
    const CUmemAllocationProp *prop,
    CUmemAllocationGranularity_flags option)
{
    if (granularity == 0 || prop == 0 ||
        prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
        (prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE &&
            prop->location.type != CU_MEM_LOCATION_TYPE_HOST_NUMA))
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *granularity = option == CU_MEM_ALLOC_GRANULARITY_MINIMUM
        ? (size_t)65536
        : (size_t)(2ull * 1024ull * 1024ull);
    return CUDA_SUCCESS;
}


static int cuda_stub_vmm_single_mapping(const cuda_stub_vmm_phys *phys,
    CUdeviceptr *pointer_out)
{
    uint32_t index;
    uint32_t found = 0u;
    cuda_stub_ledger_lock();
    for (index = 0u; index < cuda_stub_tracked_count; index++)
    {
        cuda_stub_vmm_reservation *reservation = cuda_stub_vmm_reservation_at(
            cuda_stub_tracked[index]);
        uint32_t mapping_index;
        if (reservation == 0)
        {
            continue;
        }
        for (mapping_index = 0u; mapping_index < reservation->mapped_count;
            mapping_index++)
        {
            if (reservation->mappings[mapping_index].phys == phys)
            {
                *pointer_out = reservation->mappings[mapping_index].pointer;
                found++;
            }
        }
    }
    cuda_stub_ledger_unlock();
    return found == 1u;
}

CUresult cuMemExportToShareableHandle(void *shareable_handle,
    CUmemGenericAllocationHandle handle,
    CUmemAllocationHandleType handle_type,
    unsigned long long flags)
{
    cuda_stub_vmm_phys *phys = (cuda_stub_vmm_phys *)handle;
    cuda_stub_share_header header;
    CUdeviceptr mapped_at = 0;
    int fd;
    (void)flags;
    cuda_stub_export_calls++;
    if (cuda_stub_export_calls == cuda_stub_fail_export_at)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (shareable_handle == 0 || phys == 0 ||
        ((cuda_stub_alloc_header *)phys - 1)->magic != CUDA_STUB_ALLOC_MAGIC ||
        phys->magic != CUDA_STUB_VMM_MAGIC ||
        handle_type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR ||
        flags != 0ull || phys->bytes == 0ull)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if ((phys->prop.requestedHandleTypes &
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (phys->backing == 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (cuda_stub_vmm_single_mapping(phys, &mapped_at) &&
        !cuda_stub_page_aligned(mapped_at, phys->bytes))
        memcpy(cuda_stub_backing_data(phys->backing), (const void *)(uintptr_t)mapped_at, (size_t)phys->bytes);
    header.magic = CUDA_STUB_SHARE_MAGIC;
    header.version = CUDA_STUB_SHARE_VERSION;
    header.bytes = phys->bytes;
    header.process = (uint64_t)getpid();
    header.backing = (uint64_t)(uintptr_t)phys->backing;
    header.location = (uint32_t)phys->prop.location.type;
    header.reserved = 0u;
    if (pwrite(phys->backing->fd, &header, sizeof(header), (off_t)phys->bytes) != (ssize_t)sizeof(header))
        return CUDA_ERROR_OUT_OF_MEMORY;
    fd = fcntl(phys->backing->fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0)
        return CUDA_ERROR_OUT_OF_MEMORY;
    *(int *)shareable_handle = fd;
    return CUDA_SUCCESS;
}

static uint32_t cuda_stub_import_count,cuda_stub_import_fail_at,cuda_stub_unmap_fail;
static void cuda_stub_sleep_microseconds(uint32_t microseconds)
{
    struct timespec delay;
    delay.tv_sec = (time_t)(microseconds / 1000000u);
    delay.tv_nsec = (long)(microseconds % 1000000u) * 1000L;
    while (nanosleep(&delay, &delay) != 0 && errno == EINTR)
        ;
}

static uint32_t cuda_stub_import_delay_us;
static uint32_t cuda_stub_create_delay_us;
static uint32_t cuda_stub_map_delay_us;
static uint32_t cuda_stub_map_calls;
static uint32_t cuda_stub_unmap_calls;

uint32_t spark_stub_cuda_map_calls(void)
{
    return __atomic_load_n(&cuda_stub_map_calls, __ATOMIC_ACQUIRE);
}

uint32_t spark_stub_cuda_unmap_calls(void)
{
    return __atomic_load_n(&cuda_stub_unmap_calls, __ATOMIC_ACQUIRE);
}

void spark_stub_cuda_set_map_delay(uint32_t delay)
{
    cuda_stub_map_delay_us = delay;
}

void spark_stub_cuda_set_import_delay(uint32_t delay)
{
    cuda_stub_import_delay_us = delay;
}

void spark_stub_cuda_set_create_delay(uint32_t delay)
{
    cuda_stub_create_delay_us = delay;
}

void spark_stub_cuda_fail_import_after(uint32_t calls)
{
    cuda_stub_import_fail_at = cuda_stub_import_count + calls;
}

void spark_stub_cuda_fail_next_unmap(void)
{
    cuda_stub_unmap_fail = 1u;
}

CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *handle,
    void *shareable_handle,
    CUmemAllocationHandleType handle_type)
{
    cuda_stub_vmm_phys *phys;
    cuda_stub_share_header header;
    cuda_stub_vmm_backing *backing = 0;
    cuda_stub_vmm_backing *shared;
    struct stat status;
    uint8_t *header_cursor;
    size_t remaining;
    int fd;
    int received;
    if (cuda_stub_import_delay_us != 0u)
        cuda_stub_sleep_microseconds(cuda_stub_import_delay_us);
    cuda_stub_import_count++;
    if (cuda_stub_import_count == cuda_stub_import_fail_at)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (handle == 0 || shareable_handle == 0 ||
        handle_type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    fd = (int)(uintptr_t)shareable_handle;
    if (fd < 0 || fcntl(fd, F_GETFD) < 0 || fstat(fd, &status) != 0)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if ((status.st_mode & 077) != 0 ||
        (uint64_t)status.st_size <= (uint64_t)sizeof(header))
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    header_cursor = (uint8_t *)&header;
    remaining = sizeof(header);
    while (remaining != 0u)
    {
        received = (int)pread(fd, header_cursor, remaining,
            (off_t)((uint64_t)status.st_size - sizeof(header) + (uint64_t)(header_cursor - (uint8_t *)&header)));
        if (received <= 0)
        {
            if (received < 0 && errno == EINTR)
            {
                continue;
            }
            return CUDA_ERROR_INVALID_VALUE;
        }
        header_cursor += received;
        remaining -= (size_t)received;
    }
    if (header.magic != CUDA_STUB_SHARE_MAGIC ||
        header.version != CUDA_STUB_SHARE_VERSION || header.bytes == 0ull ||
        (header.location != (uint32_t)CU_MEM_LOCATION_TYPE_DEVICE && header.location != (uint32_t)CU_MEM_LOCATION_TYPE_HOST_NUMA) ||
        (uint64_t)status.st_size != (uint64_t)sizeof(header) + header.bytes)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (cuda_stub_alloc((void **)&phys, sizeof(*phys)) != cudaSuccess)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    shared = (cuda_stub_vmm_backing *)(uintptr_t)header.backing;
    if (header.process == (uint64_t)getpid() && shared != 0 &&
        shared->magic == CUDA_STUB_BACKING_MAGIC && shared->bytes == header.bytes)
    {
        __atomic_add_fetch(&shared->refs, 1u, __ATOMIC_ACQ_REL);
        backing = shared;
    }
    else if ((backing = cuda_stub_backing_adopt(fd, header.bytes)) == 0)
    {
        (void)cuda_stub_free(phys);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    phys->magic = CUDA_STUB_VMM_MAGIC;
    phys->mapped_count = 0u;
    phys->bytes = header.bytes;
    phys->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    phys->prop.location.type = (CUmemLocationType)header.location;
    phys->prop.location.id = 0;
    phys->prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    phys->backing = backing;
    *handle = (CUmemGenericAllocationHandle)phys;
    return CUDA_SUCCESS;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle *handle,
    size_t bytes,
    const CUmemAllocationProp *prop,
    unsigned long long flags)
{
    cuda_stub_vmm_phys *phys;
    if (cuda_stub_create_delay_us != 0u)
        cuda_stub_sleep_microseconds(cuda_stub_create_delay_us);
    if (handle == 0 || prop == 0 ||
        prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
        (prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE &&
            (prop->location.type != CU_MEM_LOCATION_TYPE_HOST_NUMA || cuda_stub_host_share == 0u)) ||
        flags != 0ull || bytes == 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (cuda_stub_alloc((void **)&phys, sizeof(*phys)) != cudaSuccess)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    phys->magic = CUDA_STUB_VMM_MAGIC;
    phys->mapped_count = 0u;
    phys->bytes = (uint64_t)bytes;
    phys->prop = *prop;
    phys->backing = cuda_stub_backing_create((uint64_t)bytes);
    if (phys->backing == 0)
    {
        phys->magic = 0u;
        (void)cuda_stub_free(phys);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *handle = (CUmemGenericAllocationHandle)phys;
    return CUDA_SUCCESS;
}

CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr pointer,
    size_t bytes, CUmemRangeHandleType type, unsigned long long flags)
{
    (void)handle; (void)pointer; (void)bytes; (void)type; (void)flags;
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemAddressReserve(CUdeviceptr *pointer,
    size_t bytes,
    size_t alignment,
    CUdeviceptr address,
    unsigned long long flags)
{
    cuda_stub_vmm_reservation *reservation;
    if (pointer == 0 || bytes == 0u || alignment > (size_t)4096u ||
        address != 0ull || flags != 0ull)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    {
        size_t page = cuda_stub_page_bytes();
        size_t region = (bytes + page - 1u) / page * page;
        void *va = mmap(0, region, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (va == MAP_FAILED)
            return CUDA_ERROR_OUT_OF_MEMORY;
        if (cuda_stub_alloc((void **)&reservation, sizeof(*reservation)) != cudaSuccess)
        {
            (void)munmap(va, region);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        memset(reservation, 0, sizeof(*reservation));
        reservation->magic = CUDA_STUB_RESERVATION_MAGIC;
        reservation->bytes = (uint64_t)bytes;
        reservation->va_base = (CUdeviceptr)va;
        reservation->va_region = (uint64_t)region;
        *pointer = reservation->va_base;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemMap(CUdeviceptr pointer,
    size_t bytes,
    size_t offset,
    CUmemGenericAllocationHandle handle,
    unsigned long long flags)
{
    cuda_stub_vmm_reservation *reservation;
    cuda_stub_vmm_phys *phys = (cuda_stub_vmm_phys *)handle;
    __atomic_add_fetch(&cuda_stub_map_calls, 1u, __ATOMIC_ACQ_REL);
    if (phys == 0 || ((cuda_stub_alloc_header *)phys - 1)->magic !=
                         CUDA_STUB_ALLOC_MAGIC ||
        phys->magic != CUDA_STUB_VMM_MAGIC || offset != (size_t)0u ||
        flags != 0ull || bytes == 0u || (uint64_t)bytes != phys->bytes)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    reservation = cuda_stub_vmm_reservation_for_va(pointer);
    if (reservation == 0 ||
        (uint64_t)bytes > reservation->bytes - reservation->mapped_bytes)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (reservation->mapped_count >= CUDA_STUB_VMM_MAPPED_MAX)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (cuda_stub_map_delay_us != 0u)
        cuda_stub_sleep_microseconds(cuda_stub_map_delay_us);
    if (phys->backing != 0 && cuda_stub_page_aligned(pointer, (uint64_t)bytes) &&
        mmap((void *)(uintptr_t)pointer, bytes, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_FIXED, phys->backing->fd, 0) == MAP_FAILED)
    {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    reservation->mappings[reservation->mapped_count].pointer = pointer;
    reservation->mappings[reservation->mapped_count].bytes = bytes;
    reservation->mappings[reservation->mapped_count].phys = phys;
    reservation->mapped_count++;
    reservation->mapped_bytes += (uint64_t)bytes;
    phys->mapped_count++;
    if (phys->backing != 0 && !cuda_stub_page_aligned(pointer, (uint64_t)bytes))
    {
        memcpy((void *)(uintptr_t)pointer, cuda_stub_backing_data(phys->backing), bytes);
    }
    return CUDA_SUCCESS;
}

CUresult cuMemSetAccess(CUdeviceptr pointer,
    size_t bytes,
    const CUmemAccessDesc *descriptors,
    size_t descriptor_count)
{
    cuda_stub_vmm_reservation *reservation;
    CUdeviceptr span_start;
    uint64_t offset;
    if (descriptors == 0 || descriptor_count == (size_t)0u || descriptor_count > (size_t)2u ||
        (descriptors[0].location.type != CU_MEM_LOCATION_TYPE_DEVICE && descriptors[0].location.type != CU_MEM_LOCATION_TYPE_HOST_NUMA) ||
        (descriptor_count == (size_t)2u && (descriptors[0].location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
            descriptors[1].location.type != CU_MEM_LOCATION_TYPE_HOST_NUMA)) ||
        (descriptors[0].flags & ~CU_MEM_ACCESS_FLAGS_PROT_READWRITE) != 0u ||
        (descriptor_count == (size_t)2u && (descriptors[1].flags & ~CU_MEM_ACCESS_FLAGS_PROT_READWRITE) != 0u))
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    reservation = cuda_stub_vmm_reservation_for_va(pointer);
    if (reservation == 0 || bytes == 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    span_start = reservation->va_base;
    offset = pointer - span_start;
    if (offset > reservation->bytes ||
        (uint64_t)bytes > reservation->bytes - offset)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    reservation->granted_access = descriptors[0].location.type == CU_MEM_LOCATION_TYPE_DEVICE
        ? (unsigned int)descriptors[0].flags : reservation->granted_access;
    return CUDA_SUCCESS;
}

void spark_stub_cuda_host_memory_share(uint32_t enabled)
{
    cuda_stub_host_share = enabled != 0u ? 1u : 0u;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
    if (device == 0 || ordinal != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attribute, CUdevice device)
{
    if (value == 0 || device != 0)
        return CUDA_ERROR_INVALID_VALUE;
    *value = attribute == CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED ? (int)cuda_stub_host_share : 0;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD(CUdeviceptr destination, CUdeviceptr source,
    size_t bytes)
{
    /* Host-model D2D: VMM reservations and plain allocations are host
     * memory in this stub; validate VMM bounds/access when resolvable and
     * copy. Unresolvable (plain cudaMalloc) pointers copy directly, same
     * as the stub cudaMemcpy device paths. */
    cuda_stub_vmm_reservation *target =
        cuda_stub_vmm_reservation_for_va(destination);
    cuda_stub_vmm_reservation *origin =
        cuda_stub_vmm_reservation_for_va(source);
    if ( bytes == 0u )
        return CUDA_SUCCESS;
    if ( target != 0 )
    {
        CUdeviceptr span_start = target->va_base;
        uint64_t offset = destination - span_start;
        if ( offset > target->bytes ||
            (uint64_t)bytes > target->bytes - offset ||
            target->granted_access != CU_MEM_ACCESS_FLAGS_PROT_READWRITE )
            return CUDA_ERROR_INVALID_VALUE;
    }
    if ( origin != 0 )
    {
        CUdeviceptr span_start = origin->va_base;
        uint64_t offset = source - span_start;
        if ( offset > origin->bytes ||
            (uint64_t)bytes > origin->bytes - offset )
            return CUDA_ERROR_INVALID_VALUE;
    }
    memmove((void *)(uintptr_t)destination,
        (const void *)(uintptr_t)source,bytes);
    return CUDA_SUCCESS;
}

CUresult cuda_stub_vmm_probe_write(CUdeviceptr pointer,
    const void *bytes,
    size_t count)
{
    cuda_stub_vmm_reservation *reservation =
        cuda_stub_vmm_reservation_for_va(pointer);
    CUdeviceptr span_start;
    uint64_t offset;
    if (reservation == 0 || bytes == 0 || count == 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    span_start = reservation->va_base;
    offset = pointer - span_start;
    if (offset > reservation->bytes ||
        (uint64_t)count > reservation->bytes - offset)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (reservation->granted_access != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy((void *)(uintptr_t)pointer, bytes, count);
    return CUDA_SUCCESS;
}

CUresult cuMemUnmap(CUdeviceptr pointer, size_t bytes)
{
    __atomic_add_fetch(&cuda_stub_unmap_calls, 1u, __ATOMIC_ACQ_REL);
    if (cuda_stub_unmap_fail != 0u)
    {
        cuda_stub_unmap_fail = 0u;
        return CUDA_ERROR_INVALID_VALUE;
    }
    cuda_stub_vmm_reservation *reservation =
        cuda_stub_vmm_reservation_for_va(pointer);
    uint32_t mapping_index;
    uint32_t removed = 0u;
    if (reservation != 0)
    {
        for (mapping_index = 0u; mapping_index < reservation->mapped_count;
            mapping_index++)
        {
            CUdeviceptr mapped_at = reservation->mappings[mapping_index].pointer;
            uint64_t mapped_bytes = reservation->mappings[mapping_index].bytes;
            if (mapped_at >= pointer &&
                mapped_at + mapped_bytes <= pointer + (uint64_t)bytes)
            {
                if (reservation->mappings[mapping_index].phys->backing != 0 &&
                    cuda_stub_page_aligned(mapped_at, mapped_bytes))
                {
                    if (mmap((void *)(uintptr_t)mapped_at, (size_t)mapped_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED)
                        return CUDA_ERROR_OUT_OF_MEMORY;
                }
                else if (reservation->mappings[mapping_index].phys->backing != 0)
                    memcpy(cuda_stub_backing_data(reservation->mappings[mapping_index].phys->backing),
                        (const void *)(uintptr_t)mapped_at, (size_t)mapped_bytes);
                reservation->mappings[mapping_index].phys->mapped_count--;
                reservation->mapped_bytes -= mapped_bytes;
                reservation->mappings[mapping_index] =
                    reservation->mappings[reservation->mapped_count - 1u];
                reservation->mapped_count--;
                removed++;
                mapping_index--;
            }
            else if (mapped_at < pointer + (uint64_t)bytes &&
                pointer < mapped_at + mapped_bytes)
            {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
    }
    return removed != 0u ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle)
{
    cuda_stub_vmm_phys *phys = (cuda_stub_vmm_phys *)handle;
    if (phys == 0 || ((cuda_stub_alloc_header *)phys - 1)->magic !=
                         CUDA_STUB_ALLOC_MAGIC ||
        phys->magic != CUDA_STUB_VMM_MAGIC)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (phys->mapped_count != 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (phys->backing != 0)
    {
        cuda_stub_backing_release(phys->backing);
        phys->backing = 0;
    }
    return cuda_stub_free(phys);
}

CUresult cuMemAddressFree(CUdeviceptr pointer, size_t bytes)
{
    cuda_stub_vmm_reservation *reservation =
        cuda_stub_vmm_reservation_for_va(pointer);
    (void)bytes;
    if (reservation == 0 ||
        reservation->va_base != pointer)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (reservation->mapped_count != 0u)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    (void)munmap((void *)(uintptr_t)reservation->va_base, (size_t)reservation->va_region);
    return cuda_stub_free(reservation);
}

CUresult cuTensorMapEncodeTiled(CUtensorMap *map, CUtensorMapDataType type, cuuint32_t rank, void *address,
    const cuuint64_t *dimension, const cuuint64_t *stride, const cuuint32_t *box, const cuuint32_t *element_stride,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion,
    CUtensorMapFloatOOBfill fill)
{
    cuuint32_t index;
    (void)type;
    (void)interleave;
    (void)promotion;
    (void)fill;
    if (map == NULL || address == NULL || ((uintptr_t)address % 16u) != 0u || rank == 0u || rank > 5u ||
        dimension == NULL || box == NULL || element_stride == NULL || (rank > 1u && stride == NULL) ||
        (unsigned)swizzle > (unsigned)CU_TENSOR_MAP_SWIZZLE_128B)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (index = 0u; index < rank; index++)
    {
        if (dimension[index] == 0u || box[index] == 0u || box[index] > 256u || element_stride[index] == 0u ||
            element_stride[index] > 8u || (index + 1u < rank && (stride[index] % 16u) != 0u))
        {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    memset(map, 0, sizeof(*map));
    return CUDA_SUCCESS;
}

uint32_t cuda_stub_mesh_publish_calls = 0u;
uint32_t cuda_stub_mesh_publish_null_seq_cell = 0u;
uint32_t cuda_stub_mesh_publish_null_epoch_cell = 0u;

static uint64_t cuda_stub_roundloop_now_ns(void);

static void cuda_stub_mesh_fault_record(SparkTpMeshRoundControl *control,uint64_t phase,uint64_t peer,uint64_t want,uint64_t seen)
{
    control->fault_hits++;
    if ( control->fault_phase != SPARK_TP_MESH_FAULT_NONE )
        return;
    control->fault_phase = phase;
    control->fault_peer = peer;
    control->fault_want = want;
    control->fault_seen = seen;
}

cudaError_t SparkTpLaunchMeshGuard(cudaStream_t stream,
    volatile void *error_word,void *output)
{
    (void)stream;
    if ( error_word == NULL || output == NULL )
        return cudaErrorInvalidValue;
    if ( *(volatile uint64_t *)error_word != 0u )
    {
        SparkTpMeshRoundControl *control = (SparkTpMeshRoundControl *)(void *)((uintptr_t)error_word - offsetof(SparkTpMeshRoundControl,error_word));
        *(uint64_t *)output = UINT64_MAX;
        control->guard_poisons++;
    }
    return cudaSuccess;
}

cudaError_t SparkTpLaunchMeshCopyDown(cudaStream_t stream,
    volatile void *destination,const void *source,uint64_t bytes,
    const volatile void *shipped_cell,void *round_control,
    const volatile void *cancel_cell,uint64_t timeout_ns)
{
    SparkTpMeshRoundControl *control = (SparkTpMeshRoundControl *)round_control;
    const volatile uint64_t *shipped = (const volatile uint64_t *)shipped_cell;
    const volatile uint64_t *cancel = (const volatile uint64_t *)cancel_cell;
    uint64_t deadline = cuda_stub_roundloop_now_ns() + timeout_ns;
    uint64_t previous,expected_cancel;
    (void)stream;
    if ( destination == NULL || source == NULL || bytes == 0u ||
         shipped == NULL || control == NULL || cancel == NULL || timeout_ns == 0u )
        return cudaErrorInvalidValue;
    previous = control->round_seq;
    expected_cancel = control->cancel_expected;
    while ( previous != 0u && *shipped != previous )
    {
        if ( control->error_word != 0u )
            return cudaSuccess;
        if ( *cancel != expected_cancel )
        {
            control->error_word = UINT64_C(0xFFFFFFFFFE000000) | previous;
            return cudaSuccess;
        }
        if ( cuda_stub_roundloop_now_ns() >= deadline )
        {
            control->error_word = previous;
            return cudaSuccess;
        }
        sched_yield();
    }
    if ( *cancel != expected_cancel && control->error_word == 0u )
        control->error_word = UINT64_C(0xFFFFFFFFFE000000) | previous;
    if ( control->error_word == 0u )
    {
        memcpy((void *)destination,source,(size_t)bytes);
        __sync_synchronize();
    }
    return cudaSuccess;
}

cudaError_t SparkTpLaunchMeshPublish(cudaStream_t stream,
    volatile void *entry,void *seq_cell,const void *epoch_cell,
    void *round_seq,uint64_t bytes,
    uint64_t slot_index,uint64_t slots_per_rank,volatile void *slot_tail,
    void *error_word,uint32_t peer_mask)
{
    (void)stream;(void)round_seq;(void)bytes;
    (void)slots_per_rank;(void)error_word;
    (void)__sync_add_and_fetch(&cuda_stub_mesh_publish_calls,1u);
    if ( seq_cell == NULL )
        cuda_stub_mesh_publish_null_seq_cell++;
    if ( epoch_cell == NULL )
        cuda_stub_mesh_publish_null_epoch_cell++;
    if ( error_word != NULL && *(uint64_t *)error_word != 0u )
        return cudaSuccess;
    if ( entry != NULL && seq_cell != NULL && epoch_cell != NULL && slot_tail != NULL )
    {
        uint64_t tag = (*(uint64_t *)epoch_cell << 32) | ((*(uint64_t *)seq_cell + 1u) & 0xffffffffu);
        volatile uint64_t *ent = (volatile uint64_t *)entry;
        ent[2] = slot_index;
        ent[1] = bytes;
        ent[3] = peer_mask;
        __sync_synchronize();
        *(volatile uint64_t *)slot_tail = tag;
        *(uint64_t *)round_seq = tag;
        *(uint64_t *)seq_cell = *(uint64_t *)seq_cell + 1u;
        __sync_synchronize();
        ent[0] = tag;
    }
    return cudaSuccess;
}

uint32_t cuda_stub_mesh_seq_pad_calls = 0u;

cudaError_t SparkTpLaunchMeshSeqPad(cudaStream_t stream,
    void *seq_cell)
{
    (void)stream;
    cuda_stub_mesh_seq_pad_calls++;
    if ( seq_cell != NULL )
        *(uint64_t *)seq_cell = *(uint64_t *)seq_cell + 1u;
    return cudaSuccess;
}

cudaError_t SparkTpLaunchMeshWait(cudaStream_t stream,
    volatile void *band_base,uint64_t slot_bytes,const void *round_seq,
    uint64_t slots_per_rank,uint32_t rank,uint32_t degree,void *error_word,
    unsigned long long deadline_ns,void *diag_word,volatile void *cancel_cell,
    const void *cancel_expected,void *arrival_ring)
{
    uint64_t sequence = *(const uint64_t *)round_seq;
    uint64_t expected_cancel = *(const uint64_t *)cancel_expected;
    uint64_t ring = (sequence - 1u) & (slots_per_rank - 1u);
    uint64_t deadline = cuda_stub_roundloop_now_ns() + deadline_ns;
    uint32_t peer;
    (void)stream;
    if ( *(volatile uint64_t *)cancel_cell != expected_cancel )
    {
        *(volatile uint64_t *)error_word = UINT64_C(0xFFFFFFFFFE000000) | sequence;
        return cudaSuccess;
    }
    for ( peer = 0u; peer < degree; peer++ )
    {
        const volatile uint64_t *tail;
        if ( peer == rank ) continue;
        tail = (const volatile uint64_t *)((const uint8_t *)band_base +
            ((uint64_t)peer * slots_per_rank + ring) * slot_bytes + slot_bytes - 8u);
        while ( (*tail >> 32u) != (sequence >> 32u) || *tail < sequence )
        {
            if ( *(volatile uint64_t *)error_word != 0u ) return cudaSuccess;
            if ( *(volatile uint64_t *)cancel_cell != expected_cancel )
            {
                *(volatile uint64_t *)error_word = UINT64_C(0xFFFFFFFFFE000000) | sequence;
                return cudaSuccess;
            }
            if ( cuda_stub_roundloop_now_ns() >= deadline )
            {
                *(volatile uint64_t *)diag_word = ((uint64_t)peer << 56u) |
                    ((sequence & 0xffffu) << 16u) | (*tail & 0xffffu);
                *(volatile uint64_t *)error_word = sequence;
                return cudaSuccess;
            }
            sched_yield();
        }
    }
    __sync_synchronize();
    if ( arrival_ring != NULL )
        ((uint64_t *)arrival_ring)[sequence & 255u] = cuda_stub_roundloop_now_ns();
    return cudaSuccess;
}

static uint16_t cuda_stub_roundloop_bf16_rne(float value)
{
    uint32_t bits;
    uint32_t lsb;
    memcpy(&bits, &value, 4u);
    lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static int cuda_stub_tree_wait(const volatile uint64_t *cell,uint64_t tag,
    const volatile uint64_t *cancel,SparkTpMeshRoundControl *control,uint64_t deadline,uint64_t expected_cancel)
{
    for (;;)
    {
        if ( control->error_word != 0u ) return 0;
        if ( *cancel != expected_cancel )
        {
            control->error_word = UINT64_C(0xFFFFFFFFFE000000) | tag;
            return 0;
        }
        if ( tag == 0u || *cell == tag ) return 1;
        if ( cuda_stub_roundloop_now_ns() >= deadline )
        {
            control->error_word = tag;
            control->diag_word = *cell;
            return 0;
        }
        sched_yield();
    }
}

uint32_t cuda_stub_mesh_tree_calls;
uint64_t cuda_stub_mesh_tree_elements;

cudaError_t SparkTpLaunchMeshTree(cudaStream_t stream,void *band_base,
    uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry_address,
    const volatile void *shipped_address,const volatile void *cancel_address,
    void *round_control,uint32_t rank,uint32_t degree,const void *local,
    void *output,void *scratch,uint64_t elements,
    uint32_t operation,uint32_t rounds,uint64_t timeout_ns)
{
    uint8_t *band = (uint8_t *)band_base;
    volatile uint64_t *entry = (volatile uint64_t *)entry_address;
    const volatile uint64_t *shipped = (const volatile uint64_t *)shipped_address;
    const volatile uint64_t *cancel = (const volatile uint64_t *)cancel_address;
    SparkTpMeshRoundControl *control = (SparkTpMeshRoundControl *)round_control;
    uint32_t levels = SparkTpMeshTreeLevels(degree);
    uint32_t width = operation == 2u ? 8u : operation == 1u ? 4u : 2u;
    uint64_t capacity = (slot_bytes - 16u) / width;
    uint64_t deadline = cuda_stub_roundloop_now_ns() + timeout_ns;
    uint64_t expected_cancel = control->cancel_expected;
    uint32_t round;
    (void)stream;
    cuda_stub_mesh_tree_calls++;
    cuda_stub_mesh_tree_elements = elements;
    for ( round = 0u; round < rounds; round++ )
    {
        uint64_t begin;
        for ( begin = 0u; begin < elements; begin += capacity )
        {
            uint64_t count = elements - begin < capacity ? elements - begin : capacity;
            uint64_t i;
            uint32_t phase;
            for ( i = 0u; i < count; i++ )
            {
                uint64_t index = begin + i;
                if ( operation == 1u )
                {
                    uint32_t bits = (uint32_t)((const uint16_t *)local)[index] << 16u;
                    memcpy((float *)scratch + i,&bits,sizeof(bits));
                }
                else if ( operation == 2u ) ((uint64_t *)scratch)[i] = ((const uint64_t *)local)[index];
                else
                {
                    uint32_t owner = (uint32_t)(index / (elements / degree));
                    uint64_t source = index % (elements / degree);
                    ((uint16_t *)scratch)[i] = owner == rank ? ((const uint16_t *)local)[source] : 0u;
                }
            }
            for ( phase = 0u; phase < 2u * levels; phase++ )
            {
                uint32_t route = SparkTpMeshTreeRoute(rank,degree,phase);
                uint32_t send = route >> 16u, receive = route & 0xffffu;
                uint64_t tag,ring;
                if ( control->seq >= UINT32_MAX || control->error_word != 0u )
                { control->error_word = UINT64_MAX; return cudaSuccess; }
                tag = (control->epoch << 32u) | (control->seq + 1u);
                ring = (tag - 1u) & (slots_per_rank - 1u);
                if ( send != 0u )
                {
                    uint64_t slot = ((uint64_t)rank * slots_per_rank + ring) * slot_bytes;
                    if ( !cuda_stub_tree_wait(shipped,control->round_seq,cancel,control,deadline,expected_cancel) ) return cudaSuccess;
                    memcpy(band + slot,scratch,(size_t)(count * width));
                    entry[1] = count * width;
                    entry[2] = slot / slot_bytes;
                    entry[3] = 1u << (send - 1u);
                    control->round_seq = tag;
                    __sync_synchronize();
                    *(volatile uint64_t *)(band + slot + slot_bytes - 8u) = tag;
                    __sync_synchronize();
                    entry[0] = tag;
                }
                if ( receive != 0u )
                {
                    uint8_t *source = band + ((uint64_t)(receive - 1u) * slots_per_rank + ring) * slot_bytes;
                    if ( !cuda_stub_tree_wait((const volatile uint64_t *)(source + slot_bytes - 8u),tag,cancel,control,deadline,expected_cancel) ) return cudaSuccess;
                    __sync_synchronize();
                    for ( i = 0u; i < count; i++ )
                    {
                        if ( operation == 1u ) ((float *)scratch)[i] = phase < levels ?
                            ((float *)scratch)[i] + ((const float *)source)[i] : ((const float *)source)[i];
                        else if ( operation == 2u )
                        {
                            uint64_t value = ((const uint64_t *)source)[i];
                            if ( phase >= levels || value > ((uint64_t *)scratch)[i] ) ((uint64_t *)scratch)[i] = value;
                        }
                        else ((uint16_t *)scratch)[i] = phase < levels ?
                            ((uint16_t *)scratch)[i] | ((const uint16_t *)source)[i] : ((const uint16_t *)source)[i];
                    }
                }
                control->seq++;
            }
            for ( i = 0u; i < count; i++ )
            {
                if ( operation == 1u )
                {
                    ((uint16_t *)output)[begin + i] = cuda_stub_roundloop_bf16_rne(((const float *)scratch)[i]);
                }
                else if ( operation == 2u ) ((uint64_t *)output)[begin + i] = ((uint64_t *)scratch)[i];
                else ((uint16_t *)output)[begin + i] = ((uint16_t *)scratch)[i];
            }
        }
        control->slot_cursor = control->seq;
        control->rounds_done++;
    }
    return cudaSuccess;
}

uint32_t cuda_stub_roundloop_launches = 0u;
uint64_t cuda_stub_roundloop_rounds = 0u;

static uint64_t cuda_stub_roundloop_now_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return 0ull;
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) +
        (uint64_t)now.tv_nsec;
}

static float cuda_stub_roundloop_bf16_load(uint32_t packed, uint32_t high)
{
    uint32_t bits = (high != 0u ? packed & UINT32_C(0xffff0000)
        : (packed & UINT32_C(0x0000ffff)) << 16);
    float out;
    memcpy(&out, &bits, 4u);
    return out;
}

cudaError_t SparkTpLaunchMeshRoundLoop(cudaStream_t stream,
    volatile void *band_base,uint64_t slot_bytes,uint64_t slots_per_rank,
    volatile void *entry,void *shipped_cell,volatile void *cancel_cell,
    void *round_control,uint32_t rank,uint32_t degree,
    const void *local_device,void *full_device,uint64_t bytes)
{
    SparkTpMeshRoundControl *control =
        (SparkTpMeshRoundControl *)round_control;
    uint8_t *band = (uint8_t *)band_base;
    volatile uint64_t *entry_words = (volatile uint64_t *)entry;
    volatile uint64_t *shipped = (volatile uint64_t *)shipped_cell;
    volatile uint64_t *cancel = (volatile uint64_t *)cancel_cell;
    uint64_t expected_cancel = ((SparkTpMeshRoundControl *)round_control)->cancel_expected;
    uint64_t cursor, prev_tag, stop_at, parity;
    uint32_t failed = 0u;
    (void)stream;
    (void)__sync_add_and_fetch(&cuda_stub_roundloop_launches, 1u);
    cursor = control->slot_cursor;
    prev_tag = control->round_seq;
    stop_at = cuda_stub_roundloop_now_ns() + control->deadline_ns;
    while (control->rounds_done < control->rounds_total)
    {
        uint64_t slot;
        uint64_t tag;
        uint32_t peer;
        if (prev_tag != 0ull)
        {
            while (*shipped != prev_tag)
            {
                if (*cancel != expected_cancel)
                {
                    failed = 1u;
                    break;
                }
                if (cuda_stub_roundloop_now_ns() >= stop_at)
                {
                    const uint64_t seen = *shipped;
                    control->diag_word = (UINT64_C(0xa5) << 56) |
                        ((prev_tag & 0xffffull) << 16) |
                        (seen & 0xffffull);
                    cuda_stub_mesh_fault_record(control,SPARK_TP_MESH_FAULT_SHIP_ACK,rank,prev_tag,seen);
                    control->error_word = prev_tag;
                    failed = 1u;
                    break;
                }
                sched_yield();
            }
            if (failed != 0u)
                break;
        }
        slot = (uint64_t)rank * slots_per_rank +
            (cursor & (slots_per_rank - 1ull));
        parity = cursor & (slots_per_rank - 1ull);
        tag = (control->epoch << 32) |
            ((control->seq + 1ull) & UINT64_C(0xffffffff));
        memcpy(band + slot * slot_bytes, local_device, (size_t)bytes);
        entry_words[2] = slot;
        entry_words[1] = bytes;
        entry_words[3] = ((1u << degree) - 1u) & ~(1u << rank);
        control->seq = control->seq + 1ull;
        control->round_seq = tag;
        __sync_synchronize();
        *(volatile uint64_t *)(band + slot * slot_bytes +
            slot_bytes - 8ull) = tag;
        __sync_synchronize();
        entry_words[0] = tag;
        for (peer = 0u; peer < degree - 1u; peer++)
        {
            uint32_t peer_rank = peer < rank ? peer : peer + 1u;
            volatile uint64_t *end_word = (volatile uint64_t *)
                (band + ((uint64_t)peer_rank * slots_per_rank + parity) *
                    slot_bytes + slot_bytes - 8ull);
            while ((*end_word >> 32) != (tag >> 32) || *end_word < tag)
            {
                if (*cancel != expected_cancel)
                {
                    failed = 1u;
                    break;
                }
                if (cuda_stub_roundloop_now_ns() >= stop_at)
                {
                    const uint64_t ended = *end_word;
                    control->diag_word = ((uint64_t)peer_rank << 56) |
                        ((cursor & 0xffull) << 48) |
                        (parity << 32) |
                        ((tag & 0xffffull) << 16) |
                        (ended & 0xffffull);
                    cuda_stub_mesh_fault_record(control,SPARK_TP_MESH_FAULT_PEER_WAIT,peer_rank,(uint32_t)tag,(uint32_t)ended);
                    control->error_word = tag;
                    failed = 1u;
                    break;
                }
                sched_yield();
            }
            if (failed != 0u)
                break;
        }
        if (failed != 0u)
            break;
        __sync_synchronize();
        {
            const uint32_t *sources = (const uint32_t *)
                (band + parity * slot_bytes);
            uint32_t *destination = (uint32_t *)full_device;
            uint64_t pairs = bytes >> 2;
            uint64_t pair;
            uint32_t source;
            for (pair = 0ull; pair < pairs; pair++)
            {
                float acc_x = 0.0f;
                float acc_y = 0.0f;
                uint32_t packed;
                for (source = 0u; source < degree; source++)
                {
                    packed = sources[source * slots_per_rank *
                        (slot_bytes / 4ull) + pair];
                    acc_x += cuda_stub_roundloop_bf16_load(packed, 0u);
                    acc_y += cuda_stub_roundloop_bf16_load(packed, 1u);
                }
                packed = (uint32_t)cuda_stub_roundloop_bf16_rne(acc_x) |
                    ((uint32_t)cuda_stub_roundloop_bf16_rne(acc_y) << 16);
                destination[pair] = packed;
            }
        }
        __sync_synchronize();
        cursor = cursor + 1ull;
        prev_tag = tag;
        control->slot_cursor = cursor;
        control->rounds_done = control->rounds_done + 1ull;
        (void)__sync_add_and_fetch(&cuda_stub_roundloop_rounds, 1ull);
    }
    return cudaSuccess;
}

uint32_t cuda_stub_mesh_hardware_calls;
int cuda_stub_mesh_hardware_prepare_result;
int cuda_stub_mesh_hardware_launch_result = cudaErrorUnknown;
void *cuda_stub_mesh_hardware_alias;
void *cuda_stub_mesh_hardware_band;
void *cuda_stub_mesh_hardware_gate;
void *cuda_stub_mesh_hardware_control;
uint64_t cuda_stub_mesh_hardware_elements;
uint32_t cuda_stub_mesh_hardware_operation;
uint32_t cuda_stub_mesh_hardware_logical_rows;
uint32_t cuda_stub_mesh_hardware_slice_routes;
uint64_t cuda_stub_mesh_hardware_timeout_ns;

cudaError_t SparkTpMeshHardwarePrepare(void *host,void **device)
{
    if ( cuda_stub_mesh_hardware_prepare_result != 0 )
        return cuda_stub_mesh_hardware_prepare_result;
    *device = cuda_stub_mesh_hardware_alias != 0 ? cuda_stub_mesh_hardware_alias : host;
    return cudaSuccess;
}

void *cuda_stub_mesh_hardware_staging;
cudaError_t (*cuda_stub_mesh_hardware_hook)(uint32_t rank,uint32_t degree,const void *local,void *output,uint64_t elements,
    uint32_t operation,uint32_t slice_routes);

cudaError_t SparkTpLaunchMeshHardware(cudaStream_t stream,void *band,
    uint64_t slot_bytes,uint64_t slots_per_rank,volatile void *entry,void *gate,
    void *round_control,uint32_t rank,uint32_t degree,const void *local,
    void *output,void *scratch,uint64_t elements,uint32_t operation,
    uint32_t rounds,uint32_t logical_rows,uint32_t slice_routes,void *staging,uint64_t timeout_ns,uint32_t stage)
{
    (void)stream;(void)slot_bytes;(void)slots_per_rank;(void)entry;
    cuda_stub_mesh_hardware_staging = staging;
    (void)stage;
    cuda_stub_mesh_hardware_slice_routes = slice_routes;
    (void)round_control;
    (void)scratch;(void)rounds;
    cuda_stub_mesh_hardware_timeout_ns = timeout_ns;
    cuda_stub_mesh_hardware_calls++;
    cuda_stub_mesh_hardware_band = band;
    cuda_stub_mesh_hardware_gate = gate;
    cuda_stub_mesh_hardware_control = round_control;
    cuda_stub_mesh_hardware_elements = elements;
    cuda_stub_mesh_hardware_operation = operation;
    cuda_stub_mesh_hardware_logical_rows = logical_rows;
    if ( cuda_stub_mesh_hardware_hook != 0 && cuda_stub_mesh_hardware_launch_result == 0 )
        return cuda_stub_mesh_hardware_hook(rank,degree,local,output,elements,operation,slice_routes);
    return cuda_stub_mesh_hardware_launch_result;
}

__attribute__((weak)) void SparkTpDeviceCollectiveRegisterLaunchers(const SparkTpMeshLaunchers *launchers)
{
    (void)launchers;
}

static const SparkTpMeshLaunchers SparkTpMeshStubLaunchers =
{
    SPARK_TP_MESH_LAUNCHERS_ABI_VERSION,
    (uint32_t)sizeof(SparkTpMeshLaunchers),
    (SparkTpMeshCopyDownFunction)SparkTpLaunchMeshCopyDown,
    (SparkTpMeshPublishFunction)SparkTpLaunchMeshPublish,
    (SparkTpMeshTreeFunction)SparkTpLaunchMeshTree,
    (SparkTpMeshHardwarePrepareFunction)SparkTpMeshHardwarePrepare,
    (SparkTpMeshHardwareFunction)SparkTpLaunchMeshHardware,
    (SparkTpMeshSeqPadFunction)SparkTpLaunchMeshSeqPad,
    (SparkTpMeshGuardFunction)SparkTpLaunchMeshGuard,
    (SparkTpMeshWaitFunction)SparkTpLaunchMeshWait,
    (SparkTpMeshRoundLoopFunction)SparkTpLaunchMeshRoundLoop
};

__attribute__((constructor)) static void SparkTpMeshStubLaunchersInstall(void)
{
    SparkTpDeviceCollectiveRegisterLaunchers(&SparkTpMeshStubLaunchers);
}

cudaError_t cudaGetDriverEntryPointByVersion(const char *symbol,void **function,unsigned int cuda_version,unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *status)
{
    static const struct
    {
        const char *symbol;
        void *function;
    } entries[] = {
        {"cuCtxGetCurrent",(void *)cuCtxGetCurrent},
        {"cuCtxSetCurrent",(void *)cuCtxSetCurrent},
        {"cuMemGetAllocationGranularity",(void *)cuMemGetAllocationGranularity},
        {"cuMemCreate",(void *)cuMemCreate},
        {"cuMemRelease",(void *)cuMemRelease},
        {"cuMemExportToShareableHandle",(void *)cuMemExportToShareableHandle},
        {"cuMemImportFromShareableHandle",(void *)cuMemImportFromShareableHandle},
        {"cuMemAddressReserve",(void *)cuMemAddressReserve},
        {"cuMemAddressFree",(void *)cuMemAddressFree},
        {"cuMemMap",(void *)cuMemMap},
        {"cuMemSetAccess",(void *)cuMemSetAccess},
        {"cuMemUnmap",(void *)cuMemUnmap},
        {"cuTensorMapEncodeTiled",(void *)cuTensorMapEncodeTiled},
        {"cuDeviceGet",(void *)cuDeviceGet},
        {"cuDeviceGetAttribute",(void *)cuDeviceGetAttribute},
    };
    size_t index;
    if (symbol == 0 || function == 0 || cuda_version == 0u || flags != 0ull)
        return cudaErrorInvalidValue;
    *function = 0;
    if (status != 0)
        *status = cudaDriverEntryPointSymbolNotFound;
    for (index = 0u; index < sizeof(entries) / sizeof(entries[0]); index++)
    {
        if (strcmp(entries[index].symbol,symbol) == 0)
        {
            *function = entries[index].function;
            if (status != 0)
                *status = cudaDriverEntryPointSuccess;
            break;
        }
    }
    return cudaSuccess;
}


#include "sparkpipe/spark_gpu.h"

SparkGpuError SparkGpuGetLastError(void) { return cudaGetLastError(); }
SparkGpuError SparkGpuPeekAtLastError(void) { return cudaGetLastError(); }
const char *SparkGpuGetErrorString(SparkGpuError error) { return cudaGetErrorString(error); }
SparkGpuError SparkGpuGetDeviceCount(int *count) { return cudaGetDeviceCount(count); }
SparkGpuError SparkGpuGetDevice(int *device) { return cudaGetDevice(device); }
SparkGpuError SparkGpuSetDevice(int device) { return cudaSetDevice(device); }
SparkGpuError SparkGpuGetDeviceProperties(SparkGpuDeviceProperties *properties, int device)
{
    struct cudaDeviceProp prop;
    cudaError_t err;
    if (properties == 0) return SPARK_GPU_ERROR_INVALID_VALUE;
    memset(&prop, 0, sizeof(prop));
    memset(properties, 0, sizeof(*properties));
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return err;
    memcpy(properties->name, prop.name, sizeof(properties->name));
    properties->totalGlobalMem = prop.totalGlobalMem;
    properties->warpSize = prop.warpSize;
    properties->multiProcessorCount = prop.multiProcessorCount;
    properties->major = prop.major;
    properties->minor = prop.minor;
    properties->integrated = prop.integrated;
    return SPARK_GPU_SUCCESS;
}
SparkGpuError SparkGpuDeviceGetAttribute(int *value, SparkGpuDeviceAttribute attribute, int device) { return cudaDeviceGetAttribute(value, (enum cudaDeviceAttr)attribute, device); }
SparkGpuError SparkGpuDeviceGetStreamPriorityRange(int *least_priority, int *greatest_priority) { return cudaDeviceGetStreamPriorityRange(least_priority, greatest_priority); }
SparkGpuError SparkGpuDeviceSynchronize(void) { return cudaDeviceSynchronize(); }
SparkGpuError SparkGpuMemGetInfo(size_t *free_bytes, size_t *total_bytes) { return cudaMemGetInfo(free_bytes, total_bytes); }
SparkGpuError SparkGpuMalloc(void **pointer, size_t bytes) { return cudaMalloc(pointer, bytes); }
SparkGpuError SparkGpuMallocManaged(void **pointer, size_t bytes, unsigned int flags) { return cudaMallocManaged(pointer, bytes, flags); }
SparkGpuError SparkGpuMallocHost(void **pointer, size_t bytes) { return cudaHostAlloc(pointer, bytes, 0u); }
SparkGpuError SparkGpuHostAlloc(void **pointer, size_t bytes, unsigned int flags) { return cudaHostAlloc(pointer, bytes, flags); }
SparkGpuError SparkGpuHostGetDevicePointer(void **device_pointer, void *host_pointer, unsigned int flags) { return cudaHostGetDevicePointer(device_pointer, host_pointer, flags); }
SparkGpuError SparkGpuHostRegister(void *host_pointer, size_t bytes, unsigned int flags) { return cudaHostRegister(host_pointer, bytes, flags); }
SparkGpuError SparkGpuHostUnregister(void *host_pointer) { return cudaHostUnregister(host_pointer); }
SparkGpuError SparkGpuFree(void *pointer) { return cudaFree(pointer); }
SparkGpuError SparkGpuFreeHost(void *pointer) { return cudaFreeHost(pointer); }
SparkGpuError SparkGpuMemcpy(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind)
{
    const cudaError_t err = cudaMemcpy(destination, source, bytes, (cudaMemcpyKind)kind);
    if (err != cudaSuccess || kind == SPARK_GPU_COPY_DEVICE_TO_HOST) return err;
    return cudaStreamSynchronize(0);
}
SparkGpuError SparkGpuMemcpyAsync(void *destination, const void *source, size_t bytes, SparkGpuCopyKind kind, SparkGpuStream stream) { return cudaMemcpyAsync(destination, source, bytes, (cudaMemcpyKind)kind, (cudaStream_t)stream); }
SparkGpuError SparkGpuMemcpy2DAsync(void *destination, size_t destination_pitch, const void *source, size_t source_pitch, size_t width, size_t height, SparkGpuCopyKind kind, SparkGpuStream stream) { return cudaMemcpy2DAsync(destination, destination_pitch, source, source_pitch, width, height, (cudaMemcpyKind)kind, (cudaStream_t)stream); }
SparkGpuError SparkGpuMemset(void *destination, int value, size_t bytes)
{
    const cudaError_t err = cudaMemset(destination, value, bytes);
    return err != cudaSuccess ? err : cudaStreamSynchronize(0);
}
SparkGpuError SparkGpuMemsetAsync(void *destination, int value, size_t bytes, SparkGpuStream stream) { return cudaMemsetAsync(destination, value, bytes, (cudaStream_t)stream); }
SparkGpuError SparkGpuMemset2DAsync(void *destination, size_t pitch, int value, size_t width, size_t height, SparkGpuStream stream)
{
    size_t row;
    for (row = 0u; row < height; ++row)
    {
        cudaError_t err = cudaMemsetAsync((unsigned char *)destination + row * pitch, value, width, (cudaStream_t)stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
SparkGpuError SparkGpuStreamCreateWithFlags(SparkGpuStream *stream, unsigned int flags) { cudaStream_t cs = 0; cudaError_t e = cudaStreamCreateWithFlags(&cs, flags); if (stream) *stream = (SparkGpuStream)cs; return e; }
SparkGpuError SparkGpuStreamCreateWithPriority(SparkGpuStream *stream, unsigned int flags, int priority) { cudaStream_t cs = 0; cudaError_t e = cudaStreamCreateWithPriority(&cs, flags, priority); if (stream) *stream = (SparkGpuStream)cs; return e; }
SparkGpuError SparkGpuStreamDestroy(SparkGpuStream stream) { return cudaStreamDestroy((cudaStream_t)stream); }
SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream stream) { return cudaStreamSynchronize((cudaStream_t)stream); }
SparkGpuError SparkGpuStreamQuery(SparkGpuStream stream) { return cudaStreamQuery((cudaStream_t)stream); }
SparkGpuError SparkGpuStreamWaitEvent(SparkGpuStream stream, SparkGpuEvent event, unsigned int flags) { return cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, flags); }
SparkGpuError SparkGpuStreamIsCapturing(SparkGpuStream stream, SparkGpuCaptureStatus *status) { (void)stream; if (status) *status = (SparkGpuCaptureStatus)0; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuStreamBeginCapture(SparkGpuStream stream, SparkGpuCaptureMode mode) { return cudaStreamBeginCapture((cudaStream_t)stream, (cudaStreamCaptureMode)mode); }
SparkGpuError SparkGpuStreamEndCapture(SparkGpuStream stream, SparkGpuGraph *graph) { cudaGraph_t cg = 0; cudaError_t e = cudaStreamEndCapture((cudaStream_t)stream, &cg); if (graph) *graph = (SparkGpuGraph)cg; return e; }
SparkGpuError SparkGpuLaunchHostFunc(SparkGpuStream stream, SparkGpuHostFunction function, void *context) { return cudaLaunchHostFunc((cudaStream_t)stream, (cudaHostFn_t)function, context); }
SparkGpuError SparkGpuEventCreate(SparkGpuEvent *event) { cudaEvent_t ce = 0; cudaError_t e = cudaEventCreate(&ce); if (event) *event = (SparkGpuEvent)ce; return e; }
SparkGpuError SparkGpuEventCreateWithFlags(SparkGpuEvent *event, unsigned int flags) { cudaEvent_t ce = 0; cudaError_t e = cudaEventCreateWithFlags(&ce, flags); if (event) *event = (SparkGpuEvent)ce; return e; }
SparkGpuError SparkGpuEventDestroy(SparkGpuEvent event) { return cudaEventDestroy((cudaEvent_t)event); }
SparkGpuError SparkGpuEventRecord(SparkGpuEvent event, SparkGpuStream stream) { return cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream); }
SparkGpuError SparkGpuEventQuery(SparkGpuEvent event) { return cudaEventQuery((cudaEvent_t)event); }
SparkGpuError SparkGpuEventSynchronize(SparkGpuEvent event) { return cudaEventSynchronize((cudaEvent_t)event); }
SparkGpuError SparkGpuEventElapsedTime(float *milliseconds, SparkGpuEvent start, SparkGpuEvent stop) { return cudaEventElapsedTime(milliseconds, (cudaEvent_t)start, (cudaEvent_t)stop); }
SparkGpuError SparkGpuGraphInstantiate(SparkGpuGraphExec *exec, SparkGpuGraph graph, uint64_t flags) { cudaGraphExec_t ce = 0; cudaError_t e = cudaGraphInstantiate(&ce, (cudaGraph_t)graph, flags); if (exec) *exec = (SparkGpuGraphExec)ce; return e; }
SparkGpuError SparkGpuGraphUpload(SparkGpuGraphExec exec, SparkGpuStream stream) { return cudaGraphUpload((cudaGraphExec_t)exec, (cudaStream_t)stream); }
SparkGpuError SparkGpuGraphLaunch(SparkGpuGraphExec exec, SparkGpuStream stream) { return cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream); }
SparkGpuError SparkGpuGraphGetNodes(SparkGpuGraph graph, SparkGpuGraphNode *nodes, size_t *count) { (void)graph; (void)nodes; if (count) *count = 0u; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuGraphExecDestroy(SparkGpuGraphExec exec) { return cudaGraphExecDestroy((cudaGraphExec_t)exec); }
SparkGpuError SparkGpuGraphDestroy(SparkGpuGraph graph) { return cudaGraphDestroy((cudaGraph_t)graph); }
SparkGpuError SparkGpuFuncSetAttribute(const void *function, SparkGpuFunctionAttribute attribute, int value) { (void)function; (void)attribute; (void)value; return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuFuncGetAttributes(SparkGpuFunctionAttributes *attributes, const void *function) { (void)function; if (attributes) memset(attributes, 0, sizeof(*attributes)); return SPARK_GPU_SUCCESS; }
SparkGpuError SparkGpuOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, const void *function, int block_threads, size_t shared_bytes) { (void)function; (void)block_threads; (void)shared_bytes; if (blocks) *blocks = 1; return SPARK_GPU_SUCCESS; }
