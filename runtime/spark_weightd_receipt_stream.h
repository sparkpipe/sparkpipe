#ifndef SPARKPIPE_WEIGHTD_RECEIPT_STREAM_H
#define SPARKPIPE_WEIGHTD_RECEIPT_STREAM_H

static SparkStatus stream_read(
    StreamState *state,
    uint8_t *buffer,
    uint64_t offset,
    uint64_t want)
{
    uint64_t request = want;
    uint64_t end_offset = 0u;
    uint64_t done = 0u;
    if (state->direct != 0) {
        uint64_t padded = 0u;
        if (__builtin_add_overflow(want, (uint64_t)SPARK_WEIGHTD_STREAM_ALIGN - 1u, &padded)) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        request = padded & ~(uint64_t)(SPARK_WEIGHTD_STREAM_ALIGN - 1u);
    }
    if (__builtin_add_overflow(offset, request, &end_offset) || end_offset > (uint64_t)INT64_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (done < want) {
        const ssize_t count = pread(
            state->fd,
            buffer + done,
            (size_t)(request - done),
            (off_t)(offset + done));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        done += (uint64_t)count;
    }
    return SPARK_STATUS_OK;
}

static int32_t stream_wait_empty(StreamState *state, StreamSlot *slot)
{
    (void)pthread_mutex_lock(&state->lock);
    while (state->stop == 0 && slot->state != STREAM_SLOT_EMPTY) {
        (void)pthread_cond_wait(&state->changed, &state->lock);
    }
    if (state->stop != 0) {
        (void)pthread_mutex_unlock(&state->lock);
        return 0;
    }
    (void)pthread_mutex_unlock(&state->lock);
    return 1;
}

static void *stream_reader(void *argument)
{
    StreamReaderArg *arg = (StreamReaderArg *)argument;
    StreamState *state = arg->state;
    for (uint64_t index = arg->index; index < state->chunks; index += state->readers) {
        StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
        uint64_t offset;
        uint64_t want;
        SparkStatus status;
        if (!stream_wait_empty(state, slot)) {
            return 0;
        }
        offset = index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
        want = state->bytes - offset < SPARK_WEIGHTD_STREAM_CHUNK_BYTES
            ? state->bytes - offset
            : SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
        status = stream_read(state, slot->buffer, offset, want);
        (void)pthread_mutex_lock(&state->lock);
        slot->chunk = index;
        slot->length = want;
        slot->status = status;
        slot->state = STREAM_SLOT_FULL;
        (void)pthread_cond_broadcast(&state->changed);
        (void)pthread_mutex_unlock(&state->lock);
        if (status != SPARK_STATUS_OK) {
            return 0;
        }
    }
    return 0;
}

static void stream_stop_broadcast(StreamState *state)
{
    (void)pthread_mutex_lock(&state->lock);
    state->stop = 1;
    (void)pthread_cond_broadcast(&state->changed);
    (void)pthread_mutex_unlock(&state->lock);
}

static SparkStatus stream_consume(StreamState *state, const SparkWeightdPackStreamCtx *ctx)
{
    SparkStatus status = SPARK_STATUS_OK;
    for (uint64_t index = 0u; index < state->chunks && status == SPARK_STATUS_OK; index++) {
        StreamSlot *slot = &state->slots[index % SPARK_WEIGHTD_STREAM_DEPTH];
        uint64_t mark = receipt_now(CLOCK_MONOTONIC);
        (void)pthread_mutex_lock(&state->lock);
        while (!(slot->state == STREAM_SLOT_FULL && slot->chunk == index)) {
            (void)pthread_cond_wait(&state->changed, &state->lock);
        }
        status = slot->status;
        (void)pthread_mutex_unlock(&state->lock);
        ctx->stats->wait_ns += receipt_now(CLOCK_MONOTONIC) - mark;
        if (status == SPARK_STATUS_OK) {
            mark = receipt_now(CLOCK_MONOTONIC);
            status = ctx->sink(
                ctx->context,
                slot->buffer,
                index * SPARK_WEIGHTD_STREAM_CHUNK_BYTES,
                slot->length);
            ctx->stats->sink_ns += receipt_now(CLOCK_MONOTONIC) - mark;
        }
        (void)pthread_mutex_lock(&state->lock);
        if (status == SPARK_STATUS_OK) {
            ctx->stats->bytes += slot->length;
        } else {
            state->stop = 1;
        }
        slot->state = STREAM_SLOT_EMPTY;
        (void)pthread_cond_broadcast(&state->changed);
        (void)pthread_mutex_unlock(&state->lock);
    }
    stream_stop_broadcast(state);
    return status;
}

static SparkStatus stream_open(StreamState *state, const char *pack_path, int32_t fd)
{
    struct stat shared;
    struct stat direct;
    state->fd = fd;
    state->direct = 0;
#if defined(O_DIRECT)
    {
        const int32_t direct_fd = open(pack_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (direct_fd < 0) {
            return errno == EINVAL ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
        }
        const int32_t st_ok = (fstat(fd, &shared) == 0 && fstat(direct_fd, &direct) == 0);
        if (!st_ok || shared.st_dev != direct.st_dev || shared.st_ino != direct.st_ino) {
            (void)close(direct_fd);
            SPARK_FAIL(SPARK_STATUS_HASH_MISMATCH);
        }
        state->fd = direct_fd;
        state->direct = 1;
    }
#else
    (void)pack_path;
    (void)shared;
    (void)direct;
#endif
    return SPARK_STATUS_OK;
}

typedef struct StreamPersistentPool {
    pthread_mutex_t run_gate;
    pthread_mutex_t work_lock;
    pthread_cond_t work_cv;
    pthread_t workers[SPARK_WEIGHTD_STREAM_READERS];
    uint8_t *buffers[SPARK_WEIGHTD_STREAM_DEPTH];
    StreamState state;
    uint64_t epoch;
    uint32_t active_readers;
    uint32_t busy_workers;
    uint32_t started_workers;
    uint32_t allocated_buffers;
    uint32_t shutdown;
    SparkStatus init_status;
} StreamPersistentPool;

static pthread_once_t s_stream_once = PTHREAD_ONCE_INIT;
static StreamPersistentPool s_stream_pool;

static void *stream_pool_worker_loop(void *argument)
{
    const uint32_t lane = (uint32_t)(uintptr_t)argument;
    uint64_t seen = 0u;
    (void)pthread_mutex_lock(&s_stream_pool.work_lock);
    for (;;) {
        while (s_stream_pool.shutdown == 0u &&
               (s_stream_pool.epoch == seen || lane >= s_stream_pool.active_readers)) {
            (void)pthread_cond_wait(&s_stream_pool.work_cv, &s_stream_pool.work_lock);
        }
        if (s_stream_pool.shutdown != 0u) {
            break;
        }
        seen = s_stream_pool.epoch;
        (void)pthread_mutex_unlock(&s_stream_pool.work_lock);
        {
            StreamReaderArg arg = { &s_stream_pool.state, lane };
            (void)stream_reader(&arg);
        }
        (void)pthread_mutex_lock(&s_stream_pool.work_lock);
        s_stream_pool.busy_workers -= 1u;
        if (s_stream_pool.busy_workers == 0u) {
            (void)pthread_cond_broadcast(&s_stream_pool.work_cv);
        }
    }
    (void)pthread_mutex_unlock(&s_stream_pool.work_lock);
    return 0;
}

static void stream_pool_teardown_close(void)
{
    (void)pthread_mutex_lock(&s_stream_pool.work_lock);
    s_stream_pool.shutdown = 1u;
    (void)pthread_cond_broadcast(&s_stream_pool.work_cv);
    (void)pthread_mutex_unlock(&s_stream_pool.work_lock);
    for (uint32_t i = 0u; i < s_stream_pool.started_workers; i++) {
        (void)pthread_join(s_stream_pool.workers[i], 0);
    }
    for (uint32_t i = 0u; i < s_stream_pool.allocated_buffers; i++) {
        free(s_stream_pool.buffers[i]);
        s_stream_pool.buffers[i] = 0;
    }
    (void)pthread_cond_destroy(&s_stream_pool.state.changed);
    (void)pthread_mutex_destroy(&s_stream_pool.state.lock);
    (void)pthread_cond_destroy(&s_stream_pool.work_cv);
    (void)pthread_mutex_destroy(&s_stream_pool.work_lock);
    (void)pthread_mutex_destroy(&s_stream_pool.run_gate);
}

static SparkStatus stream_pool_alloc_buffers_init(void)
{
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_STREAM_DEPTH; i++) {
        void *mem = 0;
        if (posix_memalign(
                &mem,
                SPARK_WEIGHTD_STREAM_ALIGN,
                (size_t)SPARK_WEIGHTD_STREAM_CHUNK_BYTES) != 0) {
            return SPARK_STATUS_CAPACITY_EXCEEDED;
        }
        s_stream_pool.buffers[i] = (uint8_t *)mem;
        s_stream_pool.allocated_buffers += 1u;
    }
    return SPARK_STATUS_OK;
}

static void stream_pool_boot_init(void)
{
    memset(&s_stream_pool, 0, sizeof(s_stream_pool));
    if (pthread_mutex_init(&s_stream_pool.run_gate, 0) != 0 ||
        pthread_mutex_init(&s_stream_pool.work_lock, 0) != 0 ||
        pthread_cond_init(&s_stream_pool.work_cv, 0) != 0) {
        s_stream_pool.init_status = SPARK_STATUS_INTERNAL_ERROR;
        return;
    }
    if (pthread_mutex_init(&s_stream_pool.state.lock, 0) != 0 ||
        pthread_cond_init(&s_stream_pool.state.changed, 0) != 0) {
        s_stream_pool.init_status = SPARK_STATUS_INTERNAL_ERROR;
        return;
    }
    s_stream_pool.init_status = stream_pool_alloc_buffers_init();
    if (s_stream_pool.init_status != SPARK_STATUS_OK) {
        return;
    }
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_STREAM_READERS; i++) {
        if (pthread_create(
                &s_stream_pool.workers[i], 0, stream_pool_worker_loop, (void *)(uintptr_t)i) != 0) {
            s_stream_pool.init_status = SPARK_STATUS_INTERNAL_ERROR;
            break;
        }
        s_stream_pool.started_workers += 1u;
    }
    if (s_stream_pool.init_status != SPARK_STATUS_OK) {
        stream_pool_teardown_close();
        return;
    }
    (void)atexit(stream_pool_teardown_close);
}

static void stream_prepare_pooled_state(StreamState *st, uint64_t bytes)
{
    st->bytes = bytes;
    st->chunks = (bytes + SPARK_WEIGHTD_STREAM_CHUNK_BYTES - 1u)
        / SPARK_WEIGHTD_STREAM_CHUNK_BYTES;
    st->readers = st->chunks < SPARK_WEIGHTD_STREAM_READERS
        ? (uint32_t)st->chunks
        : SPARK_WEIGHTD_STREAM_READERS;
    st->slot_count = st->chunks < SPARK_WEIGHTD_STREAM_DEPTH
        ? (uint32_t)st->chunks
        : SPARK_WEIGHTD_STREAM_DEPTH;
    st->stop = 0;
    for (uint32_t i = 0u; i < SPARK_WEIGHTD_STREAM_DEPTH; i++) {
        st->slots[i].buffer = s_stream_pool.buffers[i];
        st->slots[i].chunk = 0u;
        st->slots[i].length = 0u;
        st->slots[i].state = STREAM_SLOT_EMPTY;
        st->slots[i].status = SPARK_STATUS_OK;
    }
}

static SparkStatus stream_dispatch_pooled(const SparkWeightdPackStreamCtx *ctx)
{
    StreamState *st = &s_stream_pool.state;
    SparkStatus status;
    (void)pthread_mutex_lock(&s_stream_pool.work_lock);
    s_stream_pool.active_readers = st->readers;
    s_stream_pool.busy_workers = st->readers;
    s_stream_pool.epoch += 1u;
    (void)pthread_cond_broadcast(&s_stream_pool.work_cv);
    (void)pthread_mutex_unlock(&s_stream_pool.work_lock);
    status = stream_consume(st, ctx);
    (void)pthread_mutex_lock(&s_stream_pool.work_lock);
    while (s_stream_pool.busy_workers != 0u) {
        (void)pthread_cond_wait(&s_stream_pool.work_cv, &s_stream_pool.work_lock);
    }
    (void)pthread_mutex_unlock(&s_stream_pool.work_lock);
    return status;
}

SparkStatus SparkWeightdStreamRun(const SparkWeightdPackStreamCtx *ctx)
{
    StreamState *st = &s_stream_pool.state;
    SparkStatus status;
    uint64_t start;
    if (ctx == 0 || ctx->pack_path == 0 || ctx->fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ctx->bytes == 0u || ctx->bytes > (uint64_t)INT64_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ctx->sink == 0 || ctx->stats == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(ctx->stats, 0, sizeof(*ctx->stats));
    (void)pthread_once(&s_stream_once, stream_pool_boot_init);
    if (s_stream_pool.init_status != SPARK_STATUS_OK) {
        SPARK_FAIL(s_stream_pool.init_status);
    }
    start = receipt_now(CLOCK_MONOTONIC);
    (void)pthread_mutex_lock(&s_stream_pool.run_gate);
    stream_prepare_pooled_state(st, ctx->bytes);
    status = stream_open(st, ctx->pack_path, ctx->fd);
    if (status == SPARK_STATUS_OK) {
        ctx->stats->direct = (uint8_t)st->direct;
        status = stream_dispatch_pooled(ctx);
        if (st->direct != 0) {
            (void)close(st->fd);
        }
    }
    (void)pthread_mutex_unlock(&s_stream_pool.run_gate);
    ctx->stats->elapsed_ns = receipt_now(CLOCK_MONOTONIC) - start;
    if (status == SPARK_STATUS_OK && ctx->stats->bytes != ctx->bytes) {
        status = SPARK_STATUS_IO_ERROR;
    }
    SPARK_RETURN(status);
}

#endif
