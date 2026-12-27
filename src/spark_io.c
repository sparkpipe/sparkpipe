#include "sparkpipe/spark_io.h"

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdbool.h>
#include <sys/socket.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"

#define SPARK_IO_MAX_CHUNK ((size_t)(UINT64_C(1) << 30u))

typedef struct SparkIoFileOp {
    int32_t fd;
    void *buf;
    size_t bytes;
    uint64_t offset;
    bool positioned;
    bool is_write;
} SparkIoFileOp;

ssize_t SparkIoSend(int32_t fd, const void *data, size_t bytes)
{
#if defined(MSG_NOSIGNAL)
    return send(fd, data, bytes, MSG_NOSIGNAL);
#else
    return send(fd, data, bytes, 0);
#endif
}

static ssize_t spark_io_step_fd(const SparkIoFileOp *op, size_t done, size_t chunk)
{
    uint8_t *ptr = (uint8_t *)op->buf + done;

    if (op->positioned) {
        const off_t off = (off_t)(op->offset + (uint64_t)done);
        return op->is_write ? pwrite(op->fd, ptr, chunk, off) : pread(op->fd, ptr, chunk, off);
    }
    return op->is_write ? write(op->fd, ptr, chunk) : read(op->fd, ptr, chunk);
}

static SparkStatus spark_io_run_file_op(const SparkIoFileOp *op)
{
    size_t done = 0u;

    if (op->fd < 0 || (op->bytes > 0u && op->buf == NULL)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (op->positioned &&
        (op->offset > (uint64_t)INT64_MAX || (uint64_t)op->bytes > (uint64_t)INT64_MAX - op->offset)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (done < op->bytes) {
        const size_t rem = op->bytes - done;
        const size_t chunk = rem > SPARK_IO_MAX_CHUNK ? SPARK_IO_MAX_CHUNK : rem;
        const ssize_t n = spark_io_step_fd(op, done, chunk);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        done += (size_t)n;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkIoReadAll(int32_t fd, void *data, size_t bytes)
{
    const SparkIoFileOp op = {fd, data, bytes, 0u, false, false};
    return spark_io_run_file_op(&op);
}

SparkStatus SparkIoWriteAll(int32_t fd, const void *data, size_t bytes)
{
    const SparkIoFileOp op = {fd, (void *)(uintptr_t)data, bytes, 0u, false, true};
    return spark_io_run_file_op(&op);
}

SparkStatus SparkIoPreadAll(int32_t fd, void *data, size_t bytes, uint64_t offset)
{
    const SparkIoFileOp op = {fd, data, bytes, offset, true, false};
    return spark_io_run_file_op(&op);
}

SparkStatus SparkIoPwriteAll(int32_t fd, const void *data, size_t bytes, uint64_t offset)
{
    const SparkIoFileOp op = {fd, (void *)(uintptr_t)data, bytes, offset, true, true};
    return spark_io_run_file_op(&op);
}

static SparkStatus SparkIoWait(int32_t fd, int16_t events, uint64_t deadline_ns)
{
    for (;;) {
        const uint64_t now = SparkMonotonicNs();
        uint64_t rem_ms;
        struct pollfd pfd;
        int32_t tms;
        int32_t rdy;
        if (now == 0u) {
            SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
        }
        if (now >= deadline_ns) {
            SPARK_FAIL(SPARK_STATUS_BUSY);
        }
        rem_ms = (deadline_ns - now) / UINT64_C(1000000) + UINT64_C(1);
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        tms = rem_ms > (uint64_t)INT32_MAX ? INT32_MAX : (int32_t)rem_ms;
        rdy = poll(&pfd, 1u, tms);
        if (rdy < 0 && errno == EINTR) {
            continue;
        }
        if (rdy == 0) {
            SPARK_FAIL(SPARK_STATUS_BUSY);
        }
        if (rdy < 0 || (pfd.revents & (events | POLLHUP | POLLERR)) == 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        return SPARK_STATUS_OK;
    }
}

static bool spark_io_would_retry(void)
{
    return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK;
}

typedef struct SparkIoSockOp {
    int32_t fd;
    uint8_t *buf;
    size_t bytes;
    uint64_t deadline_ns;
    bool is_send;
} SparkIoSockOp;

static SparkStatus spark_io_sock_step(const SparkIoSockOp *op, size_t *done)
{
    ssize_t xfer;

    if (!op->is_send) {
        const SparkStatus st = SparkIoWait(op->fd, POLLIN, op->deadline_ns);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
        xfer = recv(op->fd, op->buf + *done, op->bytes - *done, 0);
    } else {
        xfer = SparkIoSend(op->fd, op->buf + *done, op->bytes - *done);
    }
    if (xfer < 0 && spark_io_would_retry()) {
        if (op->is_send && errno != EINTR) {
            return SparkIoWait(op->fd, POLLOUT, op->deadline_ns);
        }
        return SPARK_STATUS_OK;
    }
    if (xfer <= 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    *done += (size_t)xfer;
    return SPARK_STATUS_OK;
}

static SparkStatus spark_io_sock_before(
    int32_t fd, void *buf, size_t bytes, uint64_t deadline_ns, bool is_send)
{
    const SparkIoSockOp op = {fd, (uint8_t *)buf, bytes, deadline_ns, is_send};
    size_t done = 0u;

    if (fd < 0 || (bytes > 0u && buf == NULL)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (done < bytes) {
        const SparkStatus st = spark_io_sock_step(&op, &done);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkIoRecvAllBefore(int32_t fd, void *data, size_t bytes, uint64_t deadline_ns)
{
    return spark_io_sock_before(fd, data, bytes, deadline_ns, false);
}

SparkStatus SparkIoSendAllBefore(int32_t fd, const void *data, size_t bytes, uint64_t deadline_ns)
{
    return spark_io_sock_before(fd, (void *)(uintptr_t)data, bytes, deadline_ns, true);
}
