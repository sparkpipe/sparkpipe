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

ssize_t SparkIoSend(int32_t fd, const void *data, size_t bytes)
{
#if defined(MSG_NOSIGNAL)
	return send(fd, data, bytes, MSG_NOSIGNAL);
#else
	return send(fd, data, bytes, 0);
#endif
}

static SparkStatus spark_io_xfer(int32_t fd, void *buf, size_t bytes, bool is_write)
{
	if (fd < 0 || (bytes > 0u && buf == NULL)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	size_t done = 0u;
	while (done < bytes) {
		uint8_t *ptr = (uint8_t *)buf + done;
		const size_t rem = bytes - done;
		const size_t chunk = rem > SPARK_IO_MAX_CHUNK ? SPARK_IO_MAX_CHUNK : rem;
		const ssize_t n = is_write ? write(fd, ptr, chunk) : read(fd, ptr, chunk);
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
	return spark_io_xfer(fd, data, bytes, false);
}

SparkStatus SparkIoWriteAll(int32_t fd, const void *data, size_t bytes)
{
	return spark_io_xfer(fd, (void *)(uintptr_t)data, bytes, true);
}

static SparkStatus spark_io_pxfer(int32_t fd, void *buf, size_t bytes, uint64_t offset, bool is_write)
{
	if (fd < 0 || (bytes > 0u && buf == NULL)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	if (offset > (uint64_t)INT64_MAX || (uint64_t)bytes > (uint64_t)INT64_MAX - offset) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	size_t done = 0u;
	while (done < bytes) {
		uint8_t *ptr = (uint8_t *)buf + done;
		const size_t rem = bytes - done;
		const size_t chunk = rem > SPARK_IO_MAX_CHUNK ? SPARK_IO_MAX_CHUNK : rem;
		const off_t off = (off_t)(offset + (uint64_t)done);
		const ssize_t n = is_write ? pwrite(fd, ptr, chunk, off) : pread(fd, ptr, chunk, off);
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

SparkStatus SparkIoPreadAll(int32_t fd, void *data, size_t bytes, uint64_t offset)
{
	return spark_io_pxfer(fd, data, bytes, offset, false);
}

SparkStatus SparkIoPwriteAll(int32_t fd, const void *data, size_t bytes, uint64_t offset)
{
	return spark_io_pxfer(fd, (void *)(uintptr_t)data, bytes, offset, true);
}

static SparkStatus SparkIoWait(int32_t fd, int16_t events, uint64_t deadline_ns)
{
	for (;;) {
		const uint64_t now = SparkMonotonicNs();
		if (now == 0u) {
			SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		}
		if (now >= deadline_ns) {
			SPARK_FAIL(SPARK_STATUS_BUSY);
		}
		const uint64_t rem_ms = (deadline_ns - now) / UINT64_C(1000000) + UINT64_C(1);
		struct pollfd pfd = {
			.fd = fd,
			.events = events,
			.revents = 0,
		};
		const int32_t tms = rem_ms > (uint64_t)INT32_MAX ? INT32_MAX : (int32_t)rem_ms;
		const int32_t rdy = poll(&pfd, 1u, tms);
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

static bool spark_io_retryable(int32_t err)
{
	return err == EINTR || err == EAGAIN || err == EWOULDBLOCK;
}

SparkStatus SparkIoRecvAllBefore(int32_t fd, void *data, size_t bytes, uint64_t deadline_ns)
{
	if (fd < 0 || (bytes > 0u && data == NULL)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	size_t done = 0u;
	while (done < bytes) {
		const SparkStatus st = SparkIoWait(fd, POLLIN, deadline_ns);
		if (st != SPARK_STATUS_OK) {
			return st;
		}
		const ssize_t got = recv(fd, (uint8_t *)data + done, bytes - done, 0);
		if (got < 0 && spark_io_retryable(errno)) {
			continue;
		}
		if (got <= 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		done += (size_t)got;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkIoSendAllBefore(int32_t fd, const void *data, size_t bytes, uint64_t deadline_ns)
{
	if (fd < 0 || (bytes > 0u && data == NULL)) {
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	}
	size_t done = 0u;
	while (done < bytes) {
		const ssize_t put = SparkIoSend(fd, (const uint8_t *)data + done, bytes - done);
		if (put < 0 && spark_io_retryable(errno)) {
			const SparkStatus st = errno == EINTR ? SPARK_STATUS_OK : SparkIoWait(fd, POLLOUT, deadline_ns);
			if (st != SPARK_STATUS_OK) {
				return st;
			}
			continue;
		}
		if (put <= 0) {
			SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		}
		done += (size_t)put;
	}
	return SPARK_STATUS_OK;
}
