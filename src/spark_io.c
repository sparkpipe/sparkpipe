#include "sparkpipe/spark_io.h"

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_error_site.h"

ssize_t SparkIoSend(int32_t fd, const void *data, size_t bytes)
{
#if defined(MSG_NOSIGNAL)
	return(send(fd,data,bytes,MSG_NOSIGNAL));
#else
	return(send(fd,data,bytes,0));
#endif
}

SparkStatus SparkIoReadAll(int32_t fd, void *data, size_t bytes)
{
	size_t done = 0u;
	while ( done < bytes ) {
		const ssize_t got = read(fd, (uint8_t *)data + done, bytes - done);
		if ( got < 0 && errno == EINTR ) continue;
		if ( got <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)got;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkIoWriteAll(int32_t fd, const void *data, size_t bytes)
{
	size_t done = 0u;
	while ( done < bytes ) {
		const ssize_t put = write(fd, (const uint8_t *)data + done, bytes - done);
		if ( put < 0 && errno == EINTR ) continue;
		if ( put <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)put;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkIoPreadAll(int32_t fd, void *data, size_t bytes, uint64_t offset)
{
	size_t done = 0u;
	while ( done < bytes ) {
		const ssize_t got = pread(fd, (uint8_t *)data + done, bytes - done, (off_t)(offset + done));
		if ( got < 0 && errno == EINTR ) continue;
		if ( got <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)got;
	}
	return SPARK_STATUS_OK;
}

SparkStatus SparkIoPwriteAll(int32_t fd, const void *data, size_t bytes, uint64_t offset)
{
	size_t done = 0u;
	if ( fd < 0 || (bytes > 0u && data == NULL) )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	if ( offset > (uint64_t)INT64_MAX || (uint64_t)bytes > (uint64_t)INT64_MAX - offset )
		SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
	while ( done < bytes ) {
		size_t rem = bytes - done;
		size_t chunk = rem > (size_t)(UINT64_C(1) << 30u) ? (size_t)(UINT64_C(1) << 30u) : rem;
		const ssize_t put = pwrite(fd, (const uint8_t *)data + done, chunk, (off_t)(offset + (uint64_t)done));
		if ( put < 0 && errno == EINTR ) continue;
		if ( put <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)put;
	}
	return SPARK_STATUS_OK;
}

static SparkStatus SparkIoWait(int32_t fd, int16_t events, uint64_t deadline_ns)
{
	struct pollfd descriptor;
	for (;;) {
		const uint64_t now = SparkMonotonicNs();
		uint64_t remaining_ms;
		int32_t ready;
		if ( now == 0u ) SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
		if ( now >= deadline_ns ) SPARK_FAIL(SPARK_STATUS_BUSY);
		remaining_ms = (deadline_ns - now) / UINT64_C(1000000) + UINT64_C(1);
		descriptor.fd = fd;
		descriptor.events = events;
		descriptor.revents = 0;
		ready = poll(&descriptor,1u,remaining_ms > (uint64_t)INT_MAX ? INT_MAX : (int32_t)remaining_ms);
		if ( ready < 0 && errno == EINTR ) continue;
		if ( ready == 0 ) SPARK_FAIL(SPARK_STATUS_BUSY);
		if ( ready < 0 || (descriptor.revents & (events | POLLHUP | POLLERR)) == 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		return(SPARK_STATUS_OK);
	}
}

SparkStatus SparkIoRecvAllBefore(int32_t fd, void *data, size_t bytes, uint64_t deadline_ns)
{
	size_t done = 0u;
	while ( done < bytes ) {
		const SparkStatus status = SparkIoWait(fd,POLLIN,deadline_ns);
		ssize_t got;
		if ( status != SPARK_STATUS_OK ) return(status);
		got = recv(fd,(uint8_t *)data + done,bytes - done,0);
		if ( got < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) ) continue;
		if ( got <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)got;
	}
	return(SPARK_STATUS_OK);
}

SparkStatus SparkIoSendAllBefore(int32_t fd, const void *data, size_t bytes, uint64_t deadline_ns)
{
	size_t done = 0u;
	while ( done < bytes ) {
		const ssize_t put = SparkIoSend(fd,(const uint8_t *)data + done,bytes - done);
		if ( put < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) ) {
			const SparkStatus status = errno == EINTR ? SPARK_STATUS_OK : SparkIoWait(fd,POLLOUT,deadline_ns);
			if ( status != SPARK_STATUS_OK ) return(status);
			continue;
		}
		if ( put <= 0 ) SPARK_FAIL(SPARK_STATUS_IO_ERROR);
		done += (size_t)put;
	}
	return(SPARK_STATUS_OK);
}
