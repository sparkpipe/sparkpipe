#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "sparkpipe/spark_clock.h"
#include "sparkpipe/spark_io.h"

static void test_rt12_file_and_pread_bounds(void)
{
	char tmpl[] = "/tmp/spark_io_rt12_XXXXXX";
	int fd = mkstemp(tmpl);
	int pfd[2] = {-1, -1};
	uint8_t payload[8192];
	uint8_t verify[8192];

	assert(fd >= 0);
	(void)unlink(tmpl);
	for (size_t i = 0u; i < sizeof(payload); ++i) {
		payload[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
	}
	memset(verify, 0, sizeof(verify));

	assert(SparkIoPreadAll(-1, verify, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(-1, payload, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoReadAll(-1, verify, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoWriteAll(-1, payload, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPreadAll(fd, NULL, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, NULL, 16u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoReadAll(fd, NULL, 16u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoWriteAll(fd, NULL, 16u) == SPARK_STATUS_INVALID_ARGUMENT);

	assert(SparkIoReadAll(fd, NULL, 0u) == SPARK_STATUS_OK);
	assert(SparkIoWriteAll(fd, NULL, 0u) == SPARK_STATUS_OK);
	assert(SparkIoPreadAll(fd, NULL, 0u, 0u) == SPARK_STATUS_OK);
	assert(SparkIoPwriteAll(fd, NULL, 0u, 0u) == SPARK_STATUS_OK);

	assert(SparkIoPreadAll(fd, verify, 1u, (uint64_t)INT64_MAX + 1u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPreadAll(fd, verify, 16u, (uint64_t)INT64_MAX - 8u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, payload, 1u, (uint64_t)INT64_MAX + 1u) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoPwriteAll(fd, payload, 16u, (uint64_t)INT64_MAX - 8u) == SPARK_STATUS_INVALID_ARGUMENT);

	assert(SparkIoPwriteAll(fd, payload, sizeof(payload), 4096u) == SPARK_STATUS_OK);
	assert(SparkIoPreadAll(fd, verify, sizeof(verify), 4096u) == SPARK_STATUS_OK);
	assert(memcmp(payload, verify, sizeof(payload)) == 0);
	assert(SparkIoPreadAll(fd, verify, sizeof(verify), 8192u) == SPARK_STATUS_IO_ERROR);
	(void)close(fd);

	assert(pipe(pfd) == 0);
	memset(verify, 0, sizeof(verify));
	assert(SparkIoWriteAll(pfd[1], payload, 2048u) == SPARK_STATUS_OK);
	(void)close(pfd[1]);
	assert(SparkIoReadAll(pfd[0], verify, 2048u) == SPARK_STATUS_OK);
	assert(memcmp(payload, verify, 2048u) == 0);
	assert(SparkIoReadAll(pfd[0], verify, 1u) == SPARK_STATUS_IO_ERROR);
	(void)close(pfd[0]);
}

static void test_rt12_socket_deadline_bounds(void)
{
	int sfd[2] = {-1, -1};
	uint8_t tx[512];
	uint8_t rx[512];
	uint64_t now;

	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sfd) == 0);
	for (size_t i = 0u; i < sizeof(tx); ++i) {
		tx[i] = (uint8_t)((i * 53u + 9u) & 0xffu);
	}
	memset(rx, 0, sizeof(rx));
	now = SparkMonotonicNs();
	assert(now > 0u);

	assert(SparkIoRecvAllBefore(-1, rx, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoSendAllBefore(-1, tx, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoRecvAllBefore(sfd[0], NULL, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoSendAllBefore(sfd[0], NULL, 16u, now + UINT64_C(500000000)) == SPARK_STATUS_INVALID_ARGUMENT);
	assert(SparkIoRecvAllBefore(sfd[0], NULL, 0u, 0u) == SPARK_STATUS_OK);
	assert(SparkIoSendAllBefore(sfd[0], NULL, 0u, 0u) == SPARK_STATUS_OK);

	assert(SparkIoSendAllBefore(sfd[0], tx, sizeof(tx), now + UINT64_C(2000000000)) == SPARK_STATUS_OK);
	assert(SparkIoRecvAllBefore(sfd[1], rx, sizeof(rx), now + UINT64_C(2000000000)) == SPARK_STATUS_OK);
	assert(memcmp(tx, rx, sizeof(tx)) == 0);
	assert(SparkIoRecvAllBefore(sfd[1], rx, 8u, SparkMonotonicNs()) == SPARK_STATUS_BUSY);

	(void)close(sfd[0]);
	(void)close(sfd[1]);
}

int main(void)
{
	test_rt12_file_and_pread_bounds();
	test_rt12_socket_deadline_bounds();
	printf("PASS test_spark_io_rt12\n");
	return 0;
}
