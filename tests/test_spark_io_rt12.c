#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sparkpipe/spark_ck128.h"
#include "sparkpipe/spark_io.h"
#include "sparkpipe/spark_sha256.h"

static void test_rt12_pread_pwrite_bounds(void)
{
    char tmpl[] = "/tmp/spark_io_rt12_XXXXXX";
    int fd = mkstemp(tmpl);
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
}

static void test_lockfree_spsc_sha256_file(void)
{
    static const size_t k_sizes[] = {0u, 1u, 64u, 32767u, 32768u, 32769u, 65536u, 524288u};
    uint8_t *buf = (uint8_t *)malloc(524288u);
    assert(buf != NULL);
    for (size_t i = 0u; i < 524288u; ++i) {
        buf[i] = (uint8_t)((i * 73u + (i >> 8u)) & 0xffu);
    }

    for (size_t s = 0u; s < sizeof(k_sizes) / sizeof(k_sizes[0]); ++s) {
        char tmpl[] = "/tmp/spark_sha_spsc_XXXXXX";
        int fd = mkstemp(tmpl);
        char expected_hex[SPARK_SHA256_HEX_BYTES];
        char actual_hex[SPARK_SHA256_HEX_BYTES];
        size_t sz = k_sizes[s];

        assert(fd >= 0);
        if (sz > 0u) {
            assert(SparkIoPwriteAll(fd, buf, sz, 0u) == SPARK_STATUS_OK);
        }
        (void)close(fd);

        assert(SparkSha256Bytes(buf, sz, expected_hex) == SPARK_STATUS_OK);
        assert(SparkSha256File(tmpl, actual_hex) == SPARK_STATUS_OK);
        assert(strcmp(expected_hex, actual_hex) == 0);
        assert(SparkSha256ValidHex(actual_hex));
        (void)unlink(tmpl);
    }

    {
        static const uint8_t sample[16] = {
            0x01u, 0x23u, 0x45u, 0x67u, 0x89u, 0xabu, 0xcdu, 0xefu,
            0xfeu, 0xdcu, 0xbau, 0x98u, 0x76u, 0x54u, 0x32u, 0x10u
        };
        char ck_hex[SPARK_CK128_HEX_BYTES];
        SparkCk128ToHex(sample, ck_hex);
        assert(strcmp(ck_hex, "0123456789abcdef" "fedcba9876543210") == 0);
    }

    free(buf);
}

int main(void)
{
    test_rt12_pread_pwrite_bounds();
    test_lockfree_spsc_sha256_file();
    printf("PASS test_spark_io_rt12 + lock-free SPSC SparkSha256File\n");
    return 0;
}
