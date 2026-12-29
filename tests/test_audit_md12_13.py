#!/usr/bin/env python3
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AuditMd12Md13Tests(unittest.TestCase):
    def test_md12_direct_validate_spans_int64_alignment_bound(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp-md12-") as tmpd:
            tmp = Path(tmpd)
            data_file = tmp / "weights.bin"
            data_file.write_bytes(b"A" * 8192)
            harness = tmp / "md12_harness.c"
            binary = tmp / "md12_harness"
            harness.write_text(
                r"""
#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include "sparkpipe/spark_weightd_direct.h"

static SparkStatus test_sink(
    void *ctx, uint32_t span_idx, uint64_t span_off, const uint8_t *data, uint64_t bytes)
{
    uint64_t *acc = (uint64_t *)ctx;
    (void)span_idx;
    (void)span_off;
    assert(data != 0);
    *acc += bytes;
    return SPARK_STATUS_OK;
}

int main(int argc, char **argv)
{
    SparkWeightdDirect *direct = 0;
    const uint64_t max_end = (uint64_t)INT64_MAX - SPARK_WEIGHTD_DIRECT_ALIGNMENT;
    int fd;
    uint64_t total = 0u;
    assert(argc == 2);
    fd = open(argv[1], O_RDONLY);
    assert(fd >= 0);
    assert(SparkWeightdDirectCreate(65536u, 1u, &direct) == SPARK_STATUS_OK);

    {
        SparkWeightdDirectSpan bad_wrap = { UINT64_MAX - 8192u, 4096u };
        SparkWeightdDirectRequest req = { fd, 1u, &bad_wrap, 1u, test_sink, &total, 0 };
        assert(SparkWeightdDirectRunReq(direct, &req) == SPARK_STATUS_INVALID_ARGUMENT);
    }
    {
        SparkWeightdDirectSpan bad_edge = { max_end, 1u };
        SparkWeightdDirectRequest req = { fd, 1u, &bad_edge, 1u, test_sink, &total, 0 };
        assert(SparkWeightdDirectRunReq(direct, &req) == SPARK_STATUS_INVALID_ARGUMENT);
    }
    {
        SparkWeightdDirectSpan bad_len = { 0u, max_end + 1u };
        SparkWeightdDirectRequest req = { fd, 1u, &bad_len, 1u, test_sink, &total, 0 };
        assert(SparkWeightdDirectRunReq(direct, &req) == SPARK_STATUS_INVALID_ARGUMENT);
    }
    {
        SparkWeightdDirectSpan ok_span = { 0u, 4096u };
        SparkWeightdDirectRequest req = { fd, 0u, &ok_span, 1u, test_sink, &total, 0 };
        assert(SparkWeightdDirectRunReq(direct, &req) == SPARK_STATUS_OK);
        assert(total == 4096u);
    }

    SparkWeightdDirectDestroy(direct);
    close(fd);
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    "-pthread",
                    "-Iinclude",
                    str(harness),
                    "runtime/spark_weightd_direct.c",
                    "-o",
                    str(binary),
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run([str(binary), str(data_file)], cwd=ROOT, check=True)

    def test_md13_weightd_spawn_eagain_and_einprogress_poll_retry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp-md13-") as tmpd:
            tmp = Path(tmpd)
            packs = tmp / "rt" / "packs"
            packs.mkdir(parents=True)
            digest = "a" * 64
            (packs / "rank0.spstage.sha256").write_text(digest + "\n", encoding="utf-8")
            harness = tmp / "md13_harness.c"
            binary = tmp / "md13_harness"
            harness.write_text(
                r"""
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

static int g_mode = 0;
static int g_connect_calls = 0;
static int g_poll_calls = 0;
static nfds_t g_last_nfds = 99u;

static int TestConnect(int fd, const struct sockaddr *addr, socklen_t len)
{
    (void)fd;
    (void)addr;
    (void)len;
    g_connect_calls++;
    if (g_mode == 0) {
        if (g_connect_calls <= 3) {
            errno = EAGAIN;
            return -1;
        }
        return 0;
    }
    if (g_mode == 1) {
        if (g_connect_calls == 1) {
            errno = EINPROGRESS;
            return -1;
        }
        errno = EISCONN;
        return -1;
    }
    errno = ECONNREFUSED;
    return -1;
}

static int TestPoll(struct pollfd *fds, nfds_t nfds, int timeout)
{
    (void)fds;
    assert(timeout == 10);
    g_poll_calls++;
    g_last_nfds = nfds;
    return 0;
}

#define connect TestConnect
#define poll TestPoll
#include "node/weightd_spawn.c"
#undef connect
#undef poll

int main(int argc, char **argv)
{
    assert(argc == 2);
    g_mode = 0;
    g_connect_calls = 0;
    g_poll_calls = 0;
    assert(SparkModelResidentdPrepareWeightd(argv[1], "/tmp/mock_wd.sock") == 0);
    assert(g_connect_calls == 4);
    assert(g_poll_calls == 3);
    assert(g_last_nfds == 1u);
    assert(strcmp(getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET), "/tmp/mock_wd.sock") == 0);

    g_mode = 1;
    g_connect_calls = 0;
    g_poll_calls = 0;
    assert(SparkModelResidentdPrepareWeightd(argv[1], "/tmp/mock_wd2.sock") == 0);
    assert(g_connect_calls == 2);
    assert(g_poll_calls == 1);
    assert(g_last_nfds == 1u);

    g_mode = 2;
    g_connect_calls = 0;
    g_poll_calls = 0;
    assert(SparkModelResidentdPrepareWeightd(argv[1], "/tmp/mock_wd3.sock") == -16);
    assert(g_connect_calls == 1);
    assert(g_poll_calls == 0);
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    "-I.",
                    "-Iinclude",
                    "-Inode",
                    str(harness),
                    "-o",
                    str(binary),
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run([str(binary), str(tmp / "rt")], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
