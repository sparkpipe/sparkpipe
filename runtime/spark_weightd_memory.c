#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_error_site.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/file.h>
#include <unistd.h>

SparkStatus SparkWeightdMemInfoRead(const char *path, uint64_t *total_bytes, uint64_t *available_bytes)
{
    char line[256];
    uint64_t value = 0u;
    uint32_t found = 0u;
    FILE *file = fopen(path, "r");
    if (file == 0)
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    while (found != 3u && fgets(line, sizeof(line), file) != 0) {
        if (sscanf(line, "MemTotal: %" SCNu64 " kB", &value) == 1) {
            *total_bytes = value * 1024u;
            found |= 1u;
        } else if (sscanf(line, "MemAvailable: %" SCNu64 " kB", &value) == 1) {
            *available_bytes = value * 1024u;
            found |= 2u;
        }
    }
    (void)fclose(file);
    if (found != 3u)
        SPARK_FAIL(SPARK_STATUS_PARSE_ERROR);
    return SPARK_STATUS_OK;
}

uint64_t SparkWeightdKvMemoryMargin(uint64_t total_bytes)
{
    return total_bytes / 100u * SPARK_WEIGHTD_KV_EARLYOOM_PERCENT + SPARK_WEIGHTD_KV_RUNTIME_HEADROOM_BYTES;
}

SparkStatus SparkWeightdNodeMemoryAdmit(
    const char *meminfo_path,
    uint64_t bytes,
    const char *what,
    const char *model)
{
    uint64_t total = 0u;
    uint64_t available = 0u;
    uint64_t margin;
    SparkStatus status = SparkWeightdMemInfoRead(meminfo_path, &total, &available);
    if (status != SPARK_STATUS_OK) {
        fprintf(
            stderr,
            "node memory refused: %s for model=%s needs %" PRIu64 " bytes and %s gives no MemTotal and MemAvailable\n",
            what, model, bytes, meminfo_path);
        SPARK_RETURN(status);
    }
    margin = SparkWeightdKvMemoryMargin(total);
    if (available >= margin && bytes <= available - margin)
        return SPARK_STATUS_OK;
    fprintf(
        stderr,
        "node memory refused: %s for model=%s needs %" PRIu64 " bytes beside the %" PRIu64 "-byte margin "
        "and MemAvailable is %" PRIu64 " of %" PRIu64 "; other engines on this node, or one still exiting, "
        "hold the rest\n",
        what, model, bytes, margin, available, total);
    SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
}

SparkStatus SparkWeightdNodeMemoryLock(const char *lock_path, int32_t *lock_fd)
{
    int32_t fd = open(lock_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0 && errno == ENOENT)
        fd = open(lock_path, O_RDONLY | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0 && errno == EACCES)
        fd = open(lock_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "node memory lock %s cannot open: errno=%d\n", lock_path, errno);
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    while (flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) {
            fprintf(stderr, "node memory lock %s cannot lock: errno=%d\n", lock_path, errno);
            (void)close(fd);
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
    }
    *lock_fd = fd;
    return SPARK_STATUS_OK;
}

void SparkWeightdNodeMemoryUnlock(int32_t lock_fd)
{
    (void)flock(lock_fd, LOCK_UN);
    (void)close(lock_fd);
}
