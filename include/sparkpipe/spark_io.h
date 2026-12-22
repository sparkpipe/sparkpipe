#pragma once

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "sparkpipe/spark_status.h"

#ifdef __cplusplus
extern "C" {
#endif

ssize_t SparkIoSend(int32_t fd, const void *data, size_t bytes);
SparkStatus SparkIoReadAll(int32_t fd, void *data, size_t bytes);
SparkStatus SparkIoWriteAll(int32_t fd, const void *data, size_t bytes);
SparkStatus SparkIoPreadAll(int32_t fd, void *data, size_t bytes, uint64_t offset);
SparkStatus SparkIoPwriteAll(int32_t fd, const void *data, size_t bytes, uint64_t offset);
SparkStatus SparkIoRecvAllBefore(int32_t fd, void *data, size_t bytes, uint64_t deadline_ns);
SparkStatus SparkIoSendAllBefore(int32_t fd, const void *data, size_t bytes, uint64_t deadline_ns);

#ifdef __cplusplus
}
#endif
