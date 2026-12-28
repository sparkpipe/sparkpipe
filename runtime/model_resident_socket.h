#pragma once

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <sys/socket.h>

#include "sparkpipe/spark_status.h"

static inline SparkStatus SparkModelResidentConfigureSocket(int32_t fd)
{
#if defined(__APPLE__)
    int32_t enabled = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled)) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
#else
    (void)fd;
#endif
    return SPARK_STATUS_OK;
}

static inline void SparkResidentArmQuickAck(int32_t fd)
{
#if defined(TCP_QUICKACK)
    int32_t enabled = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &enabled, sizeof(enabled));
#else
    (void)fd;
#endif
}

#define SparkModelResidentArmQuickAck SparkResidentArmQuickAck

static inline SparkStatus SparkModelResidentConfigureTcp(int32_t fd)
{
    int32_t enabled = 1;
    int32_t idle = 10;
    int32_t interval = 5;
    int32_t count = 3;
#if defined(__APPLE__)
    const int32_t idle_option = TCP_KEEPALIVE;
#else
    const int32_t idle_option = TCP_KEEPIDLE;
#endif
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) != 0 ||
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled)) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    if (setsockopt(fd, IPPROTO_TCP, idle_option, &idle, sizeof(idle)) != 0 ||
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval)) != 0 ||
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &count, sizeof(count)) != 0) {
        return SPARK_STATUS_IO_ERROR;
    }
    SparkResidentArmQuickAck(fd);
    return SPARK_STATUS_OK;
}
