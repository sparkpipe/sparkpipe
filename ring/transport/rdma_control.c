#include "sparkpipe/spark_hidden_transport_rdma_control.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_hidden_transport.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

uint64_t SparkHiddenTransportRdmaControlMonotonicNs(void)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return UINT64_MAX;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

uint64_t SparkHiddenTransportRdmaControlDeadlineNs(uint32_t timeout_milli)
{
    uint64_t now;
    uint64_t interval;
    if (timeout_milli == 0u) {
        return 0u;
    }
    now = SparkHiddenTransportRdmaControlMonotonicNs();
    interval = (uint64_t)timeout_milli * UINT64_C(1000000);
    if (now == UINT64_MAX || now > UINT64_MAX - interval) {
        return 0u;
    }
    return now + interval;
}

SparkStatus SparkHiddenTransportRdmaControlSetNonblocking(int32_t fd)
{
    int32_t flags;
    if (fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    flags = (int32_t)fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus rdma_control_wait_once(int32_t fd, int16_t events, uint64_t deadline_ns)
{
    struct pollfd descriptor;
    uint64_t now = SparkHiddenTransportRdmaControlMonotonicNs();
    uint64_t remaining_ms;
    int32_t timeout;
    int32_t result;
    if (now == UINT64_MAX) {
        SPARK_FAIL(SPARK_STATUS_IO_ERROR);
    }
    if (deadline_ns == 0u || now >= deadline_ns) {
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    remaining_ms = (deadline_ns - now + UINT64_C(999999)) / UINT64_C(1000000);
    timeout = remaining_ms > (uint64_t)INT32_MAX ? INT32_MAX : (int32_t)remaining_ms;
    memset(&descriptor, 0, sizeof(descriptor));
    descriptor.fd = fd;
    descriptor.events = events;
    result = (int32_t)poll(&descriptor, 1, timeout);
    if (result > 0) {
        return (descriptor.revents & events) != 0
            ? SPARK_STATUS_OK : SPARK_STATUS_IO_ERROR;
    }
    if (result == 0) {
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    return errno == EINTR ? SPARK_STATUS_NOT_FOUND : SPARK_STATUS_IO_ERROR;
}

static SparkStatus rdma_control_wait(int32_t fd, int16_t events, uint64_t deadline_ns)
{
    for (;;) {
        SparkStatus status = rdma_control_wait_once(fd, events, deadline_ns);
        if (status != SPARK_STATUS_NOT_FOUND) {
            if (status != SPARK_STATUS_OK) {
                SPARK_RETURN(status);
            }
            return SPARK_STATUS_OK;
        }
    }
}

SparkStatus SparkHiddenTransportRdmaControlReadFullDeadline(
    int32_t fd,
    void *buffer,
    uint64_t bytes,
    uint64_t deadline_ns)
{
    uint8_t *cursor = (uint8_t *)buffer;
    uint64_t done = 0u;
    if (fd < 0 || buffer == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (bytes == 0u || deadline_ns == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (done < bytes) {
        ssize_t result = recv(fd, cursor + done, (size_t)(bytes - done), 0);
        if (result > 0) {
            done += (uint64_t)result;
            continue;
        }
        if (result == 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        {
            SparkStatus status = rdma_control_wait(fd, POLLIN, deadline_ns);
            if (status != SPARK_STATUS_OK) {
                return status;
            }
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHiddenTransportRdmaControlWriteFullDeadline(
    int32_t fd,
    const void *buffer,
    uint64_t bytes,
    uint64_t deadline_ns)
{
    const uint8_t *cursor = (const uint8_t *)buffer;
    uint64_t done = 0u;
    int32_t send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags = MSG_NOSIGNAL;
#endif
    if (fd < 0 || buffer == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (bytes == 0u || deadline_ns == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    while (done < bytes) {
        ssize_t result = send(fd, cursor + done, (size_t)(bytes - done), send_flags);
        if (result > 0) {
            done += (uint64_t)result;
            continue;
        }
        if (result == 0) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            SPARK_FAIL(SPARK_STATUS_IO_ERROR);
        }
        {
            SparkStatus status = rdma_control_wait(fd, POLLOUT, deadline_ns);
            if (status != SPARK_STATUS_OK) {
                return status;
            }
        }
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHiddenTransportRdmaControlFenceSession(int32_t fd)
{
    if (fd < 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (shutdown(fd, SHUT_RDWR) == 0 || errno == ENOTCONN) {
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_IO_ERROR);
}

static uint32_t rdma_v4_header_ok(const SparkHiddenTransportRdmaV4Identity *id)
{
    if (id->magic != SPARK_HIDDEN_TRANSPORT_RDMA_CONTROL_MAGIC ||
        id->protocol_version != SPARK_HIDDEN_TRANSPORT_RDMA_CONTROL_VERSION ||
        id->transport_abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION) {
        return 0u;
    }
    if (id->descriptor_bytes != sizeof(*id) || id->reserved != 0u) {
        return 0u;
    }
    return (id->sender_role <= 1u && id->peer_sender_role <= 1u) ? 1u : 0u;
}

static uint32_t rdma_v4_roles_match(
    const SparkHiddenTransportRdmaV4Identity *local,
    const SparkHiddenTransportRdmaV4Identity *peer)
{
    if (peer->sender_role != local->peer_sender_role ||
        peer->peer_sender_role != local->sender_role) {
        return 0u;
    }
    if (peer->local_rank != local->peer_rank || peer->peer_rank != local->local_rank) {
        return 0u;
    }
    if (peer->source_rank != local->source_rank || peer->sink_rank != local->sink_rank) {
        return 0u;
    }
    return peer->control_port == local->control_port ? 1u : 0u;
}

static uint32_t rdma_v4_geometry_match(
    const SparkHiddenTransportRdmaV4Identity *local,
    const SparkHiddenTransportRdmaV4Identity *peer)
{
    if (peer->hidden_dimension != local->hidden_dimension ||
        peer->bytes_per_sequence != local->bytes_per_sequence ||
        peer->max_active_sequence_count != local->max_active_sequence_count) {
        return 0u;
    }
    if (peer->persistent_credit_count != local->persistent_credit_count ||
        peer->lane_count != local->lane_count ||
        peer->doorbell_max_bytes != local->doorbell_max_bytes) {
        return 0u;
    }
    if (peer->memory_mode != local->memory_mode ||
        peer->capability_flags != local->capability_flags) {
        return 0u;
    }
    return (peer->max_packet_bytes == local->max_packet_bytes &&
        peer->route_identifier == local->route_identifier) ? 1u : 0u;
}

SparkStatus SparkHiddenTransportRdmaV4ValidatePeerIdentity(
    const SparkHiddenTransportRdmaV4Identity *local,
    const SparkHiddenTransportRdmaV4Identity *peer)
{
    if (local == 0 || peer == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (rdma_v4_header_ok(local) == 0u || rdma_v4_header_ok(peer) == 0u) {
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    if (rdma_v4_roles_match(local, peer) == 0u ||
        rdma_v4_geometry_match(local, peer) == 0u) {
        SPARK_FAIL(SPARK_STATUS_VALIDATION_FAILED);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHiddenTransportRdmaV4ExchangeCompatibilityHello(
    int32_t fd,
    uint64_t deadline_ns,
    const SparkHiddenTransportRdmaV4Identity *local_identity,
    SparkHiddenTransportRdmaV4Identity *peer_identity_out)
{
    SparkHiddenTransportRdmaV4Identity peer_identity;
    SparkStatus status;
    if (local_identity == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkHiddenTransportRdmaControlSetNonblocking(fd);
    if (status == SPARK_STATUS_OK) {
        status = SparkHiddenTransportRdmaControlWriteFullDeadline(
            fd, local_identity, sizeof(*local_identity), deadline_ns);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkHiddenTransportRdmaControlReadFullDeadline(
            fd, &peer_identity, sizeof(peer_identity), deadline_ns);
    }
    if (status == SPARK_STATUS_OK) {
        status = SparkHiddenTransportRdmaV4ValidatePeerIdentity(local_identity, &peer_identity);
    }
    if (status == SPARK_STATUS_OK && peer_identity_out != 0) {
        *peer_identity_out = peer_identity;
    }
    return status;
}
