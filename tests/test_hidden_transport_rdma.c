#define _POSIX_C_SOURCE 200809L
#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const SparkHiddenTransportInterface *SparkHiddenTransportGetInterface(void);

typedef struct MockBroadcastCall {
    uint32_t calls;
    uint32_t peer_mask;
    uint64_t source_offset;
    uint64_t remote_offset;
    uint32_t length;
} MockBroadcastCall;

static MockBroadcastCall mock_broadcast;
static int32_t mock_client_tag;
static uint32_t mock_connect_calls;
static uint32_t mock_close_calls;

SparkStatus SparkWeightdClientConnect(
    const char *socket_path,
    SparkWeightdClient **client,
    SparkWeightdHelloResult *hello_out)
{
    (void)hello_out;
    if (socket_path == 0 || socket_path[0] == '\0' || client == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    mock_connect_calls++;
    *client = (SparkWeightdClient *)&mock_client_tag;
    return SPARK_STATUS_OK;
}

void SparkWeightdClientClose(SparkWeightdClient *client)
{
    if (client != 0)
        mock_close_calls++;
}

SparkStatus SparkWeightdClientMeshBroadcast(
    SparkWeightdClient *client,
    uint32_t peer_mask,
    uint64_t source_offset,
    uint64_t remote_offset,
    uint32_t length,
    uint64_t seq_value,
    uint64_t seq_remote_offset,
    uint64_t timeout_nanoseconds)
{
    (void)seq_value;
    (void)seq_remote_offset;
    (void)timeout_nanoseconds;
    assert(client == (SparkWeightdClient *)&mock_client_tag);
    mock_broadcast.calls++;
    mock_broadcast.peer_mask = peer_mask;
    mock_broadcast.source_offset = source_offset;
    mock_broadcast.remote_offset = remote_offset;
    mock_broadcast.length = length;
    return SPARK_STATUS_OK;
}

static void TestRankPeerMasks(const SparkHiddenTransportInterface *iface)
{
    uint8_t mesh[64], payload[16];
    uint32_t rank;

    memset(mesh, 0, sizeof(mesh));
    for (rank = 0u; rank < sizeof(payload); rank++)
        payload[rank] = (uint8_t)(0x40u + rank);

    for (rank = 0u; rank < SPARK_WEIGHTD_MESH_RANKS; rank++) {
        SparkHiddenTransportEndpoint endpoint;
        SparkHiddenTransportPacket packet;
        void *state = 0;

        memset(&endpoint, 0, sizeof(endpoint));
        endpoint.sink_rank_index = rank;
        assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_OK);
        assert(state != 0);
        assert(iface->set_fixed_local(state, mesh, sizeof(mesh)) == SPARK_STATUS_OK);

        memset(&packet, 0, sizeof(packet));
        packet.active_sequence_count = 2u;
        packet.hidden_dimension = 4u;
        packet.bytes_per_sequence = 8u;
        packet.hidden_bf16 = payload;
        memset(&mock_broadcast, 0, sizeof(mock_broadcast));
        assert(iface->send(state, &packet) == SPARK_STATUS_OK);
        assert(mock_broadcast.calls == 1u);
        assert(mock_broadcast.peer_mask == (uint32_t)(UINT64_C(1) << rank));
        assert(mock_broadcast.length == 16u);
        assert(mock_broadcast.remote_offset == 0u);
        assert(memcmp(mesh, payload, 16u) == 0);

        memset(&mock_broadcast, 0, sizeof(mock_broadcast));
        assert(iface->send_fixed(state, payload, 12u, 256u, 7u) == SPARK_STATUS_OK);
        assert(mock_broadcast.calls == 1u);
        assert(mock_broadcast.peer_mask == (uint32_t)(UINT64_C(1) << rank));
        assert(mock_broadcast.length == 12u);
        assert(mock_broadcast.remote_offset == 256u);

        if (rank == 15u)
            assert(mock_broadcast.peer_mask == 0x8000u);

        iface->destroy(state);
    }
}

static void TestCapabilitiesAndStubbedHooks(const SparkHiddenTransportInterface *iface)
{
    SparkHiddenTransportEndpoint endpoint;
    SparkHiddenTransportPacket packet;
    SparkHiddenTransportPollDescriptor fds[2];
    uint32_t fd_count = 99u;
    void *state = 0;

    assert(iface->capability_flags == SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS);
    assert((iface->capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_POLL_DESCRIPTORS) == 0u);
    assert((iface->capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_PERSISTENT_RECEIVE_CREDITS) == 0u);

    memset(&endpoint, 0, sizeof(endpoint));
    endpoint.sink_rank_index = 1u;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_OK);
    memset(&packet, 0, sizeof(packet));

    assert(iface->get_poll_descriptors(state, fds, 2u, &fd_count) == SPARK_STATUS_UNSUPPORTED);
    assert(fd_count == 0u);
    assert(iface->post_receive(state, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->post_receive_batch(state, &packet, 1u) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->cancel(state, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->set_fixed_remote(state, 0u, 64u, 1u) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->register_persistent_receive(state, 0u, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->persistent_remote_credit_ready(state, 0u) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->activate_persistent_receive(state, 0u, 1u, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->cancel_persistent_receive(state, 0u, 1u) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->release_persistent_receive(state, 0u, 1u, 0) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->send_persistent(state, 0u, 1u, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->reserve_persistent_send(state, 0u, 1u, &packet) == SPARK_STATUS_UNSUPPORTED);
    assert(iface->cancel_persistent_send(state, 0u, 1u) == SPARK_STATUS_UNSUPPORTED);

    iface->destroy(state);
}

static void TestValidation(const SparkHiddenTransportInterface *iface)
{
    SparkHiddenTransportEndpoint endpoint;
    SparkHiddenTransportPacket packet;
    uint8_t mesh[32], payload[32];
    void *state = 0;

    memset(&endpoint, 0, sizeof(endpoint));
    endpoint.sink_rank_index = SPARK_WEIGHTD_MESH_RANKS;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(state == 0);

    endpoint.sink_rank_index = 32u;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_INVALID_ARGUMENT);
    endpoint.sink_rank_index = 63u;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_INVALID_ARGUMENT);
    endpoint.sink_rank_index = UINT32_MAX;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_INVALID_ARGUMENT);

    endpoint.sink_rank_index = 15u;
    assert(iface->initialize(&endpoint, &state) == SPARK_STATUS_OK);
    assert(iface->set_fixed_local(state, 0, 1u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(iface->set_fixed_local(state, mesh, (uint64_t)UINT32_MAX + 1ull) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(iface->set_fixed_local(state, 0, 0u) == SPARK_STATUS_OK);
    assert(iface->set_fixed_local(state, mesh, sizeof(mesh)) == SPARK_STATUS_OK);

    memset(&packet, 0, sizeof(packet));
    packet.hidden_bf16 = payload;
    packet.active_sequence_count = 1u;
    packet.hidden_dimension = 8u;
    packet.bytes_per_sequence = 32u;
    assert(iface->send(state, &packet) == SPARK_STATUS_INVALID_ARGUMENT);

    packet.hidden_dimension = UINT32_MAX;
    packet.bytes_per_sequence = 8u;
    assert(iface->send(state, &packet) == SPARK_STATUS_INVALID_ARGUMENT);

    packet.hidden_dimension = 16u;
    packet.bytes_per_sequence = 32u;
    packet.active_sequence_count = 2u;
    assert(iface->send(state, &packet) == SPARK_STATUS_INVALID_ARGUMENT);

    assert(iface->send_fixed(state, payload, sizeof(mesh) + 1u, 0u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(iface->send_fixed(state, payload, (uint64_t)UINT32_MAX + 1ull, 0u, 0u) == SPARK_STATUS_INVALID_ARGUMENT);

    iface->destroy(state);
}

int main(void)
{
    const SparkHiddenTransportInterface *iface = SparkHiddenTransportGetInterface();
    assert(iface != 0);
    assert(setenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET, "/tmp/mock-weightd.sock", 1) == 0);
    TestRankPeerMasks(iface);
    TestCapabilitiesAndStubbedHooks(iface);
    TestValidation(iface);
    assert(mock_connect_calls == SPARK_WEIGHTD_MESH_RANKS + 2u);
    assert(mock_close_calls == mock_connect_calls);
    printf("PASS test_hidden_transport_rdma\n");
    return 0;
}
