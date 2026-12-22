#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct SparkHiddenSparkHostRdmaState {
    SparkWeightdClient *client;
    void *mesh_buffer;
    uint64_t mesh_buffer_bytes;
    uint32_t peer_mask;
} SparkHiddenSparkHostRdmaState;

static SparkStatus host_rdma_init(
    const SparkHiddenTransportEndpoint *endpoint,
    void **transport_state)
{
    SparkHiddenSparkHostRdmaState *state;
    const char *socket;

    if (endpoint == 0 || transport_state == 0 ||
        endpoint->sink_rank_index >= SPARK_WEIGHTD_MESH_RANKS) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    *transport_state = 0;
    state = (SparkHiddenSparkHostRdmaState *)calloc(1u, sizeof(*state));
    if (state == 0) {
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    }
    socket = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
    if (socket == 0 || socket[0] == '\0') {
        fprintf(stderr,
            "host rdma transport refused: residentd hands it the weightd socket in %s and this process has none\n",
            SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
        free(state);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (SparkWeightdClientConnect(socket, &state->client, 0) != SPARK_STATUS_OK) {
        free(state);
        return SPARK_STATUS_IO_ERROR;
    }
    state->peer_mask = 1u << endpoint->sink_rank_index;
    *transport_state = state;
    return SPARK_STATUS_OK;
}

static void host_rdma_destroy(void *transport_state)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;
    if (state == 0) {
        return;
    }
    SparkWeightdClientClose(state->client);
    free(state);
}

static uint32_t host_rdma_packet_valid(
    const SparkHiddenSparkHostRdmaState *state,
    const SparkHiddenTransportPacket *packet)
{
    if (state == 0 || packet == 0 || state->mesh_buffer == 0) {
        return 0u;
    }
    if (packet->hidden_bf16 == 0 || packet->active_sequence_count == 0u ||
        packet->bytes_per_sequence == 0u) {
        return 0u;
    }
    if (packet->hidden_dimension != 0u &&
        (uint64_t)packet->hidden_dimension * SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT !=
            (uint64_t)packet->bytes_per_sequence) {
        return 0u;
    }
    return ((uint64_t)packet->active_sequence_count <=
        UINT64_MAX / (uint64_t)packet->bytes_per_sequence) ? 1u : 0u;
}

static SparkStatus host_rdma_send(
    void *transport_state,
    const SparkHiddenTransportPacket *packet)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;
    uint64_t bytes;
    if (host_rdma_packet_valid(state, packet) == 0u) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    bytes = (uint64_t)packet->active_sequence_count * (uint64_t)packet->bytes_per_sequence;
    if (bytes == 0u || bytes > state->mesh_buffer_bytes || bytes > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memcpy(state->mesh_buffer, packet->hidden_bf16, (size_t)bytes);
    return SparkWeightdClientMeshBroadcast(
        state->client, state->peer_mask, 0, 0, (uint32_t)bytes, 0u, 0u, UINT64_C(5000000000));
}

static SparkStatus host_rdma_send_fixed(
    void *transport_state,
    const void *local_buffer,
    uint64_t bytes,
    uint64_t remote_offset,
    uint32_t sequence)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;
    (void)sequence;
    if (state == 0 || local_buffer == 0 || state->mesh_buffer == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    if (bytes == 0u || bytes > state->mesh_buffer_bytes || bytes > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memcpy(state->mesh_buffer, local_buffer, (size_t)bytes);
    return SparkWeightdClientMeshBroadcast(
        state->client, state->peer_mask, 0, remote_offset,
        (uint32_t)bytes, 0u, 0u, UINT64_C(5000000000));
}

static SparkStatus host_rdma_poll(
    void *transport_state,
    SparkHiddenTransportCompletion *completion)
{
    if (transport_state == 0 || completion == 0) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    memset(completion, 0, sizeof(*completion));
    completion->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    completion->descriptor_bytes = sizeof(*completion);
    completion->status = SPARK_STATUS_BUSY;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_poll_fds(
    void *transport_state,
    SparkHiddenTransportPollDescriptor *descriptors,
    uint32_t descriptor_capacity,
    uint32_t *descriptor_count)
{
    (void)transport_state;
    (void)descriptors;
    (void)descriptor_capacity;
    if (descriptor_count != 0) {
        *descriptor_count = 0u;
    }
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_post_recv(
    void *transport_state,
    SparkHiddenTransportPacket *packet)
{
    (void)transport_state;
    (void)packet;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_cancel(
    void *transport_state,
    const SparkHiddenTransportPacket *packet)
{
    return (transport_state == 0 || packet == 0)
        ? SPARK_STATUS_INVALID_ARGUMENT : SPARK_STATUS_OK;
}

static SparkStatus host_rdma_set_local(void *transport_state, void *buffer, uint64_t bytes)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;
    if (state == 0 || (buffer == 0 && bytes != 0u) || bytes > UINT32_MAX) {
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    state->mesh_buffer = buffer;
    state->mesh_buffer_bytes = bytes;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_set_remote(
    void *transport_state,
    uint64_t remote_addr,
    uint64_t remote_bytes,
    uint32_t rkey)
{
    (void)transport_state;
    (void)remote_addr;
    (void)remote_bytes;
    (void)rkey;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_reg_persist(
    void *transport_state,
    uint32_t credit_index,
    SparkHiddenTransportPacket *packet_template)
{
    (void)transport_state;
    (void)credit_index;
    (void)packet_template;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_credit_ready(void *transport_state, uint32_t credit_index)
{
    (void)transport_state;
    (void)credit_index;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_act_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation,
    SparkHiddenTransportPacket *packet)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    (void)packet;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_cancel_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_rel_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation,
    SparkDeviceQueue *consumer_cuda_stream)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    (void)consumer_cuda_stream;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_send_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation,
    const SparkHiddenTransportPacket *packet)
{
    (void)credit_index;
    (void)generation;
    return host_rdma_send(transport_state, packet);
}

static SparkStatus host_rdma_res_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation,
    const SparkHiddenTransportPacket *packet)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    (void)packet;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_cancel_psend(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_post_recv_batch(
    void *transport_state,
    SparkHiddenTransportPacket *packets,
    uint32_t packet_count)
{
    uint32_t index;
    for (index = 0u; index < packet_count; ++index) {
        SparkStatus status = host_rdma_post_recv(transport_state, &packets[index]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus host_rdma_send_batch(
    void *transport_state,
    const SparkHiddenTransportPacket *packets,
    uint32_t packet_count)
{
    uint32_t index;
    for (index = 0u; index < packet_count; ++index) {
        SparkStatus status = host_rdma_send(transport_state, &packets[index]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkHiddenTransportInterface spark_hidden_spark_host_rdma_interface;

const SparkHiddenTransportInterface *SparkHiddenTransportGetInterface(void)
{
    SparkHiddenTransportInterface *iface = &spark_hidden_spark_host_rdma_interface;
    memset(iface, 0, sizeof(*iface));
    iface->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    iface->descriptor_bytes = sizeof(SparkHiddenTransportInterface);
    iface->capability_flags = SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS |
        SPARK_HIDDEN_TRANSPORT_CAP_POLL_DESCRIPTORS |
        SPARK_HIDDEN_TRANSPORT_CAP_PERSISTENT_RECEIVE_CREDITS;
    iface->initialize = host_rdma_init;
    iface->destroy = host_rdma_destroy;
    iface->send = host_rdma_send;
    iface->send_fixed = host_rdma_send_fixed;
    iface->poll = host_rdma_poll;
    iface->get_poll_descriptors = host_rdma_poll_fds;
    iface->post_receive = host_rdma_post_recv;
    iface->cancel = host_rdma_cancel;
    iface->post_receive_batch = host_rdma_post_recv_batch;
    iface->send_batch = host_rdma_send_batch;
    iface->set_fixed_local = host_rdma_set_local;
    iface->set_fixed_remote = host_rdma_set_remote;
    iface->register_persistent_receive = host_rdma_reg_persist;
    iface->persistent_remote_credit_ready = host_rdma_credit_ready;
    iface->activate_persistent_receive = host_rdma_act_persist;
    iface->cancel_persistent_receive = host_rdma_cancel_persist;
    iface->release_persistent_receive = host_rdma_rel_persist;
    iface->send_persistent = host_rdma_send_persist;
    iface->reserve_persistent_send = host_rdma_res_persist;
    iface->cancel_persistent_send = host_rdma_cancel_psend;
    return iface;
}
