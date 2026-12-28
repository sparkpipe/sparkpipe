#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_status.h"
#include "sparkpipe/spark_weightd.h"
#include "sparkpipe/spark_weightd_attach.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOST_RDMA_STATE_SLOTS 64u

typedef struct SparkHiddenSparkHostRdmaState {
    _Atomic uint32_t in_use;
    uint32_t peer_mask;
    SparkWeightdClient *client;
    void *mesh_buffer;
    uint64_t mesh_buffer_bytes;
} SparkHiddenSparkHostRdmaState;

static SparkHiddenSparkHostRdmaState g_host_rdma_slots[HOST_RDMA_STATE_SLOTS];

static SparkHiddenSparkHostRdmaState *host_rdma_acquire_slot(void)
{
    for (uint32_t i = 0u; i < HOST_RDMA_STATE_SLOTS; ++i) {
        uint32_t expected = 0u;
        if (atomic_compare_exchange_strong_explicit(
                &g_host_rdma_slots[i].in_use,
                &expected,
                1u,
                memory_order_acq_rel,
                memory_order_relaxed)) {
            g_host_rdma_slots[i].peer_mask = 0u;
            g_host_rdma_slots[i].client = 0;
            g_host_rdma_slots[i].mesh_buffer = 0;
            g_host_rdma_slots[i].mesh_buffer_bytes = 0u;
            return &g_host_rdma_slots[i];
        }
    }
    return 0;
}

static void host_rdma_release_slot(SparkHiddenSparkHostRdmaState *state)
{
    if (state == 0)
        return;
    if (state->client != 0)
        SparkWeightdClientClose(state->client);
    state->client = 0;
    state->mesh_buffer = 0;
    state->mesh_buffer_bytes = 0u;
    state->peer_mask = 0u;
    atomic_store_explicit(&state->in_use, 0u, memory_order_release);
}

static SparkStatus host_rdma_init(
    const SparkHiddenTransportEndpoint *endpoint,
    void **transport_state)
{
    SparkHiddenSparkHostRdmaState *state;
    const char *socket_path;
    uint64_t mask64;

    if (endpoint == 0 || transport_state == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    *transport_state = 0;
    if (endpoint->sink_rank_index >= SPARK_WEIGHTD_MESH_RANKS || endpoint->sink_rank_index >= 32u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    socket_path = getenv(SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
    if (socket_path == 0 || socket_path[0] == '\0') {
        fprintf(stderr,
            "host rdma transport refused: residentd hands it the weightd socket in %s and this process has none\n",
            SPARK_WEIGHTD_ATTACH_ENV_SOCKET);
        return SPARK_STATUS_INVALID_ARGUMENT;
    }
    state = host_rdma_acquire_slot();
    if (state == 0)
        return SPARK_STATUS_CAPACITY_EXCEEDED;
    if (SparkWeightdClientConnect(socket_path, &state->client, 0) != SPARK_STATUS_OK) {
        host_rdma_release_slot(state);
        return SPARK_STATUS_IO_ERROR;
    }
    mask64 = UINT64_C(1) << endpoint->sink_rank_index;
    state->peer_mask = (uint32_t)mask64;
    *transport_state = state;
    return SPARK_STATUS_OK;
}

static void host_rdma_destroy(void *transport_state)
{
    host_rdma_release_slot((SparkHiddenSparkHostRdmaState *)transport_state);
}

static uint32_t host_rdma_packet_valid(
    const SparkHiddenSparkHostRdmaState *state,
    const SparkHiddenTransportPacket *packet)
{
    if (state == 0 || packet == 0 || state->mesh_buffer == 0)
        return 0u;
    if (packet->hidden_bf16 == 0 || packet->active_sequence_count == 0u || packet->bytes_per_sequence == 0u)
        return 0u;
    if (packet->hidden_dimension != 0u &&
        (uint64_t)packet->hidden_dimension * SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT !=
            (uint64_t)packet->bytes_per_sequence)
        return 0u;
    return (uint64_t)packet->active_sequence_count <= UINT64_MAX / (uint64_t)packet->bytes_per_sequence ? 1u : 0u;
}

static SparkStatus host_rdma_send(
    void *transport_state,
    const SparkHiddenTransportPacket *packet)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;
    uint64_t bytes;

    if (host_rdma_packet_valid(state, packet) == 0u)
        return SPARK_STATUS_INVALID_ARGUMENT;
    bytes = (uint64_t)packet->active_sequence_count * (uint64_t)packet->bytes_per_sequence;
    if (bytes == 0u || bytes > state->mesh_buffer_bytes || bytes > UINT32_MAX)
        return SPARK_STATUS_INVALID_ARGUMENT;
    memcpy(state->mesh_buffer, packet->hidden_bf16, (size_t)bytes);
    return SparkWeightdClientMeshBroadcast(
        state->client, state->peer_mask, 0u, 0u, (uint32_t)bytes, 0u, 0u, UINT64_C(5000000000));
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
    if (state == 0 || local_buffer == 0 || state->mesh_buffer == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    if (bytes == 0u || bytes > state->mesh_buffer_bytes || bytes > UINT32_MAX)
        return SPARK_STATUS_INVALID_ARGUMENT;
    memcpy(state->mesh_buffer, local_buffer, (size_t)bytes);
    return SparkWeightdClientMeshBroadcast(
        state->client, state->peer_mask, 0u, remote_offset, (uint32_t)bytes, 0u, 0u, UINT64_C(5000000000));
}

static SparkStatus host_rdma_poll(
    void *transport_state,
    SparkHiddenTransportCompletion *completion)
{
    if (transport_state == 0 || completion == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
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
    if (descriptor_count != 0)
        *descriptor_count = 0u;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_post_recv(
    void *transport_state,
    SparkHiddenTransportPacket *packet)
{
    if (transport_state == 0 || packet == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_cancel(
    void *transport_state,
    const SparkHiddenTransportPacket *packet)
{
    if (transport_state == 0 || packet == 0)
        return SPARK_STATUS_INVALID_ARGUMENT;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_set_local(void *transport_state, void *buffer, uint64_t bytes)
{
    SparkHiddenSparkHostRdmaState *state = (SparkHiddenSparkHostRdmaState *)transport_state;

    if (state == 0 || (buffer == 0 && bytes != 0u) || bytes > UINT32_MAX)
        return SPARK_STATUS_INVALID_ARGUMENT;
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
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_reg_persist(
    void *transport_state,
    uint32_t credit_index,
    SparkHiddenTransportPacket *packet_template)
{
    (void)transport_state;
    (void)credit_index;
    (void)packet_template;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_credit_ready(void *transport_state, uint32_t credit_index)
{
    (void)transport_state;
    (void)credit_index;
    return SPARK_STATUS_UNSUPPORTED;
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
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_cancel_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    return SPARK_STATUS_UNSUPPORTED;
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
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_send_persist(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation,
    const SparkHiddenTransportPacket *packet)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    (void)packet;
    return SPARK_STATUS_UNSUPPORTED;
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
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_cancel_psend(
    void *transport_state,
    uint32_t credit_index,
    uint64_t generation)
{
    (void)transport_state;
    (void)credit_index;
    (void)generation;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_recv_batch(
    void *transport_state,
    SparkHiddenTransportPacket *packets,
    uint32_t packet_count)
{
    if (transport_state == 0 || (packets == 0 && packet_count != 0u))
        return SPARK_STATUS_INVALID_ARGUMENT;
    return SPARK_STATUS_UNSUPPORTED;
}

static SparkStatus host_rdma_send_batch(
    void *transport_state,
    const SparkHiddenTransportPacket *packets,
    uint32_t packet_count)
{
    if (transport_state == 0 || (packets == 0 && packet_count != 0u))
        return SPARK_STATUS_INVALID_ARGUMENT;
    for (uint32_t index = 0u; index < packet_count; ++index) {
        SparkStatus status = host_rdma_send(transport_state, &packets[index]);
        if (status != SPARK_STATUS_OK)
            return status;
    }
    return SPARK_STATUS_OK;
}

static const SparkHiddenTransportInterface g_spark_host_rdma_iface = {
    .abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION,
    .descriptor_bytes = sizeof(SparkHiddenTransportInterface),
    .capability_flags = SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS,
    .reserved = 0u,
    .initialize = host_rdma_init,
    .destroy = host_rdma_destroy,
    .post_receive = host_rdma_post_recv,
    .send = host_rdma_send,
    .poll = host_rdma_poll,
    .post_receive_batch = host_rdma_recv_batch,
    .send_batch = host_rdma_send_batch,
    .get_poll_descriptors = host_rdma_poll_fds,
    .register_persistent_receive = host_rdma_reg_persist,
    .persistent_remote_credit_ready = host_rdma_credit_ready,
    .reserve_persistent_send = host_rdma_res_persist,
    .cancel_persistent_send = host_rdma_cancel_psend,
    .activate_persistent_receive = host_rdma_act_persist,
    .cancel_persistent_receive = host_rdma_cancel_persist,
    .send_persistent = host_rdma_send_persist,
    .release_persistent_receive = host_rdma_rel_persist,
    .send_fixed = host_rdma_send_fixed,
    .set_fixed_remote = host_rdma_set_remote,
    .set_fixed_local = host_rdma_set_local,
    .cancel = host_rdma_cancel,
};

const SparkHiddenTransportInterface *SparkHiddenTransportGetInterface(void)
{
    return &g_spark_host_rdma_iface;
}
