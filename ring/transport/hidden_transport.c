#include "sparkpipe/spark_hidden_transport.h"
#include "sparkpipe/spark_error_site.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>

struct SparkHiddenTransportSession {
    SparkHiddenTransportEndpoint endpoint;
    SparkHiddenTransportInterface transport_interface;
    void *transport_state;
    char transport_module_id[512];
    char route_name[512];
    char source_host[512];
    char sink_host[512];
};

typedef struct HtRingState {
    SparkHiddenTransportEndpoint endpoint;
    SparkHiddenTransportCompletionQueue completion_queue;
    uint64_t send_count;
    uint64_t receive_count;
} HtRingState;

typedef struct HtRdmaSpec {
    uint32_t hidden_dimension;
    uint32_t max_active_sequence_count;
    uint64_t validated_latency_ns;
    const char *route_name;
    const char *transport_module_id;
    uint32_t capability_flags;
} HtRdmaSpec;

enum { HT_SESSION_POOL_CAP = 64u, HT_RING_POOL_CAP = 64u };

static struct SparkHiddenTransportSession g_ht_sessions[HT_SESSION_POOL_CAP];
static atomic_uint g_ht_session_used[HT_SESSION_POOL_CAP];
static HtRingState g_ht_rings[HT_RING_POOL_CAP];
static atomic_uint g_ht_ring_used[HT_RING_POOL_CAP];

static struct SparkHiddenTransportSession *ht_session_acquire(void) {
    for (uint32_t i = 0u; i < HT_SESSION_POOL_CAP; ++i) {
        if (atomic_exchange_explicit(&g_ht_session_used[i], 1u, memory_order_acq_rel) == 0u) {
            memset(&g_ht_sessions[i], 0, sizeof(g_ht_sessions[i]));
            return &g_ht_sessions[i];
        }
    }
    return 0;
}

static void ht_session_release(struct SparkHiddenTransportSession *s) {
    if (!s || s < &g_ht_sessions[0] || s >= &g_ht_sessions[HT_SESSION_POOL_CAP]) {
        return;
    }
    memset(s, 0, sizeof(*s));
    atomic_store_explicit(&g_ht_session_used[(size_t)(s - &g_ht_sessions[0])], 0u, memory_order_release);
}

static HtRingState *ht_ring_acquire(void) {
    for (uint32_t i = 0u; i < HT_RING_POOL_CAP; ++i) {
        if (atomic_exchange_explicit(&g_ht_ring_used[i], 1u, memory_order_acq_rel) == 0u) {
            memset(&g_ht_rings[i], 0, sizeof(g_ht_rings[i]));
            return &g_ht_rings[i];
        }
    }
    return 0;
}

static void ht_ring_release(void *ptr) {
    HtRingState *r = (HtRingState *)ptr;
    if (!r || r < &g_ht_rings[0] || r >= &g_ht_rings[HT_RING_POOL_CAP]) {
        return;
    }
    memset(r, 0, sizeof(*r));
    atomic_store_explicit(&g_ht_ring_used[(size_t)(r - &g_ht_rings[0])], 0u, memory_order_release);
}

static SparkStatus ht_copy_text(char *dst, uint32_t dst_bytes, const char *src, uint32_t required) {
    uint64_t bytes;
    if (dst == 0 || dst_bytes == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (required != 0u && (src == 0 || src[0] == '\0')) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (src == 0) {
        dst[0] = '\0';
        return SPARK_STATUS_OK;
    }
    bytes = (uint64_t)strlen(src) + 1u;
    if (bytes > dst_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    memcpy(dst, src, (size_t)bytes);
    return SPARK_STATUS_OK;
}

static SparkStatus ht_own_ep_text(SparkHiddenTransportSession *session,
    const SparkHiddenTransportEndpoint *ep) {
    SparkStatus status;
    session->endpoint = *ep;
    status = ht_copy_text(session->transport_module_id, sizeof(session->transport_module_id),
        ep->transport_module_id, 1u);
    if (status == SPARK_STATUS_OK) {
        status = ht_copy_text(session->route_name, sizeof(session->route_name), ep->route_name, 1u);
    }
    if (status == SPARK_STATUS_OK) {
        status = ht_copy_text(session->source_host, sizeof(session->source_host), ep->source_host, 0u);
    }
    if (status == SPARK_STATUS_OK) {
        status = ht_copy_text(session->sink_host, sizeof(session->sink_host), ep->sink_host, 0u);
    }
    session->endpoint.transport_module_id = session->transport_module_id;
    session->endpoint.route_name = session->route_name;
    session->endpoint.source_host = ep->source_host != 0 ? session->source_host : 0;
    session->endpoint.sink_host = ep->sink_host != 0 ? session->sink_host : 0;
    return status;
}

static uint32_t ht_needs_batch(const SparkHiddenTransportInterface *iface, uint32_t req_caps) {
    return ((iface->capability_flags | req_caps) &
        SPARK_HIDDEN_TRANSPORT_CAP_BATCHED_SUBMISSION) != 0u;
}

static uint32_t ht_can_batch(const SparkHiddenTransportSession *s) {
    return (s->transport_interface.capability_flags &
        SPARK_HIDDEN_TRANSPORT_CAP_BATCHED_SUBMISSION) != 0u &&
        s->transport_interface.post_receive_batch != 0 &&
        s->transport_interface.send_batch != 0;
}

static uint32_t ht_can_poll_fd(const SparkHiddenTransportSession *s) {
    return s != 0 &&
        (s->transport_interface.capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_POLL_DESCRIPTORS) != 0u &&
        s->transport_interface.get_poll_descriptors != 0;
}

static uint32_t ht_is_sim(uint32_t caps) {
    return (caps & SPARK_HIDDEN_TRANSPORT_CAP_SIMULATION_ONLY) != 0u;
}

static uint32_t ht_has_prod_caps(uint32_t caps) {
    return (caps & SPARK_HIDDEN_TRANSPORT_REQUIRED_PRODUCTION_CAPS) ==
        SPARK_HIDDEN_TRANSPORT_REQUIRED_PRODUCTION_CAPS;
}

static uint32_t ht_has_rdma_caps(uint32_t caps) {
    return (caps & SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS) ==
        SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS;
}

static uint32_t ht_has_sim_caps(uint32_t caps) {
    return (caps & SPARK_HIDDEN_TRANSPORT_REQUIRED_SIMULATION_CAPS) ==
        SPARK_HIDDEN_TRANSPORT_REQUIRED_SIMULATION_CAPS;
}

static void ht_copy_route_cfg(SparkHiddenTransportEndpoint *dst,
    const SparkHiddenTransportEndpoint *src) {
    dst->configuration_flags = src->configuration_flags;
    dst->local_rank_index = src->local_rank_index;
    dst->source_rank_index = src->source_rank_index;
    dst->sink_rank_index = src->sink_rank_index;
    dst->control_port_base = src->control_port_base;
    dst->reserved0 = src->reserved0;
    dst->source_host = src->source_host;
    dst->sink_host = src->sink_host;
    dst->route_identifier = src->route_identifier;
}

static void ht_build_eff_ep(const SparkHiddenTransportEndpoint *ep,
    const SparkHiddenTransportInterface *iface, SparkHiddenTransportEndpoint *eff) {
    if (ep == 0 || eff == 0) {
        return;
    }
    *eff = *ep;
    if (iface != 0 && ht_has_rdma_caps(iface->capability_flags)) {
        SparkHtInitRdmaEndpoint(eff, ep->hidden_dimension,
            ep->max_active_sequence_count, ep->validated_latency_ns, ep->route_name);
        eff->bytes_per_sequence = ep->bytes_per_sequence;
        eff->max_packet_bytes = ep->max_packet_bytes;
        ht_copy_route_cfg(eff, ep);
        eff->capability_flags |= ep->capability_flags &
            SPARK_HIDDEN_TRANSPORT_CAP_PERSISTENT_RECEIVE_CREDITS;
    }
}

static uint32_t ht_str_eq(const char *left, const char *right) {
    if (left == 0 || right == 0) {
        return 0u;
    }
    return strcmp(left, right) == 0;
}

static uint32_t ht_valid_host(const char *host) {
    if (host == 0 || host[0] == '\0') {
        return 0u;
    }
    return strcmp(host, "0.0.0.0") != 0 && strcmp(host, "::") != 0 && strcmp(host, "*") != 0;
}

static SparkStatus ht_check_ep_caps(const SparkHiddenTransportEndpoint *ep) {
    if (ht_is_sim(ep->capability_flags)) {
        if (!ht_has_sim_caps(ep->capability_flags) || ht_has_prod_caps(ep->capability_flags)) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    } else if (!ht_has_prod_caps(ep->capability_flags)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->transport_module_id == 0 || ep->transport_module_id[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->route_name == 0 || ep->route_name[0] == '\0') {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((ep->configuration_flags & ~SPARK_HIDDEN_TRANSPORT_ENDPOINT_KNOWN_FLAGS) != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (((ep->configuration_flags & SPARK_HIDDEN_TRANSPORT_ENDPOINT_FLAG_OPEN_TIMEOUT) != 0u) !=
        (ep->reserved0 != 0u)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_check_implicit_route(const SparkHiddenTransportEndpoint *ep) {
    if (ep->local_rank_index != 0u || ep->source_rank_index != 0u || ep->sink_rank_index != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->control_port_base != 0u || ep->source_host != 0 || ep->sink_host != 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_check_ep_route(const SparkHiddenTransportEndpoint *ep) {
    if ((ep->configuration_flags & SPARK_HIDDEN_TRANSPORT_ENDPOINT_FLAG_EXPLICIT_ROUTE_CONFIGURATION) == 0u) {
        return ht_check_implicit_route(ep);
    }
    if (ep->local_rank_index > (uint32_t)INT32_MAX || ep->source_rank_index > (uint32_t)INT32_MAX ||
        ep->sink_rank_index > (uint32_t)INT32_MAX) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->source_rank_index == ep->sink_rank_index) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->local_rank_index != ep->source_rank_index && ep->local_rank_index != ep->sink_rank_index) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ep->control_port_base == 0u || ep->control_port_base > UINT16_MAX - ep->sink_rank_index) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ht_valid_host(ep->source_host) == 0u || ht_valid_host(ep->sink_host) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHiddenTransportValidateEndpoint(const SparkHiddenTransportEndpoint *endpoint) {
    uint64_t bytes_per_seq;
    uint64_t max_payload;
    SparkStatus status;
    if (endpoint == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (endpoint->abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION ||
        endpoint->descriptor_bytes != SPARK_HIDDEN_TRANSPORT_ENDPOINT_BYTES) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    status = ht_check_ep_caps(endpoint);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (endpoint->hidden_dimension == 0u || endpoint->bytes_per_sequence == 0u ||
        endpoint->max_active_sequence_count == 0u || endpoint->max_packet_bytes == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = ht_check_ep_route(endpoint);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    bytes_per_seq = (uint64_t)endpoint->hidden_dimension * SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT;
    if (bytes_per_seq > UINT32_MAX || endpoint->bytes_per_sequence != bytes_per_seq) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    max_payload = (uint64_t)endpoint->bytes_per_sequence * (uint64_t)endpoint->max_active_sequence_count;
    if (max_payload > endpoint->max_packet_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHtSetOpenTimeout(SparkHiddenTransportEndpoint *endpoint,
    uint32_t timeout_milli) {
    if (endpoint == 0 || timeout_milli == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    endpoint->configuration_flags |= SPARK_HIDDEN_TRANSPORT_ENDPOINT_FLAG_OPEN_TIMEOUT;
    endpoint->reserved0 = timeout_milli;
    return SPARK_STATUS_OK;
}

static SparkStatus ht_check_pkt_flags(const SparkHiddenTransportEndpoint *ep,
    const SparkHiddenTransportPacket *pkt) {
    uint32_t known = SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_BF16 |
        SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_DEVICE_POINTER |
        SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_END_OF_SEQUENCE |
        SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SIDEBAND_PAYLOAD |
        SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SUBRANGE_SHAPE;
    uint32_t req = SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_BF16;
    if ((pkt->flags & ~known) != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((ep->capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_DEVICE_POINTER_IO) != 0u ||
        (ep->capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_NO_HOST_STAGING) != 0u) {
        req |= SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_DEVICE_POINTER;
    }
    if ((pkt->flags & req) != req) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((ep->capability_flags & SPARK_HIDDEN_TRANSPORT_CAP_STREAM_ORDERED) != 0u &&
        pkt->cuda_stream == 0) {
        fprintf(stderr, "G5N-TP validate-stream-zero caps=%" PRIx32 "\n", ep->capability_flags);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static uint32_t ht_pkt_shape_ok(const SparkHiddenTransportEndpoint *ep,
    const SparkHiddenTransportPacket *pkt) {
    uint64_t expected_bps;
    uint32_t subrange = (pkt->flags & SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SUBRANGE_SHAPE) != 0u;
    if (pkt->hidden_bf16 == 0 || pkt->active_sequence_count == 0u ||
        pkt->active_sequence_count > ep->max_active_sequence_count) {
        return 0u;
    }
    expected_bps = (uint64_t)pkt->hidden_dimension * SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT;
    if (pkt->hidden_dimension == 0u || pkt->bytes_per_sequence != expected_bps) {
        return 0u;
    }
    if (subrange == 0u) {
        return pkt->hidden_dimension == ep->hidden_dimension &&
            pkt->bytes_per_sequence == ep->bytes_per_sequence;
    }
    return pkt->hidden_dimension <= ep->hidden_dimension &&
        pkt->bytes_per_sequence <= ep->bytes_per_sequence;
}

static SparkStatus ht_check_pkt_bytes(const SparkHiddenTransportEndpoint *ep,
    const SparkHiddenTransportPacket *pkt) {
    uint64_t hidden_bytes = (uint64_t)pkt->bytes_per_sequence * (uint64_t)pkt->active_sequence_count;
    uint64_t sideband_bytes = 0u;
    uint64_t total_bytes;
    if (hidden_bytes / pkt->active_sequence_count != (uint64_t)pkt->bytes_per_sequence) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    if ((pkt->flags & SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SIDEBAND_PAYLOAD) != 0u) {
        sideband_bytes = (uint64_t)pkt->sideband_bytes_per_sequence * (uint64_t)pkt->active_sequence_count;
        if (pkt->sideband_payload == 0 || pkt->sideband_kind == 0u ||
            pkt->sideband_bytes_per_sequence == 0u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
        if (sideband_bytes / pkt->active_sequence_count != (uint64_t)pkt->sideband_bytes_per_sequence) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    } else if (pkt->sideband_payload != 0 || pkt->sideband_kind != 0u ||
        pkt->sideband_bytes_per_sequence != 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    total_bytes = hidden_bytes + sideband_bytes;
    if (total_bytes < hidden_bytes || total_bytes > ep->max_packet_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHiddenTransportValidatePacket(const SparkHiddenTransportEndpoint *endpoint,
    const SparkHiddenTransportPacket *packet) {
    SparkStatus status = SparkHiddenTransportValidateEndpoint(endpoint);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (packet->abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION ||
        packet->descriptor_bytes != SPARK_HIDDEN_TRANSPORT_PACKET_BYTES) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    status = ht_check_pkt_flags(endpoint, packet);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (ht_pkt_shape_ok(endpoint, packet) == 0u) {
        fprintf(stderr,
            "G5N-TP validate-shape hidden=%p rows=%" PRIu32 "/%" PRIu32 " dim=%" PRIu32
            " bps=%" PRIu32 "/%" PRIu32 " flags=%" PRIx32 " ep_dim=%" PRIu32 "\n",
            packet->hidden_bf16, packet->active_sequence_count, endpoint->max_active_sequence_count,
            packet->hidden_dimension, packet->bytes_per_sequence, endpoint->bytes_per_sequence,
            packet->flags, endpoint->hidden_dimension);
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return ht_check_pkt_bytes(endpoint, packet);
}

SparkStatus SparkHtCheckPacketBatch(const SparkHiddenTransportEndpoint *endpoint,
    const SparkHiddenTransportPacket *packets, uint32_t packet_count) {
    uint32_t i;
    if (packets == 0 || packet_count == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (i = 0u; i < packet_count; ++i) {
        SparkStatus status = SparkHiddenTransportValidatePacket(endpoint, &packets[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static uint32_t ht_iface_core_ok(const SparkHiddenTransportInterface *iface) {
    if (iface->reserved != 0u || iface->initialize == 0 || iface->destroy == 0) {
        return 0u;
    }
    if (iface->post_receive == 0 || iface->send == 0 || iface->poll == 0 || iface->cancel == 0) {
        return 0u;
    }
    return 1u;
}

static uint32_t ht_iface_persist_ok(const SparkHiddenTransportInterface *iface) {
    if (iface->register_persistent_receive == 0 || iface->persistent_remote_credit_ready == 0 ||
        iface->reserve_persistent_send == 0 || iface->cancel_persistent_send == 0) {
        return 0u;
    }
    if (iface->activate_persistent_receive == 0 || iface->cancel_persistent_receive == 0 ||
        iface->send_persistent == 0 || iface->release_persistent_receive == 0) {
        return 0u;
    }
    return 1u;
}

SparkStatus SparkHiddenTransportValidateInterface(
    const SparkHiddenTransportInterface *transport_interface, uint32_t required_capability_flags) {
    if (transport_interface == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (transport_interface->abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION ||
        transport_interface->descriptor_bytes != SPARK_HIDDEN_TRANSPORT_INTERFACE_BYTES) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (ht_is_sim(transport_interface->capability_flags) &&
        ht_has_prod_caps(required_capability_flags)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((transport_interface->capability_flags & required_capability_flags) !=
        required_capability_flags || ht_iface_core_ok(transport_interface) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ht_needs_batch(transport_interface, required_capability_flags) &&
        (transport_interface->post_receive_batch == 0 || transport_interface->send_batch == 0)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((transport_interface->capability_flags &
        SPARK_HIDDEN_TRANSPORT_CAP_PERSISTENT_RECEIVE_CREDITS) != 0u &&
        ht_iface_persist_ok(transport_interface) == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHtLoadSharedIface(const char *shared_object_path,
    uint32_t required_capability_flags, SparkHiddenTransportDynamicLibrary *library) {
    SparkHiddenTransportGetInterfaceFunction get_interface;
    const SparkHiddenTransportInterface *iface;
    SparkStatus status;
    void *dl;
    if (shared_object_path == 0 || shared_object_path[0] == '\0' || library == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(library, 0, sizeof(*library));
    dl = dlopen(shared_object_path, RTLD_NOW | RTLD_LOCAL);
    if (dl == 0) {
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }
    get_interface = (SparkHiddenTransportGetInterfaceFunction)dlsym(dl,
        SPARK_HIDDEN_TRANSPORT_INTERFACE_SYMBOL);
    if (get_interface == 0) {
        dlclose(dl);
        SPARK_FAIL(SPARK_STATUS_DRIVER_LOAD_ERROR);
    }
    iface = get_interface();
    status = SparkHiddenTransportValidateInterface(iface, required_capability_flags);
    if (status != SPARK_STATUS_OK) {
        dlclose(dl);
        return status;
    }
    library->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    library->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_DYNAMIC_LIBRARY_BYTES;
    library->dynamic_library = dl;
    library->transport_interface = *iface;
    return SPARK_STATUS_OK;
}

void SparkHiddenTransportUnloadInterface(SparkHiddenTransportDynamicLibrary *library) {
    if (library == 0) {
        return;
    }
    if (library->dynamic_library != 0) {
        dlclose(library->dynamic_library);
    }
    memset(library, 0, sizeof(*library));
}

SparkStatus SparkHiddenTransportOpen(const SparkHiddenTransportEndpoint *endpoint,
    const SparkHiddenTransportInterface *transport_interface, uint32_t required_capability_flags,
    SparkHiddenTransportSession **session_out) {
    SparkHiddenTransportSession *session;
    SparkHiddenTransportEndpoint eff;
    SparkStatus status;
    if (session_out == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *session_out = 0;
    status = SparkHiddenTransportValidateEndpoint(endpoint);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    status = SparkHiddenTransportValidateInterface(transport_interface, required_capability_flags);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    ht_build_eff_ep(endpoint, transport_interface, &eff);
    status = SparkHiddenTransportValidateEndpoint(&eff);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if ((transport_interface->capability_flags & eff.capability_flags) != eff.capability_flags) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    session = ht_session_acquire();
    if (session == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    status = ht_own_ep_text(session, &eff);
    if (status != SPARK_STATUS_OK) {
        ht_session_release(session);
        return status;
    }
    session->transport_interface = *transport_interface;
    status = session->transport_interface.initialize(&session->endpoint, &session->transport_state);
    if (status != SPARK_STATUS_OK || session->transport_state == 0) {
        ht_session_release(session);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *session_out = session;
    return SPARK_STATUS_OK;
}

void SparkHiddenTransportClose(SparkHiddenTransportSession *session) {
    if (session == 0) {
        return;
    }
    if (session->transport_interface.destroy != 0 && session->transport_state != 0) {
        session->transport_interface.destroy(session->transport_state);
    }
    ht_session_release(session);
}

SparkStatus SparkHiddenTransportPostReceive(SparkHiddenTransportSession *session,
    SparkHiddenTransportPacket *packet) {
    SparkStatus status;
    if (session == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkHiddenTransportValidatePacket(&session->endpoint, packet);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return session->transport_interface.post_receive(session->transport_state, packet);
}

SparkStatus SparkHiddenTransportSend(SparkHiddenTransportSession *session,
    const SparkHiddenTransportPacket *packet) {
    SparkStatus status;
    if (session == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkHiddenTransportValidatePacket(&session->endpoint, packet);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    return session->transport_interface.send(session->transport_state, packet);
}

SparkStatus SparkHiddenTransportCancel(SparkHiddenTransportSession *session,
    const SparkHiddenTransportPacket *packet) {
    if (session == 0 || packet == 0 || session->transport_interface.cancel == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return session->transport_interface.cancel(session->transport_state, packet);
}

SparkStatus SparkHtPostRecvBatch(SparkHiddenTransportSession *session,
    SparkHiddenTransportPacket *packets, uint32_t packet_count) {
    SparkStatus status;
    if (session == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkHtCheckPacketBatch(&session->endpoint, packets, packet_count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (ht_can_batch(session) == 0u) {
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    return session->transport_interface.post_receive_batch(session->transport_state, packets,
        packet_count);
}

SparkStatus SparkHiddenTransportSendBatch(SparkHiddenTransportSession *session,
    const SparkHiddenTransportPacket *packets, uint32_t packet_count) {
    SparkStatus status;
    if (session == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    status = SparkHtCheckPacketBatch(&session->endpoint, packets, packet_count);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (ht_can_batch(session) == 0u) {
        SPARK_FAIL(SPARK_STATUS_MODULE_NOT_VALIDATED);
    }
    return session->transport_interface.send_batch(session->transport_state, packets, packet_count);
}

SparkStatus SparkHiddenTransportPoll(SparkHiddenTransportSession *session,
    SparkHiddenTransportCompletion *completion) {
    SparkStatus status;
    if (session == 0 || completion == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(completion, 0, sizeof(*completion));
    completion->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    completion->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_COMPLETION_BYTES;
    status = session->transport_interface.poll(session->transport_state, completion);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (completion->abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION ||
        completion->descriptor_bytes != SPARK_HIDDEN_TRANSPORT_COMPLETION_BYTES) {
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    }
    if (completion->active_sequence_count > session->endpoint.max_active_sequence_count ||
        completion->transfer_bytes > session->endpoint.max_packet_bytes) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkHtGetPollFds(SparkHiddenTransportSession *session,
    SparkHiddenTransportPollDescriptor *descriptors, uint32_t descriptor_capacity,
    uint32_t *descriptor_count_out) {
    SparkStatus status;
    uint32_t i;
    uint32_t valid_ev = SPARK_HIDDEN_TRANSPORT_POLL_READ | SPARK_HIDDEN_TRANSPORT_POLL_WRITE;
    if (session == 0 || descriptor_count_out == 0 ||
        (descriptors == 0 && descriptor_capacity != 0u)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    *descriptor_count_out = 0u;
    if (ht_can_poll_fd(session) == 0u) {
        SPARK_FAIL(SPARK_STATUS_NOT_FOUND);
    }
    status = session->transport_interface.get_poll_descriptors(session->transport_state,
        descriptors, descriptor_capacity, descriptor_count_out);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (*descriptor_count_out > descriptor_capacity) {
        SPARK_FAIL(SPARK_STATUS_CAPACITY_EXCEEDED);
    }
    for (i = 0u; i < *descriptor_count_out; ++i) {
        if (descriptors[i].abi_version != SPARK_HIDDEN_TRANSPORT_ABI_VERSION ||
            descriptors[i].descriptor_bytes != SPARK_HIDDEN_TRANSPORT_POLL_DESCRIPTOR_BYTES ||
            descriptors[i].fd < 0 || (descriptors[i].events & ~valid_ev) != 0u) {
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        }
    }
    return SPARK_STATUS_OK;
}

void SparkHtCqInit(SparkHiddenTransportCompletionQueue *queue) {
    if (queue != 0) {
        memset(queue, 0, sizeof(*queue));
    }
}

uint32_t SparkHtCqIsFull(
    const SparkHiddenTransportCompletionQueue *queue) {
    return queue != 0 && queue->count >= SPARK_HIDDEN_TRANSPORT_COMPLETION_QUEUE_DEPTH;
}

SparkStatus SparkHtCqPush(SparkHiddenTransportCompletionQueue *queue,
    const SparkHiddenTransportCompletion *completion) {
    uint32_t tail;
    if (queue == 0 || completion == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (SparkHtCqIsFull(queue) != 0u) {
        queue->dropped_count += 1u;
        SPARK_FAIL(SPARK_STATUS_BUSY);
    }
    tail = (queue->head + queue->count) % SPARK_HIDDEN_TRANSPORT_COMPLETION_QUEUE_DEPTH;
    queue->entries[tail] = *completion;
    queue->count += 1u;
    queue->total_count += 1u;
    return SPARK_STATUS_OK;
}

SparkStatus SparkHtCqPushPacket(
    SparkHiddenTransportCompletionQueue *queue, const SparkHiddenTransportPacket *packet,
    SparkStatus status, uint64_t service_time_ns) {
    SparkHiddenTransportCompletion completion;
    uint64_t transfer_bytes;
    if (queue == 0 || packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    transfer_bytes = (uint64_t)packet->bytes_per_sequence * (uint64_t)packet->active_sequence_count;
    if ((packet->flags & SPARK_HIDDEN_TRANSPORT_PACKET_FLAG_SIDEBAND_PAYLOAD) != 0u) {
        transfer_bytes += (uint64_t)packet->sideband_bytes_per_sequence *
            (uint64_t)packet->active_sequence_count;
    }
    memset(&completion, 0, sizeof(completion));
    completion.abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    completion.descriptor_bytes = SPARK_HIDDEN_TRANSPORT_COMPLETION_BYTES;
    completion.status = status;
    completion.active_sequence_count = packet->active_sequence_count;
    completion.sequence_id = packet->sequence_id;
    completion.token_index = packet->token_index;
    completion.transfer_bytes = transfer_bytes;
    completion.service_time_ns = service_time_ns;
    return SparkHtCqPush(queue, &completion);
}

SparkStatus SparkHtCqPop(SparkHiddenTransportCompletionQueue *queue,
    SparkHiddenTransportCompletion *completion) {
    if (queue == 0 || completion == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (queue->count == 0u) {
        memset(completion, 0, sizeof(*completion));
        completion->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
        completion->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_COMPLETION_BYTES;
        completion->status = SPARK_STATUS_BUSY;
        return SPARK_STATUS_OK;
    }
    *completion = queue->entries[queue->head];
    queue->head = (queue->head + 1u) % SPARK_HIDDEN_TRANSPORT_COMPLETION_QUEUE_DEPTH;
    queue->count -= 1u;
    return SPARK_STATUS_OK;
}

static SparkStatus ht_ring_push(HtRingState *state, const SparkHiddenTransportPacket *packet,
    SparkStatus packet_status) {
    if (state == 0 || packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SparkHtCqPushPacket(&state->completion_queue, packet,
        packet_status, state->endpoint.validated_latency_ns);
}

static SparkStatus ht_ring_init(const SparkHiddenTransportEndpoint *endpoint,
    void **transport_state) {
    HtRingState *state;
    if (endpoint == 0 || transport_state == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    state = ht_ring_acquire();
    if (state == 0) {
        SPARK_FAIL(SPARK_STATUS_INTERNAL_ERROR);
    }
    state->endpoint = *endpoint;
    *transport_state = state;
    return SPARK_STATUS_OK;
}

static void ht_ring_destroy(void *transport_state) {
    ht_ring_release(transport_state);
}

static SparkStatus ht_ring_post(void *transport_state, SparkHiddenTransportPacket *packet) {
    HtRingState *state;
    SparkStatus status;
    if (transport_state == 0 || packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    state = (HtRingState *)transport_state;
    fprintf(stderr, "STUB-POST state=%p seq=%" PRIu64 " tok=%" PRIu64 "\n", transport_state,
        packet->sequence_id, packet->token_index);
    status = ht_ring_push(state, packet, SPARK_STATUS_OK);
    if (status == SPARK_STATUS_OK) {
        state->receive_count += 1u;
    }
    return status;
}

static SparkStatus ht_ring_send(void *transport_state, const SparkHiddenTransportPacket *packet) {
    HtRingState *state;
    SparkStatus status;
    if (transport_state == 0 || packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    fprintf(stderr, "STUB-SEND state=%p seq=%" PRIu64 " tok=%" PRIu64 "\n", transport_state,
        packet->sequence_id, packet->token_index);
    state = (HtRingState *)transport_state;
    status = ht_ring_push(state, packet, SPARK_STATUS_OK);
    if (status == SPARK_STATUS_OK) {
        state->send_count += 1u;
    }
    return status;
}

static SparkStatus ht_ring_cancel(void *transport_state, const SparkHiddenTransportPacket *packet) {
    if (transport_state == 0 || packet == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_ring_post_batch(void *transport_state, SparkHiddenTransportPacket *packets,
    uint32_t packet_count) {
    uint32_t i;
    if (transport_state == 0 || packets == 0 || packet_count == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (i = 0u; i < packet_count; ++i) {
        SparkStatus status = ht_ring_post(transport_state, &packets[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_ring_send_batch(void *transport_state,
    const SparkHiddenTransportPacket *packets, uint32_t packet_count) {
    uint32_t i;
    if (transport_state == 0 || packets == 0 || packet_count == 0u) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    for (i = 0u; i < packet_count; ++i) {
        SparkStatus status = ht_ring_send(transport_state, &packets[i]);
        if (status != SPARK_STATUS_OK) {
            return status;
        }
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_ring_poll(void *transport_state, SparkHiddenTransportCompletion *completion) {
    HtRingState *state;
    if (transport_state == 0 || completion == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    state = (HtRingState *)transport_state;
    return SparkHtCqPop(&state->completion_queue, completion);
}

SparkStatus SparkHtRingGetIface(
    SparkHiddenTransportInterface *transport_interface) {
    if (transport_interface == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    memset(transport_interface, 0, sizeof(*transport_interface));
    transport_interface->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    transport_interface->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_INTERFACE_BYTES;
    transport_interface->capability_flags = SPARK_HIDDEN_TRANSPORT_RECOMMENDED_SIMULATION_CAPS;
    transport_interface->initialize = ht_ring_init;
    transport_interface->destroy = ht_ring_destroy;
    transport_interface->post_receive = ht_ring_post;
    transport_interface->send = ht_ring_send;
    transport_interface->poll = ht_ring_poll;
    transport_interface->post_receive_batch = ht_ring_post_batch;
    transport_interface->send_batch = ht_ring_send_batch;
    transport_interface->cancel = ht_ring_cancel;
    return SPARK_STATUS_OK;
}

SparkStatus SparkHtRingGetStats(SparkHiddenTransportSession *session,
    SparkHiddenTransportPersistentRingStatistics *statistics) {
    HtRingState *state;
    if (session == 0 || statistics == 0 || session->transport_state == 0) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (session->transport_interface.initialize != ht_ring_init ||
        session->transport_interface.poll != ht_ring_poll) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    state = (HtRingState *)session->transport_state;
    memset(statistics, 0, sizeof(*statistics));
    statistics->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    statistics->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_PERSISTENT_RING_STATISTICS_BYTES;
    statistics->send_count = state->send_count;
    statistics->receive_count = state->receive_count;
    statistics->completion_count = state->completion_queue.total_count;
    statistics->dropped_completion_count = state->completion_queue.dropped_count;
    statistics->queued_completion_count = state->completion_queue.count;
    statistics->queue_depth = SPARK_HIDDEN_TRANSPORT_PERSISTENT_RING_DEFAULT_QUEUE_DEPTH;
    return SPARK_STATUS_OK;
}

static void ht_init_rdma_ep(SparkHiddenTransportEndpoint *ep, const HtRdmaSpec *spec) {
    uint32_t max_dim = UINT32_MAX / SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT;
    if (ep == 0) {
        return;
    }
    memset(ep, 0, sizeof(*ep));
    ep->abi_version = SPARK_HIDDEN_TRANSPORT_ABI_VERSION;
    ep->descriptor_bytes = SPARK_HIDDEN_TRANSPORT_ENDPOINT_BYTES;
    ep->capability_flags = spec->capability_flags;
    ep->hidden_dimension = spec->hidden_dimension;
    ep->bytes_per_sequence = spec->hidden_dimension <= max_dim ?
        spec->hidden_dimension * SPARK_HIDDEN_TRANSPORT_BF16_BYTES_PER_ELEMENT : 0u;
    ep->max_active_sequence_count = spec->max_active_sequence_count;
    ep->max_packet_bytes = (uint64_t)ep->bytes_per_sequence *
        (uint64_t)spec->max_active_sequence_count;
    ep->validated_latency_ns = spec->validated_latency_ns;
    ep->transport_module_id = spec->transport_module_id;
    ep->route_name = spec->route_name;
}

static SparkStatus ht_check_rdma_ep(const SparkHiddenTransportEndpoint *ep,
    const char *mod_id, uint32_t req_caps) {
    SparkStatus status = SparkHiddenTransportValidateEndpoint(ep);
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (!ht_str_eq(ep->transport_module_id, mod_id)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if ((ep->capability_flags & req_caps) != req_caps) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    if (ht_is_sim(ep->capability_flags)) {
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    }
    return SPARK_STATUS_OK;
}

static SparkStatus ht_rdma_preflight(const SparkHiddenTransportEndpoint *ep,
    const char *sysfs_path, const char *mod_id, uint32_t req_caps) {
    SparkStatus status = ht_check_rdma_ep(ep, mod_id, req_caps);
    const char *path = sysfs_path;
    if (status != SPARK_STATUS_OK) {
        return status;
    }
    if (path == 0 || path[0] == '\0') {
        path = SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_INFINIBAND_SYSFS_PATH;
    }
    if (access(path, F_OK) != 0) {
        SPARK_FAIL(SPARK_STATUS_ROUTE_NOT_FOUND);
    }
    return SPARK_STATUS_OK;
}

void SparkHtInitRdmaEndpoint(SparkHiddenTransportEndpoint *endpoint,
    uint32_t hidden_dimension, uint32_t max_active_sequence_count, uint64_t validated_latency_ns,
    const char *route_name) {
    HtRdmaSpec spec = {
        hidden_dimension,
        max_active_sequence_count,
        validated_latency_ns,
        route_name,
        SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_VERBS_MODULE_ID,
        SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS
    };
    ht_init_rdma_ep(endpoint, &spec);
}

SparkStatus SparkHtCheckRdmaEndpoint(
    const SparkHiddenTransportEndpoint *endpoint) {
    return ht_check_rdma_ep(endpoint,
        SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_VERBS_MODULE_ID,
        SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS);
}

SparkStatus SparkHtRdmaVerbsPreflight(
    const SparkHiddenTransportEndpoint *endpoint, const char *infiniband_sysfs_path) {
    return ht_rdma_preflight(endpoint, infiniband_sysfs_path,
        SPARK_HIDDEN_TRANSPORT_SPARK_HOST_RDMA_VERBS_MODULE_ID,
        SPARK_HIDDEN_TRANSPORT_REQUIRED_SPARK_HOST_RDMA_CAPS);
}
