#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sparkpipe/spark_pack_window.h"
#include "sparkpipe/spark_fabric_topology.h"
#include "sparkpipe/spark_hidden_transport_rdma_control.h"

static void test_pack_window_sizing(void) {
    uint64_t stage_slots = 2u * SPARK_PACK_WINDOW_STAGES;
    assert(SparkPackWindowRegionBytes(2u, 1u, 64u, 0u, 0u) == 128u);
    assert(SparkPackWindowRegionBytes(4u, 3u, 256u, 2u, 128u) == 12u * 256u + (2u + stage_slots) * 128u);
    assert(SparkPackWindowRegionBytes(8u, 4u, UINT64_MAX / 16u, 0u, 0u) == UINT64_MAX);
    assert(SparkPackWindowRegionBytes(2u, 1u, UINT64_MAX / 2u, 2u, 64u) == UINT64_MAX);
    assert(SparkPackWindowRegionBytes(2u, 1u, 128u, 4u, UINT64_MAX / 2u) == UINT64_MAX);
}

static void test_pack_window_init_guards(void) {
    uint8_t region[4096];
    SparkPackWindow win;
    SparkPackWindowConfig cfg;
    memset(region, 0, sizeof(region));
    memset(&win, 0, sizeof(win));
    memset(&cfg, 0, sizeof(cfg));
    assert(SparkPackWindowInitialize(0, &cfg) != SPARK_STATUS_OK);
    assert(SparkPackWindowInitialize(&win, 0) != SPARK_STATUS_OK);
    memset(&cfg.stream, 1, sizeof(cfg.stream));
    cfg.region = region;
    cfg.ranks = 1u;
    cfg.rank = 0u;
    cfg.dense_buffers = 1u;
    cfg.dense_capacity = 64u;
    cfg.region_bytes = sizeof(region);
    assert(SparkPackWindowInitialize(&win, &cfg) != SPARK_STATUS_OK);
    cfg.ranks = 2u;
    cfg.rank = 2u;
    assert(SparkPackWindowInitialize(&win, &cfg) != SPARK_STATUS_OK);
}

static void test_fabric_topology_guards(void) {
    SparkFabricTopologyConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    assert(SparkFabricTopologyValidate(0) == SPARK_STATUS_INVALID_ARGUMENT);
    cfg.abi_version = SPARK_FABRIC_TOPOLOGY_ABI_VERSION + 1u;
    cfg.descriptor_bytes = SPARK_FABRIC_TOPOLOGY_CONFIGURATION_DESCRIPTOR_BYTES;
    assert(SparkFabricTopologyValidate(&cfg) == SPARK_STATUS_ABI_MISMATCH);
    cfg.abi_version = SPARK_FABRIC_TOPOLOGY_ABI_VERSION;
    cfg.node_count = 4u;
    cfg.local_node_index = 3u;
    cfg.link_speed_gbps = SPARK_FABRIC_TOPOLOGY_LINK_SPEED_GBPS;
    cfg.mtu_bytes = SPARK_FABRIC_TOPOLOGY_MINIMUM_MTU_BYTES;
    cfg.mode = SPARK_FABRIC_TOPOLOGY_MODE_RING_DEBUG_SINGLE_RAIL;
    cfg.rail_count = 1u;
    cfg.switch_count = 0u;
    cfg.active_port_count = 2u;
    cfg.flags = SPARK_FABRIC_TOPOLOGY_FLAG_DEBUG_ONLY;
    assert(SparkFabricTopologyValidate(&cfg) == SPARK_STATUS_OK);
    cfg.local_node_index = 4u;
    assert(SparkFabricTopologyValidate(&cfg) == SPARK_STATUS_INVALID_ARGUMENT);
    cfg.local_node_index = 1u;
    cfg.mtu_bytes = SPARK_FABRIC_TOPOLOGY_MINIMUM_MTU_BYTES - 1u;
    assert(SparkFabricTopologyValidate(&cfg) == SPARK_STATUS_INVALID_ARGUMENT);
    cfg.mtu_bytes = SPARK_FABRIC_TOPOLOGY_MAXIMUM_MTU_BYTES + 1u;
    assert(SparkFabricTopologyValidate(&cfg) == SPARK_STATUS_INVALID_ARGUMENT);
}

static void test_rdma_deadline_guards(void) {
    uint64_t t0;
    uint64_t d1;
    assert(SparkHiddenTransportRdmaControlDeadlineNs(0u) == 0u);
    t0 = SparkHiddenTransportRdmaControlMonotonicNs();
    d1 = SparkHiddenTransportRdmaControlDeadlineNs(25u);
    assert(d1 >= t0 + UINT64_C(25000000));
    assert(SparkHiddenTransportRdmaControlSetNonblocking(-1) == SPARK_STATUS_INVALID_ARGUMENT);
}

int main(void) {
    test_pack_window_sizing();
    test_pack_window_init_guards();
    test_fabric_topology_guards();
    test_rdma_deadline_guards();
    printf("test_sparkpipe_ring_unit: PASS\n");
    return 0;
}
