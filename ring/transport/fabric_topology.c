#include "sparkpipe/spark_fabric_topology.h"
#include "sparkpipe/spark_error_site.h"

#include <string.h>

static uint32_t SparkFabricBoundsValid(const SparkFabricTopologyConfiguration *cfg)
{
    if ((cfg->flags & ~SPARK_FABRIC_TOPOLOGY_KNOWN_FLAGS) != 0u)
        return 0u;
    if (cfg->node_count < 2u || cfg->local_node_index >= cfg->node_count)
        return 0u;
    if (cfg->link_speed_gbps != SPARK_FABRIC_TOPOLOGY_LINK_SPEED_GBPS)
        return 0u;
    if (cfg->mtu_bytes < SPARK_FABRIC_TOPOLOGY_MINIMUM_MTU_BYTES ||
        cfg->mtu_bytes > SPARK_FABRIC_TOPOLOGY_MAXIMUM_MTU_BYTES)
        return 0u;
    return cfg->reserved0 == 0u ? 1u : 0u;
}

static SparkStatus SparkFabricValidateCommon(const SparkFabricTopologyConfiguration *cfg)
{
    if (cfg == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (cfg->abi_version != SPARK_FABRIC_TOPOLOGY_ABI_VERSION ||
        cfg->descriptor_bytes != SPARK_FABRIC_TOPOLOGY_CONFIGURATION_DESCRIPTOR_BYTES)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (SparkFabricBoundsValid(cfg) == 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    return SPARK_STATUS_OK;
}

static uint32_t SparkFabricModeMatches(
    const SparkFabricTopologyConfiguration *cfg,
    uint32_t rails,
    uint32_t switches,
    uint32_t ports,
    uint32_t flags)
{
    if (cfg->rail_count != rails || cfg->switch_count != switches)
        return 0u;
    return (cfg->active_port_count == ports && cfg->flags == flags) ? 1u : 0u;
}

SparkStatus SparkFabricTopologyValidate(const SparkFabricTopologyConfiguration *cfg)
{
    SparkStatus status = SparkFabricValidateCommon(cfg);
    if (status != SPARK_STATUS_OK)
        return status;
    if (cfg->mode == SPARK_FABRIC_TOPOLOGY_MODE_RING_DEBUG_SINGLE_RAIL) {
        if (SparkFabricModeMatches(cfg, 1u, 0u, 2u, SPARK_FABRIC_TOPOLOGY_FLAG_DEBUG_ONLY) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        return SPARK_STATUS_OK;
    }
    if (cfg->mode == SPARK_FABRIC_TOPOLOGY_MODE_SINGLE_SWITCH_SINGLE_RAIL) {
        if (SparkFabricModeMatches(cfg, 1u, 1u, 1u, SPARK_FABRIC_TOPOLOGY_FLAG_SWITCHED) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        return SPARK_STATUS_OK;
    }
    if (cfg->mode == SPARK_FABRIC_TOPOLOGY_MODE_DUAL_SWITCH_DUAL_RAIL_FUTURE) {
        uint32_t want = SPARK_FABRIC_TOPOLOGY_FLAG_SWITCHED | SPARK_FABRIC_TOPOLOGY_FLAG_FUTURE_ONLY;
        if (SparkFabricModeMatches(cfg, 2u, 2u, 2u, want) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}

static void SparkFabricInitRoute(
    const SparkFabricTopologyConfiguration *cfg,
    uint32_t destination_node_index,
    SparkFabricRoute *route)
{
    memset(route, 0, sizeof(*route));
    route->abi_version = SPARK_FABRIC_TOPOLOGY_ABI_VERSION;
    route->descriptor_bytes = SPARK_FABRIC_ROUTE_DESCRIPTOR_BYTES;
    route->topology_mode = cfg->mode;
    route->source_node_index = cfg->local_node_index;
    route->destination_node_index = destination_node_index;
    route->first_hop_node_index = SPARK_FABRIC_TOPOLOGY_NO_NODE;
    route->source_port_index = SPARK_FABRIC_TOPOLOGY_NO_PORT;
}

static SparkStatus SparkFabricResolveRing(
    const SparkFabricTopologyConfiguration *cfg,
    uint32_t destination_node_index,
    SparkFabricRoute *route)
{
    uint32_t cw = (destination_node_index + cfg->node_count - cfg->local_node_index) % cfg->node_count;
    uint32_t ccw = (cfg->local_node_index + cfg->node_count - destination_node_index) % cfg->node_count;
    route->rail_index = 0u;
    route->switched = 0u;
    if (cw <= ccw) {
        route->source_port_index = 1u;
        route->first_hop_node_index = (cfg->local_node_index + 1u) % cfg->node_count;
        route->hop_count = cw;
    } else {
        route->source_port_index = 0u;
        route->first_hop_node_index = (cfg->local_node_index + cfg->node_count - 1u) % cfg->node_count;
        route->hop_count = ccw;
    }
    return SPARK_STATUS_OK;
}

SparkStatus SparkFabricTopologyResolveRoute(
    const SparkFabricTopologyConfiguration *cfg,
    uint32_t destination_node_index,
    SparkFabricRoute *route)
{
    SparkStatus status;
    if (route == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    status = SparkFabricTopologyValidate(cfg);
    if (status != SPARK_STATUS_OK)
        return status;
    if (destination_node_index >= cfg->node_count || destination_node_index == cfg->local_node_index)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    SparkFabricInitRoute(cfg, destination_node_index, route);
    if (cfg->mode == SPARK_FABRIC_TOPOLOGY_MODE_RING_DEBUG_SINGLE_RAIL)
        return SparkFabricResolveRing(cfg, destination_node_index, route);
    if (cfg->mode == SPARK_FABRIC_TOPOLOGY_MODE_SINGLE_SWITCH_SINGLE_RAIL) {
        route->rail_index = 0u;
        route->source_port_index = 0u;
        route->first_hop_node_index = destination_node_index;
        route->hop_count = 1u;
        route->switched = 1u;
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_UNSUPPORTED);
}
