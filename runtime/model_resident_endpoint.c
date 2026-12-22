#include "sparkpipe/spark_model_resident_endpoint.h"
#include "sparkpipe/spark_error_site.h"

static uint32_t SparkEndpointUnixValid(const SparkModelResidentEndpoint *ep)
{
    if (ep->unix_socket_path == 0 || ep->unix_socket_path[0] == '\0')
        return 0u;
    return (ep->tcp_host == 0 && ep->tcp_port == 0u) ? 1u : 0u;
}

static uint32_t SparkEndpointTcpValid(const SparkModelResidentEndpoint *ep)
{
    if (ep->tcp_host == 0 || ep->tcp_host[0] == '\0')
        return 0u;
    if (ep->tcp_port == 0u || ep->tcp_port > UINT16_MAX)
        return 0u;
    return ep->unix_socket_path == 0 ? 1u : 0u;
}

SparkStatus SparkModelResidentEndpointValidate(const SparkModelResidentEndpoint *endpoint)
{
    if (endpoint == 0)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (endpoint->abi_version != SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION ||
        endpoint->descriptor_bytes != SPARK_MODEL_RESIDENT_ENDPOINT_BYTES)
        SPARK_FAIL(SPARK_STATUS_ABI_MISMATCH);
    if (endpoint->reserved0 != 0u || endpoint->reserved1 != 0u)
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    if (endpoint->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX) {
        if (SparkEndpointUnixValid(endpoint) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        return SPARK_STATUS_OK;
    }
    if (endpoint->kind == SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP) {
        if (SparkEndpointTcpValid(endpoint) == 0u)
            SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
        return SPARK_STATUS_OK;
    }
    SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
}
