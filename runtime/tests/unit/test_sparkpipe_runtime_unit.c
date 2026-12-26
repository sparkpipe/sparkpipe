#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "sparkpipe/spark_model_resident_endpoint.h"
#include "sparkpipe/spark_weightd_pacer.h"

typedef struct PacerClockState {
    uint64_t now_ns;
    uint64_t total_slept;
    uint32_t sleep_calls;
} PacerClockState;

static uint64_t test_clock_fn(void *ctx) {
    PacerClockState *state = (PacerClockState *)ctx;
    return state->now_ns;
}

static void test_sleep_fn(void *ctx, uint64_t wait_ns) {
    PacerClockState *state = (PacerClockState *)ctx;
    state->sleep_calls += 1u;
    state->total_slept += wait_ns;
    state->now_ns += wait_ns;
}

static void test_nvrm_occupancy_boundaries(void) {
    const char *cited = "E11 E12 E13";
    SparkNvrmOccupancyLimits lim;
    (void)cited;
    lim.warps_per_sm = 48u;
    lim.registers_per_sm = 65536u;
    lim.blocks_per_sm = 24u;
    lim.shared_per_sm = 102400u;
    lim.register_unit = 256u;
    lim.shared_unit = 128u;
    assert(SparkNvrmOccupancy(0, 128u, 32u, 0u) == 0u);
    assert(SparkNvrmOccupancy(&lim, 0u, 32u, 0u) == 0u);
    assert(SparkNvrmOccupancy(&lim, 1536u, 0u, 0u) == 1u);
    assert(SparkNvrmOccupancy(&lim, 1537u, 0u, 0u) == 0u);
    assert(SparkNvrmOccupancy(&lim, 32u, 0u, 0u) == 24u);
    assert(SparkNvrmOccupancy(&lim, 128u, 0u, 0u) == 12u);
    assert(SparkNvrmOccupancy(&lim, 128u, 56u, 0u) == 9u);
    assert(SparkNvrmOccupancy(&lim, 32u, 2048u, 0u) == 1u);
    assert(SparkNvrmOccupancy(&lim, 32u, 2049u, 0u) == 0u);
    assert(SparkNvrmOccupancy(&lim, 128u, 32u, 32768u) == 3u);
    assert(SparkNvrmOccupancy(&lim, 128u, 32u, 102400u) == 1u);
    assert(SparkNvrmOccupancy(&lim, 128u, 32u, 102401u) == 0u);
}

static void test_weightd_pacer_serving_and_refusal(void) {
    const char *cited = "E11 E12 E13";
    PacerClockState clk = {5000u, 0u, 0u};
    SparkWeightdPacer pacer;
    (void)cited;
    assert(SparkWeightdPacerInitialize(0, 1000u, test_clock_fn, test_sleep_fn, &clk) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkWeightdPacerInitialize(&pacer, 1000u, 0, test_sleep_fn, &clk) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkWeightdPacerInitialize(&pacer, 1000u, test_clock_fn, 0, &clk) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkWeightdPacerTake(0, 100u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);
    assert(SparkWeightdPacerInitialize(&pacer, 0u, test_clock_fn, test_sleep_fn, &clk) == SPARK_STATUS_OK);
    assert(SparkWeightdPacerTake(&pacer, 500u, 0u) == SPARK_STATUS_OK);
    assert(pacer.next_ns == 5000u && pacer.refused_count == 0u);
    assert(SparkWeightdPacerTake(&pacer, 500u, 1u) == SPARK_STATUS_CAPACITY_EXCEEDED);
    assert(pacer.refused_count == 1u);
    assert(SparkWeightdPacerInitialize(&pacer, 1000000000ULL, test_clock_fn, test_sleep_fn, &clk) == SPARK_STATUS_OK);
    assert(SparkWeightdPacerTake(&pacer, 2500u, 1u) == SPARK_STATUS_OK);
    assert(pacer.next_ns == 7500u && pacer.wait_ns == 0u && pacer.paced_bytes == 2500u);
    clk.now_ns = 6000u;
    assert(SparkWeightdPacerTake(&pacer, 1000u, 1u) == SPARK_STATUS_OK);
    assert(clk.sleep_calls == 1u && pacer.wait_ns == 1500u && pacer.next_ns == 8500u && pacer.paced_bytes == 3500u);
}

static void test_resident_endpoint_validation(void) {
    const char *cited = "E11 E12 E13";
    SparkModelResidentEndpoint endp;
    (void)cited;
    assert(SparkModelResidentEndpointValidate(0) == SPARK_STATUS_INVALID_ARGUMENT);
    memset(&endp, 0, sizeof(endp));
    endp.abi_version = 2u;
    endp.descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_ABI_MISMATCH);
    endp.abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
    endp.descriptor_bytes -= 1u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_ABI_MISMATCH);
    endp.descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
    endp.kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_UNIX;
    endp.unix_socket_path = "/tmp/spark_resident.sock";
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_OK);
    endp.reserved0 = 1u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    endp.reserved0 = 0u;
    endp.tcp_port = 80u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    endp.tcp_port = 0u;
    endp.unix_socket_path = "";
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    memset(&endp, 0, sizeof(endp));
    endp.abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
    endp.descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
    endp.kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
    endp.tcp_host = "10.0.0.1";
    endp.tcp_port = 8080u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_OK);
    endp.tcp_port = 0u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    endp.tcp_port = 65536u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    endp.tcp_port = 65535u;
    endp.unix_socket_path = "/tmp/conflict.sock";
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
    endp.unix_socket_path = 0;
    endp.kind = 99u;
    assert(SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_INVALID_ARGUMENT);
}

int main(void) {
    test_nvrm_occupancy_boundaries();
    test_weightd_pacer_serving_and_refusal();
    test_resident_endpoint_validation();
    printf("test_sparkpipe_runtime_unit: PASS\n");
    return 0;
}
