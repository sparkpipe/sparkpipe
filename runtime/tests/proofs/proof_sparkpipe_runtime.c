#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "runtime/device/nvrm/nvrm_occupancy.h"
#include "sparkpipe/spark_model_resident_endpoint.h"
#include "sparkpipe/spark_weightd_pacer.h"

typedef struct SimClock {
    uint64_t now_ns;
    uint64_t slept_ns;
} SimClock;

static uint64_t sim_clock_read(void *ctx) {
    SimClock *clk = (SimClock *)ctx;
    return clk->now_ns;
}

static void sim_clock_sleep(void *ctx, uint64_t delta_ns) {
    SimClock *clk = (SimClock *)ctx;
    clk->slept_ns += delta_ns;
    clk->now_ns += delta_ns;
}

static int32_t proof_runtime_occupancy_lattice(uint64_t *checks) {
    const char *cited = "E11 E12 E13";
    SparkNvrmOccupancyLimits lim;
    uint32_t threads;
    (void)cited;
    lim.warps_per_sm = 48u;
    lim.registers_per_sm = SPARK_NVRM_OCCUPANCY_REGISTERS_PER_SM;
    lim.blocks_per_sm = SPARK_NVRM_OCCUPANCY_BLOCKS_PER_SM;
    lim.shared_per_sm = SPARK_NVRM_OCCUPANCY_SHARED_PER_SM;
    lim.register_unit = SPARK_NVRM_OCCUPANCY_REGISTER_UNIT;
    lim.shared_unit = SPARK_NVRM_OCCUPANCY_SHARED_UNIT;
    for (threads = 32u; threads <= 2048u; threads += 32u) {
        uint32_t blocks = SparkNvrmOccupancy(&lim, threads, 40u, 4096u);
        uint32_t warps = threads / 32u;
        (*checks) += 1u;
        if (blocks > lim.blocks_per_sm || blocks * warps > lim.warps_per_sm) {
            return 0;
        }
        if (warps > lim.warps_per_sm && blocks != 0u) {
            return 0;
        }
    }
    return 1;
}

static int32_t proof_runtime_pacer_and_endpoint(uint64_t *checks) {
    const char *cited = "E11 E12 E13";
    SimClock clk = {1000u, 0u};
    SparkWeightdPacer pacer;
    SparkModelResidentEndpoint endp;
    uint32_t step;
    (void)cited;
    if (SparkWeightdPacerInitialize(&pacer, 1000000000ULL, sim_clock_read, sim_clock_sleep, &clk) != SPARK_STATUS_OK) {
        return 0;
    }
    for (step = 0u; step < 8u; ++step) {
        uint64_t prev_next = pacer.next_ns;
        if (SparkWeightdPacerTake(&pacer, 500u, 1u) != SPARK_STATUS_OK) {
            return 0;
        }
        (*checks) += 1u;
        if (pacer.next_ns < prev_next || pacer.paced_bytes != (uint64_t)(step + 1u) * 500u) {
            return 0;
        }
    }
    memset(&endp, 0, sizeof(endp));
    endp.abi_version = SPARK_MODEL_RESIDENT_ENDPOINT_ABI_VERSION;
    endp.descriptor_bytes = SPARK_MODEL_RESIDENT_ENDPOINT_BYTES;
    endp.kind = SPARK_MODEL_RESIDENT_ENDPOINT_KIND_TCP;
    endp.tcp_host = "127.0.0.1";
    endp.tcp_port = 65535u;
    (*checks) += 1u;
    return SparkModelResidentEndpointValidate(&endp) == SPARK_STATUS_OK ? 1 : 0;
}

int main(void) {
    uint64_t checks = 0u;
    if (!proof_runtime_occupancy_lattice(&checks)) {
        return 1;
    }
    if (!proof_runtime_pacer_and_endpoint(&checks)) {
        return 2;
    }
    printf("RUNTIME_FAMILY_E_PROVED checks=%" PRIu64 " E11 E12 E13\n", checks);
    return 0;
}
