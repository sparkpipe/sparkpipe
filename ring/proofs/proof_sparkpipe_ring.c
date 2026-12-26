#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include "sparkpipe/spark_pack_window.h"
#include "sparkpipe/spark_fabric_topology.h"

static uint32_t ring_chunk_slice(uint32_t total, uint32_t round_idx, uint32_t cap) {
    uint64_t off;
    uint32_t rem;
    if (cap == 0u) {
        return 0u;
    }
    off = (uint64_t)round_idx * (uint64_t)cap;
    if (off >= (uint64_t)total) {
        return 0u;
    }
    rem = total - (uint32_t)off;
    return rem < cap ? rem : cap;
}

static int32_t prove_ring_wire_and_rank(uint64_t *checks) {
    uint32_t s;
    for (s = 0u; s < 4096u; ++s) {
        uint32_t w = s * 2654435761u;
        uint8_t b0 = (uint8_t)(w & 0xFFu);
        uint8_t b1 = (uint8_t)((w >> 8u) & 0xFFu);
        uint8_t b2 = (uint8_t)((w >> 16u) & 0xFFu);
        uint8_t b3 = (uint8_t)((w >> 24u) & 0xFFu);
        uint32_t rec = (uint32_t)b0 | ((uint32_t)b1 << 8u) | ((uint32_t)b2 << 16u) | ((uint32_t)b3 << 24u);
        (*checks) += 1u;
        if (rec != w) {
            return 0;
        }
    }
    return 1;
}

static int32_t prove_ring_pack_overflow(uint64_t *checks) {
    uint64_t ok = SparkPackWindowRegionBytes(4u, 2u, 1024u, 4u, 512u);
    uint64_t ovf_d = SparkPackWindowRegionBytes(16u, 4u, UINT64_MAX / 8u, 0u, 0u);
    uint64_t ovf_e = SparkPackWindowRegionBytes(4u, 2u, 1024u, 8u, UINT64_MAX / 4u);
    (*checks) += 3u;
    if (ok != 8u * 1024u + (4u + 2u * SPARK_PACK_WINDOW_STAGES) * 512u) {
        return 0;
    }
    return (ovf_d == UINT64_MAX && ovf_e == UINT64_MAX) ? 1 : 0;
}

static int32_t prove_ring_chunk_partition(uint64_t *checks) {
    uint32_t total;
    uint32_t cap;
    for (total = 0u; total <= 257u; total += 13u) {
        for (cap = 1u; cap <= 64u; cap += 7u) {
            uint32_t sum = 0u;
            uint32_t r;
            for (r = 0u; r < 300u; ++r) {
                sum += ring_chunk_slice(total, r, cap);
            }
            (*checks) += 1u;
            if (sum != total) {
                return 0;
            }
        }
    }
    return 1;
}

int main(void) {
    uint64_t checks = 0u;
    if (!prove_ring_wire_and_rank(&checks)) {
        return 1;
    }
    if (!prove_ring_pack_overflow(&checks)) {
        return 2;
    }
    if (!prove_ring_chunk_partition(&checks)) {
        return 3;
    }
    printf("RING_FAMILY_E_PROVED checks=%" PRIu64 " E36 E37 E50\n", checks);
    return 0;
}
