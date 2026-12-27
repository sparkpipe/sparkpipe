#ifndef SPARKPIPE_SPARK_SKL2_HKV_MLA_H
#define SPARKPIPE_SPARK_SKL2_HKV_MLA_H

#include <stddef.h>
#include <stdint.h>

#define SPARK_HKV_BOX_BYTES 1156u
#define SPARK_HKV_BLOCK_DIRECT_BYTES 0x3000u
#define SPARK_HKV_PART_STRIDE_U32 516u

typedef struct SparkSkl2HkvBox {
    int8_t c_min[512], c_max[512], pe_min[64], pe_max[64];
    uint16_t c_scale_f16, pe_scale_f16;
} SparkSkl2HkvBox;

typedef struct SparkSkl2HkvBlockDirect {
    int8_t c_kv[8192], k_pe[1024];
    uint16_t c_scale_f16[16], pe_scale_f16[16];
    uint32_t token_slot_meta[16];
    uint8_t direct_pad[2944];
} SparkSkl2HkvBlockDirect;

typedef struct SparkHkvSplitReq {
    size_t n_queries;
    uint64_t n_cand_blocks;
    size_t target_cores;
    uintptr_t direct_aligned;
    uint32_t sm_scale_bits;
} SparkHkvSplitReq;

typedef struct SparkHkvSplitPlan {
    uint32_t grid_x, grid_y_splits, reduce_grid_x, total_part_u32;
    uint64_t cfg_packed;
    uint32_t agx_tile_lanes[8];
} SparkHkvSplitPlan;

static inline uint64_t hkv_mla_pack_cfg(
    uint32_t n_cand, uint32_t n_q, uintptr_t direct_al, uint32_t sm_bits) {
    return (uint64_t)(n_cand & 0xFFFFu) | ((uint64_t)(n_q & 0xFFFu) << 16u)
        | ((uint64_t)(direct_al != 0u ? 1u : 0u) << 28u) | ((uint64_t)sm_bits << 32u);
}

static inline int32_t hkv_mla_plan_splitk(const SparkHkvSplitReq *req, SparkHkvSplitPlan *out) {
    uint32_t gx = 0u, sp = 1u;
    if (!req || !out || req->n_queries == 0u || req->n_cand_blocks == 0u) {
        return -1;
    }
    gx = (uint32_t)((req->n_queries + 7u) >> 3u);
    if (req->target_cores > gx) {
        sp = (uint32_t)((req->target_cores + gx - 1u) / gx);
    }
    if (sp > req->n_cand_blocks) {
        sp = (uint32_t)req->n_cand_blocks;
    }
    if (sp > 64u) {
        sp = 64u;
    }
    out->grid_x = gx;
    out->grid_y_splits = sp;
    out->reduce_grid_x = (uint32_t)req->n_queries;
    out->total_part_u32 = (uint32_t)req->n_queries * sp * 516u;
    out->cfg_packed = hkv_mla_pack_cfg(
        (uint32_t)req->n_cand_blocks, (uint32_t)req->n_queries, req->direct_aligned, req->sm_scale_bits);
    return 0;
}

#endif
