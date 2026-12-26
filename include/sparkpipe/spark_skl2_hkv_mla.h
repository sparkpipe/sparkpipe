#ifndef SPARKPIPE_SPARK_SKL2_HKV_MLA_H
#define SPARKPIPE_SPARK_SKL2_HKV_MLA_H

#include <stddef.h>
#include <stdint.h>

#define SPARK_HKV_DC_DIM 512u
#define SPARK_HKV_PE_DIM 64u
#define SPARK_HKV_HEAD_DIM 576u
#define SPARK_HKV_BLOCK_TOKENS 16u
#define SPARK_HKV_BOX_BYTES 1156u
#define SPARK_HKV_BLOCK_RAW_BYTES 9344u
#define SPARK_HKV_BLOCK_DIRECT_BYTES 12288u
#define SPARK_HKV_PART_STRIDE_U32 516u
#define SPARK_HKV_Q_TILE_AGX 8u

typedef struct SparkSkl2HkvBox {
    int8_t c_min[SPARK_HKV_DC_DIM];
    int8_t c_max[SPARK_HKV_DC_DIM];
    int8_t pe_min[SPARK_HKV_PE_DIM];
    int8_t pe_max[SPARK_HKV_PE_DIM];
    uint16_t c_scale_f16;
    uint16_t pe_scale_f16;
} SparkSkl2HkvBox;

typedef struct SparkSkl2HkvBlockDirect {
    int8_t c_kv[SPARK_HKV_BLOCK_TOKENS * SPARK_HKV_DC_DIM];
    int8_t k_pe[SPARK_HKV_BLOCK_TOKENS * SPARK_HKV_PE_DIM];
    uint16_t c_scale_f16[SPARK_HKV_BLOCK_TOKENS];
    uint16_t pe_scale_f16[SPARK_HKV_BLOCK_TOKENS];
    uint32_t token_slot_meta[SPARK_HKV_BLOCK_TOKENS];
    uint8_t direct_pad[SPARK_HKV_BLOCK_DIRECT_BYTES - SPARK_HKV_BLOCK_RAW_BYTES];
} SparkSkl2HkvBlockDirect;

typedef struct SparkHkvSplitReq {
    size_t n_queries;
    uint64_t n_cand_blocks;
    size_t target_cores;
    uintptr_t direct_aligned;
    uint32_t sm_scale_bits;
} SparkHkvSplitReq;

typedef struct SparkHkvSplitPlan {
    uint32_t grid_x;
    uint32_t grid_y_splits;
    uint32_t reduce_grid_x;
    uint32_t total_part_u32;
    uint64_t cfg_packed;
    uint32_t agx_tile_lanes[SPARK_HKV_Q_TILE_AGX];
} SparkHkvSplitPlan;

static inline uint64_t hkv_mla_pack_cfg(
    uint32_t n_cand_blocks, uint32_t n_queries, uint32_t direct_aligned, uint32_t sm_scale_bits) {
    uint64_t lo = (uint64_t)(n_cand_blocks & 0xFFFFu)
        | ((uint64_t)(n_queries & 0xFFFu) << 16u)
        | ((uint64_t)(direct_aligned != 0u ? 1u : 0u) << 28u);
    return lo | ((uint64_t)sm_scale_bits << 32u);
}

static inline int32_t hkv_mla_plan_splitk(const SparkHkvSplitReq *req, SparkHkvSplitPlan *out_plan) {
    uint32_t gx = 0u;
    uint32_t splits = 1u;
    if (req == NULL || out_plan == NULL || req->n_queries == 0u || req->n_cand_blocks == 0u) {
        return -1;
    }
    gx = ((uint32_t)req->n_queries + SPARK_HKV_Q_TILE_AGX - 1u) / SPARK_HKV_Q_TILE_AGX;
    if ((uint32_t)req->target_cores > gx) {
        splits = ((uint32_t)req->target_cores + gx - 1u) / gx;
    }
    if (splits > (uint32_t)req->n_cand_blocks) {
        splits = (uint32_t)req->n_cand_blocks;
    }
    if (splits > 64u) {
        splits = 64u;
    }
    out_plan->grid_x = gx;
    out_plan->grid_y_splits = splits;
    out_plan->reduce_grid_x = (uint32_t)req->n_queries;
    out_plan->total_part_u32 = (uint32_t)req->n_queries * splits * SPARK_HKV_PART_STRIDE_U32;
    out_plan->cfg_packed = hkv_mla_pack_cfg(
        (uint32_t)req->n_cand_blocks, (uint32_t)req->n_queries,
        (uint32_t)(req->direct_aligned != 0u ? 1u : 0u), (uint32_t)req->sm_scale_bits);
    return 0;
}

#endif
