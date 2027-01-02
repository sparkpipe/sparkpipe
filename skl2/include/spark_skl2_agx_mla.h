#ifndef SPARKPIPE_SKL2_AGX_MLA_H
#define SPARKPIPE_SKL2_AGX_MLA_H

#include <stdint.h>
#include <string.h>

enum {
    SPARK_AGX_M5U_CORES = 80u,
    SPARK_AGX_MLA_PART_U32 = 516u,
    SPARK_AGX_MLA_BOX_U32 = 289u,
    SPARK_AGX_MLA_BLK_U32_8B = 2336u,
    SPARK_AGX_MLA_BLK_U32_4B = 1184u,
    SPARK_AGX_MLA_CODEC_INT8 = 0u,
    SPARK_AGX_MLA_CODEC_FP8 = 1u,
    SPARK_AGX_MLA_CODEC_FP4 = 2u
};

typedef struct SparkAgxMlaSplitSpec {
    uint64_t cfg_packed;
    float sm_scale;
    uint32_t n_queries;
    uint32_t n_cand_blocks;
    uint32_t grid_x;
    uint32_t grid_y_splits;
    uint32_t reduce_grid_x;
    uint32_t total_part_u32;
    uint16_t target_agx_cores;
    uint16_t block_words_u32;
    uint8_t codec;
} SparkAgxMlaSplitSpec;

static inline uint64_t SparkAgxMlaPackCfg(uint32_t n_cand, uint32_t n_q, uint32_t sm_bits)
{
    uint64_t lo = (uint64_t)(n_cand & 0xFFFFu) | ((uint64_t)(n_q & 0xFFFu) << 16u);
    return lo | ((uint64_t)sm_bits << 32u);
}

static inline int32_t SparkAgxPlanSplit(SparkAgxMlaSplitSpec *spec)
{
    if (!spec || spec->n_queries == 0u || spec->n_cand_blocks == 0u)
        return -1;
    if (spec->n_cand_blocks > 65535u || spec->n_queries > 4095u)
        return -1;
    if (spec->codec > SPARK_AGX_MLA_CODEC_FP4)
        return -1;
    uint32_t gx = (spec->n_queries + 7u) >> 3u;
    uint32_t cores = spec->target_agx_cores != 0u ? (uint32_t)spec->target_agx_cores : SPARK_AGX_M5U_CORES;
    uint32_t sp = cores > gx ? ((cores + gx - 1u) / gx) : 1u;
    if (sp > spec->n_cand_blocks)
        sp = spec->n_cand_blocks;
    if (sp > 64u)
        sp = 64u;
    uint32_t sm_bits = 0u;
    memcpy(&sm_bits, &spec->sm_scale, sizeof(sm_bits));
    spec->grid_x = gx;
    spec->grid_y_splits = sp;
    spec->reduce_grid_x = spec->n_queries;
    spec->total_part_u32 = spec->n_queries * sp * SPARK_AGX_MLA_PART_U32;
    spec->block_words_u32 = (uint16_t)(spec->codec == SPARK_AGX_MLA_CODEC_FP4
        ? SPARK_AGX_MLA_BLK_U32_4B : SPARK_AGX_MLA_BLK_U32_8B);
    spec->cfg_packed = SparkAgxMlaPackCfg(spec->n_cand_blocks, spec->n_queries, sm_bits);
    return 0;
}

#endif
