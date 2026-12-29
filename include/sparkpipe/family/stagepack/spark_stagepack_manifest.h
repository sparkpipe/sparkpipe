#pragma once

#include "sparkpipe/family/stagepack/spark_stagepack_wire.h"
#include "sparkpipe/spark_error_site.h"
#include "sparkpipe/spark_expert_planes.h"
#include "sparkpipe/spark_weightd_manifest.h"

static inline SparkStatus spw_manifest_check(
    const SparkStagePackWireEntry *entries,
    uint32_t count,
    uint32_t w1_kind,
    uint32_t w2_kind,
    const SparkWeightdManifest *mf)
{
    uint64_t cov = 0u;
    if (!mf || (count != 0u && !entries))
        SPARK_FAIL(SPARK_STATUS_INVALID_ARGUMENT);
    for (uint32_t i = 0u; i < count; ++i) {
        const SparkStagePackWireEntry *e = &entries[i];
        if (e->tensor_kind != w1_kind && e->tensor_kind != w2_kind) {
            continue;
        }
        SparkStatus st = SparkExpertPlanesCovered(mf, e->tensor_kind, e->layer_index,
            e->weight_codec, e->scale_encoding, e->group_count,
            e->payload_offset, e->payload_bytes, e->scale_offset, e->scale_bytes, &cov);
        if (st != SPARK_STATUS_OK) {
            return st;
        }
    }
    if (cov != mf->range_count) {
        SPARK_FAIL(SPARK_STATUS_SCHEMA_ERROR);
    }
    return SPARK_STATUS_OK;
}
