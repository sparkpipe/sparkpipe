#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sparkpipe/spark_river1_device_stage.h"

#define S(fn) void fn(void); void fn(void) {}
S(SparkDeviceAttentionRopePrepare) S(SparkDeviceLatentRopeInit) S(SparkDeviceLayerDispatch)
S(SparkDeviceStageAllocate) S(SparkDeviceStageAllReduce) S(SparkDeviceStageAttachKv)
S(SparkDeviceStageBindWeightd) S(SparkDeviceStageClose) S(SparkDeviceStageExpectConfig)
S(SparkDeviceStageGeometry) S(SparkDeviceStageKeepRelocate) S(SparkDeviceStageKeepTables)
S(SparkDeviceStageLane) S(SparkDeviceStageLayerDone) S(SparkDeviceStageManifestCheck)
S(SparkDeviceStageNoteRouted) S(SparkDeviceStageOpen) S(SparkDeviceStagePaged)
S(SparkDeviceStagePlan) S(SparkDeviceStageProbeBuffers) S(SparkDeviceStageRecurrent)
S(SparkDeviceStageRecurrentCopy) S(SparkDeviceStageRefuse) S(SparkDeviceStageReport)
S(SparkDeviceStageReserve) S(SparkDeviceStageResetSlot) S(SparkDeviceStageSideband)
S(SparkDeviceStageStepTables) S(SparkOpsAttentionScratchBytes) S(SparkOpsDispatch)
S(SparkPackConfigU32) S(SparkStageBindTensor) S(SparkStageLayerTensor)
S(SparkStageLayerWeight) S(SparkTensorSlice)

int main(void)
{
    const uint32_t valid_tps[] = { 1u, 2u, 4u, 8u, 16u, 32u };
    const uint32_t invalid_tps[] = { 0u, 3u, 5u, 7u, 12u, 64u };
    assert(SPARK_RIVER1_NO_DISTILL_CENTAUR == 1u);
    assert(SPARK_RIVER1_BOS_TOKEN_ID == 128000u);
    assert(SPARK_RIVER1_LAYERS == 62u);
    assert(SPARK_RIVER1_HIDDEN == 8192u);
    assert(SPARK_RIVER1_VOCAB == 128256u);
    assert(SPARK_RIVER1_EXPERTS == 1536u);
    assert(SPARK_RIVER1_TOP_K == 16u);
    assert(SPARK_RIVER1_STREAMS == 4u);
    assert(SPARK_RIVER1_ENGRAM_L0 == 1u && SPARK_RIVER1_ENGRAM_L1 == 30u);
    for (uint32_t i = 0u; i < sizeof(valid_tps) / sizeof(valid_tps[0]); ++i) {
        const SparkStageRunnerModelInterface *iface = SparkRiverDeviceStageModelAt(valid_tps[i]);
        assert(iface != NULL);
        assert(strcmp(iface->tag, "sparkpipe_river1_base_device") == 0);
        assert(iface->open != NULL && iface->step != NULL && iface->close != NULL);
        assert(iface->keep_rows != NULL && iface->bind_device != NULL);
    }
    assert(SparkRiverDeviceStageModel() == SparkRiverDeviceStageModelAt(1u));
    for (uint32_t i = 0u; i < sizeof(invalid_tps) / sizeof(invalid_tps[0]); ++i) {
        assert(SparkRiverDeviceStageModelAt(invalid_tps[i]) == NULL);
    }
    SparkRiver1PackPlan p2;
    SparkRiver1PackPlan p5;
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 16u, 1u, &p2) == 1u);
    assert(p2.nvfp4_end_layer == 50u && p2.local_experts == 96u && p2.no_distill_centaur == 1u);
    assert(p2.stream_chunk_bytes == (64ull << 20));
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_FULL_5TB, 32u, 1u, &p5) == 1u);
    assert(p5.nvfp4_end_layer == 0u && p5.local_experts == 48u && p5.total_bytes > p2.total_bytes);
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 16u, 0u, &p2) == 0u);
    assert(SparkRiverPackPlan(2u, 16u, 1u, &p2) == 0u);
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 7u, 1u, &p2) == 0u);
    printf("PASS test_river1_base_driver (pure C11, 6 TP, 2TB+5TB pack plan, no_distill_centaur=1)\n");
    return 0;
}
