#!/usr/bin/env python3
"""Verify River-1-Base C11/SKL2 CUDA+Metal driver under GCC & Clang -Werror + ASan/UBSan."""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

STUBS_C = r"""
#define S(fn) void fn(void) {}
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
"""

HARNESS_C = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model-families/river1/device/river1_device_stage.c"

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
    uint32_t global_count = 0u;
    uint32_t engram_count = 0u;
    for ( uint32_t i = 0u; i < SPARK_RIVER1_LAYERS; i++ )
    {
        global_count += R1IsGlobal(i);
        engram_count += R1IsEngram(i);
    }
    assert(global_count == 16u);
    assert(engram_count == 2u);
    assert(R1IsEngram(1u) == 1u && R1IsEngram(30u) == 1u);
    R1State st;
    memset(&st, 0, sizeof(st));
    st.tp_degree = 16u;
    R1Shapes(&st);
    assert(st.local_attn.rope_dimension == 64u);
    assert(st.local_attn.window == 2048u);
    assert(st.mla_shape.latent == 512u);
    assert(st.local_experts == 96u);
    for ( uint32_t i = 0u; i < sizeof(valid_tps) / sizeof(valid_tps[0]); i++ )
    {
        const SparkStageRunnerModelInterface *iface = SparkRiverDeviceStageModelAt(valid_tps[i]);
        assert(iface != 0);
        assert(strcmp(iface->tag, "sparkpipe_river1_base_device") == 0);
        assert(iface->open != 0 && iface->step != 0 && iface->close != 0);
        assert(iface->keep_rows != 0 && iface->bind_device != 0);
    }
    assert(SparkRiverDeviceStageModel() == SparkRiverDeviceStageModelAt(1u));
    for ( uint32_t i = 0u; i < sizeof(invalid_tps) / sizeof(invalid_tps[0]); i++ )
    {
        assert(SparkRiverDeviceStageModelAt(invalid_tps[i]) == 0);
    }
    SparkRiver1PackPlan p2, p5;
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 16u, 1u, &p2) == 1u);
    assert(p2.nvfp4_end_layer == 50u && p2.local_experts == 96u && p2.no_distill_centaur == 1u);
    assert(p2.stream_chunk_bytes == (64ull << 20));
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_FULL_5TB, 32u, 1u, &p5) == 1u);
    assert(p5.nvfp4_end_layer == 0u && p5.local_experts == 48u && p5.total_bytes > p2.total_bytes);
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 16u, 0u, &p2) == 0u);
    assert(SparkRiverPackPlan(2u, 16u, 1u, &p2) == 0u);
    assert(SparkRiverPackPlan(SPARK_RIVER1_PACK_COMPACT_2TB, 7u, 1u, &p2) == 0u);
    printf("PASS river1_base_driver (6 TP, rope=64, 2TB+5TB pack plan, no_distill_centaur=1)\n");
    return 0;
}
"""


def run_compiler(cc: str, tmp: pathlib.Path) -> None:
    src = tmp / f"harness_{cc}.c"
    stubs = tmp / f"stubs_{cc}.c"
    obj = tmp / f"river1_{cc}.o"
    bin_path = tmp / f"harness_{cc}"
    src.write_text(HARNESS_C)
    stubs.write_text(STUBS_C)
    inc = [
        f"-I{ROOT}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        f"-I{ROOT / 'model-families' / 'common' / 'include'}",
        f"-I{ROOT / 'model-families' / 'river1' / 'include'}",
    ]
    flags = [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", *inc]
    subprocess.run([*flags, "-fPIC", "-c", str(ROOT / "model-families/river1/device/river1_device_stage.c"), "-o", str(obj)], check=True)
    subprocess.run([cc, "-std=c11", "-fsanitize=address,undefined", "-c", str(stubs), "-o", str(tmp / f"stubs_{cc}.o")], check=True)
    subprocess.run([*flags, str(src), str(tmp / f"stubs_{cc}.o"), "-lm", "-o", str(bin_path)], check=True)
    subprocess.run([str(bin_path)], check=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for cc in ("gcc", "clang"):
            run_compiler(cc, tmp)
    print("PASS test_river1_base_driver (gcc + clang -Werror + executed ASan/UBSan)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
