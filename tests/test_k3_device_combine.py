#!/usr/bin/env python3
"""The stage runner's device collective reduces every rank's bf16 partial in fp32, in rank order, converting once.

The device collective's host round uses a registered fused combine when there is
one and otherwise adds the peers into a zeroed bf16 buffer one at a time, rounding
after every add (fifteen roundings at TP16). The stage runner runs every collective,
wide payloads included, on one device collective. It must register the fused
combine, and that combine must be the shared fixed-order fp32 rank sum, so every
rank converts the same fp32 total to bf16 once and all ranks hold identical bits.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "inference/runner/stage_runner.c"
KERNELS = ROOT / "model-families/common/include/sparkpipe/spark_tp_mesh_kernels.h"
SKL2_COLLECTIVE = ROOT / "skl2/kernels/collective.skl2"
COLLECTIVE = ROOT / "ring/transport/tp_device_collective_rounds.h"


def body(source, name):
    match = re.search(r"static SparkStatus " + name + r"\([^)]*\)\s*\{(.*?)\n\}", source, re.S)
    return match.group(1) if match else None


def braced_body(source, pattern):
    match = re.search(pattern, source, re.S)
    if match is None:
        return None
    start = match.end()
    depth = 1
    index = start
    while index < len(source) and depth > 0:
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
        index += 1
    return source[start:index - 1] if depth == 0 else None


def main():
    failures = []
    runner = RUNNER.read_text()
    fused = body(runner, "StageRunnerCombineSumRanksF32") or body(runner, "SrCombineRanksF32")
    if fused is None or "SparkTpLaunchSumRanksF32(" not in fused:
        failures.append("StageRunnerCombineSumRanksF32 does not launch the shared fp32 rank sum")
    if not re.search(r"device_config\.combine_fused_bf16_function\s*=\s*(?:StageRunnerCombineSumRanksF32|SrCombineRanksF32);", runner):
        failures.append("device_config does not register the fp32 fused combine")
    if "wide_config" in runner:
        failures.append("the runner still configures a second device collective")
    launcher = re.search(r"SparkTpLaunchSumRanksF32\((.*?)\n\}", KERNELS.read_text(), re.S)
    skl2_kernel = braced_body(SKL2_COLLECTIVE.read_text(), r"kernel\[256, 40\] tp_sum_ranks_f32\([^)]*\)\s*\{")
    rank_loop = (
        launcher is not None
        and "ALLREDUCESKL2_tp_sum_ranks_f32" in launcher.group(1)
        and skl2_kernel is not None
        and "unroll (s = 0..16)" in skl2_kernel
        and "if (s < source_count)" in skl2_kernel
        and "reg f32 acc_x = 0.0f;" in skl2_kernel and "reg f32 acc_y = 0.0f;" in skl2_kernel
        and "pack_bf16x2(acc_x, acc_y)" in skl2_kernel
    )
    if not rank_loop:
        failures.append("the shared rank sum is not an fp32 accumulation in rank order")
    combine = re.search(r"static inline SparkStatus tp_round_combine\([^)]*\)\s*\{(.*?)\n\}", COLLECTIVE.read_text(), re.S)
    combine = combine.group(1) if combine else None
    if combine is None or combine.find("combine_fused_bf16") < 0 or \
            combine.find("combine_fused_bf16") > combine.find("tp_combine_serial"):
        failures.append("the host round no longer prefers the fused combine over the serial bf16 adds")
    for failure in failures:
        print("FAIL " + failure)
    if failures:
        return 1
    print("PASS the stage runner's one device collective reduces in fp32 in rank order, converting once")
    return 0


if __name__ == "__main__":
    sys.exit(main())
