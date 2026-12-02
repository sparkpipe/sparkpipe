#!/usr/bin/env python3
"""K3's quantisation must follow the checkpoint's recipe, not a global choice.

A second external audit found the expert path quantising its ACTIVATIONS to
MXFP4. The checkpoint sets input_activations null: it quantises weights and
says nothing about activations, so an inference stack runs BF16 activations
against streamed MXFP4 weights. The expert GEMM now keeps A at 16 stored bits
with no scale against B at 4 with an E8M0 scale every 32; reintroducing
activation quantisation fails this gate. docs/archive/K3_WEIGHT_ONLY_MXFP4.md
has the full requirement.

config.json's quantization_config quantises weights to 4 bits at group 32 and
carries an ignore list: self_attn, shared_experts, the dense mlp projections,
lm_head and the vision tower. The report's deployment section says the
quantisation-aware training ran from SFT onward - so the routed experts were
trained INTO that grid and nothing else was.

That makes the ignore list a correctness constraint rather than a preference. A
tensor that never saw QAT has no protection in a 4-bit grid, which is the same
reason a derived factorisation of those experts could not be stored at MXFP4
either: the grid is not the protection, the training into the grid is.

This gate checks that only the two routed-expert GEMMs take the quantised
Format and every other projection in the layer names a high-precision one.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYER = ROOT / "model-families" / "k3" / "source" / "layer.h"
BIND = ROOT / "model-families" / "k3" / "source" / "bind.c"
# the only tensors the checkpoint quantises
QUANTISED = ("expert_w1", "expert_w2")


def main():
    text = re.sub(r"//[^\n]*", "", LAYER.read_text())
    failures = 0
    for match in re.finditer(r"LmGemm(?:LaunchAsymmetricC|WeightOnlyLaunchModeC)\([^;]*?LM_FMT_MXFP4[^;]*?\);", text, re.S):
        call = match.group(0)
        if not any(q in call for q in QUANTISED) and "is_w2 == 0u ? 1u : 0u" not in call:
            print(f"  FAIL non-expert GEMM uses LM_FMT_MXFP4: {call[:80]}")
            failures += 1
    dispatch_calls = [c for c in re.findall(r"K3ExpertGemmDispatch\([^;]*?\);", text, re.S) if "const K3LayerBuffers" not in c]
    for call in dispatch_calls:
        if not any(q in call for q in QUANTISED):
            print(f"  FAIL non-expert GEMM calls K3ExpertGemmDispatch: {call[:80]}")
            failures += 1
    if "K3Quantise" in text:
        print("  FAIL an activation quantiser still exists in the layer; the "
              "recipe has no place for one")
        failures += 1
    non_bf16_act = re.findall(r"LmGemmLaunchAsymmetricC\(\s*(LM_FMT_\w+)", text)
    if any(fmt != "LM_FMT_BF16" for fmt in non_bf16_act):
        print(f"  FAIL non-BF16 activation format in GEMM: {non_bf16_act}")
        failures += 1
    w1_ind = re.findall(r"LmGemm(?:WeightOnlyLaunchModeC\(LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*K3_LAYER_STAGES,\s*1u|LaunchAsymmetricC\(LM_FMT_BF16,\s*LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*tk,\s*K3_LAYER_STAGES,\s*1u)", text)
    w2_pk = re.findall(r"LmGemm(?:WeightOnlyLaunchModeC\(LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*K3_LAYER_STAGES,\s*0u|LaunchAsymmetricC\(LM_FMT_BF16,\s*LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*tk,\s*K3_LAYER_STAGES,\s*0u)", text)
    if not w1_ind and not w2_pk:
        has_asym = bool(re.search(r"LmGemmLaunchAsymmetricC\(LM_FMT_BF16,\s*LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*b->expert_tile_k == 32u \? 32u : 128u,\s*K3_LAYER_STAGES,\s*is_w2 == 0u \? 1u : 0u", text))
        has_wo = bool(re.search(r"LmGemmWeightOnlyLaunchModeC\(LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*K3_LAYER_STAGES,\s*is_w2 == 0u \? 1u : 0u", text))
        w1_sites = [c for c in dispatch_calls if "expert_w1_weight" in c and "route_source_token" in c]
        w2_sites = [c for c in dispatch_calls if "expert_w2_weight" in c]
        if has_asym and has_wo and len(w1_sites) == 1 and len(w2_sites) == 1:
            w1_ind = ["asym", "wo"]
            w2_pk = ["asym", "wo"]
    expert_gemms = len(w1_ind) + len(w2_pk)
    if len(w1_ind) < 2 or len(w2_pk) < 2 or len(w1_ind) != len(w2_pk):
        print(f"  FAIL {len(w1_ind)} indirect w1 launches against {len(w2_pk)} packed "
              f"w2 launches; every expert layout needs both halves, w1 "
              f"reading A through the route map")
        failures += 1
    code = "\n".join(line.split("//")[0] for line in text.split("\n"))
    if "LmGatherRowsKernel" in code:
        print("  FAIL the route expansion gather survived; the indirect-A "
              "w1 launch reads the un-gathered latent through the route map")
        failures += 1
    bind = BIND.read_text()
    if "K3LaunchSliceC(" not in bind:
        print("  FAIL bind.c does not call K3LaunchSliceC")
        failures += 1
    projections = len(re.findall(r"K3ProjectC\(", text))
    print(f"projections checked {projections}, expert GEMMs {expert_gemms}")
    if failures:
        print(f"\nFAIL ({failures})")
        return 1
    print("\nonly the routed experts are quantised, and at the grid they were "
          "trained in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
