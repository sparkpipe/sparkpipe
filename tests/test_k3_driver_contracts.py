#!/usr/bin/env python3
"""K3's driver-side contracts, gated as source.

Three contracts live in model-families/k3/source and nowhere else, and all are
the kind that compiles while it rots:

  1. THE BF16 KDA STATE OPTION FAILS CLOSED. The slot is 6 MiB of fp32 per
     sequence per layer, so the half-width option is the biggest batch lever
     in the model - and LmDeltaRuleKernel still addresses the pool as float.
     A flag that launches against a half-width pool does not crash; it
     mis-strides every head and sequence and decodes fluently. So the
     consumer flag must exist, the bind must propagate it, the pool
     arithmetic must be exactly half, and every launch path must refuse it
     until the kernel grows a bf16-store variant. Default off, and nothing
     in the tree may set it.

  2. NO HOST-DEVICE TRAFFIC BETWEEN LAUNCHES. The layer, slice, engine and
     bind sources enqueue work on the caller's stream and never name a
     synchronising, allocating or copying CUDA call: the runner owns memory
     and completion, and a sync inside the layer path would serialise every
     launch.

  3. THE PACK V2 BIND IS THE ONLY BIND. The pack emits the fused
     kda_qkv_beta_weight, the standalone decay_down and the full-rank gate
     per KDA layer, and interleaved expert weight+scale streams; the V1
     per-projection tensors do not exist. So the stale fields must be gone
     from both structs, the bind must propagate the fused tensors, the
     interleave flag and its tile_k, the KDA projection block must be
     exactly three wide GEMMs on the normed input plus the one section
     split, and the routed experts must DISPATCH the interleaved stream
     through the interleaved weight-only GEMMs at both tile_k 128 and 32 -
     no far-plane scale descriptor may survive, because the scales are
     co-tiled with the payload.

The gather/indirect-A contract is landed: the w1 expert GEMM reads A rows
through route_source_token, so the gather launch and its buffer are gone.
tests/test_k3_layer_host.py runs the layer and observes which launches the
interleave flag reaches.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K3 = ROOT / "model-families" / "k3" / "source"


def defines(*paths):
    text = "\n".join(p.read_text() for p in paths).replace("\\\n", " ")
    values = {}
    for name, value in re.findall(r"#define (K3_\w+)[ \t]+([^\n]+)", text):
        expression = re.sub(r"\(u?int\d+_t\)", "", value.strip())
        expression = re.sub(r"(?<=\d)ull|(?<=\d)u", "", expression)
        expression = re.sub(r"K3_\w+",
                            lambda m: str(values.get(m.group(0), 0)),
                            expression)
        try:
            values[name] = int(eval(expression))
        except Exception:
            pass
    return values


def function_body(text, name):
    """One top-level function body, braces balanced."""
    match = re.search(r"static (?:inline )?int32_t " + name + r"\(", text)
    if match is None:
        return ""
    index = text.find("{", match.end())
    depth, cursor = 1, index + 1
    while cursor < len(text) and depth:
        if text[cursor] == "{":
            depth += 1
        elif text[cursor] == "}":
            depth -= 1
        cursor += 1
    return text[index:cursor]


def main():
    config = defines(K3 / "generated_config.h", K3 / "config.h")
    layer = (K3 / "layer.h").read_text()
    slice_ = (K3 / "slice.h").read_text()
    failures = 0

    # -- the slot arithmetic: fp32 slot, and the option is exactly half -------
    heads = config.get("K3_KDA_HEADS", 0)
    slot = config.get("K3_KDA_STATE_SLOT_BYTES", 0)
    slot_bf16 = config.get("K3_KDA_STATE_SLOT_BYTES_BF16", 0)
    expect = heads * config.get("K3_KDA_KEY_DIM", 0) \
        * config.get("K3_KDA_VALUE_DIM", 0) * 4
    if slot != expect or slot_bf16 * 2 != slot or slot_bf16 == 0:
        print(f"  FAIL state slot {slot}, bf16 {slot_bf16}, expected "
              f"{expect} and exactly half")
        failures += 1

    # -- the flag exists on both structs and the bind propagates it -----------
    if not re.search(r"\buint32_t\b[^;]*\bkda_state_bf16\b", layer):
        print("  FAIL K3LayerBuffers lost the bf16-state flag")
        failures += 1
    if not re.search(r"\buint32_t\b[^;]*\bkda_state_bf16\b", slice_):
        print("  FAIL K3SliceState lost the bf16-state flag")
        failures += 1
    if not re.search(r"\b(?:buffers|b)->kda_state_bf16 = (?:state|st)->kda_state_bf16;", slice_):
        print("  FAIL the bind no longer propagates the state dtype flag")
        failures += 1
    if not re.search(r"K3_KDA_RANK_STATE_SLOT_BYTES\((?:state|st)->kda_rank_heads,\s*(?:state|st)->kda_state_bf16\)", slice_):
        print("  FAIL the bind does not stride the pool by the flag; a pool "
              "bound at one width and launched at another aliases sequences")
        failures += 1

    # -- every launch path REFUSES the flag while the kernel is fp32-only -----
    for name, text, where in (
            ("layer.h", layer, "K3LayerKdaC"),
            ("slice.h", slice_, "K3FoldAcceptedC")):
        if not re.search(
                r"kda_state_bf16 != 0u[^;\n]*\)\s*(?:return\(?LM_LAUNCH_ERR_SHAPE\)?|SPARK_FAIL\(LM_LAUNCH_ERR_SHAPE\))",
                text):
            print(f"  FAIL {name}: {where} does not fail closed on the "
                  f"bf16-state flag; the delta kernel addresses the pool as "
                  f"float and a launched flag mis-strides every head")
            failures += 1

    # -- default off: the only assignment is the bind's propagation -----------
    for name in ("layer.h", "slice.h", "bind.c", "unity.c"):
        text = re.sub(r"//[^\n]*", "", (K3 / name).read_text())
        for match in re.finditer(r"kda_state_bf16\s*=\s*([^;\n]+);", text):
            value = match.group(1).strip()
            if value not in ("state->kda_state_bf16", "st->kda_state_bf16"):
                print(f"  FAIL {name} sets kda_state_bf16 to {value!r}; the "
                      f"option is admission-time and off by default, and no "
                      f"driver source may turn it on while launches refuse it")
                failures += 1

    for name in ("layer.h", "slice.h", "bind.c", "unity.c"):
        text = re.sub(r"//[^\n]*", "", (K3 / name).read_text())
        for call in ("Memcpy", "Malloc", "Free", "StreamSynchronize",
                     "DeviceSynchronize", "MemcpyAsync"):
            call = next((prefix + call for prefix in ("cuda", "SparkGpu") if prefix + call in text), None)
            if call is not None:
                print(f"  FAIL {name} names {call}; the layer path only "
                      f"enqueues launches, the runner owns memory and "
                      f"completion")
                failures += 1

    if re.search(r"LmGatherRowsKernel|route_gather_bf16",
                 re.sub(r"//[^\n]*", "", layer)):
        print("  FAIL the route gather survived; the grouped GEMM stages A "
              "rows through route_source_token, so the packed copy is a "
              "double touch")
        failures += 1
    stripped = re.sub(r"//[^\n]*", "", layer)
    moe = "".join(function_body(stripped, name) for name in
                  ("K3ExpertGemmDispatch", "K3LayerLatentMoeC", "K3LatentMoe", "K3LayerMoeRouteC", "K3MoeRoute", "K3LayerMoeWeightedC", "K3MoeWeighted"))
    has_direct_map = "gemm.source_row_map = b->route_source_token;" in moe
    has_dispatch_map = ("gemm.source_row_map = src_map;" in moe and
                        re.search(r"K3ExpertGemmDispatch\([^;]*b->expert_w1_weight[^;]*b->route_source_token", moe) is not None)
    if not (has_direct_map or has_dispatch_map):
        print("  FAIL the w1 launch does not read A rows through "
              "route_source_token; the map the route build writes is exactly "
              "the indirect-A consumer contract")
        failures += 1
    if not re.search(r"LmGemmWeightOnlyLaunchModeC\(LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*K3_LAYER_STAGES,\s*(?:1u|is_w2 == 0u \? 1u : 0u),", moe):
        print("  FAIL the w1 expert GEMM is not the indirect launch; without "
              "INDIRECT_A the source_row_map word is refused by the launcher")
        failures += 1

    for stale in ("kda_q_weight", "kda_q_scale", "kda_k_weight", "kda_k_scale",
                  "kda_v_weight", "kda_v_scale", "kda_beta_weight",
                  "kda_gate_down_weight",
                  "expert_w1_scale", "expert_w2_scale"):
        for name, text in (("layer.h", layer), ("slice.h", slice_)):
            if re.search(r"\b" + stale + r"\b", text):
                print(f"  FAIL {name} still names {stale}; pack V2 does not "
                      f"emit it - the fused tensors are the only bind")
                failures += 1
    for field in ("kda_qkv_beta_weight", "kda_decay_down_weight",
                  "kda_gate_weight"):
        if not re.search(r"\bconst void\s*\*[^;]*\b" + field + r"\b", layer):
            print(f"  FAIL K3LayerBuffers lost {field}")
            failures += 1
        if (f"buffers->{field} = weights->{field};" not in slice_ and
                f"K3_BF({field});" not in slice_ and "offsetof(K3LayerBuffers, attn_norm_weight)" not in slice_):
            print(f"  FAIL the bind no longer propagates {field}; a layer "
                  f"would project through a stale pointer")
            failures += 1
    for field in ("expert_interleave", "expert_tile_k"):
        if (f"buffers->{field} = weights->{field};" not in slice_ and
                f"K3_BF({field});" not in slice_ and "offsetof(K3LayerBuffers, attn_norm_weight)" not in slice_):
            print(f"  FAIL the bind no longer propagates {field}; an "
                  f"interleaved pack would launch the wrong GEMM layout")
            failures += 1

    kda = (function_body(re.sub(r"//[^\n]*", "", layer), "K3LayerKdaProjectC") or function_body(re.sub(r"//[^\n]*", "", layer), "K3KdaProject"))
    wide = len(re.findall(r"K3ProjectC\(b,\s*b->normed_bf16", kda))
    if wide != 3:
        print(f"  FAIL {wide} projection GEMMs read normed_bf16 in K3LayerKda; "
              f"the released checkpoint keeps qkv_beta fused with "
              f"decay_down standalone and the full-rank gate (docs/archive/"
              f"K3_GATE_RECONCILIATION.md), so exactly three wide GEMMs run")
        failures += 1
    if len(re.findall(r"K3Skl2_k3_split_fused_proj_256\(", kda)) != 1:
        print("  FAIL the fused projections lost their section split; every "
              "consumer reads dense rows, so the wide GEMM needs the split")
        failures += 1
    if not re.search(r"\buint16_t\s*\*[^;]*\bfused_qkvb_bf16\b", layer):
        print("  FAIL K3LayerBuffers lost the fused_qkvb_bf16 wide scratch")
        failures += 1

    dispatch = function_body(stripped, "K3ExpertGemmDispatch")
    weighted = (function_body(stripped, "K3LayerMoeWeightedC") or function_body(stripped, "K3MoeWeighted"))
    has_unified_interleave = (
        re.search(
            r"if \( b->expert_interleave != 0u \)\s*\n?\s*return LmGemmLaunchAsymmetricC\(LM_FMT_BF16,\s*LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*b->expert_tile_k == 32u \? 32u : 128u,\s*K3_LAYER_STAGES,\s*is_w2 == 0u \? 1u : 0u,\s*SPARK_ACTIVATION_CODEC_NONE,\s*1u",
            dispatch, re.S) is not None
        and "K3ExpertGemmDispatch(b, b->expert_w1_weight" in weighted
        and "K3ExpertGemmDispatch(b, b->expert_w2_weight" in weighted
    )
    if not has_unified_interleave:
        branches = re.findall(
            r"if \( b->expert_interleave != 0u \)\s*\{(.*?)\n\t\}",
            weighted, re.S)
        launches = [re.findall(r"LmGemmLaunchAsymmetricC\(LM_FMT_BF16,\s*LM_FMT_MXFP4,\s*K3_LAYER_TILE_N,\s*tk,\s*K3_LAYER_STAGES,\s*([01])u,\s*SPARK_ACTIVATION_CODEC_NONE,\s*1u",
                               branch) for branch in branches]
        want = [["1"], ["0"]]
        if launches != want or not all("b->expert_tile_k == 32u ? 32u : 128u" in branch for branch in branches):
            print(f"  FAIL the interleave flag does not dispatch w1 and w2 to the "
                  f"interleaved weight-only GEMMs at tile_k 32 and 128: {launches}")
            failures += 1
        if any("LM_LAUNCH_ERR" in branch for branch in branches):
            print("  FAIL an interleaved branch returns a launch error; the pack "
                  "V2 interleave is the only expert layout and must launch")
            failures += 1
    if "LmScaleTensorBlockUe8m0" in re.sub(r"//[^\n]*", "", layer):
        print("  FAIL a far-plane scale descriptor survives; pack V2 co-tiles "
              "the scales with the payload and the interleaved GEMMs decode "
              "them in the load")
        failures += 1

    if failures:
        print(f"\nFAIL ({failures})")
        return 1
    print("\nthe bf16 state option is wired, refused, and off; the layer "
          "path only enqueues; the gather is deleted and the map feeds the "
          "GEMM; the interleaved experts dispatch at tile_k 32 and 128")
    return 0


if __name__ == "__main__":
    sys.exit(main())
