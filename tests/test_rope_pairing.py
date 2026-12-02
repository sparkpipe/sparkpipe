#!/usr/bin/env python3
"""Each model must rotate with the convention its checkpoint was trained under.

Both conventions are called "rope". Half-split pairs element i with
i + rope_dim/2; interleaved pairs 2i with 2i+1, the view_as_complex layout. They
are different rotations of the same vector, so serving a checkpoint under the
wrong one produces text that is fluent and positionally wrong - no crash, no
NaN, nothing a shape check would catch.

kernels/attn.cuh carried a comment warning about exactly this and a single
hardcoded convention, which was correct until a model needed the other one.
DeepSeek V4 encodes interleaved pairs to match its released checkpoint.

This gate pins the instantiation to the documented convention per model. The
expectations below cite where each comes from, because a table of expectations
with no provenance is just a second place to be wrong.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# model -> (pairing, source of the claim)
EXPECTED = {
    "glm5_2": ("LM_ROPE_INTERLEAVED",
                "zai-org/GLM-5.2 config: rope_interleave and "
                "indexer_rope_interleave are true"),
    "mimo_2_5": ("LM_ROPE_HALF_SPLIT", "MiMo 2.5"),
    # K3 applies NO rope. modeling_kimi_linear.py sets rotary_emb = None, asserts
    # use_nope, and splits q_rot/k_rot out only to concatenate them back
    # unrotated. Position is carried by KDA's decay instead, which is how it
    # reaches 1M tokens without RoPE rescaling. A pairing expectation here
    # would assert a convention for a rotation that never happens.
    "kimi_k3": (None, "NoPE - no rotation on any layer"),
}

SOURCES = {"kimi_k3": ROOT / "model-families" / "k3" / "source"}

ROPE_CALL = re.compile(r"LmRope(?:PerHead|Yarn)?(?:Kernel\s*<([^>]*)>|LaunchC\s*\(([^,)]+))")


def pairings_used(model):
    """Every pairing the model's sources instantiate, by reading the template
    or launch arguments. A default argument means half-split, which is what the
    kernel declares."""
    found = set()
    for name in ("unity.c", "layer.h", "slice.h", "unity.cu", "layer.cuh"):
        path = SOURCES.get(model, ROOT / "inference" / "llms" / model) / name
        if not path.exists():
            continue
        for tmpl_args, c_arg in ROPE_CALL.findall(path.read_text()):
            arguments = tmpl_args or c_arg
            if "LM_ROPE_INTERLEAVED" in arguments:
                found.add("LM_ROPE_INTERLEAVED")
            elif "LM_ROPE_HALF_SPLIT" in arguments:
                found.add("LM_ROPE_HALF_SPLIT")
            else:
                found.add("LM_ROPE_HALF_SPLIT")
    return found


def kernel_offers_both():
    """The kernel must actually implement two distinct pairings. If someone
    collapses them back to one, every expectation below passes vacuously."""
    text = (ROOT / "inference" / "kernels" / "attn.h").read_text()
    if "LM_ROPE_INTERLEAVED" not in text or "LM_ROPE_HALF_SPLIT" not in text:
        return "attn.h does not declare both pairings"
    if "pairing == LM_ROPE_INTERLEAVED" not in text:
        return "attn.h no longer forwards the RoPE pairing flag"
    skl2 = (ROOT / "skl2" / "kernels" / "norm_rope.skl2").read_text()
    if "instantiate rope_rows_256_tpl<2> as sh_attn_rope_row_256;" not in skl2:
        return "sh_attn_rope_row_256 instantiation is gone"
    body = re.search(r"rope_rows_256_tpl<MODE>\(.*?\n\}", skl2, re.S)
    if not body:
        return "rope_rows_256_tpl is gone; the pairing is hardcoded again"
    if "(idx << 1)" not in body.group(0) or "(half + idx)" not in body.group(0):
        return "sh_attn_rope_row_256 no longer computes two distinct offsets"
    return None


def main():
    problem = kernel_offers_both()
    if problem:
        print(f"FAIL {problem}")
        return 1
    failures = 0
    for model in sorted(EXPECTED):
        want, source = EXPECTED[model]
        used = pairings_used(model)
        if want is None:
            if used:
                failures += 1
                print(f"  FAIL {model}: rotates with {sorted(used)}, but this model is NoPE")
                print(f"         {source}")
            else:
                print(f"  ok   {model}: no rope, as the reference has it")
            continue
        if not used:
            print(f"  --   {model}: no rope call sites yet")
            continue
        if used == {want}:
            print(f"  ok   {model}: {want.replace('LM_ROPE_', '').lower()}")
            continue
        failures += 1
        print(f"  FAIL {model}: instantiates {sorted(used)}, checkpoint wants {want}")
        print(f"         {source}")
    print()
    if failures:
        print(f"FAIL ({failures} model(s) rotating against their checkpoint)")
        return 1
    print("every model rotates with the convention its checkpoint uses")
    return 0


if __name__ == "__main__":
    sys.exit(main())
