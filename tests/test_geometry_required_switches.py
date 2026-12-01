#!/usr/bin/env python3
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    ("model-families/glm52/source/glm52_stage.h", "GlmConfig"): (
        "expert_codec", "linear_codec", "index_pairing", "norm_round_first", "rope_rounded_terms",
    ),
    ("model-families/ling/source/ling_stage.h", "LingConfig"): (
        "attention", "norm_epsilon", "kda_doubled_beta", "norm_round_first", "kda_conv_rounded_sum",
        "kda_norm_round_once", "ffn_silu_rounded", "expert_weight_after_down",
    ),
    ("model-families/gemma4/source/gemma4_stage.h", "GemmaConfig"): (
        "norm_epsilon", "post_epsilon", "qk_norm_weighted", "query_multiply",
        "value_norm", "attention_scale", "full_rope", "gelu_mlp", "layer_scalar",
        "pre_norm", "sigmoid_router", "routed_scale", "router_float", "norm_round_first",
    ),
    ("model-families/qwen38/source/qwen38_hybrid_stage.h", "QwenHybridConfig"): (
        "gdn_sigmoid_gate", "rope_rounded_terms",
    ),
}
SOURCES = sorted(ROOT.glob("modules/*/source/*.c"))


def typedef_block(text, name):
    match = re.search(rf"typedef\s+struct\s+{re.escape(name)}\s*\{{(.*?)\}}\s*{re.escape(name)};", text, re.S)
    return match.group(1) if match else None


def main():
    failures, geometries = [], 0
    for (path, config_type), names in REQUIRED.items():
        body = typedef_block((ROOT / path).read_text(), config_type)
        if body is None:
            failures.append(f"{path}: typedef struct {config_type} not found")
            continue
        for name in names:
            if not re.search(rf"\b{name}\b", body):
                failures.append(f"{path}: {config_type} missing arithmetic switch field {name}")
        pattern = re.compile(rf"static\s+const\s+{re.escape(config_type)}\s+(\w+)\s*=\s*\{{(.*?)\n\}};", re.S)
        for source in SOURCES:
            text = source.read_text()
            for match in pattern.finditer(text):
                geometries += 1
                missing = [name for name in names if not re.search(rf"\.{name}\s*=", match.group(2))]
                if missing:
                    failures.append(f"{source.relative_to(ROOT)}: {match.group(1)} does not explicitly set {', '.join(missing)}")
    if geometries < 12:
        failures.append(f"only {geometries} geometries found; the scan no longer sees the stage geometries")
    for failure in failures:
        print("FAIL", failure)
    if failures:
        raise SystemExit(1)
    print(f"PASS geometry switches: the four pure-C stage configs define every arithmetic switch, and all {geometries} stage configs explicitly choose every one")


if __name__ == "__main__":
    sys.exit(main())
