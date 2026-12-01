#!/usr/bin/env python3
"""Production code is C/CUDA; Python lives in tests/, tools/, docs/, examples/.

The production tree ships to CUDA-only targets, so a new .py outside the
support directories is either dead weight or a build step nobody can run.
The ds4 eval comparator predates this rule, the vendored publisher
modeling files under model_contracts/references/ are pinned by path and
sha256 from the contracts and name maps, and the DSV4.1 chat encoder is
loaded by name from its family's serving directory by the hub chat
frontend (deployment/hub/chat_frontend.json), so they are whitelisted by
exact path. Anything else fails.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_DIRS = {"tests", "tools", "docs", "examples", "skl2"}
# generated or local-only directories, not production
SKIP_DIRS = {".git", ".claude", ".agents", ".lane_cache", ".audit", "build",
             "__pycache__", ".pytest_cache", "diagnostics"}
WHITELIST = {
    "qualification/ds4_eval/compare_runs.py",
    "model-families/dsv41_flash/serving/encoding_dsv41.py",
    "model_contracts/references/configuration_axk2.py",
    "model_contracts/references/configuration_exaone_moe.py",
    "model_contracts/references/configuration_solar_open2.py",
    "model_contracts/references/fla_kda_gate.py",
    "model_contracts/references/modeling_exaone_moe.py",
    "model_contracts/references/modeling_axk2.py",
    "model_contracts/references/modeling_deepseek_v32.py",
    "model_contracts/references/modeling_ling_bailing_moe_v3.py",
    "model_contracts/references/modeling_solar_open.py",
    "model_contracts/references/modeling_solar_open2.py",
    "model_contracts/references/modular_axk2.py",
    "model_contracts/references/modular_solar_open2.py",
    "model_contracts/references/modeling_muse_glimmer.py",
    "model_contracts/references/modeling_qwen4_exp.py",
}


def main():
    failures = 0
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            rel = (Path(root) / name).relative_to(ROOT)
            if rel.parts[0] in ALLOWED_DIRS or str(rel) in WHITELIST:
                continue
            print(f"  FAIL {rel}: Python outside tests/, tools/, docs/, "
                  f"examples/ and not whitelisted")
            failures += 1
    if failures:
        print(f"\nFAIL ({failures})")
        return 1
    print("no Python in the production tree beyond the whitelist")
    return 0


if __name__ == "__main__":
    sys.exit(main())
