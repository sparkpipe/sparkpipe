#!/usr/bin/env python3
"""Host check that CI's sm_121a compile gate builds with pure C11 + skl2c and zero CUDA/nvcc."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "cuda13-sm121a-compile.yml"
GATE = ROOT / "tools" / "cuda13_sm121a_compile_gate.sh"


def main():
    failures = []
    workflow = WORKFLOW.read_text()
    job = workflow[workflow.find("  compile-sm121a:"):workflow.find("  host-tests:")]
    if "nvidia/cuda" in job or "NVCC:" in job:
        failures.append("the compile-sm121a job still depends on nvidia/cuda or NVCC")
    if "tools/cuda13_sm121a_compile_gate.sh" not in job:
        failures.append("the compile-sm121a job does not run tools/cuda13_sm121a_compile_gate.sh")
    gate = GATE.read_text()
    for required in ("build/skl2c", "skl2-bundles", "sparkpipe_audit", "libcudart|libcuda|libstdc"):
        if required not in gate:
            failures.append(f"the sm_121a compile gate is missing required pure-C11 check {required!r}")
    if "nvcc" in gate:
        failures.append("the sm_121a compile gate still references nvcc")
    for failure in failures:
        print("FAIL " + failure)
    if not failures:
        print("PASS CI's sm_121a compile gate runs pure C11 + skl2c with zero CUDA/nvcc dependency")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
