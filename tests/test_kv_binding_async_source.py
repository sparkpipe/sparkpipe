#!/usr/bin/env python3
"""Source contracts for the asynchronous KV binding: no synchronous copies, no removed entry points and a completion entry that never takes the KV lock."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
RUNTIME_FILES = [ROOT / "runtime/stage_kv_binding.c", ROOT / "runtime/kv_device_copy.c"] + sorted((ROOT / "runtime").glob("stage_kv_*.h"))
REMOVED = [
    r"SparkKvPageStoreCopyResidentPage",
    r"SparkKvPageCacheSaveSequence",
    r"SparkKvPageCacheSaveChain",
    r"SparkKvPageCacheSaveEntry",
    r"\bSparkStageKvBindingFinish\s*\(",
    r"write_back_degraded_block_count",
]


def body(text, name):
    match = re.search(r"^[A-Za-z_][^\n;]*\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{", text, re.M)
    if match is None:
        raise AssertionError(f"{name} definition not found")
    depth, index = 1, match.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        index += 1
    return text[match.end():index - 1]


def scanned_files():
    for directory in ("cache", "runtime", "include", "modules", "model-families", "common"):
        dpath = ROOT / directory
        if not dpath.exists():
            continue
        for path in dpath.rglob("*"):
            if path.is_file() and path.suffix in (".c", ".h", ".cu", ".cuh", ".inc"):
                yield path
    for pattern in ("*.c", "*.py"):
        for path in (ROOT / "tests").glob(pattern):
            if path.resolve() != SELF:
                yield path


def main():
    failures = []
    for path in RUNTIME_FILES + sorted((ROOT / "cache").glob("*.c")):
        if path.exists() and re.search(r"\b(?:cuda|SparkGpu)Memcpy\s*\(", path.read_text()):
            failures.append(f"synchronous device copy in {path.relative_to(ROOT)}")
    for path in scanned_files():
        text = path.read_text(errors="replace")
        for pattern in REMOVED:
            if re.search(pattern, text):
                failures.append(f"{pattern} still present in {path.relative_to(ROOT)}")
    binding = (ROOT / "runtime/stage_kv_binding.c").read_text()
    fn_name = "KvBindFinishAsync" if "KvBindFinishAsync" in binding else "SparkStageKvBindingFinishAsync"
    finish = body(binding, fn_name)
    for forbidden in ("binding->mutex", "SparkStageKvBindingLock", "KvBindLock", "cuda"):
        if forbidden in finish:
            failures.append(f"{fn_name} touches {forbidden}")
    for path in RUNTIME_FILES:
        if not path.exists():
            continue
        text = path.read_text()
        for pattern in (r"\bgetenv\s*\(", r"\busleep\s*\(", r"\bnanosleep\s*\(", r"\bsleep\s*\("):
            if re.search(pattern, text):
                failures.append(f"{pattern} in {path.relative_to(ROOT)}")
    if failures:
        for failure in failures:
            print("FAIL " + failure, file=sys.stderr)
        sys.exit(1)
    print("PASS kv binding async source contracts: no synchronous copies, removed entry points gone, completion entry lock-free, no sleeps or env switches")


if __name__ == "__main__":
    main()
