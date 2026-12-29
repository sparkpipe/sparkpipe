#!/usr/bin/env python3
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/test_metal_kernels"


def check_it03_bounds() -> int:
    for rel, token, count in [
        ("inference/kernels/metal/recurrent.metal", "state_slot >= p.state_slots", 3),
        ("inference/kernels/metal/indexer.metal", "sequence < p.table_sequences", 1),
        ("inference/kernels/metal/indexer.metal", "state_slot >= p.state_slots", 1),
        ("inference/kernels/metal/attention.metal", "sequence < table_sequences", 1),
        ("inference/kernels/metal/ngram.metal", "state_slot >= p.state_slots", 2),
        ("inference/kernels/metal/elementwise.metal", "state_slot >= p.state_slots", 3),
    ]:
        if (ROOT / rel).read_text(encoding="utf-8").count(token) < count:
            print(f"FAIL IT-03 guard missing in {rel}: {token}")
            return 1
    cc = os.environ.get("CC", "cc")
    with tempfile.TemporaryDirectory() as td:
        pc, pb, exe = Path(td) / "p.c", Path(td) / "p", Path(td) / "it03"
        pc.write_text("int main(void){return 0;}\n", encoding="utf-8")
        san = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        has_san = subprocess.run([cc, "-std=c11", *san, str(pc), "-o", str(pb)], capture_output=True).returncode == 0
        cmd = [
            cc, "-std=c11", "-O2", "-g", "-Wall", "-Wextra", "-Werror", "-D_GNU_SOURCE",
            *(san if has_san else []), "-I.", "-Iinclude", "-Isrc",
            "tests/test_device_ops_it03.c", "inference/runner/device_ops.c",
            "inference/runner/device_indexer.c", "src/spark_status.c", "-ldl", "-lm", "-pthread", "-o", str(exe),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        res = subprocess.run([str(exe)], cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0 or "PASS test_device_ops_it03" not in res.stdout:
            sys.stderr.write(res.stdout + res.stderr)
            return 1
    return 0


def main():
    if check_it03_bounds() != 0:
        return 1
    built = subprocess.run(["make", "-s", str(BINARY.relative_to(ROOT))], cwd=ROOT, capture_output=True, text=True)
    if built.returncode != 0:
        print(built.stdout + built.stderr)
        return 1
    if platform.system() != "Darwin" or not BINARY.is_file():
        print("SKIP test_metal_kernels (Metal needs macOS and a Metal 4.0 toolchain; IT-03 host+shader bounds PASS)")
        return 0
    result = subprocess.run([str(BINARY)] + sys.argv[1:], capture_output=True, text=True, timeout=3600)
    print(result.stdout + result.stderr, end="")
    if result.returncode == 0 and result.stdout.startswith("SKIP test_metal_kernels"):
        return 0
    return 0 if result.returncode == 0 and "PASS metal kernels" in result.stdout else 1


if __name__ == "__main__":
    sys.exit(main())
