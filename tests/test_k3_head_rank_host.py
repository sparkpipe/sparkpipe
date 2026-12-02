#!/usr/bin/env python3
import subprocess
import sys
import tempfile
from pathlib import Path

from host_c_compiler import compile_host_c

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tests" / "host_c" / "k3_head_rank_host.c"


def main():
    with tempfile.TemporaryDirectory() as scratch:
        binary = Path(scratch) / "lm_k3_head_rank_host"
        try:
            compile_host_c(
                SOURCE,
                binary,
                include_dirs=(ROOT / "model-families" / "common" / "include",),
            )
        except subprocess.CalledProcessError as exc:
            print("FAIL host build:", exc)
            return 1
        run = subprocess.run([str(binary)], capture_output=True, text=True)
    print(run.stdout[-1200:])
    if run.returncode != 0 or "global token id" not in run.stdout:
        print("FAIL a vocabulary-sliced multi-row head returned rank-local token ids")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
