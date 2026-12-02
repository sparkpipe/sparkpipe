#!/usr/bin/env python3
"""Execute required KV access failures through the pure C11 host kernel path."""

import subprocess
import sys
import tempfile
from pathlib import Path

from host_c_compiler import compile_host_c

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tests" / "host_c" / "kv_failure_host.c"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="kv-failure-host-") as directory:
        binary = Path(directory) / "lm_kv_failure_host"
        try:
            compile_host_c(SOURCE, binary, opt="-O0")
        except subprocess.CalledProcessError as exc:
            print("FAIL host build:", exc)
            return 1
        run = subprocess.run([str(binary)], capture_output=True, text=True)
    print(run.stdout, end="")
    if run.returncode != 0:
        print(run.stderr, end="")
        return run.returncode
    if "PASS (0 failures)" not in run.stdout:
        print("FAIL missing success receipt")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
