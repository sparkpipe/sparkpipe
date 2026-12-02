#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys
import tempfile

from host_c_compiler import compile_host_c

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "host_c" / "tp_reduce_host.c"


def main():
    with tempfile.TemporaryDirectory(prefix="tp-reduce-") as directory:
        binary = Path(directory) / "tp_reduce"
        compile_host_c(SOURCE, binary, link_emu=False, skl2_headers=(), opt="-O2")
        subprocess.run([str(binary)], check=True, timeout=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
