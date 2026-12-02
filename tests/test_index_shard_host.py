#!/usr/bin/env python3
"""Run the shared index-shard merge, KV gather and query pack kernels in pure C11 against replicated oracles."""
import pathlib
import subprocess
import sys
import tempfile

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "host_c" / "index_shard_host.c"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="index-shard-host-") as directory:
        binary = pathlib.Path(directory) / "probe"
        compile_host_c(
            SOURCE,
            binary,
            include_dirs=(ROOT / "model-families" / "common" / "include",),
            opt="-O2",
        )
        subprocess.run([str(binary)] + sys.argv[1:], check=True, timeout=1800)
    return 0


if __name__ == "__main__":
    sys.exit(main())
