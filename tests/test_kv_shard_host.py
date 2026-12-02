#!/usr/bin/env python3
"""Run the shared latent KV shard kernels in pure C11 against the replicated-storage oracle."""
import pathlib
import subprocess
import sys
import tempfile

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "host_c" / "kv_shard_host.c"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="kv-shard-host-") as directory:
        binary = pathlib.Path(directory) / "probe"
        compile_host_c(SOURCE, binary, opt="-O2")
        subprocess.run([str(binary)] + sys.argv[1:], check=True, timeout=1800)
    return 0


if __name__ == "__main__":
    sys.exit(main())
