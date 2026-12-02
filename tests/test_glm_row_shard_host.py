#!/usr/bin/env python3
"""Row-sharded GLM residual and norm equal the replicated path bit for bit in pure C11."""
import pathlib
import subprocess
import sys
import tempfile

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "host_c" / "glm_row_shard_host.c"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="glm-row-shard-") as directory:
        binary = pathlib.Path(directory) / "probe"
        compile_host_c(
            SOURCE,
            binary,
            include_dirs=(ROOT / "model-families" / "common" / "include",),
            opt="-O2",
        )
        subprocess.run([str(binary)], check=True, timeout=900)
    return 0


if __name__ == "__main__":
    sys.exit(main())
