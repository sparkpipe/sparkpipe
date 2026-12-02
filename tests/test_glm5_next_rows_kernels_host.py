#!/usr/bin/env python3
"""Run the GLM head rows kernel and all-heads latent attention in pure C11 on host threads."""
import pathlib
import subprocess
import sys
import tempfile

from host_c_compiler import compile_host_c

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "host_c" / "glm_rows_kernels_host.c"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="glm-rows-kernels-") as directory:
        binary = pathlib.Path(directory) / "probe"
        compile_host_c(
            SOURCE,
            binary,
            include_dirs=(ROOT / "model-families" / "common" / "include",),
            opt="-O2",
        )
        subprocess.run([str(binary)], check=True, timeout=600)
    return 0


if __name__ == "__main__":
    sys.exit(main())
