#!/usr/bin/env python3
"""Select the pure C11 compiler and build helper for CPU host tests."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SKL2_HEADERS = (
    "build/skl2_norm_embedded.h",
    "build/skl2_attn_shared_embedded.h",
    "build/skl2_route_embedded.h",
    "build/skl2_head_embedded.h",
    "build/skl2_linear_embedded.h",
    "build/skl2_k3_embedded.h",
)


def host_c_cc():
    for key in ("SPARKPIPE_HOST_CC", "CC"):
        configured = os.environ.get(key)
        if configured:
            if shutil.which(configured) is None:
                raise RuntimeError(f"{key} is not executable: {configured}")
            return configured
    if shutil.which("cc") is not None:
        return "cc"
    if shutil.which("gcc") is not None:
        return "gcc"
    if shutil.which("clang") is not None:
        return "clang"
    raise RuntimeError("a C11 compiler (cc/gcc/clang) is required for host tests")


def ensure_skl2_embedded(headers=DEFAULT_SKL2_HEADERS):
    missing = [h for h in headers if not (ROOT / h).is_file()]
    if not missing:
        return
    subprocess.run(
        ["make", "-j4", *missing],
        cwd=str(ROOT),
        check=True,
    )


def ensure_host_c_emu_obj():
    obj = ROOT / "build" / "obj" / "test_host_c_emu.o"
    src = ROOT / "tests" / "host_c" / "lm_host_skl2_emu.c"
    hdr = ROOT / "tests" / "host_c" / "lm_host_c.h"
    if obj.is_file():
        obj_mtime = obj.stat().st_mtime
        if obj_mtime >= src.stat().st_mtime and obj_mtime >= hdr.stat().st_mtime:
            return obj
    obj.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".host_c_emu_", suffix=".o", dir=str(obj.parent))
    os.close(fd)
    try:
        subprocess.run(
            [
                host_c_cc(),
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                "-D_GNU_SOURCE",
                "-D_DARWIN_C_SOURCE",
                "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                "-DLM_GPU_LAUNCH_ACTIVE",
                f"-I{ROOT}",
                f"-I{ROOT / 'include'}",
                f"-I{ROOT / 'build'}",
                f"-I{ROOT / 'tests' / 'host_c'}",
                "-c",
                str(src),
                "-o",
                tmp_name,
            ],
            check=True,
        )
        os.replace(tmp_name, obj)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return obj


def compile_host_c(
    source_path,
    output_path,
    extra_sources=(),
    extra_flags=(),
    include_dirs=(),
    link_emu=True,
    skl2_headers=DEFAULT_SKL2_HEADERS,
    opt="-O2",
):
    if skl2_headers:
        ensure_skl2_embedded(skl2_headers)
    cmd = [
        host_c_cc(),
        "-std=c11",
        opt,
        "-pthread",
        "-D_GNU_SOURCE",
        "-D_DARWIN_C_SOURCE",
        "-DSPARKPIPE_SKL2_HOST_LAUNCH",
        "-DLM_GPU_LAUNCH_ACTIVE",
        f"-I{ROOT}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'build'}",
        f"-I{ROOT / 'tests' / 'host_c'}",
    ]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    cmd.extend(extra_flags)
    cmd.append(str(source_path))
    cmd.extend(str(s) for s in extra_sources)
    if link_emu:
        cmd.append(str(ensure_host_c_emu_obj()))
    cmd.extend(["-lm", "-o", str(output_path)])
    subprocess.run(cmd, check=True)
    return Path(output_path)
