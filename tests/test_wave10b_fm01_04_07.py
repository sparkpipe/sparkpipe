#!/usr/bin/env python3
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_headers() -> None:
    needed = [
        ROOT / "build" / "skl2_nemotron_h_embedded.h",
        ROOT / "build" / "skl2_head_embedded.h",
        ROOT / "build" / "skl2_drafters_embedded.h",
        ROOT / "build" / "skl2_gigachat4_embedded.h",
        ROOT / "build" / "skl2_ernie55_embedded.h",
        ROOT / "build" / "skl2_linear_embedded.h",
        ROOT / "build" / "skl2_norm_embedded.h",
        ROOT / "build" / "skl2_allreduce_embedded.h",
        ROOT / "build" / "skl2_allreduce_policy.h",
        ROOT / "build" / "skl2_attn_shared_embedded.h",
        ROOT / "build" / "skl2_route_embedded.h",
    ]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        subprocess.run(["make", "-j8", *missing], cwd=str(ROOT), check=True)


def compile_unit(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def build_and_run(sanitizer_flags: list[str], use_setarch: bool, tmp_dir: Path, tag: str) -> None:
    cc = os.environ.get("CC", "cc")
    e55_obj = tmp_dir / f"e55_{tag}.o"
    nem_obj = tmp_dir / f"nem_{tag}.o"
    main_obj = tmp_dir / f"main_{tag}.o"
    bin_path = tmp_dir / f"probe_{tag}"
    common = [
        cc,
        "-std=c11",
        "-O2",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        "-D_GNU_SOURCE",
        "-DLM_GPU_LAUNCH_ACTIVE",
        "-DSPARKPIPE_SKL2_HOST_LAUNCH",
        "-DSPARKPIPE_DEVICE_NVRM",
        *sanitizer_flags,
        f"-I{ROOT}",
        f"-I{ROOT / 'build'}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        f"-I{ROOT / 'model-families' / 'common' / 'include'}",
        f"-I{ROOT / 'model-families' / 'gigachat4' / 'include'}",
        f"-I{ROOT / 'model-families' / 'mistral4' / 'include'}",
        f"-I{ROOT / 'model-families' / 'ernie55' / 'include'}",
        f"-I{ROOT / 'model-families' / 'nemotron_h' / 'source'}",
        f"-I{ROOT / 'modules' / 'nemotron_h_resident_decode_stage' / 'include'}",
    ]
    jobs = [
        [
            *common,
            "-Dspark_drafter_module_interface=e55d_test_interface",
            "-c",
            str(ROOT / "modules" / "ernie55_dspark_draft_stage" / "source" / "spark_ernie55_dspark_module.c"),
            "-o",
            str(e55_obj),
        ],
        [
            *common,
            "-DNEMOTRON_H_TP_DEGREE=4u",
            "-c",
            str(ROOT / "modules" / "nemotron_h_resident_decode_stage" / "source" / "spark_nemotron_h_stage_model.c"),
            "-o",
            str(nem_obj),
        ],
        [
            *common,
            "-c",
            str(ROOT / "tests" / "test_wave10b_fm01_04_07.c"),
            "-o",
            str(main_obj),
        ],
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for fut in [pool.submit(compile_unit, j) for j in jobs]:
            fut.result()
    support_srcs = [
        ROOT / "runtime" / "named_pack.c",
        ROOT / "runtime" / "json.c",
        ROOT / "runtime" / "filesystem.c",
        ROOT / "src" / "spark_status.c",
        ROOT / "src" / "spark_sha256.c",
    ]
    subprocess.run(
        [
            *common,
            *(str(s) for s in support_srcs),
            str(main_obj),
            str(e55_obj),
            str(nem_obj),
            "-lm",
            "-ldl",
            "-o",
            str(bin_path),
        ],
        cwd=str(ROOT),
        check=True,
    )
    pack_file = tmp_dir / f"nem_{tag}.pack"
    run_cmd = [str(bin_path), str(pack_file)]
    if use_setarch and shutil.which("setarch"):
        run_cmd = ["setarch", platform.machine(), "-R", *run_cmd]
    subprocess.run(run_cmd, cwd=str(ROOT), check=True)


def main() -> None:
    ensure_headers()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        build_and_run(["-fsanitize=address,undefined", "-fno-sanitize-recover=all"], False, tmp, "asan")
        build_and_run(["-fsanitize=thread"], True, tmp, "tsan")


if __name__ == "__main__":
    main()
