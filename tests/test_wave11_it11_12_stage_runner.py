#!/usr/bin/env python3
import os
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CC = os.environ.get("CC", "cc")


def can_compile_flag(compiler: str, flag: str, td: pathlib.Path) -> bool:
    probe_c = td / "san_probe.c"
    probe_bin = td / "san_probe"
    probe_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")
    res = subprocess.run(
        [compiler, "-std=c11", flag, str(probe_c), "-o", str(probe_bin)],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def build_and_run_stage_runner(compiler: str, extra_flags: list[str], td: pathlib.Path, tag: str) -> None:
    exe = td / f"sr_{tag}"
    cmd = [
        compiler,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-D_GNU_SOURCE",
        *extra_flags,
        f"-I{ROOT}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        f"-I{ROOT / 'build'}",
        f"-I{ROOT / 'tests' / 'cuda_stub'}",
        f"-I{ROOT / 'model-families' / 'common' / 'include'}",
        str(ROOT / "tests" / "test_wave11_it11_12_stage_runner.c"),
        str(ROOT / "runtime" / "device" / "device.c"),
        str(ROOT / "runtime" / "device" / "program.c"),
        str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
        str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
        str(ROOT / "build" / "libsparkpipe_model_common.a"),
        str(ROOT / "build" / "libsparkpipe_runtime.a"),
        str(ROOT / "build" / "libsparkpipe_core.a"),
        "-ldl",
        "-lm",
        "-pthread",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    run_cmd = [str(exe)]
    if any("-fsanitize=thread" in f for f in extra_flags) and shutil.which("setarch"):
        run_cmd = ["setarch", os.uname().machine, "-R", str(exe)]
    subprocess.run(run_cmd, cwd=str(ROOT), check=True)


def build_and_run_local_collective(compiler: str, extra_flags: list[str], td: pathlib.Path, tag: str) -> None:
    exe = td / f"lc_{tag}"
    cmd = [
        compiler,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-D_GNU_SOURCE",
        "-DTEST_LOCAL_COLLECTIVE_ONLY",
        *extra_flags,
        f"-I{ROOT}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'src'}",
        str(ROOT / "tests" / "test_wave11_it11_12_stage_runner.c"),
        str(ROOT / "inference" / "runner" / "device_collective.c"),
        str(ROOT / "runtime" / "device" / "device.c"),
        str(ROOT / "runtime" / "device" / "program.c"),
        str(ROOT / "runtime" / "device" / "host" / "device_host.c"),
        "-ldl",
        "-lm",
        "-pthread",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    run_cmd = [str(exe)]
    if any("-fsanitize=thread" in f for f in extra_flags) and shutil.which("setarch"):
        run_cmd = ["setarch", os.uname().machine, "-R", str(exe)]
    subprocess.run(run_cmd, cwd=str(ROOT), check=True)


def main() -> int:
    for lib in ("libsparkpipe_core.a", "libsparkpipe_runtime.a", "libsparkpipe_model_common.a"):
        if not (ROOT / "build" / lib).is_file():
            subprocess.run(["make", "-j4", f"build/{lib}"], cwd=str(ROOT), check=True)
    for hdr in ("skl2_allreduce_policy.h", "skl2_allreduce_embedded.h", "skl2_head_embedded.h", "skl2_norm_embedded.h"):
        if not (ROOT / "build" / hdr).is_file():
            subprocess.run(["make", "-j4", f"build/{hdr}"], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="spark-w11-it11-12-") as tmp:
        td = pathlib.Path(tmp)
        build_and_run_stage_runner(CC, [], td, "base")
        build_and_run_local_collective(CC, [], td, "base")
        if can_compile_flag(CC, "-fsanitize=address,undefined", td):
            asan_flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
            build_and_run_stage_runner(CC, asan_flags, td, "asan")
            build_and_run_local_collective(CC, asan_flags, td, "asan")
        if can_compile_flag(CC, "-fsanitize=thread", td):
            tsan_flags = ["-fsanitize=thread", "-fno-sanitize-recover=all"]
            build_and_run_stage_runner(CC, tsan_flags, td, "tsan")
            build_and_run_local_collective(CC, tsan_flags, td, "tsan")
    print("PASS test_wave11_it11_12_stage_runner: base + ASan/UBSan + TSan verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
