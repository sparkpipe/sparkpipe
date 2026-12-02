"""Run the mesh copy-down kernel on an sm_121 device and check a cancel or timeout never overwrites an earlier error code."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
NVCC = os.environ.get("NVCC", "nvcc")
REQUIRED_COMPUTE_CAPABILITY = "12.1"


def device_capabilities():
    if shutil.which("nvidia-smi") is None:
        return []
    result = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


capabilities = device_capabilities()
if REQUIRED_COMPUTE_CAPABILITY not in capabilities:
    print(f"SKIP test_mesh_copy_down_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_mesh_copy_down_cuda: an sm_121 device is present but nvcc is unavailable")
(ROOT / "build").mkdir(parents=True, exist_ok=True)
subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
subprocess.run([str(ROOT / "build/skl2c"), "--arch", "sm_121a", "--primitive", "std.allreduce@latest", "--prefix", "AllReduceSkl2", "--emit-header", str(ROOT / "build/skl2_allreduce_embedded.h")], cwd=ROOT, check=True)
with tempfile.TemporaryDirectory(prefix="mesh-copy-down-cuda-") as directory:
    binary = str(pathlib.Path(directory) / "probe")
    subprocess.run([NVCC, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                    "-I.", "-Itests/cuda_helpers", "-Iinclude", "-Imodel-families/common/include",
                    "tests/cuda/mesh_copy_down_cuda.cu", "-o", binary, "-lcuda"], cwd=ROOT, check=True)
    subprocess.run([binary], check=True, timeout=900)
