"""Run the certified FP8-screened BF16 head argmax on an sm_121 device against an exact f64 argmax, including hidden sizes that are a multiple of 256 but not 512."""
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
    print(f"SKIP test_head_certified_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_head_certified_cuda: an sm_121 device is present but nvcc is unavailable")
(ROOT / "build").mkdir(parents=True, exist_ok=True)
subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
subprocess.run([str(ROOT / "build/skl2c"), "--arch", "sm_121a", "--primitive", "std.head@latest", "--prefix", "HeadSkl2", "--emit-header", str(ROOT / "build/skl2_head_embedded.h")], cwd=ROOT, check=True)
with tempfile.TemporaryDirectory(prefix="head-certified-cuda-") as directory:
    binary = str(pathlib.Path(directory) / "probe")
    subprocess.run([NVCC, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                    "-I.", "-Itests/cuda_helpers", "-Iinclude", "-Imodel-families/common/include",
                    "tests/cuda/head_certified_cuda.cu", "-lcuda", "-o", binary], cwd=ROOT, check=True)
    subprocess.run([binary], check=True, timeout=900)
