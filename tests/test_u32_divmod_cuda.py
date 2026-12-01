"""Run the shipped u32_divmod macro on an sm_121 device against a bit-serial division and, for every 32-bit divisor, the exact quotient identity."""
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
    print(f"SKIP test_u32_divmod_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_u32_divmod_cuda: an sm_121 device is present but nvcc is unavailable")
with tempfile.TemporaryDirectory(prefix="u32-divmod-cuda-") as directory:
    kernels = str(pathlib.Path(directory) / "kernels.cubin")
    binary = str(pathlib.Path(directory) / "probe")
    subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    subprocess.run([str(ROOT / "build/skl2c"), "--arch", "sm_121a",
                    "--only", "u32_divmod_random", "--only", "u32_divmod_sweep", "-o", kernels,
                    "tests/cuda/u32_divmod_check.skl2"], cwd=ROOT, check=True)
    subprocess.run([NVCC, "-O3", "-std=c++17", "tests/cuda/u32_divmod_cuda.cu", "-lcuda", "-o", binary], cwd=ROOT, check=True)
    subprocess.run([binary, kernels], check=True, timeout=900)
