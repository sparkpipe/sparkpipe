"""Run the sparse latent prefill attention, in blocks of 32 and of 16 queries, against fp64 references of its union tiles and of exact sparse attention on an sm_121 device."""
import os
import pathlib
import shutil
import subprocess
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
    print(f"SKIP test_attn_prefill_sparse_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_attn_prefill_sparse_cuda: an sm_121 device is present but nvcc is unavailable")
subprocess.run(["make", "-s", "build/skl2_attn_shared_embedded.h"], cwd=ROOT, check=True)
with tempfile.TemporaryDirectory(prefix="attn-prefill-sparse-cuda-") as directory:
    binary = str(pathlib.Path(directory) / "probe")
    subprocess.run([NVCC, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                    "-I.", "-Itests/cuda_helpers", "-Ibuild", "-Iinclude", "-Imodel-families/common/include",
                    "tests/cuda/attn_prefill_sparse_cuda.cu", "-lcuda", "-o", binary], cwd=ROOT, check=True)
    subprocess.run([binary], check=True, timeout=900)
