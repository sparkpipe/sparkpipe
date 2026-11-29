"""Run the streamed K3.1 MLA layer with the indexer on four emulated nodes and on one, against the host top-2,048 and the dense streamed path, on an sm_121 device."""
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
    print(f"SKIP test_k3_streamed_mla_index_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_k3_streamed_mla_index_cuda: an sm_121 device is present but nvcc is unavailable")
subprocess.run(["make", "-s", "build/skl2_k3_embedded.h"], cwd=ROOT, check=True)
with tempfile.TemporaryDirectory(prefix="k3-streamed-mla-index-cuda-") as directory:
    binary = str(pathlib.Path(directory) / "probe")
    subprocess.run([NVCC, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                    "-I.", "-Itests/cuda_helpers", "-Ibuild", "-Iinclude", "-Imodel-families/common/include", "-Imodel-families/k3/include",
                    "tests/cuda/k3_streamed_mla_index_cuda.cu", "-o", binary, "-lpthread", "-lcuda"], cwd=ROOT, check=True)
    subprocess.run([binary], check=True, timeout=1800)
