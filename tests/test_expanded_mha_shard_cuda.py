"""Run expanded-MHA shard attention (latent keys expanded per head, tiled shard partials, merge) on an sm_121 device against a double reference."""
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
    print(f"SKIP test_expanded_mha_shard_cuda (needs an sm_121 device; this host reports {capabilities or 'none'})")
    raise SystemExit(0)
if shutil.which(NVCC) is None:
    raise SystemExit("FAIL test_expanded_mha_shard_cuda: an sm_121 device is present but nvcc is unavailable")
subprocess.run(["make", "-s", "build/skl2_attn_shared_embedded.h"], cwd=ROOT, check=True)
with tempfile.TemporaryDirectory(prefix="expanded-mha-shard-cuda-") as directory:
    binary = str(pathlib.Path(directory) / "probe")
    skl2_hdr = str(pathlib.Path(directory) / "skl2_k3_embedded.h")
    subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    subprocess.run(["build/skl2c", "--arch", "sm_121a", "--model", "kimi_k31_pro", "--prefix", "K3Skl2", "--emit-header", skl2_hdr], cwd=ROOT, check=True)
    subprocess.run([NVCC, "-O3", "-std=c++17", "-gencode", "arch=compute_121a,code=sm_121a",
                    "-I.", "-Itests/cuda_helpers", "-Ibuild", "-I" + directory, "-Iinclude", "-Imodel-families/common/include",
                    "tests/cuda/expanded_mha_shard_cuda.cu", "-lcuda", "-o", binary], cwd=ROOT, check=True)
    subprocess.run([binary], check=True, timeout=900)
