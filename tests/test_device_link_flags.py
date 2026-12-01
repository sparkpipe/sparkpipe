"""Production link flags name no vendor CUDA library.

NVRM is the sole NVIDIA GPU device flavour: even when CUDA_HOME points at a
toolkit, LDFLAGS, LDLIBS, SPARKPIPE_CUDA_DRIVER_LINK and
SPARKPIPE_CUDA_RUNTIME_LINK carry zero vendor library flags or toolkit paths.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VARIABLES = ("LDFLAGS", "LDLIBS", "SPARKPIPE_CUDA_DRIVER_LINK", "SPARKPIPE_CUDA_RUNTIME_LINK")
VENDOR = re.compile(r"-l(?:cuda|cudart|nvidia\S*|nvrtc|cublas\S*|nccl|nvidia-ml)\b|cuda[^ ]*/lib")
PRINTER = "".join("$(info LINK %s=$(%s))\n" % (name, name) for name in VARIABLES)


def link_variables(toolkit, goal):
    with tempfile.TemporaryDirectory(prefix="link-flags-") as scratch:
        printer = Path(scratch) / "print.mk"
        printer.write_text(PRINTER)
        run = subprocess.run(["make", "--no-print-directory", "-n", "-f", "Makefile", "-f", str(printer),
                              "CUDA_HOME=" + str(toolkit), "SPARKPIPE_DEVICE=nvrm", goal],
                             cwd=ROOT, capture_output=True, text=True)
    values = {}
    for line in run.stdout.splitlines():
        match = re.match(r"LINK (\w+)=(.*)$", line)
        if match:
            values[match.group(1)] = match.group(2).strip()
    if run.returncode != 0 or set(values) != set(VARIABLES):
        raise SystemExit("make -n %s for SPARKPIPE_DEVICE=nvrm failed: %s" % (goal, run.stderr.strip()[-300:]))
    return values


def main():
    failures = []
    with tempfile.TemporaryDirectory(prefix="toolkit-") as scratch:
        toolkit = Path(scratch)
        (toolkit / "include").mkdir()
        (toolkit / "include" / "cuda_runtime.h").write_text("")
        nvrm = link_variables(toolkit, "nvrm-device")
    for name, value in sorted(nvrm.items()):
        found = VENDOR.findall(value)
        if found:
            failures.append("SPARKPIPE_DEVICE=nvrm: %s names %s" % (name, " ".join(found)))
    if nvrm["SPARKPIPE_CUDA_DRIVER_LINK"]:
        failures.append("SPARKPIPE_CUDA_DRIVER_LINK is non-empty: %r" % nvrm["SPARKPIPE_CUDA_DRIVER_LINK"])
    if nvrm["SPARKPIPE_CUDA_RUNTIME_LINK"]:
        failures.append("SPARKPIPE_CUDA_RUNTIME_LINK is non-empty: %r" % nvrm["SPARKPIPE_CUDA_RUNTIME_LINK"])
    for failure in failures:
        print("FAIL %s" % failure)
    if failures:
        print("\nFAIL (%d)" % len(failures))
        return 1
    print("PASS production link flags name no vendor CUDA library")
    return 0


if __name__ == "__main__":
    sys.exit(main())
