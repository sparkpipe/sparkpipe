#!/usr/bin/env python3
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "model-families" / "dsv41_flash" / "source" / "dsv41_flash_stage.h"
ALLOWED = {"D41StageTap", "D41StageTapPlan"}
HEAD = re.compile(r"\b((?:\w+::)?\w+)\s*\((?:[^;{}])*\)\s*(?:const\s*)?$")
KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "do", "else"}


def strip(text):
    out, index, length = [], 0, len(text)
    while index < length:
        if text.startswith("//", index):
            end = text.find("\n", index)
            index = length if end < 0 else end
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            out.append(" " * ((length if end < 0 else end + 2) - index))
            index = length if end < 0 else end + 2
        elif text[index] in "\"'":
            quote, start = text[index], index
            index += 1
            while index < length and text[index] != quote:
                index += 2 if text[index] == "\\" else 1
            index += 1
            out.append(quote + " " * max(0, index - start - 2) + quote)
        else:
            out.append(text[index])
            index += 1
    return "".join(out)


def functions(text):
    result, stack, boundary, line = [], [], 0, 1
    for index, character in enumerate(text):
        if character == "\n":
            line += 1
        elif character == "{":
            match = HEAD.search(text[boundary:index])
            name = match.group(1) if match and match.group(1) not in KEYWORDS else None
            stack.append((name, line))
            boundary = index + 1
        elif character == "}":
            name, first = stack.pop()
            if name is not None:
                result.append((name, first, line))
            boundary = index + 1
        elif character == ";":
            boundary = index + 1
    return result


def run_fm08_c11_sanitizer(tp: int = 16) -> int:
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        ["make", "-s", "build/skl2_dsv41_embedded.h", "build/skl2_norm_embedded.h",
         "build/skl2_linear_embedded.h", "build/skl2_route_embedded.h", "build/skl2_head_embedded.h",
         "build/skl2_allreduce_embedded.h", "build/skl2_allreduce_policy.h", "build/skl2_attn_shared_embedded.h",
         "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/libsparkpipe_core.a"],
        cwd=ROOT, check=True,
    )
    with tempfile.TemporaryDirectory() as td:
        probe_c, probe_b, exe = Path(td) / "p.c", Path(td) / "p", Path(td) / "fm08"
        probe_c.write_text("int main(void){return 0;}\n")
        san = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        has_san = subprocess.run([cc, "-std=c11", *san, str(probe_c), "-o", str(probe_b)], capture_output=True).returncode == 0
        cmd = [
            cc, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-D_GNU_SOURCE",
            "-DSPARKPIPE_SKL2_HOST_LAUNCH", f"-DDSV41_FLASH_TP_DEGREE={tp}u", '-DDSV41_FLASH_CONTRACT_SHA256="0000"',
            *(san if has_san else []), "-I.", "-Ibuild", "-Iinclude", "-Isrc", "-Itests/cuda_stub",
            "-Imodules/dsv41_flash_resident_decode_stage/include", "-Imodel-families/dsv41_flash/source",
            "-Imodel-families/dsv41_flash/include", "-Imodel-families/common/include",
            "tests/test_dsv41_fm08_stage.c", "tests/cuda_stub/cuda_runtime_stub.c", "tests/cuda_stub/device_stub.c",
            "runtime/device/device.c", "runtime/device/program.c", "build/libsparkpipe_runtime.a",
            "build/libsparkpipe_model_common.a", "build/libsparkpipe_core.a", "-ldl", "-lm", "-pthread", "-o", str(exe),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        res = subprocess.run([str(exe)], cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0 or "PASS test_dsv41_fm08_stage" not in res.stdout:
            sys.stderr.write(res.stdout + res.stderr)
            return 1
    return 0


def main():
    text = strip(SOURCE.read_text())
    bodies = functions(text)
    lines = text.split("\n")
    readers = set()
    failures = []
    for number, line in enumerate(lines, 1):
        if "tap_slab" not in line or re.search(r"uint16_t\s*\*\s*tap_slab\s*;", line):
            continue
        owners = [(first, name) for name, first, last in bodies if first <= number <= last]
        owner = max(owners)[1] if owners else None
        readers.add(owner)
        if owner not in ALLOWED:
            failures.append(f"line {number} reads tap_slab in {owner or 'no function'}: a path choice there differs on the tap rank")
    plan = [(first, last) for name, first, last in bodies if name == "D41StageTapPlan"]
    if not plan:
        failures.append("D41StageTapPlan is missing")
    elif not any(re.search(r"state->taps\s*=\s*1u\s*;", line) for line in lines[plan[0][0] - 1:plan[0][1]]):
        failures.append("D41StageTapPlan does not set the taps flag on every rank")
    if "D41StageTap" not in readers:
        failures.append("the tap hook no longer writes the tap slab")
    for failure in failures:
        print(f"FAIL {failure}")
    if failures:
        return 1
    if run_fm08_c11_sanitizer(16) != 0 or run_fm08_c11_sanitizer(8) != 0:
        return 1
    print(f"PASS dsv41 tap paths: tap_slab read only by {sorted(name for name in readers if name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
