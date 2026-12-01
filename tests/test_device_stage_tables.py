"""Compile every device stage source on the host with missing-initializer warnings as errors.

A device stage fills SparkStageRunnerModelInterface by position. When a field
is appended to the interface, a table that is not extended stops compiling on
macOS, where the Metal runner is built; Linux CI builds no Metal code, so this
check compiles the C and C++ sources alone. A control copy of a table with its
last entry dropped must fail the same command.
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CC = os.environ.get("CC", "cc")
CXX = os.environ.get("CXX", "c++")
FLAGS = ["-Wall", "-Wextra", "-Werror", "-Wmissing-field-initializers", "-I.", "-Iinclude", "-Isrc", "-Iinference/runner", "-Imodel-families/common/include"]
MODULE_INCLUDES = ["-I" + str(path) for path in sorted(ROOT.glob("modules/*/include"))]


def compile_source(path, extra, before=()):
    compiler, standard = (CXX, "-std=c++20") if path.suffix == ".cpp" else (CC, "-std=c11")
    return subprocess.run([compiler, standard, *before, *FLAGS, *MODULE_INCLUDES, *extra, "-c", str(path), "-o", os.devnull], cwd=ROOT,
                          capture_output=True, text=True)


def main():
    sources = sorted(ROOT.glob("model-families/*/device/*.c")) + sorted(ROOT.glob("model-families/*/device/*.cpp"))
    if not sources:
        print("FAIL test_device_stage_tables: no device stage sources found")
        return 1
    failures = 0
    shared_headers = [
        ("device_stage_c.h", ROOT / "inference" / "runner" / "device_stage_c.h"),
    ]
    shared_checked = set()
    for source in sources:
        family = source.parent.parent
        extra = ["-I" + str(family / "include"), "-I" + str(source.parent)]
        result = compile_source(source, extra)
        if result.returncode != 0:
            failures += 1
            print(f"FAIL {source.relative_to(ROOT)}:\n{result.stderr}")
        text = source.read_text()
        table = re.search(r"static const SparkStageRunnerModelInterface interface_table =\s*\{(.*?)\n\t+\};", text, re.S)
        if table is not None:
            entries = table.group(1).rstrip().rsplit(",", 1)[0]
            control = text[:table.start(1)] + entries + text[table.end(1):]
            with tempfile.TemporaryDirectory(prefix="device-stage-table-") as directory:
                copy = pathlib.Path(directory) / source.name
                copy.write_text(control)
                if compile_source(copy, extra).returncode == 0:
                    failures += 1
                    print(f"FAIL {source.relative_to(ROOT)}: the control with its last table entry dropped still compiles")
        else:
            matched_shared = None
            for header_name, header_path in shared_headers:
                if header_name in text and header_path.is_file():
                    matched_shared = (header_name, header_path)
                    break
            if matched_shared is not None:
                header_name, shared_header = matched_shared
                if header_name not in shared_checked:
                    shared_checked.add(header_name)
                    header_text = shared_header.read_text()
                    header_table = re.search(
                        r"static const SparkStageRunnerModelInterface interface_table =\s*\\?\n\t*\{\s*\\?(.*?)\n\t+\};",
                        header_text, re.S,
                    )
                    if header_table is None:
                        failures += 1
                        print(f"FAIL inference/runner/{header_name}: no positional interface table found for the control")
                        continue
                    entries = header_table.group(1).rstrip().rsplit(",", 1)[0]
                    if header_table.group(1).rstrip().endswith("\\") and not entries.rstrip().endswith("\\"):
                        entries = entries + " \\"
                    control_header = header_text[:header_table.start(1)] + entries + header_text[header_table.end(1):]
                    with tempfile.TemporaryDirectory(prefix="device-stage-table-") as directory:
                        override = pathlib.Path(directory) / "inference" / "runner" / header_name
                        override.parent.mkdir(parents=True, exist_ok=True)
                        override.write_text(control_header)
                        if compile_source(source, extra, before=["-I" + directory, "-I" + str(override.parent)]).returncode == 0:
                            failures += 1
                            print(f"FAIL inference/runner/{header_name}: the control with its last table entry dropped still compiles")
            else:
                failures += 1
                print(f"FAIL {source.relative_to(ROOT)}: no positional interface table found for the control")
    if failures:
        return 1
    print(f"PASS device stage tables: {len(sources)} device stages compile with every interface field filled; "
          "each control with a dropped entry fails")
    return 0


if __name__ == "__main__":
    sys.exit(main())
