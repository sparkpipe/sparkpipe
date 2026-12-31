#!/usr/bin/env python3
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from glm52_model_contract import (
    CODECS,
    description_path,
    load_model_contract,
    render_c_header,
    render_model_description,
)

SOURCE_SUFFIXES = {".c", ".cu", ".h", ".py"}
SKIP_PARTS = {".git", ".claude", ".agents", ".lane_cache", "__pycache__", "build", "docs", "tests", "third_party"}
CALL_NAME = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
MEMORY_CALL = re.compile(
    r"alloc|malloc|calloc|realloc|memcpy|memset|copy|zero", re.I)
RAW_BYTE_MULTIPLIER = re.compile(r"\*\s*(2|4|8)(?:u|ul|ull)?\b")
RAW_TYPED_FIELD_ARGUMENT = re.compile(r"(?:1|2|4|8)(?:u|ul|ull)?")
RAW_DTYPE_BYTES = re.compile(
    r'"(?:BF16|F32|F8_E4M3)"\s*,\s*(?:1|2|4)(?:u|ul|ull)?\b', re.S)
RAW_HEADER_OFFSET = re.compile(r"\bheader_bytes\s*\+\s*(?:16|80|88)u\b")
RAW_REGION_INDEX = re.compile(r"\bheader\.regions\[(?:0|1|2|3)\]")
RAW_DIMENSION_DEFINE = re.compile(
    r"#define\s+SPARK_GLM52_RESIDENT_DECODE_STAGE_"
    r"(?:QUERY_B_DIMENSION|KV_A_DIMENSION|KV_B_DIMENSION|QK_HEAD_DIMENSION|"
    r"CACHE_TOKEN_ELEMENTS|QUERY_ROPE_PROJECTION_DIMENSION)\s+[0-9]+u\b")
RAW_MODEL_SCALAR_ASSIGNMENT = re.compile(
    r"\b(?:qk_scale|rms_norm_epsilon|index_softmax_scale|"
    r"moe_routed_scaling_factor)\s*=\s*"
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?f?\b",
    re.I)
RAW_SCALAR_WIDTH_ASSIGNMENT = re.compile(
    r"\b(?:bytes_per_scalar|bytes_per_element|element_bytes)\s*=\s*"
    r"(?:1|2|4|8)(?:u|ul|ull)?\b")
RAW_PROTOCOL_BUFFER = re.compile(
    r"\b(?:read|write|packet|header|event|payload|message|wire|frame)_buffer"
    r"\s*\[\s*[0-9]+u?\s*\]")
RAW_TYPED_BYTE_ARRAY = re.compile(
    r"\buint8_t\s+(?:bytes|encoded|header_length_bytes)"
    r"\s*\[\s*[0-9]+u?\s*\]")
RAW_SIDEBAND_BYTE_ASSIGNMENT = re.compile(
    r"\bsideband_bytes_per_sequence\s*=\s*[1-9][0-9]*u?\b")
RAW_PACKET_BYTE_SLACK = re.compile(
    r"\bmax_packet_bytes\s*=\s*[1-9][0-9]*u?\s*\+")
SIZEOF_CONTRACT_SUFFIXES = (
    "_COMPLETION_BYTES",
    "_DESCRIPTOR_BYTES",
    "_DYNAMIC_LIBRARY_BYTES",
    "_INTERFACE_BYTES",
    "_PACKET_BYTES",
    "_STATISTICS_BYTES",
)
MODEL_LITERAL_ALLOWLIST = {
    "6144": {"model-families/glm52/include/sparkpipe/spark_glm52_model.h"},
    "154880": {
        "model-families/glm52/include/sparkpipe/spark_glm52_model.h",
        "model-families/glm5_next/include/sparkpipe/spark_glm5_next_model.h",
    },
    "28672": set(),
    "576": set(),
    "12288": {
        "model-families/glm52/include/sparkpipe/spark_glm52_model.h",
        "model-families/glm5_next/include/sparkpipe/spark_glm5_next_model.h",
    },
}
TYPED_FIELD_CALLS = {"ALLOC_FIELD", "ALLOC_FIELD_MAPPED", "ZERO_FIELD"}
GLM_LINEAGE_FAMILIES = {"common", "glm52", "glm5_next"}
NON_GLM_FAMILIES = tuple(sorted(
    path.name for path in (ROOT / "model-families").iterdir()
    if path.is_dir() and path.name not in GLM_LINEAGE_FAMILIES))
SIZE_ARGUMENTS_BY_CALL = {
    "cudaHostAlloc": (1,),
    "cudaMalloc": (1,),
    "cudaMallocManaged": (1,),
    "cudaMemcpy": (2,),
    "cudaMemcpyAsync": (2,),
    "cudaMemset": (2,),
    "cudaMemsetAsync": (2,),
    "SparkGpuHostAlloc": (1,),
    "SparkGpuMalloc": (1,),
    "SparkGpuMallocManaged": (1,),
    "SparkGpuMemcpy": (2,),
    "SparkGpuMemcpyAsync": (2,),
    "SparkGpuMemset": (2,),
    "SparkGpuMemsetAsync": (2,),
    "fread": (1, 2),
    "fwrite": (1, 2),
    "malloc": (0,),
    "memcmp": (2,),
    "memcpy": (2,),
    "memmove": (2,),
    "memset": (2,),
    "mmap": (1,),
    "munmap": (1,),
    "read": (2,),
    "realloc": (1,),
    "recv": (2,),
    "send": (2,),
    "SparkSha256Update": (2,),
    "strncmp": (2,),
    "write": (2,),
}
RAW_DIRECT_BYTE_COUNT = re.compile(
    r"(?:\([^)]+\))?\s*(?:[2-9]|[1-9][0-9]+)(?:u|ul|ull)?")


def names_family(stem, family):
    tokens, family_tokens = stem.split("_"), family.split("_")
    return any(tokens[index:index + len(family_tokens)] == family_tokens
               for index in range(len(tokens)))


def glm_model_literal_scope(relative_path):
    parts = pathlib.PurePosixPath(relative_path).parts
    if len(parts) > 2 and parts[:2] == ("inference", "llms"):
        return parts[2].startswith("glm")
    for family in NON_GLM_FAMILIES:
        if len(parts) > 1 and parts[0] in {"model-families", "qualification"} and \
                parts[1] == family:
            return False
        if len(parts) > 1 and parts[0] == "modules" and \
                parts[1].startswith(family + "_"):
            return False
        if parts[0] == "tools" and \
                names_family(pathlib.PurePosixPath(relative_path).stem, family):
            return False
    return True


def source_paths():
    paths = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_PARTS)
        for name in sorted(files):
            path = pathlib.Path(root) / name
            if path.suffix in SOURCE_SUFFIXES:
                paths.append(path)
    for path in sorted(paths):
        yield path


def calls(text):
    for match in CALL_NAME.finditer(text):
        depth = 1
        index = match.end()
        quote = None
        escaped = False
        while index < len(text) and depth != 0:
            value = text[index]
            if quote is not None:
                if escaped:
                    escaped = False
                elif value == "\\":
                    escaped = True
                elif value == quote:
                    quote = None
            elif value in {"\"", "'"}:
                quote = value
            elif value == "(":
                depth += 1
            elif value == ")":
                depth -= 1
            index += 1
        if depth == 0:
            yield match.start(), match.group(1), text[match.end():index - 1]


def split_arguments(arguments):
    result = []
    begin = 0
    depth = 0
    for index, value in enumerate(arguments):
        if value == "(":
            depth += 1
        elif value == ")":
            depth -= 1
        elif value == "," and depth == 0:
            result.append(arguments[begin:index].strip())
            begin = index + 1
    result.append(arguments[begin:].strip())
    return result


def report(violations, path, text, offset, message):
    line = text.count("\n", 0, offset) + 1
    violations.append(f"{path.relative_to(ROOT)}:{line}: {message}")


def logical_preprocessor_lines(text):
    lines = text.splitlines(keepends=True)
    offset = 0
    index = 0
    while index < len(lines):
        begin = offset
        value = lines[index]
        offset += len(lines[index])
        index += 1
        while value.rstrip().endswith("\\") and index < len(lines):
            value += lines[index]
            offset += len(lines[index])
            index += 1
        yield begin, value


def main():
    violations = []
    for path in source_paths():
        relative = str(path.relative_to(ROOT))
        text = path.read_text(errors="replace")
        for offset, name, arguments in calls(text):
            if MEMORY_CALL.search(name) and RAW_BYTE_MULTIPLIER.search(arguments):
                report(violations, path, text, offset,
                    f"{name} uses a raw byte-width multiplier")
            if name in TYPED_FIELD_CALLS:
                call_arguments = split_arguments(arguments)
                if call_arguments and RAW_TYPED_FIELD_ARGUMENT.fullmatch(
                        call_arguments[-1]):
                    report(violations, path, text, offset,
                        f"{name} uses an untyped element width")
            size_argument_indices = SIZE_ARGUMENTS_BY_CALL.get(name)
            if size_argument_indices is not None:
                call_arguments = split_arguments(arguments)
                for size_argument_index in size_argument_indices:
                    if size_argument_index < len(call_arguments) and \
                            RAW_DIRECT_BYTE_COUNT.fullmatch(
                                call_arguments[size_argument_index]):
                        report(violations, path, text, offset,
                            f"{name} uses a direct size/count literal")
        for match in RAW_DTYPE_BYTES.finditer(text):
            report(violations, path, text, match.start(),
                "tensor dtype is paired with a raw byte width")
        for match in RAW_HEADER_OFFSET.finditer(text):
            report(violations, path, text, match.start(),
                "wire header uses a numeric field offset")
        for match in RAW_REGION_INDEX.finditer(text):
            report(violations, path, text, match.start(),
                "FP8 pack region uses a numeric field index")
        if glm_model_literal_scope(relative):
            for match in RAW_DIMENSION_DEFINE.finditer(text):
                report(violations, path, text, match.start(),
                    "derived GLM dimension is defined as a literal")
            for match in RAW_MODEL_SCALAR_ASSIGNMENT.finditer(text):
                report(violations, path, text, match.start(),
                    "GLM model scalar is assigned from a raw literal")
        for match in RAW_SCALAR_WIDTH_ASSIGNMENT.finditer(text):
            report(violations, path, text, match.start(),
                "scalar element width is assigned as a byte literal")
        for match in RAW_PROTOCOL_BUFFER.finditer(text):
            report(violations, path, text, match.start(),
                "protocol buffer capacity is a raw numeric extent")
        for match in RAW_TYPED_BYTE_ARRAY.finditer(text):
            report(violations, path, text, match.start(),
                "typed byte array extent is a raw numeric width")
        for match in RAW_SIDEBAND_BYTE_ASSIGNMENT.finditer(text):
            report(violations, path, text, match.start(),
                "sideband byte width is a raw numeric value")
        for match in RAW_PACKET_BYTE_SLACK.finditer(text):
            report(violations, path, text, match.start(),
                "transport packet capacity contains numeric slack")
        for offset, logical_line in logical_preprocessor_lines(text):
            match = re.match(r"\s*#define\s+([A-Z0-9_]+)\s+", logical_line)
            if match is None or not match.group(1).endswith(
                    SIZEOF_CONTRACT_SUFFIXES):
                continue
            if "sizeof(" not in logical_line:
                report(violations, path, text, offset,
                    f"{match.group(1)} is not derived from its wire type")
        for literal, allowed_paths in MODEL_LITERAL_ALLOWLIST.items():
            if not glm_model_literal_scope(relative) or relative in allowed_paths:
                continue
            if path.suffix == ".py":
                pattern = re.compile(rf"(?<![A-Za-z0-9_]){literal}(?![A-Za-z0-9_])")
            else:
                pattern = re.compile(rf"\b{literal}(?:u|ul|ull)\b")
            for match in pattern.finditer(text):
                report(violations, path, text, match.start(),
                    f"GLM model literal {literal} is outside the model contract")
    module_header = ROOT / (
        "modules/glm52_sm121_flashinfer_b12x_moe/include/sparkpipe/"
        "spark_glm52_sm121_flashinfer_b12x_moe.h")
    if module_header.exists():
        violations.append("B12x public ABI header has a duplicate module copy")
    model_contract = load_model_contract(ROOT)
    model_header = ROOT / "model-families/glm52/include/sparkpipe/spark_glm52_model.h"
    if model_header.read_text() != render_c_header(model_contract):
        violations.append("generated GLM-5.2 C model contract is stale")
    all_source_text = "\n".join(
        path.read_text(errors="replace") for path in source_paths()
        if path.suffix in {".c", ".cu", ".h"})
    if "SPARK_GLM52_RESIDENT_DECODE_STAGE_DSA_PREFILL_TILE_ROWS" in all_source_text:
        violations.append("DSA score tile rows have a duplicate prefill constant")
    if "dsa_prefill_scores_f32" in all_source_text:
        violations.append("DSA score storage retains a prefill-only ABI field")
    for codec in CODECS:
        path = description_path(ROOT,codec)
        if not path.is_file() or path.read_text() != render_model_description(
                model_contract,codec):
            violations.append(f"generated GLM-5.2 {codec} description is stale")
    enforce_ratchet(violations)


# IR-7 split (red-gate lane, 2026-08-28): the source-hygiene inventory is
# parked, with a list, not silently red. The per-occurrence findings above
# are compared against tests/test_memory_contracts_parked.txt (counts per
# "path: message"). NEW violations fail. Shrunk entries fail too, asking
# for the re-pin prune in the same commit as the fix — the parked list
# must always equal reality. The structural checks (duplicate headers,
# stale generated contracts/descriptions, duplicate constants) are NOT
# parkable: they fail hard.
INVENTORY_LINE = re.compile(r"^(?P<path>[^:]+):(?P<line>[0-9]+): (?P<message>.+)$")
PARKED_LIST_PATH = pathlib.Path(__file__).with_name(
    "test_memory_contracts_parked.txt")


def enforce_ratchet(violations):
    structural = [v for v in violations if not INVENTORY_LINE.match(v)]
    current = {}
    for violation in violations:
        match = INVENTORY_LINE.match(violation)
        if match:
            key = f"{match.group('path')}: {match.group('message')}"
            current[key] = current.get(key, 0) + 1
    parked = {}
    for line in PARKED_LIST_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        count, entry = line.split(None, 1)
        parked[entry] = parked.get(entry, 0) + int(count)
    failures = list(structural)
    for entry, count in sorted(current.items()):
        allowed = parked.get(entry, 0)
        if count > allowed:
            failures.append(
                f"NEW memory-contract violation (ratchet): {entry} "
                f"({count}x; parked list allows {allowed})")
    for entry, count in sorted(parked.items()):
        actual = current.get(entry, 0)
        if actual < count:
            failures.append(
                f"parked entry shrank (ratchet re-pin): {entry} "
                f"({count}x parked, {actual}x now) - prune it from "
                f"tests/test_memory_contracts_parked.txt in the same "
                f"commit as the fix")
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"memory-contract inventory: {sum(current.values())} parked "
        f"occurrences across {len(current)} entries (IR-7; the list is "
        f"tests/test_memory_contracts_parked.txt)")


if __name__ == "__main__":
    main()
