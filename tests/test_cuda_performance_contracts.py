#!/usr/bin/env python3

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CUDA_ROOTS = (
    ROOT / "inference",
    ROOT / "runtime",
    ROOT / "modules",
    ROOT / "model-families",
)


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def require(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise AssertionError(f"{label} is missing {needle!r}")


def forbid(text: str, needle: str, label: str) -> None:
    if needle in text:
        raise AssertionError(f"{label} contains forbidden {needle!r}")


def strip_comments_and_literals(text: str) -> str:
    output: list[str] = []
    index = 0
    state = "code"
    quote = ""

    while index < len(text):
        current = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if state == "code":
            if current == "/" and following == "/":
                output.extend("  ")
                index += 2
                state = "line_comment"
                continue
            if current == "/" and following == "*":
                output.extend("  ")
                index += 2
                state = "block_comment"
                continue
            if current in ("'", '"'):
                quote = current
                output.append(" ")
                index += 1
                state = "literal"
                continue
            output.append(current)
            index += 1
            continue
        if state == "line_comment":
            if current == "\n":
                output.append("\n")
                state = "code"
            else:
                output.append(" ")
            index += 1
            continue
        if state == "block_comment":
            if current == "*" and following == "/":
                output.extend("  ")
                index += 2
                state = "code"
            else:
                output.append("\n" if current == "\n" else " ")
                index += 1
            continue
        if current == "\\" and index + 1 < len(text):
            output.extend("  ")
            index += 2
            continue
        if current == quote:
            output.append(" ")
            index += 1
            state = "code"
            continue
        output.append("\n" if current == "\n" else " ")
        index += 1

    if state == "block_comment":
        raise AssertionError("unterminated block comment")
    if state == "literal":
        raise AssertionError("unterminated source literal")
    return "".join(output)


def validate_balanced_delimiters(path: Path) -> None:
    source = strip_comments_and_literals(path.read_text(encoding="utf-8"))
    opening = {"(": ")", "[": "]", "{": "}"}
    closing = {value: key for key, value in opening.items()}
    stack: list[tuple[str, int]] = []

    for offset, character in enumerate(source):
        if character in opening:
            stack.append((character, offset))
        elif character in closing:
            if not stack or stack[-1][0] != closing[character]:
                raise AssertionError(
                    f"{path.relative_to(ROOT)} has unmatched {character!r} "
                    f"at byte {offset}"
                )
            stack.pop()
    if stack:
        character, offset = stack[-1]
        raise AssertionError(
            f"{path.relative_to(ROOT)} has unmatched {character!r} "
            f"at byte {offset}"
        )


def owned_cuda_files() -> list[Path]:
    files: list[Path] = []
    for root in CUDA_ROOTS:
        if not root.exists():
            continue
        files.extend(root.rglob("*.h"))
        files.extend(root.rglob("*.c"))
    return sorted(set(files))


def validate_scale_abi() -> None:
    scale = read("inference/kernels/scale.h")
    gemm = read("inference/kernels/gemm.h")
    runtime = read("runtime/gemm.h")

    for encoding in (
        "LM_SCALE_ENCODING_NONE",
        "LM_SCALE_ENCODING_F32",
        "LM_SCALE_ENCODING_UE4M3",
        "LM_SCALE_ENCODING_UE8M0",
    ):
        require(scale, encoding, "shared scale ABI")
    for field in (
        "group_stride_entries",
        "row_group_stride_entries",
        "group_count",
        "row_count",
        "input_dimension",
        "row_group_size",
        "k_group_size",
    ):
        require(scale, field, "shared scale tensor")
    require(scale, "(uint64_t)group_index * scale->group_stride_entries", "expert scale indexing")
    if "row_index / scale->row_group_size" not in scale:
        require(scale, "rg = scale->row_group_size", "row-group scale indexing")
        require(scale, "row_index / rg", "row-group scale fallback indexing")
    if "k_index / scale->k_group_size" not in scale:
        require(scale, "kg = scale->k_group_size", "K-group scale indexing")
        require(scale, "k_index / kg", "K-group scale fallback indexing")
    require(gemm, "LmScaleTensor scale_a;", "GEMM activation scale descriptor")
    require(gemm, "LmScaleTensor scale_b;", "GEMM weight scale descriptor")
    require(runtime, "LmGemmValidateScaleTensorC(ma.scale_group", "activation scale validation")
    require(runtime, "LmGemmValidateScaleTensorC(mb.scale_group", "weight scale validation")

    cast_pattern = re.compile(r"scale_[ab]\s*=\s*\(const\s+float\s*\*\)")
    for path in owned_cuda_files():
        text = path.read_text(encoding="utf-8")
        match = cast_pattern.search(text)
        if match:
            raise AssertionError(
                f"{path.relative_to(ROOT)} reinterprets a scale plane as float*: "
                f"{match.group(0)!r}"
            )


def validate_tma_contract() -> None:
    gemm = read("inference/kernels/gemm.h")
    runtime = read("runtime/gemm.h")

    for retired in ("inference/kernels/tma.cuh", "inference/kernels/tile.cuh"):
        if (ROOT / retired).exists():
            raise AssertionError(f"retired CUDA helper still exists: {retired}")
    require(gemm, "LmLinearSkl2GemmId(", "skl2 linear/GEMM dispatcher")
    require(runtime, "LinearSkl2LaunchArgs(", "skl2 linear/GEMM launcher")
    require(runtime, "LinearSkl2_std_cell_mma_128(", "skl2 interleaved cell MMA dispatch")
    forbid(gemm, "__global__", "retired CUDA GEMM kernel")
    forbid(gemm, "__device__", "retired CUDA GEMM device helper")


def validate_quantizer_writes() -> None:
    norm = read("inference/kernels/norm.h")

    if (ROOT / "inference/kernels/mma.cuh").exists():
        raise AssertionError("retired CUDA helper still exists: inference/kernels/mma.cuh")
    forbid(strip_comments_and_literals(norm), "LmStoreCodePair", "overlapping packed pair writer")
    forbid(strip_comments_and_literals(norm), "__device__", "retired CUDA norm device helper")

    for width in (4, 6, 7, 8):
        mask = (1 << width) - 1
        codes = [((index * 37) + width) & mask for index in range(40)]
        packed = bytearray((len(codes) * width + 7) // 8)
        for begin in range(0, len(codes), 8):
            word = 0
            for lane, code in enumerate(codes[begin:begin + 8]):
                word |= code << (lane * width)
            byte = (begin * width) // 8
            packed[byte:byte + width] = word.to_bytes(8, "little")[:width]
        decoded = []
        bits = int.from_bytes(packed, "little")
        for index in range(len(codes)):
            decoded.append((bits >> (index * width)) & mask)
        if decoded != codes:
            raise AssertionError(f"{width}-bit octet packing did not round-trip")


def validate_model_precision_contracts() -> None:
    codec = read("inference/kernels/weight_codec.h")
    k3 = read("model-families/k3/source/layer.h")

    for name in (
        "INT6",
        "INT7",
        "INT8",
        "FP8_E4M3",
        "NVFP4_E2M1",
        "MXFP4_E2M1",
        "F8C12",
    ):
        require(
            codec,
            f"case SPARK_WEIGHT_CODEC_{name}:",
            f"generic {name} weight codec",
        )

    require(k3, "LmGemmWeightOnlyLaunchModeC(LM_FMT_MXFP4,", "K3 BF16-activation/MXFP4-weight experts")
    require(k3, "b->expert_interleave != 0u",
            "K3 interleaved expert stream fails closed")
    forbid(strip_comments_and_literals(k3), "LmScaleTensorBlockUe8m0(",
           "K3 far-plane scale descriptor over an interleaved stream")



def validate_k3_exact_replay() -> None:
    layer = read("model-families/k3/source/layer.h")
    slice_source = read("model-families/k3/source/slice.h")
    combined_code = strip_comments_and_literals(layer + "\n" + slice_source)

    require(layer, "float *replay_retention;", "K3 retained decay values")
    require(layer, "float *replay_write_gate;", "K3 retained write gates")
    require(layer, "? b->replay_retention : b->kda_retention", "K3 direct retention capture")
    require(layer, "? b->replay_write_gate : b->kda_write_gate_out", "K3 direct gate capture")
    require(slice_source, "buffers->replay_retention, buffers->replay_write_gate", "K3 exact fold inputs")
    require(slice_source, "K3Skl2_k3_fold_l2_norm_128(", "K3 fold SKL2 L2 norm")
    require(slice_source, "LmDeltaRuleColumnLaunchC(K3_KDA_VALUE_DIM,",
            "K3 fold SKL2 delta-rule column slices covering the whole state")
    fold_begin = slice_source.index("static inline int32_t K3FoldAcceptedC")
    fold_source = strip_comments_and_literals(slice_source[fold_begin:])
    forbid(fold_source, "LmBoundedDecayKernel", "K3 accepted-prefix gate recomputation")
    forbid(fold_source, "LmSigmoidRowsKernel", "K3 accepted-prefix beta recomputation")
    forbid(combined_code, "replay_decay_logit", "raw replay decay logits")
    forbid(combined_code, "replay_beta_logit", "raw replay beta logits")

def validate_grouped_moe_contract() -> None:
    route = read("inference/kernels/route.h")
    gemm = read("inference/kernels/gemm.h")
    runtime = read("runtime/gemm.h")
    mma_stdlib = read("skl2/stdlib/mma.skl2")

    require(route, "r->packed_rows != r->rows * r->top_k", "route cardinality validation")
    require(route, "LmLaunchGroupedTileM(r->rows, r->top_k, r->experts)", "token-priced grouped tile")
    forbid(route, "__device__", "retired CUDA route device helper")
    require(gemm, "const uint32_t *source_row_map;", "GEMM source-row map")
    require(mma_stdlib, "std_mma_load_a_tile(", "skl2 indirect activation stage")
    require(runtime, "LmGemmWeightOnlyLaunchModeC(", "weight-only launcher")
    require(runtime, "src_map = indirect_a != 0u ? args->source_row_map : (const uint32_t *)0;", "indirect-A route map wiring")


def validate_fragment_swizzle_contract() -> None:
    gemm = read("inference/kernels/gemm.h")
    require(gemm, "LmFormatInfo(LmWeightFormat fmt)", "pure-C format metadata table")
    for name in ("bf16", "fp8", "int8", "nvfp4", "mxfp4"):
        source = read(f"inference/kernels/formats/{name}.h")
        forbid(source, "__device__", f"{name} retired CUDA device helper")
        forbid(source, "__cplusplus", f"{name} retired C++ shim")


def validate_head_selection_contract() -> None:
    head = read("inference/kernels/head.h")
    skl2_head = read("skl2/kernels/head.skl2")

    require(head, "LmHeadCandidateC(", "chunked candidate launcher")
    require(head, "LmHeadCommitC(", "chunked argmax commit launcher")
    require(head, "LmHeadLogitsRowsC(", "full-logits launcher retained")
    require(head, "LmHeadSoftmaxC(", "softmax launcher retained")
    require(skl2_head, "head_candidate_256_1024_pdl_bf16", "SKL2 chunked candidate kernel")
    require(skl2_head, "head_commit_argmax_pdl_f32", "SKL2 chunked commit kernel")
    require(skl2_head, "head_logits_rows_pdl_bf16", "SKL2 full-logits kernel")
    require(skl2_head, "head_softmax_pdl_f32", "SKL2 softmax kernel")


def main() -> int:
    files = owned_cuda_files()
    if not files:
        raise AssertionError("no owned CUDA translation units were found")
    for path in files:
        validate_balanced_delimiters(path)
    validate_scale_abi()
    validate_tma_contract()
    validate_quantizer_writes()
    validate_k3_exact_replay()
    validate_model_precision_contracts()
    validate_grouped_moe_contract()
    validate_fragment_swizzle_contract()
    validate_head_selection_contract()
    print(
        f"PASS CUDA performance source contracts: {len(files)} owned CUDA files"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
