#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def require(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise SystemExit(f"missing {label}: {needle}")


def reject(text: str, needle: str, label: str) -> None:
    if needle in text:
        raise SystemExit(f"forbidden {label}: {needle}")


def main() -> None:
    route = read("inference/kernels/route.h")
    require(route, "r->packed_rows != r->rows * r->top_k", "route cardinality validation")
    require(route, "LmLaunchGroupedTileM(r->rows, r->top_k, r->experts)", "token-priced grouped tile")

    contracts = {
        "k3": (
            "model-families/k3/source/layer.h",
            "LM_TOPK_SCORE_SIGMOID",
            "K3_ROUTED_SCALE",
        ),
    }
    for family, (path, transform, scale) in contracts.items():
        text = read(path)
        require(text, "LmRouteBuildC(", f"{family} device route build")
        require(text, "group_tile_prefix_w1", f"{family} W1 prefix")
        require(text, "group_tile_prefix_w2", f"{family} W2 prefix")
        require(text, "prefix_built = 1u", f"{family} prebuilt prefix")
        require(text, transform, f"{family} router transform")
        require(text, scale, f"{family} router scale")
        reject(text, "LmLaunchGroupedTileM(packed_rows", f"{family} route-priced tile")

    k3 = read("model-families/k3/source/layer.h")
    require(k3, "K3ExpertGemmDispatch(b, b->expert_w1_weight, b->latent_bf16, b->group_tile_prefix_w1,\n\t\t\tb->route_source_token, rows, packed_rows, rows,", "K3 W1 token count and route map")
    require(k3, "K3ExpertGemmDispatch(b, b->expert_w2_weight, b->intermediate_bf16, b->group_tile_prefix_w2,\n\t\t0, 0u, packed_rows, rows,", "K3 W2 token count")
    # K3 consumes the indirect form (route.h's contract), so the gather and
    # its packed copy are deleted. The deletion comment narrates what stood
    # here, so the rejects read the code with comments stripped.
    k3_code = "\n".join(line.split("//")[0] for line in k3.split("\n"))
    require(k3, "gemm.source_row_map = src_map;",
            "K3 W1 route-map A rows")
    require(k3, "LmGemmWeightOnlyLaunchModeC(LM_FMT_MXFP4, K3_LAYER_TILE_N, K3_LAYER_STAGES, is_w2 == 0u ? 1u : 0u,",
            "K3 indirect routed W1")
    require(k3, "&gemm, act, weight, packed_rows, rows, K3_TOP_K,",
            "K3 grouped GEMM token count")
    reject(k3_code, "LmGatherRowsKernel", "K3 gathered routed activation")
    reject(k3_code, "route_gather_bf16", "K3 packed activation copy")

    model = read("tests/studies/sparkpipe_glm52_batchplane_model.c")
    require(model, "expert_sweeps_per_active_expert = 1.0", "one expert sweep model")
    require(model, "replay/chunk expert-sweep multiplier: 1.0", "removed replay multiplier")
    reject(model, "BP_LAYERS * (BP_EXPERTS", "old queue-depth divisor")

    for relative in (
        "model-families/glm52/include/sparkpipe/spark_glm52_expert_queue.h",
        "model-families/glm52/src/spark_glm52_expert_queue.c",
    ):
        if (ROOT / relative).exists():
            raise SystemExit(f"forbidden legacy GLM expert queue: {relative}")

    # -- the kernel half of the gather deletion (route.cuh's contract) --------
    gemm = read("inference/kernels/gemm.h")
    mma_stdlib = read("skl2/stdlib/mma.skl2")
    require(gemm, "const uint32_t *source_row_map;", "indirect-A row map word")
    require(mma_stdlib, "std_mma_load_a_tile(", "skl2 indirect-A staging path")
    require(mma_stdlib, "std_mma_report_route_err(", "skl2 indirect-A route bounds reporting")
    for retired in ("inference/kernels/tile.cuh", "inference/kernels/tma.cuh"):
        if (ROOT / retired).exists():
            raise SystemExit(f"retired CUDA helper still exists: {retired}")

    print("PASS grouped-MoE source contracts")


if __name__ == "__main__":
    main()
