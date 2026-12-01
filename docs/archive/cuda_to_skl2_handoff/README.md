# CUDA-to-SKL2 Reference Handoff Archive

This directory preserves an immutable, deterministic snapshot of both the last complete CUDA `__global__` reference implementation and the exact SKL2 reference implementation that achieved bit-for-bit parity across all model families on Blackwell GB10 (`sm_121a`).

Moving forward, **SKL2 (`skl2/`) is the canonical reference**; production builds are 100% pure C11 + `skl2c` with zero `nvcc` and zero C++ invocations.

## Archived Snapshots

| Archive | Contents | Source | Files | Size | SHA-256 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `cuda_reference.tar.gz` | Complete pre-SKL2-retirement production `.cu`/`.cuh` kernels, stage orchestration, and `runtime/device/cuda/` | `409b12d62092` (`perf(tp16): AllReduce Phase 4 — warp-per-peer LDG.256 RS, idle-warp AG stats, cacheline DevCache, H=7168 fused RS+AG (-11 SLOC) (#2395)`) | 146 | 1,103,187 B | `5982a75ed96ca7fc483ac599febe792a778bc7a75b0cf7ed10b2a36305b08b88` |
| `skl2_reference.tar.gz` | Complete SKL2 kernel suite (`skl2/kernels/`), stdlib (`skl2/stdlib/`), family manifests (`skl2/models/`), and `skl2c` compiler (`skl2/compiler/`) at pure-C11 handoff | `refactor/prod-pure-c` (rebased on `48e6786`) | 32 | 476,810 B | `88df7568584adff199289b2bea6887e3f1bf49ff771935e7fb55680ecddf300c` |

## Why This Lives Under `docs/archive/`

- Excluded from production code-size ceilings (`tests/test_code_size.py`), device-neutral host scans (`tests/test_device_neutral.py`), memory-contract scans (`tests/test_memory_contracts.py`), and build dependency graphs.
- Retained in-repo solely as a reproducible historical record of the clean handoff from the CUDA reference to the SKL2 reference.
