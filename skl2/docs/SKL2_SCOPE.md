# SKL2 Subsystem Scope, Contract Surfaces, and Defect Boundaries

## 1. Purpose and Architectural Positioning

`skl2` (`skl2/compiler_c/`, `skl2/stdlib/`, `skl2/kernels/`, `skl2/models/`) is SparkPipe's standalone C11 native GPU kernel compiler and declarative model-specialization toolchain for NVIDIA Blackwell (`sm_120a` and `sm_121a`). It compiles `.skl2` source directly into 128-bit Blackwell SASS instructions, CUDA ELF64 `.cubin` binaries, `SKL2BIN` runtime bundles, dependency files, `skl2.lock.v1` cryptographic lockfiles, and zero-dependency ISO C99 host headers without invoking `nvcc`, `ptxas`, or LLVM.

This document defines the authoritative external contract of `skl2` (`EXT` pillar): what `skl2` guarantees to SparkPipe model-family runtimes and build pipelines, how defect severity is classified, and which failure modes are explicitly outside compiler scope (`[out_of_scope]`).

---

## 2. Authoritative External Guarantees

- **SKL2-EXT-01 — Offline Zero-Dependency Native Compilation.** `skl2c` must compile `.skl2` kernels, stdlib primitives, and model specifications directly into valid `sm_120a` / `sm_121a` SASS `.cubin` images, `SKL2BIN` bundles, and ISO C99 headers on Linux and macOS build hosts with zero external CUDA toolkit processes and deterministic byte-identical output for identical inputs and CLI flags.
- **SKL2-EXT-02 — Total Compiler Frontend and Lowering Behavior.** For every finite input byte stream and CLI invocation, `skl2c` must either produce a valid zero-spill binary artifact satisfying all static language/ISA budgets or terminate cleanly with a structured diagnostic (`<file>:<line>: error[E_*]: <message>`) and non-zero exit code (`1` on compilation/verification error, `2` on invalid CLI usage); `skl2c` must never segfault, trigger C undefined behavior, hang, leak temporary output files on failure, or emit truncated artifacts.
- **SKL2-EXT-03 — Zero-Spill Execution Envelope.** Every compiled kernel must execute strictly within its declared `kernel[THREADS, MAX_REGS]` register envelope (`stack == 0`, `spill_stores == 0`, `spill_loads == 0`), declared CTA thread count, architectural 63-UR uniform register ceiling, and static shared-memory budget, refusing over-budget kernels at compile time via `E_REG_SPILL` or `E_SHARED`.
- **SKL2-EXT-04 — Three-Surface Host/Device ABI Equivalence.** Kernel parameter offsets, byte widths, pointer vs scalar classifications, launch bounds (`maxntid`, `@cluster`), and NVRM short names (`<= 64` bytes) must agree identically across (a) lowered SASS `LDC`/`LDCU` constant-bank `c[0x0][0x380 + offset]` reads, (b) CUDA ELF `.nv.info.<kernel>` (`EIATTR_KPARAM_INFO`) and text manifests, and (c) emitted `--emit-c-header` / `--emit-embedded-h` C99 launch structs and `SparkSkl2BundleHeader` (`SKL2BIN\0`) containers.
- **SKL2-EXT-05 — Cryptographic Model & Primitive Lockfile Reproducibility.** `skl2c lock` and `skl2c --verify-lock` (`skl2.lock.v1`) must canonically bind every resolved model family, primitive version, variant selection, kernel AST, and compile-time scalar parameter into SHA-256 digests so any unrecorded source, parameter, or policy drift fails deterministically with `E_LOCK_MISMATCH`.
- **SKL2-EXT-06 — Atomic Build-Graph Artifact Emission.** Output files written via `-o`, `--manifest`, `--emit-c-header`, `--emit-embedded-h`, `--emit-policy-h`, `--emit-bundle`, `--emit-model-manifest`, `--emit-deps`, and `--dump-ir` must preserve mtimes when content is unchanged and replace changed targets atomically via PID-scoped temporary files so concurrent `make -j` builds never observe half-written headers or cubins.

---

## 3. Consumer Surfaces

| Surface | Entrypoints & Artifacts | Consumed By |
|---|---|---|
| CLI & Build Pipeline | `build/skl2c` (`-o`, `--check`, `--stats`, `lock`, `--verify-lock`, `--model`, `--primitive`, `--only`, `--rename`, `--arch`) | Root `Makefile`, CI offline gates, `skl2/tools/kernel_spill_audit.py`, `skl2/tools/dependent_wait_audit.py` |
| Generated C99 Host Headers | `--emit-c-header`, `--emit-embedded-h`, `--emit-policy-h` | `src/`, `model-families/*`, stage runners, NVRM kernel launchers |
| Binary Runtime Containers | `.cubin` (`ELFOSABI_CUDA`, `EM_CUDA=190`) and `.skl2bin` (`SparkSkl2BundleHeader`, 168 bytes) | `nvrm_bundle.h`, `src/spark_gpu_nvrm.c`, Blackwell `sm_120a` / `sm_121a` driver loader |

---

## 4. Defect Severity Classification

| Severity | Definition | Examples |
|---|---|---|
| **P0 (Silent Miscompilation / ABI Corruption)** | Valid `.skl2` compiles without error into wrong SASS bits, missing scoreboard waits/stalls, misencoded branch/BSSY offsets, mismatched constant-bank `0x380` / C99 struct parameter layouts, broken `@pdl` / `barrier()` ordering, or `skl2.lock.v1` digest collisions. | Missing `wait` mask on `LDG`/`LDSM`/`SHFL` consumer; 32-bit pointer offset wrap before 64-bit widening; `LOP3` LUT mismatch; C99 launch macro passing `SG_U32` for a `u64` kernel parameter. |
| **P1 (Compiler Safety / Totality / Spec Enforcement Violation)** | Any input (valid or malformed) triggers ASan/UBSan fault, OOB read/write, NULL dereference, infinite loop, division by zero in `skl2c`, or `skl2c` silently accepts a construct forbidden by the language specification (`E_MACRO_MULTI_EVAL`, `E_SMEM_WAR`, `E_PDL_HAZARD`, `E_SYNC_DEPTH`, `E_SHIFT_RANGE`, `E_UNINIT`). | Unchecked recursion or parser OOB on truncated token stream; accepting divergent `barrier()` without `E_SYNC_DEPTH`; C99 header failing `-std=c99 -pedantic -Werror`. |
| **P2 (Diagnostic Precision & Ergonomics)** | Compiler safely rejects invalid input without memory/totality violation, but reports inaccurate source `file:line` coordinates or misclassifies the `E_*` diagnostic code. | Off-by-one line number after multiline comment/string; reporting `E_INTERNAL` instead of `E_TYPE` on user syntax/type mistakes. |

---

## 5. Explicit Non-Bugs and Out-of-Scope Boundaries

The following behaviors are intentional architectural design choices in `skl2` and must be treated as non-bugs during static analysis and bug hunting:

- [out_of_scope] Host-supplied device pointer range validity: `.skl2` kernels accepting raw `global T*` pointers trust the host launcher to pass mapped device virtual addresses sized for the launched grid/problem dimensions; GPU faults caused solely by caller-supplied out-of-bounds host pointers or mismatched runtime tensor dimensions are caller bugs, whereas compiler-induced address truncation (such as 32-bit `u32` byte-offset overflow prior to `u64` promotion) IS an in-scope `P0` bug.
- [out_of_scope] Intentional `E_REG_SPILL` refusal on register pressure: `skl2c` never implements stack-frame register spilling; rejecting a kernel with `E_REG_SPILL` when live GPRs exceed `MAX_REGS` or uniform registers exceed 63 is mandatory contract enforcement, not a compiler failure.
- [out_of_scope] Batch-process `xcheck` abort on host OOM: `skl2c` is a short-lived deterministic batch CLI whose `xcheck` helper intentionally terminates with exit code `1` if host `malloc`/`calloc`/`realloc` returns `NULL`, and bulk-reclaims AST/IR allocations via `Skl2Arena` at `skl2_arena_free`.
- [out_of_scope] Pre-Blackwell GPU ISA targets: `skl2c` targets exclusively NVIDIA Blackwell `sm_120` / `sm_120a` and `sm_121` / `sm_121a`; rejecting `sm_80`, `sm_89`, `sm_90`, or `sm_100` with `E_ARCH` is by design.
- [out_of_scope] Hardware SFU fast-math domain boundaries: `MUFU` intrinsics (`exp2_f32`, `log2_f32`, `sin_f32`, `cos_f32`, `rsqrt_f32`, `rcp_f32`, `tanh_f32`) and single-step `rcp_nr1_f32` intentionally expose hardware special-function domain behavior on `0.0`, `-0.0`, `Inf`, and subnormals unless a higher-level stdlib primitive explicitly specifies full-range IEEE-754 handling.
- [out_of_scope] Offline host compilation without GPU execution hardware: `skl2c` does not link against `libcuda` or `nvidia-ko` and intentionally completes `--check` and `.cubin`/`.skl2bin` emission on macOS and CPU-only CI machines without executing kernels on a GPU.
- [out_of_scope] Model-family private fixed-multiple vectorization tails: model-private elementwise kernels (`ergo_bf16_to_f32`, `ergo_relu2_bf16`, `mm3_swigluoai_bf16`, `mm3_add_bf16`, `raon1_act_glu_tpl`, `raon1_add_bf16_256`, `s5_elem_tpl`, `ink2_elem_tpl`, `ink2_msg_gate_mix_f32`) are invoked exclusively by their owning `*_stage.h` runners on `rows * hidden` slabs where `hidden` is a compile-time multiple of 8/128; omitting sub-vector remainder loops on those model-private `u32 count` kernels is by design, whereas general `@concept(elementwise)` utilities accepting arbitrary `u64 elements` (`elem_1d_vec_pdl`, `hc_elem1d_tpl`) MUST handle 64-bit counts and tails.
