# SKL2 Compiler, ISA, and ABI Invariants

This document defines the 46 authoritative invariants (`SKL2-I01` through `SKL2-I46`) governing `skl2c` (`skl2/compiler_c/`), the `.skl2` language frontend/lowering pipeline, the native Blackwell `sm_120a`/`sm_121a` SASS backend, the CUDA ELF64 / `SKL2BIN` binary emitters, and generated ISO C99 host interfaces. Every proof (`skl2/tests/proofs/`), unit test (`skl2/tests/unit/`), and fuzzer (`skl2/tests/fuzz/`) links directly to these canonical invariant IDs.

---

## 1. Lexer, Literals, Imports, and Structural Totality (`SKL2-I01` – `SKL2-I05`)

- **SKL2-I01 — Lexer Totality and In-Bounds Tokenization.** `skl2_tokenize` partitions every NUL-terminated input string in linear time without reading past the terminating NUL byte, tracking exact 1-based source line numbers across `\n`, `//` comments, `/* ... */` comments, and escaped string literals, and rejecting unterminated block comments, unterminated string literals, and unrecognized characters with `E_SYNTAX`. [confirmed]
- **SKL2-I02 — Exact Numeric Literal Parsing Without Silent Wrap.** Integer literals (`u8`, `u16`, `u32`, `i32`, `u64`, decimal and `0x` hexadecimal) and floating-point literals (`f32`) reject out-of-range magnitudes, malformed suffixes, and non-finite `strtod`/`float` overflows with `E_SYNTAX` rather than silently clamping or wrapping modulo $2^w$. [confirmed]
- **SKL2-I03 — Deterministic Acyclic Import Resolution.** `skl2_load_unit` resolves `import` paths strictly relative to the importing file or declared `skl2` roots, deduplicates canonicalized file paths so shared stdlib modules load once, and rejects missing files (`E_IO`/`E_IMPORT`) or import cycles (`E_IMPORT`/`E_CYCLE`) deterministically. [confirmed]
- **SKL2-I04 — Anti-Slop Static Hygiene Enforcement.** `skl2_check_anti_slop` rejects unreachable statements after `return`, unused local registers, unused `shared` arrays, unused macros, and uninstantiated `private`/template kernels with `E_DEAD_CODE`, duplicate AST subtrees with `E_DUP_SUBTREE`, eager global/shared memory loads inside `?:` ternary branches with `E_EAGER_TERNARY_MEM`, excessive cyclomatic/nesting complexity with `E_COMPLEXITY`, and oversized kernel bodies with `E_KERNEL_TOO_LONG`. [confirmed]
- **SKL2-I05 — Insertion-Ordered Deterministic Map Iteration.** `Skl2Map` preserves exact key insertion order in `order[0..len)` across dynamic power-of-two rehashing and tombstone deletions (`used == 2`) so symbol tables, JSON model plans, `skl2.lock.v1` digests, and generated C99 headers are byte-for-byte deterministic across platforms and runs. [confirmed]

---

## 2. Macros, Templates, `constexpr`, and Declarative Resolution (`SKL2-I06` – `SKL2-I10`)

- **SKL2-I06 — Bounded Acyclic Macro Expansion.** Macro expansion rejects arity mismatches with `E_MACRO_ARITY`, direct or mutual macro recursion (`mstack`) with `E_MACRO_RECURSION`, and runaway statement blowup (`expanded_stmts > 16384`) with `E_COMPLEXITY`. [confirmed]
- **SKL2-I07 — Single-Evaluation and Capture-Free Macro Hygiene.** Macro parameters bound to impure, side-effecting, or memory-loading expressions cannot be expanded multiple times (`E_MACRO_MULTI_EVAL`), and macro-local declarations undergo hygienic renaming (`E_MACRO_HYGIENE` on violation) so caller bindings are never captured or clobbered. [confirmed]
- **SKL2-I08 — Host-UB-Free Compile-Time `const` and `if constexpr` Evaluation.** Compile-time `const` expressions, attribute arguments, and `if constexpr` conditions evaluate without signed C overflow, division/modulo by zero, or out-of-range shifts; invalid constant expressions fail with `E_CONST`, cyclic dependencies fail with `E_CYCLE`, and local shadowing of `const` bindings fails with `E_CONST_SHADOW`. [confirmed]
- **SKL2-I09 — Template Specialization and `@concept` Contract Checking.** `instantiate` checks template parameter arity and kinds (`E_TEMPLATE`), verifies `@concept` structural requirements (`E_REF`/`E_TYPE`), and emits unique mangled target kernel names (`E_DUP_DEF` on collision) before lowering. [confirmed]
- **SKL2-I10 — Acyclic Model Inheritance and Version Pinning.** `model` declarations using `extends` resolve inheritance chains acyclically (`E_CYCLE`), validate `override` fields against ancestor schemas, and resolve `primitive`/`variant` `@version` and `@latest` selectors deterministically (`E_VERSION`, `E_REF`). [confirmed]

---

## 3. Static Type System, Arithmetic Widths, and Memory Spaces (`SKL2-I11` – `SKL2-I15`)

- **SKL2-I11 — Strict Nominal Scalar, Vector, and Pointer Typing.** Operations across `u8`, `u16`, `u32`, `i32`, `u64`, `f32`, `f32x2`, `f32x4`, `u32x2`, `u32x4`, `u32x8`, `global T*`, and `shared` arrays disallow implicit narrowing, implicit signed/unsigned mixing, and arity mismatches, rejecting ill-typed expressions or intrinsic calls with `E_TYPE`, `E_ARG_COUNT`, or `E_INTRINSIC`. [confirmed]
- **SKL2-I12 — Shift-Range Totality and Raw Integer Division Rejection.** Shift counts for `<<` and `>>` with compile-time values outside `[0, bit_width - 1]` fail with `E_SHIFT_RANGE`, and runtime integer `/` or `%` on device registers fails with `E_INT_DIV` so expensive or undefined GPU integer division is never emitted implicitly. [confirmed]
- **SKL2-I13 — Compile-Time Bounded Vector Lane and Register-Array Indexing.** Vector component accessors and register-array subscripts (`reg T arr[N]`) require compile-time integer constant indices strictly within `[0, N - 1]`, failing with `E_VEC_INDEX` or `E_CONST` on out-of-bounds or dynamic indices. [confirmed]
- **SKL2-I14 — Parameter Immutability, Scope Uniqueness, and Definite Initialization.** Kernel parameters are read-only (`E_ASSIGN_PARAM`), duplicate symbol declarations in active lexical scopes fail with `E_REDECL`, and any control-flow path reading a `reg` or `ureg` prior to definite assignment fails with `E_UNINIT`. [confirmed]
- **SKL2-I15 — Shared Memory Alignment and Capacity Bounds.** Every `shared T arr[N]` allocation has positive compile-time length `N`, receives a base byte offset aligned to `max(alignof(T), 16)` where required by wide `lds`/`sts`/`ldsm`/`ldgsts` accesses, and enforces total per-CTA shared-memory limits via `E_SHARED` without unsigned overflow. [confirmed]

---

## 4. Control Flow, Reconvergence, Synchronization, and PDL (`SKL2-I16` – `SKL2-I20`)

- **SKL2-I16 — Structured Loop, `break`, and `pipeline` Discipline.** `break` statements outside enclosing `for`/`while` loops fail with `E_BREAK`, `break` inside `pipeline` loops fails with `E_PIPELINE_BREAK`, and `pipeline` headers validate canonical step/stage structure via `E_PIPELINE_SHAPE`. [confirmed]
- **SKL2-I17 — CTA Barrier Uniformity.** Thread-block `barrier()` (`BAR.SYNC`) and cluster barriers inside thread-divergent `if`/`else` branches or non-uniform loop exits fail static uniformity validation with `E_SYNC_DEPTH` to prevent warp-divergent hardware deadlock. [confirmed]
- **SKL2-I18 — Balanced `BSSY` / `BSYNC` Warp Reconvergence.** Every lowered divergent branch or loop allocates an active convergence barrier token `B_i` (`0..15`), emits `BSSY B_i, reconv_pc` prior to divergence, and emits matching `BSYNC B_i` at the immediate post-dominator reconvergence block without aliasing live `B_i` slots across nested control flow. [confirmed]
- **SKL2-I19 — Pipelined Shared-Memory WAR Hazard Prevention.** Multi-stage `pipeline` loops and `ldgsts`/`ldsm`/`lds`/`sts` sequences enforce synchronization between stage shared-memory reads and subsequent stage shared-memory writes, rejecting unguarded write-after-read hazards with `E_SMEM_WAR`. [confirmed]
- **SKL2-I20 — Programmatic Dependent Launch (`@pdl`) Memory Ordering.** Kernels annotated `@pdl` forbid global loads dependent on upstream producer grids prior to `pdl_wait()` (`ACQBULK`), forbid `pdl_wait()`/`pdl_trigger()` (`PREEXIT`) in non-`@pdl` kernels, and reject ordering violations with `E_PDL_HAZARD`. [confirmed]

---

## 5. Zero-Spill Register Allocation and Tuple Alignment (`SKL2-I21` – `SKL2-I24`)

- **SKL2-I21 — Strict Zero-Spill GPR and Uniform Register Allocation.** Register allocation assigns physical GPRs within `[0, min(MAX_REGS, SKL2_REG_LIMIT) - 1]` (`SKL2_REG_LIMIT = 248`) and uniform registers within `[0, SKL2_UREG_LIMIT - 1]` (`SKL2_UREG_LIMIT = 64`), reporting `stack_bytes == 0` and failing deterministically with `E_REG_SPILL` whenever live interference or alignment constraints cannot fit within budget. [confirmed]
- **SKL2-I22 — Natural Tuple Contiguity and Power-of-Two Base Alignment.** Multi-word values allocate contiguous, naturally aligned physical register blocks: 2-word (`u64`, `u32x2`, `f32x2`) at even base `R_{2k}`, 4-word (`u32x4`, `f32x4`, `ldsm.x4`, `ldg128`/`sts128`) at 4-aligned base `R_{4k}`, and 8-word (`u32x8`, `ldg256`/`stg256` split quads) as disjoint 4-aligned quads. [confirmed]
- **SKL2-I23 — Loop-Carried Live-Interval Closure.** Liveness analysis extends every variable live at a loop header across the entire loop body through all backedges (`[loop_start, max_backedge]`), preventing linear-scan or graph coloring from reusing a loop-carried GPR, UR, or predicate register `P0..P6` mid-iteration. [confirmed]
- **SKL2-I24 — Hardware Zero and True Sentinel Immutability.** Physical sentinels `ISA_RZ = 0xFF`, `ISA_URZ = 0xFF`, and `ISA_PT = 7` are reserved exclusively as architectural zero/true constants and are never assigned as writable virtual register or predicate destinations. [confirmed]

---

## 6. 128-Bit Blackwell SASS Encoding and Scoreboard Scheduling (`SKL2-I25` – `SKL2-I30`)

- **SKL2-I25 — Bitfield Disjointness of 128-Bit SASS Instructions.** Every `isa_encode_*` emitter in `sklc_isa_sm121.c` packs opcode `lo[11:0]`, predicate `lo[15:12]`, register/immediate operands `lo[63:16]` and `hi[40:0]`, and `isa_ctrl_bits` control metadata `hi[61:41]` into strictly non-overlapping bit slices without bit bleed across adjacent fields for all valid register (`0..255`), predicate (`0..7`), barrier (`0..7`), stall (`0..15`), wait (`0..0x3F`), and reuse (`0..0xF`) inputs. [confirmed]
- **SKL2-I26 — Mandatory Yield Flag Normalization on Extreme Stalls.** `isa_ctrl_bits(stall, yield_flag, wr, rd, wait, reuse)` enforces `yield_flag = 1` (clearing `hi` bit 45 to `0`) whenever `stall == 0` or `stall > 11`, guaranteeing legal Blackwell scheduler control words on zero-stall and long-stall instructions. [confirmed]
- **SKL2-I27 — Variable-Latency Scoreboard Write/Wait Closure.** Every variable-latency instruction (`LDG`, `LDG256`, `LDS`, `LDSM`, `LDC`, `LDCU`, `S2R`, `S2UR`, `MUFU`, `SHFL`, `POPC`, `BREV`, `FLO`, `ATOMG`, `LDGDEPBAR`) sets a valid scoreboard write barrier `wr` in `0..5`, and every reachable consumer instruction sets `wait` bit `(1u << wr)` prior to reading any produced GPR, UR, or memory state. [confirmed]
- **SKL2-I28 — Fixed-Latency ALU, Tensor-Core, Predicate, and Uniform Stall Sufficiency.** The instruction scheduler inserts stall cycles `>=` architectural RAW/WAW latency across every basic-block and CFG boundary for fixed-latency GPR ops, `ISETP`/`FSETP` predicate producers feeding `BRA`/`SEL`/predicated ops, uniform `LDCU`/`ULEA`/`UMOV` producers feeding `LDG`/`STG`/`LDS`/`STS` descriptors, and `HMMA`/`QMMA`/`OMMA` accumulator chains. [confirmed]
- **SKL2-I29 — Exact Signed Branch and `BSSY` PC-Relative Displacements.** `isa_encode_bra` encodes 4-byte-aligned signed byte deltas `off4 = delta_bytes >> 2` losslessly across `lo[23:16]`, `lo[63:34]`, and `hi[17:0]`, `isa_encode_bssy` encodes signed reconvergence targets without 32-bit wrap, and kernel epilogue padding appends `BRA -16` followed by `NOP`s to a 128-byte `.text.<kernel>` boundary. [confirmed]
- **SKL2-I30 — Exact 8-Bit `LOP3.LUT` Boolean Semantics.** Every ternary bitwise instruction emitted via `isa_encode_lop3_r` / `isa_encode_lop3_i` carries an 8-bit truth table `lut` (`hi[15:8]`) whose boolean output on `(a, b, c)` equals bit `((a & 4) | (b & 2) | (c & 1))` of `lut` and matches the lowered `.skl2` bitwise expression for all 8 input bit triples. [confirmed]

---

## 7. Constant-Bank ABI, CUDA ELF64, and `SKL2BIN` Bundles (`SKL2-I31` – `SKL2-I33`)

- **SKL2-I31 — Constant-Bank `0x380` Parameter Alignment and Disjointness.** Kernel parameters are laid out in `c[0x0]` starting at `ISA_C0_PARAM_BASE = 0x380`; each parameter `p` satisfies `(p.offset % p.align) == 0`, strictly ascending non-overlapping `[ISA_C0_PARAM_BASE + p.offset, ISA_C0_PARAM_BASE + p.offset + p.bytes)`, `p.bytes <= 0x3FFF`, and `0x380 + param_bytes <= 0x10000` (`E_PARAM_BOUNDS` / `E_ELF`). [confirmed]
- **SKL2-I32 — Blackwell CUDA ELF64 Structural Validity.** `sklc_build_cubin` emits a well-formed 64-bit little-endian ELF executable (`EI_OSABI = 0x41`, `EI_ABIVERSION = 8`, `e_machine = 190`, `e_flags = 0x06007902` for `sm_121a` or `0x06007802` for `sm_120a`), checks 16-bit section-count bounds (`slen + 1 <= 0xFFFF`, `E_ELF`), aligns `.text.<k>` to 128 bytes and `.nv.shared.<k>` to 16 bytes, records `EXIT` (`0x94D`) offsets in `EIATTR_EXIT_INSTR_OFFSETS` (`0x1C`), and emits matching reverse-ordinal `EIATTR_KPARAM_INFO` (`0x17`) records. [confirmed]
- **SKL2-I33 — `SparkSkl2BundleHeader` (`SKL2BIN`) Layout and SHA-256 Integrity.** `sklc_emit_bundle` produces a `168`-byte `SparkSkl2BundleHeader` with magic `"SKL2BIN\0"`, version `SPARK_SKL2_BUNDLE_VERSION`, verified NUL-terminated `arch`/`prim_name`/`prim_version` strings (`E_ELF` if truncated), `1 <= kernel_count <= SPARK_SKL2_BUNDLE_MAX_KERNELS`, NUL-terminated manifest bytes (`manifest_len + 1`), and a SHA-256 digest computed over the entire serialized bundle with the `sha256` header field zeroed; `sklc_nvrm_short_name` deterministically maps any symbol `> 64` bytes to `<= 64` bytes (`<leaf_up_to_51>_<12_hex_sha256>`). [confirmed]

---

## 8. Host C99 Codegen, Policy Dispatch, and `skl2.lock.v1` (`SKL2-I34` – `SKL2-I36`)

- **SKL2-I34 — Self-Contained ISO C99 Header Emission and Struct Layout Parity.** `--emit-c-header`, `--emit-embedded-h`, and `--emit-policy-h` emit comment-free, strict ISO C99 headers (`-std=c99 -Wall -Wextra -Werror -pedantic`) with validated C identifiers (`skl2_is_c_ident`, `E_DUP_DEF` on sanitized C tag collision) whose generated parameter packing and launch descriptors match `.nv.info.<k>` parameter offsets, sizes, and pointer/scalar kinds identically. [confirmed]
- **SKL2-I35 — Total Deterministic Policy Variant Selection.** Every `policy` block validates referenced runtime shape variables and target `variant` names (`E_POLICY_EXPR`), mandates a `default` clause, and emits side-effect-free C99 dispatch functions evaluating `when` clauses in exact source declaration order before returning the `default` variant. [confirmed]
- **SKL2-I36 — Lossless `skl2.lock.v1` Canonicalization and Drift Detection.** `skl2_build_lockfile_json` produces canonical JSON and SHA-256 digests sensitive to every resolved model, primitive version, variant binding, kernel AST token/structure, and IEEE-754 scalar bit pattern (distinguishing `-0.0` vs `+0.0`, `Inf`, and NaN sign/payload bits), and `skl2_verify_lockfile` rejects any missing, added, or modified lock entry with `E_LOCK_MISMATCH`. [confirmed]

---

## 9. Shipped Standard Library, Collective, Router, and Head Kernel Invariants (`SKL2-I37` – `SKL2-I40`)

- **SKL2-I37 — Pair and Multi-Lane Scale/Payload Tail Completeness.** Every `stdlib/` or `kernels/` helper that packs `K` adjacent per-lane/per-octet items into a wider store under `(idx & (K - 1)) == 0 && idx + (K - 1) < N` MUST emit a matching remainder tail store for `N mod K != 0` (`idx < N` in the final incomplete group) unless `N mod K == 0` is an enforced kernel precondition. [confirmed]
- **SKL2-I38 — 64-Bit Stride and Offset Preservation Without Unguarded `u64_lo`.** Any `u64` kernel parameter (`slot_bytes`, `slots_per_rank`, `row_stride`, `shard_stride`, `slice_elems`, `per_peer`) or widened `reg u64` / `ureg u64` stride (`mul_wide_u32(...)` or `<<`) MUST NOT be narrowed back to 32 bits via `u64_lo(...)` inside `mul_wide_u32` or pointer offset arithmetic unless `u64_hi(x) == 0` has been verified on that execution path. [confirmed]
- **SKL2-I39 — Multi-CTA WQE and Collective Publication Grid Synchronization.** Any kernel whose threads write shared global/RDMA payload regions indexed across multiple CTAs (`ctaid_x()` / `ctaid_y()` with `gridDim > 1`) MUST synchronize grid-wide completion (via atomic CTA arrival counter + `membar_sys()`, or explicit `@cluster` `cluster_sync()`) rather than CTA-local `barrier()` alone prior to ringing an MMIO/RDMA doorbell or publishing a completion sequence tag. [confirmed]
- **SKL2-I40 — IEEE-754 Order-Preserving Sort Keys and Staging-Loop Tail Parity.** Float-to-uint order keys (`route_f32_sort_key`, `sample_key_u64`) MUST preserve total IEEE-754 order across `-Inf < finite < +Inf` and isolate `NaN` strictly via `(bits & 0x7FFFFFFF) > 0x7F800000` (never mapping `+Inf` `0x7F800000` to `0`), and every shared-memory staging loop (`dyn_sts*` / `sts*`) MUST populate the entire `[0, dim)` element domain read by downstream consumer loops (including odd `dim mod 2 == 1` tails). [confirmed]

---

## 10. GEMM Epilogue Dual-Output, Pair-Store Boundary, Elementwise 64-Bit, and Block-Residual Invariants (`SKL2-I41` – `SKL2-I44`)

- **SKL2-I41 — Dual-Output GEMM Epilogue Residual Preservation (`has_f32 && has_acc`).** Every GEMM/MMA epilogue (`std_gemm_store_pair`, `std_mma_store_elem`, `std_mma_store_tile`) accepting independent `out_f32` and `accum_bf16` pointers MUST execute the `accum_bf16` read-modify-write accumulation across all active columns `col < out_dim` even when `out_f32` vector fast paths (`stg64`) are enabled (gating vector `out_f32`-only stores on `has_acc == 0` as well as 8-byte base and row-stride alignment). [confirmed]
- **SKL2-I42 — Multi-Element Pair Store Odd-Dimension Tail Safety.** Every 2-element packed global store (`stg32` with `pack_bf16x2` or `stg64` with `pack_u32x2` in `ink2_mma_store_pair`, `raon1_moe_mma_tpl`, `mx_small_store`, `qmma_store_f32_tile`, `k3_mma_tile_store`) MUST guard `col + 1 < output_dim` (emitting a scalar `stg16`/`stg32` tail store when `col + 1 == output_dim`) and natural 4B/8B row-stride alignment so odd `output_dim` never clobbers row `r + 1` or writes past `rows * output_dim`. [confirmed]
- **SKL2-I43 — General `@concept(elementwise)` 64-Bit Count and Tail Completeness.** General `@concept(elementwise)` kernels accepting `u64 elements` (`hc_elem1d_tpl`, `elem_1d_vec_pdl`) MUST iterate in 64-bit without `u64_lo(elements >> k)` truncation above `2^(32+k)` elements and MUST process trailing `elements & ((1 << k) - 1)` scalar elements. [confirmed]
- **SKL2-I44 — Block-Residual Shared-Memory Capacity and Sentinel `row_pos` Safety.** Fixed-capacity shared-memory reductions indexed by runtime block/query counts (`ink2_attn_res_f32` `sh_w[64]`, `sh_inv[16]`) MUST bound `n_blocks + 1 <= 16` and `n_queries <= 4`, and attention kernels accepting `0xFFFFFFFF` (`ATTN_NO_ROW`) in `row_pos` (`ink2_fa_init_rows`, `ink2_gqa_step_vec`) MUST guard `rp + 1` 32-bit wraparound and `qpos - pos` unsigned distance underflow. [confirmed]

---

## 11. Post-Divergent-Return Synchronization and Policy Tag Collision Invariants (`SKL2-I45` – `SKL2-I46`)

- **SKL2-I45 — Post-Divergent-Return Barrier and Synchronization Prohibition (`cta_ret_div` / `warp_ret_div`).** Any kernel control-flow path reachable after a non-CTA-uniform early `return` (`cta_ret_div != 0` in `compile_runtime_if` / `compile_stmt` `STMT_RETURN`) MUST reject subsequent `barrier()` and `cluster_sync()` calls in `eval_bar_intrinsic` with `E_SYNC_DEPTH` (just as lane-divergent `warp_ret_div != 0` rejects `warpsync()`), preventing partial-CTA and partial-cluster hardware barrier deadlocks. [confirmed]
- **SKL2-I46 — Context-Independent Collision-Free Policy Tag Constants (`Skl2PolicyTag`).** Every emitted `SKL2_TAG_<NAME>` constant in `emit_policy_c99` / `--emit-policy-h` MUST map distinct policy string literals to strictly distinct non-zero `Skl2PolicyTag` (`int64_t`) values (`!= SKL2_TAG_NONE`) invariant to `#include` order across multiple policy headers and free of unprobed raw-hash linear-probe aliasing. [confirmed]


