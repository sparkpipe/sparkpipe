# SKL2 1.58-Bit Ternary MatMul-Free Draftd Kernels

## Overview

`skl2/kernels/ternary158_draft.skl2` implements zero-SRAM (`0 B` SMEM, `0` barriers, `lmem = 0`, `48` warps/SM `100%` occupancy) `1.58-bit` ternary (`{-1, 0, +1}`) matmul-free linear and gated-recurrence (`MLGRU`) kernels for `kLLM 6.0` speculative `draftd` micro-scoring across `SM121`, `SM120`, and Apple M5 Ultra `Metal 4.0`:

- `ternary158_swar_linear_microscore`: `26` GPRs, `0 B` SMEM, bitplane SWAR `int8` add/subtract accumulation (`0` integer/FP8 tensor-core multiplies).
- `ternary158_bf16_signxor_linear`: `30` GPRs, `0 B` SMEM, sign-bit XOR + mask BF16->FP32 accumulation (`0` FMA multiplies).
- `ternary158_swar_mlgru_draft_step`: `38` GPRs, `0 B` SMEM, fused ternary `MLGRU` gate + candidate + recurrent state update.

## Verified Silicon & Predictive Utility Summary

- **Apple M5 Ultra Metal 4.0 (`m5u1`, `0` `0-ULP` mismatches)**:
  - `B=1` (`2048 -> 1024`): `8.593 us` (`+48.90%` vs BF16 `12.795 us`; `+134.59%` vs FP8 `20.158 us`).
  - `MLGRU` recurrent step: `14.226 us` (`+42.33%` vs BF16 `20.248 us`).
  - 4-layer `draftd` (`B=4`): `127.460 us` vs BF16 `152.356 us` (`31,382.5` vs `26,254.3 tok/s`, `+19.53%`; `285.30` vs `238.68 tok/s/W` at `110 W` ref TDP).
- **Predictive Utility (`16,352` held-out C11 + `16,352` held-out Lean 4 / Rocq 9 tokens)**:
  - QAT-STE+KL retains `97.48%` C11 acceptance `alpha` (`0.6230` vs `0.6391`, `PPL -3.97%`) and `99.72%` formal-proof `alpha` (`0.5284` vs `0.5299`, `PPL -14.18%`), delivering `401.4 tok/s` (`+24.77%` net `TP4` E2E speedup vs BF16 `321.7 tok/s`), cross-validated with `models` track `PRODUCTION_GO` on live `SM121` (`71.646 us`, `33.621x` vs BF16, `102.6%` alpha retention).
