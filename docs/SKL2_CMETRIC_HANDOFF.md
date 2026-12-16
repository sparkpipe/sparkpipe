# SKL2 SM121 `cmetric` Hill-Climb — Developer Handoff

**Last Updated:** `2026-12-16`
**Baseline Commit on `main`:** `854ddcd8d` (Wave 44, PR #2865: `cmetric = 97.31` / `sum_round = 97.30800`, `SKL2_CEILING = 32,828`)
**Scorer & X-Ray Tooling:** [`tests/cmetric_lib.py`](../tests/cmetric_lib.py), [`tools/cmetric.py`](../tools/cmetric.py), [`tests/cmetric_xray.py`](../tests/cmetric_xray.py)
**CPU Numerical Oracle & Compiler Gate:** [`tests/test_skl2_cpu_exec.py`](../tests/test_skl2_cpu_exec.py), [`tests/skl2_ast_c99.py`](../tests/skl2_ast_c99.py), [`tests/test_skl2c.py`](../tests/test_skl2c.py)
**Companion Fleet Qualification Handoff:** [`docs/RAIS_56_HANDOFF.md`](RAIS_56_HANDOFF.md) (Group 7: `SKL2 cmetric -> 100.0+` lifts all 56 models simultaneously)

---

## 1. Executive Snapshot (Post-Wave 44 on `main`)

`cmetric` ([`tests/cmetric_lib.py`](../tests/cmetric_lib.py)) is the fleet-weighted GB10 (`sm_121a`) SASS code-efficiency metric calibrated so **`100.0` matches CUDA Wave-9 (`52.15` RAIS)** and **`110.0` represents a `+10%` bare-metal SASS speedup over CUDA**.

| Metric / Ratchet | Initial Baseline | Wave 22 | Wave 43 | Wave 44 (`854ddcd8d`) | Goal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Balanced Fleet `cmetric`** | `~83.0` | `93.96` | `97.12` (`97.12100`) | **`97.31` (`97.30800`)** | `100.0` (CUDA parity) -> `110.0` (+10%) |
| `cat mma_gemm_moe` (`38%` wt) | — | `92.95` | `96.98` | **`96.98`** | `102+` |
| `cat attention_indexer` (`28%` wt) | — | — | `94.75` | **`95.27`** (`+0.52`) | `102+` |
| `cat skinny_gemv` (`14%` wt) | — | — | `99.15` | **`99.15`** | `103+` |
| `cat recurrent_hybrid` (`11%` wt) | — | — | `99.88` | **`100.58`** (`+0.70`) | `105+` |
| `cat norm_hc_route_epilogue` (`9%` wt) | — | — | `96.44` | **`96.44`** | `101+` |
| `asp cycle_efficiency` | — | — | `84.48` | **`84.57`** | **#1 remaining gap** |
| `asp memory_overlap` | — | — | `97.69` | **`97.72`** | Strong |
| `asp sm121_occupancy` | — | `106.52` | `113.56` | **`114.08`** | Strong (`+14%` vs CUDA) |
| `asp tensor_core_and_udp` | — | — | `104.46` | **`104.57`** | `100%` UDP saturated (`0.0000pt` left) |
| `asp sync_and_pdl` | — | — | `92.97` | **`92.97`** | **#2 gap** (loop `barrier()` count) |
| **`SKL2_CEILING`** ([`tests/test_code_size.py`](../tests/test_code_size.py)) | `33,190` | `33,155` | `32,915` | **`32,828`** (`-87` lines) | Monotone `<= 32,828` |

---

## 2. Operational Rules, Datacenter Routing & Hard Invariants

### A. Datacenter Ops Hardware-Independent Routing & Credit Conservation
1. **Datacenter Ops is the single owner of all physical Spark hardware** (80 Fleet Sparks across Fleets 1–5 + 32 Ad-Hoc Sparks + `omen5090` `draftd`):
   - **NEVER** SSH into Sparks to start, stop, or swap engines.
   - **NEVER** hardcode fleet numbers (`fleet1`..`fleet5`), Spark hostnames, IPs, or TCP ports in code, scripts, or agent configs.
   - **Always route through the unified `all` endpoint** (`https://sparkpipe.ai/pay/api`, `X-SparkPipe-Fleet: all`, configured via `./tools/agy-plugin-sparkpipe/install.sh`) and pass the **exact resident model ID** (check via `sparkpipe_status` or `sp status`; e.g. `kimi-k3.1-pro`, `glm-5.3`, `qwen3.8-max`, `deepseek-v4.1-flash`, `qwen3.8-27b-fp8`, `qwen3.8-27b-bf16`).
2. **Conserve Agent Credits via Datacenter Delegation**:
   - Do **not** spawn Antigravity subagents (`invoke_subagent`) for file/SASS sweeps. Instead, run orchestration locally and offload heavy kernel/compiler audits to resident datacenter models via `sparkpipe_ask` / `sparkpipe_fanout` / `sparkpipe_panel` or the `sp ask` CLI, passing local file line ranges (`-f path:start-end`) so files are sent directly from disk.
   - **`sp ask` CLI `-s` flag warning**: In `sp ask`, `-s` is **`--session <session_id>`** (there is no `--system` flag on the CLI; only the MCP tool `sparkpipe_ask` has `system`). Never pass instruction text to `-s`! Put `"IMPORTANT: You have NO tools, NO file-reader, and NO shell access. All relevant code is attached above. Do NOT attempt any tool call — output your complete analysis and exact skl2 code directly in plain Markdown (zero // or /* */ comments inside skl2 code).\n\n"` at the top of your prompt, and scope each `sp ask` to 1–2 kernel templates so it finishes well inside the 300s HTTP read timeout:
     ```bash
     sp ask -e all -m kimi-k3.1-pro \
       -f skl2/kernels/attention.skl2:2140-2335 \
       -o /tmp/w45_audit.md \
       "IMPORTANT: You have NO tools, NO file-reader, and NO shell access..."
     ```

### B. Repository & Compiler Hard Gates
1. **Pure inference-only scope**: Public `sparkpipe` contains **zero** training kernels, training macros, or `kLLM` code (`SKL2_TRAIN_CEILING` is separate/reserved; do not import training primitives).
2. **Zero comments outside `tests/`**: No `//` or `/* */` anywhere in `.c`, `.h`, `.skl2`, `.sh`, or `Makefile` outside `tests/` ([`tests/test_no_source_comments.py`](../tests/test_no_source_comments.py)).
3. **Monotone code-size ratchet**: `SKL2_CEILING` (`32,828`) and `CEILING` (`235,602`) in [`tests/test_code_size.py`](../tests/test_code_size.py) must stay flat or ratchet **downward** on every PR. Compact surrounding macro formatting whenever adding logic.
4. **Compiler & SASS invariants** ([`tests/test_skl2c.py`](../tests/test_skl2c.py), [`tests/test_complexity_ceiling.py`](../tests/test_complexity_ceiling.py)):
   - `stack == 0` (`0` spills; exceeding `kernel[threads, max_regs]` aborts with `E_REG_SPILL`).
   - `<= 80` statements per kernel/macro (`E_KERNEL_TOO_LONG`), `CCN <= 16` (`E_COMPLEXITY`), nesting depth `<= 4` in `.skl2` (C files: `CCN <= 65`).
   - `0` constant-blind 8-statement AST clones (`E_DUP_SUBTREE`).
   - **No memory ops inside `?:` ternary expressions** (`E_EAGER_TERNARY_MEM`) — both arms of `?:` evaluate eagerly in `skl2c`; use `if (...) { ... } else { ... }` for conditional loads.
   - `sizeof(...)` in C files is allowed **only** inside `memcpy`, `memset`, `memmove`, or `strncmp`.
   - `static_smem + dynamic_smem <= 101,376` B on SM121 (`sm_121a`) and SM120 (`sm_120a`).
   - Never loosen existing register, warp-occupancy, instruction-count, or SMEM bounds in [`tests/test_skl2c.py`](../tests/test_skl2c.py) — only tighten them as kernels improve.
5. **Real Hardware Fidelity**: Never game [`tests/cmetric_lib.py`](../tests/cmetric_lib.py) with synthetic ops or dead branches. Verify every modified kernel numerically via [`tests/test_skl2_cpu_exec.py`](../tests/test_skl2_cpu_exec.py) (which compiles `.skl2` ASTs to native C99 and executes all 348 production kernels on CPU against reference math) and verify cross-warp SMEM address disjointness and RAW/WAR barriers by hand.

---

## 3. Fast Turnkey Worktree, 2-Second Scoring & Gate Workflow

```bash
# 1. Create a fresh wave worktree from latest main
git fetch origin main && git checkout main && git pull --ff-only origin main
git worktree add -b perf/skl2-cmetric-wave45 ../sparkpipe-w45 origin/main
cd ../sparkpipe-w45

# (Optional) If copying a warm build/ directory from another worktree, ALWAYS delete stale .d files:
# cp -R ../sparkpipe/build ./build && find build -name '*.d' -delete

# 2. Build skl2c and snapshot baseline cmetric scores (build/cmetric_base.json)
make -j build/skl2c
python3 tests/cmetric_xray.py --save-base

# 3. After editing any .skl2 or sklc_*.c file, re-score incrementally (~2s cached):
make -j build/skl2c && python3 tests/cmetric_xray.py --diff

# 4. Run targeted C99 CPU numerical execution on modified kernel group (~5s):
python3 -c 'import sys; sys.path.insert(0, "tests"); import test_skl2_cpu_exec as t; h = t.Skl2CpuHarness(); t._test_wave30_sh_gqa_shard_tiled(h); print("PASS")'

# 5. Inspect current fleet-wide ranked opportunities anytime:
python3 tests/cmetric_xray.py --xray --top 25
```

### Mandatory Pre-PR Verification Gate Suite
Run all of these before opening any PR:
```bash
python3 tests/test_code_size.py
python3 tests/test_no_source_comments.py
python3 tests/test_complexity_ceiling.py
python3 tests/test_memory_contracts.py
python3 tests/test_doc_paths_exist.py
python3 tests/test_status_truth.py
python3 tests/test_sklc.py
python3 tests/test_cuda_performance_contracts.py
python3 -u tests/test_skl2_cpu_exec.py
python3 -u tests/test_skl2c.py
```

---

## 4. How `cmetric_lib.py` Aligns With GB10 (`sm_121a`) Hardware

Understanding [`tests/cmetric_lib.py`](../tests/cmetric_lib.py) (`score_kernel_sass`, lines 318–555) avoids dead-end experiments:
- **Backward-Branch Loop Weighting (`4x`)**: Instructions inside backward-branch loops carry weight `4.0` vs `1.0` outside loops. Removing 1 `MOV_R` or 1 `BAR.SYNC` inside a K-loop or KV-tile loop has 4× the impact of prologue/epilogue edits.
- **Aspect A — `cycle_efficiency` (`84.57`, largest fleet gap)**: `base_cyc_eff * 1.12 - 0.55 * mov_ratio - 0.35 * nop_ratio + reuse_bonus`.
  - `HMMA/QMMA/OMMA` credit `10..16` productive cycles; memory/FP/SHFL credit up to `4.5`; integer/address ALU (`IADD3/IMAD/SHF/LOP3/ISETP/SEL`) credit up to `2.2`; UDP ops credit up to `2.5`.
  - `MOV_R` credits only `0.25` AND directly subtracts `0.55 * mov_ratio` while inflating `w_tot_cyc`!
  - Setting hardware operand `.reuse` bits (`bits 58..61` of 128-bit SASS word) earns up to `+0.04` `reuse_bonus` while preventing register-bank read-port stalls on Blackwell.
- **Aspect B — `memory_overlap` (`97.72`)**: Average scheduled stall distance between load issue (`SB0..SB5`) and scoreboard wait (`saturating log1p` curve over `8..120` cycles), number of distinct write scoreboards + `depbar_le(>0)`, and wide load (`128b` / `LDG256` / `LDSM` / `LDGSTS`) fraction. Using `LDGSTS` with only synchronous `depbar_le(0)` incurs a `0.65x` `sb_score` penalty.
- **Aspect C — `sm121_occupancy` (`114.08`)**: GB10 SM121 has `65,536` vector GPRs/SM (`8`-reg allocation quantum), `48` max warps/SM, `101,376` B max SMEM/SM. `target_warps` is `12` (`mma_gemm_moe`), `20` (`attention_indexer`), `24` (`skinny_gemv`), `16` (`recurrent_hybrid`), `24` (`norm_hc_route_epilogue`), saturating at `1.15 * target_warps`:
  - **4-warp CTA (`128` threads)**: `128` regs -> `16w` (4 CTAs); **`96` regs -> `20w` (5 CTAs)**; **`80` regs -> `24w` (6 CTAs)**; **`64` regs -> `32w` (8 CTAs)**; **`40` regs -> `48w` (12 CTAs)**. *(Note: `104` regs still gives `4` CTAs = `16w` because `5 * 128 * 104 = 66,560 > 65,536`!)*
  - **8-warp CTA (`256` threads)**: `240` regs -> `8w` (1 CTA); `128` regs -> `16w` (2 CTAs); **`96` regs STILL gives `16w` (2 CTAs, since `3 * 256 * 96 = 73,728 > 65,536`!)** — an 8-warp CTA **must reach `<= 80` regs** (`3 * 256 * 80 = 61,440 <= 65,536`) to jump `16w -> 24w` (3 CTAs), `<= 64` regs for `32w` (4 CTAs), or `<= 40` regs for `48w` (6 CTAs)!
- **Aspect D — `tensor_core_and_udp` (`104.57`)**: For MMA kernels, combines `tc_density = (mma_insns * 12.0) / w_tot_cyc` with `udp_ratio`. Cutting `MOV_R` and scalar address bloat inside MMA loops increases `tc_density` directly! (`udp_ratio` is already 100% saturated across all 348 kernels.)
- **Aspect E — `sync_and_pdl` (`92.97`)**: `@pdl` (`acqbulk()` placed after `>= 2` prologue setup ops + `preexit()`) minus `min(0.35, 0.09 * loop_bar_sync)` and `min(0.20, 0.05 * loop_bssy)`.

---

## 5. Post-Wave-44 Fleet X-Ray Leaderboard (`854ddcd8d`)

### Top Unsaturated Occupancy Cliffs
```text
+0.0408pt wt=0.00491 sh_gqa_shard_tiled_192_128_p          (attention.skl2) cm=87.1 regs=128->80 smem= 4160 w=16->24
+0.0400pt wt=0.00482 sh_gqa_shard_tiled_128_128_p          (attention.skl2) cm=85.6 regs=128->80 smem= 4160 w=16->24
+0.0366pt wt=0.00440 sh_gqa_shard_tiled_512_512_p          (attention.skl2) cm=83.5 regs=128->80 smem= 4160 w=16->24
+0.0354pt wt=0.00427 sh_gqa_shard_tiled_256_256_p          (attention.skl2) cm=81.1 regs=128->80 smem= 4160 w=16->24
+0.0292pt wt=0.00351 sh_attn_latent_prefill_512_64         (attention.skl2) cm=84.4 regs=128->80 smem=   16 w=16->24
+0.0288pt wt=0.00347 sh_attn_latent_prefill_512_0          (attention.skl2) cm=83.9 regs=128->80 smem=   16 w=16->24
+0.0185pt wt=0.00390 sh_gqa_shard_tiled_192_128_d          (attention.skl2) cm=95.7 regs=128->96 smem= 6208 w=16->20
+0.0182pt wt=0.00385 sh_gqa_shard_tiled_128_128_d          (attention.skl2) cm=93.8 regs=128->96 smem= 4160 w=16->20
+0.0174pt wt=0.00210 d41_attend_qt2_table_256              (attention.skl2) cm=86.8 regs=128->80 smem=    0 w=16->24
+0.0174pt wt=0.00209 d41_attend_qt2_freq_256               (attention.skl2) cm=85.8 regs=128->80 smem=    0 w=16->24
+0.0169pt wt=0.00356 sh_gqa_shard_tiled_512_512_d          (attention.skl2) cm=89.0 regs=128->96 smem=16448 w=16->20
+0.0162pt wt=0.00342 sh_gqa_shard_tiled_256_256_d          (attention.skl2) cm=86.2 regs=128->96 smem= 8256 w=16->20
+0.0128pt wt=0.00135 k3_mla_gather_prefill_6head_256       (attention.skl2) cm=77.0 regs=182->128 smem=   0 w= 8->16
+0.0128pt wt=0.00333 qwen_gdn_scalar_chunk_128_128_128_pdl (recurrent.skl2) cm=95.0 regs=112->80 smem=    0 w=16->24
+0.0128pt wt=0.00333 qwen_gdn_scalar_chunk_128_128_64_pdl  (recurrent.skl2) cm=95.7 regs= 96->80 smem=    0 w=16->24
```

### Top Weighted Overall Cycle + Memory + Sync Gap Kernels
```text
+0.1664pt (cyc=0.060 mem=0.061 syn=0.045) sh_delta_rule_chunk_128               (recurrent.skl2) cm=101.3 A=0.74 B=0.67 E=0.45 bars=13 dist=32.4
+0.1654pt (cyc=0.060 mem=0.061 syn=0.045) sh_delta_rule_chunk_64                (recurrent.skl2) cm=101.4 A=0.74 B=0.67 E=0.45 bars=12 dist=32.4
+0.1453pt (cyc=0.051 mem=0.053 syn=0.041) sh_delta_rule_chunk_32                (recurrent.skl2) cm=101.9 A=0.75 B=0.67 E=0.45 bars=12 dist=30.5
+0.1397pt (cyc=0.038 mem=0.061 syn=0.041) sh_delta_rule_chunk_16                (recurrent.skl2) cm=103.0 A=0.80 B=0.64 E=0.45 bars=12 dist=22.0
+0.1319pt (cyc=0.065 mem=0.041 syn=0.026) sh_gqa_shard_tiled_192_128_p          (attention.skl2) cm= 87.1 A=0.59 B=0.73 E=0.45 bars= 5 dist=42.8
+0.1318pt (cyc=0.066 mem=0.041 syn=0.025) sh_gqa_shard_tiled_128_128_p          (attention.skl2) cm= 85.6 A=0.58 B=0.73 E=0.45 bars= 5 dist=42.4
+0.1279pt (cyc=0.063 mem=0.042 syn=0.023) sh_gqa_shard_tiled_256_256_p          (attention.skl2) cm= 81.1 A=0.55 B=0.69 E=0.45 bars= 5 dist=36.8
+0.1274pt (cyc=0.062 mem=0.042 syn=0.023) sh_gqa_shard_tiled_512_512_p          (attention.skl2) cm= 83.5 A=0.57 B=0.70 E=0.45 bars= 5 dist=37.5
+0.0981pt (cyc=0.053 mem=0.027 syn=0.018) sh_attn_latent_prefill_512_0          (attention.skl2) cm= 83.9 A=0.54 B=0.75 E=0.45 bars= 5 dist=56.2
+0.0980pt (cyc=0.052 mem=0.027 syn=0.019) sh_attn_latent_prefill_512_64         (attention.skl2) cm= 84.4 A=0.54 B=0.75 E=0.45 bars= 5 dist=56.5
```

---

## 6. Audited Wave 45–48 Battle Plan (Exact Code Patterns & Correctness Guards)

Five datacenter model audits (`kimi-k3.1-pro`, `qwen3.8-max`, `qwen3.8-27b-fp8`) were already completed and hand-verified for Wave 45. Here are the exact ready-to-implement designs and the subtle traps already caught by hand:

### Priority 1: `sh_gqa_shard_tiled_{128_128,192_128,256_256,512_512}_{p,d}` (`+0.25` to `+0.40` Fleet Pts)
- **File**: [`skl2/kernels/attention.skl2`](../skl2/kernels/attention.skl2) (`sh_gqa_load_q` through `sh_gqa_shard_tiled_tpl`, ~L2147–L2335).
- **1A — Eliminate `285–435` `MOV_R`s in `*_p` AND delete `4–16 KB` `s_qtail` static SMEM in `*_d`**:
  - Currently `sh_gqa_tile_qk` calls `sh_gqa_load_qv_step(qb0_, qb1_, m_bits, st, qv)` across `WARP_K_STEPS = 8/12/16` unrolled steps, emitting 4 runtime `SEL`/`MOV` predicates (`m_bits & 2`, `m_bits & 4`) + vector pack shuffles per step inside the `4x`-weighted tile loop (`285..435` weighted MOVs!).
  - **Exactness proof for replacing `sh_gqa_load_qv_step` with unmasked `mla_load_qv_step(0, qb0_, qb1_, 0, st, qv)`**:
    1. Early exit `if (ids[0] == 0) { preexit(); return; }` ensures `rows >= 1, heads >= 1, HD >= 128` whenever `sh_gqa_load_q` runs.
    2. `sh_gqa_load_q` already clamps inactive rows' `q_off0`/`q_off1` to `0`, so `mla_load_qv_step(0, ...)` only reads `query_bf16[0 .. WARP_K_STEPS*16 - 1]`, strictly inside `[0 .. HD - 1]` of row 0, head 0.
    3. `HMMA.16816` keeps row 0 (`sc[fr][0..1]`) and row 1 (`sc[fr][2..3]`) completely disjoint, `V_GROUPS > 1` sums `sc` elementwise per row, and `sh_gqa_tile_mask_max` unconditionally sets `e_ = 0, f_ = 0, bm_ = 0` for any inactive row (`mem == 0`), evaluating `(0) ? sc : u32_as_f32(ATTN_NEG_INF)` directly to `-inf` before softmax (even if `query_bf16[0]` held `NaN`!).
  - **Trap to avoid**: Do **not** wrap `sh_gqa_tile_qk` in `if ((m_bits & 6) == 6) { unmasked } else { masked }` — emitting both unrolled branches keeps all `285` MOVs in the static `.cubin` text section! Replace `sh_gqa_load_qv_step` directly with `mla_load_qv_step(0, ...)`, and switch `*_d` from `Q_REGS = 0` (`s_qtail`) to `Q_REGS = 99` (L1/L2 Q-streaming, freeing `4,096..16,384` B static SMEM per CTA so 3 CTAs of `128_128_d` fit in `101,376` B on real GB10 hardware!).
- **1B — Occupancy Promotion (`*_d`: `128 -> 96` regs = `16 -> 20` warps/SM)**:
  - On `*_d` (`BLOCK_WARPS = 4`, `128` threads), dropping `REGS` from `128` to **`96`** promotes all four `*_d` kernels from `16` to **`20` warps/SM** (`+0.070` fleet pts on Aspect C alone!).
  - Stage epilogue-only scalars (`r_s0, h_s0, act_m, part_blk`) into a tiny **static** `shared u32 s_ep[8]` before `sh_gqa_run_tiles` and reload before `sh_gqa_store_both`.
  - **Trap to avoid**: Never stage epilogue scalars past `slot_u32 + TILE * 2` in **dynamic** SMEM unless also updating the C host launcher's `dynamic_smem` byte size — otherwise real GPU launches fault OOB of dynamic SMEM!

### Priority 2: `sh_attn_latent_prefill_512_{0,64}` (`+0.09` to `+0.14` Fleet Pts)
- **File**: [`skl2/kernels/attention.skl2`](../skl2/kernels/attention.skl2) (`sh_lsp_*` and `sh_attn_latent_prefill_tpl`, ~L1855–L1995).
- **Audited refactoring (`128 -> 80` regs = `16 -> 24` warps/SM, `4562 -> <4200` insns, `210.5 -> ~155` MOVs)**:
  1. Replace advancing `lqp`/`hqp` 64-bit pointers with invariant `(lbase, hbase, loff)` where `sh_lsp_load_qv` uses `ptr_add(lbase, loff + st * 8, 4)` and `ptr_add(lbase, loff + st * 8 + 4, 4)` (`-4` live regs across the tile loop).
  2. Re-derive `qt_ = wid >> 2`, `qh_ = (wid >> 1) & 1`, `qp_ = wid & 1`, `cw_ = wid & 3`, and `sw0_` inside `sh_lsp_consume_tile` instead of passing 5 live registers across `sh_lsp_tile_loop` (`-5` live regs), and stage `(q_pk, r_pk, h_pk)` into `s_meta` so `REGS` drops from `128` to **`80` (`24` warps/SM = `+0.058` fleet pts on Aspect C alone)**.
  3. Vectorize `sh_lsp_store_direct_half` via `WH_B` SMEM staging (`sts64` -> `lds128` -> `stg128`) to eliminate 32 `pack_u32x2` + `stg64` sequences per copy.
  - **CRITICAL DEADLOCK GUARD**: Do **not** put `barrier()` inside `if (do_lo_ != 0)` or `if (do_hi_ != 0)`! Because `lq` depends on `(qt_ << 4) + (lane >> 2)`, `row + lq <= last_row` diverges across lanes within the same warp/CTA on partial tail blocks. Either stage per-lane into disjoint `WH_B` addresses using intra-quad/warp indexing with **no** `barrier()`, or execute `barrier()` unconditionally outside `if (do_lo_ != 0)`.

### Priority 3: `std_gemm_mma_nvfp4_128` & `std_gemm_grp_fp8_128x128` (`+0.05` to `+0.09` Fleet Pts)
- **Files**: [`skl2/kernels/mma_gemm.skl2`](../skl2/kernels/mma_gemm.skl2) (~L790–L1002) & [`skl2/stdlib/mma.skl2`](../skl2/stdlib/mma.skl2) (~L110–L125).
- **`std_gemm_mma_nvfp4_128` (`12 -> 16` warps/SM)**:
  - `std_gemm_mma_tpl<4, 3, 128>` (`128` threads = `4` warps/CTA, `128` regs) declares `shared u32 smem[3 * 2560]` = `30,720` B static SMEM -> `floor(101,376 / 30,720) = 3` CTAs = `12` warps/SM.
  - Switching `STAGES` from `3` to `2` (`std_gemm_mma_tpl<4, 2, 128>`) drops static SMEM to `20,480` B -> `4` CTAs = **`16` warps/SM** (check any `smem` test assertion in [`tests/test_skl2c.py`](../tests/test_skl2c.py)).
- **`std_gemm_grp_fp8_128x128` (`240 -> 128` regs, `8 -> 16` warps/SM)**:
  - At `256` threads (`8` warps), each warp owns `64x32` (`MF = 4, NF = 4`: `acc[16] = 64` regs + unchunked `part[16] = 64` regs because `moe_fp8_mma_k128_scale_acc` only chunks `(MF == 4 && NF == 2)`!), AND dynamic SMEM is `98,304` B/CTA (fitting only 1 CTA/SM on real GB10 hardware).
  - Generalize `(MF == 4 && NF == 2)` to `(MF == 4)` in [`skl2/stdlib/mma.skl2`](../skl2/stdlib/mma.skl2) (`part` drops `64 -> 16` regs immediately). Better yet, check whether the C host launcher derives `blockDim.x` from the `.skl2bin` manifest `maxntid` for `std_gemm_grp_fp8_128x128`: if so, parameterizing `THREADS = 512` (`16` warps/CTA, `WARPS_M = 2, WARPS_N = 8 -> MF = 4, NF = 2`, `acc[8] = 32` regs, `part[2] = 8` regs, `a_src[4] = 8` regs) compiles at `<= 128` regs and delivers **`16` warps/SM inside 1 CTA (`98,304` B SMEM)** on real GB10 silicon!

### Priority 4: `sample_rows_pdl_256` (`head.skl2`, `+0.04` to `+0.06` Fleet Pts)
- **File**: [`skl2/kernels/head.skl2`](../skl2/kernels/head.skl2) (~L209–L327; `cm = 84.9, insns = 2280, mov = 192.5`).
- **Surgical optimizations**:
  1. Hoist `reg u32x4 z4_ = pack_u32x4(0, 0, 0, 0);` before `unroll (w_ = 0..4)` in `sample_select_u64` (`-96` MOVs across the 8 radix passes).
  2. Fold the sequential `top_k` (`floor_key = 0, by_mass = 0`) and `nucleus` (`floor_key = flr_, by_mass = 1`) calls in `sample_pick_best` into a 2-iteration runtime loop sharing **one** `sample_select_u64` expansion (`u64 ky_ >= 0` is identically true when `floor_key == 0`), cutting ~500 static instructions and ~35 lines of `.skl2`!
  3. Parallelize `sample_hist_pick` (`SINGLE == 0`) across warp 0 using **contiguous descending 8-bin chunks** (`rev_bin = ((31 - lane) << 3) + (7 - b_)` for `b_ = 0..8` — do **not** stride by 32 or radix order breaks!) + 5-step warp inclusive prefix + `ctz(ballot(above_io + pref >= target))`.
  4. Tighten `max_regs` on `sample_rows_pdl_t` from `96` to `40` if `regs <= 40` (`48` warps/SM).

### Priority 5: Wave 46–48 Targets (`98.2 -> 100.0+`)
1. **`draft_q38_attn_split_128`** ([`skl2/kernels/attention.skl2`](../skl2/kernels/attention.skl2)): Stream Q via `ldg32_persist` (`160 -> 80` regs) and single-stage or ping-pong K/V tiles into `16,640` B static SMEM (`33,024 -> 16,640` B) to jump **`12 -> 24` warps/SM (`2x` occupancy)**.
2. **`sh_delta_rule_chunk_{16,32,64,128}`** ([`skl2/kernels/recurrent.skl2`](../skl2/kernels/recurrent.skl2), `+0.617` combined fleet headroom): Reduce loop `barrier()` count (`12..13 -> <= 6`) by fusing disjoint SMEM writes across adjacent WY/delta stages and issuing next-chunk global loads before `barrier()`.
3. **Remaining `8 -> 16` and `16 -> 24` warp promotions**:
   - `k3_mla_gather_prefill_6head_256` (`182 -> 128` regs = `8 -> 16w`, same Q-streaming pattern as Wave 44 `g5n_mla_gather_prefill_*_256`)
   - `qwen_gdn_scalar_chunk_128_128_{64,128}_pdl` (`96/112 -> 80` regs = `16 -> 24w`)
   - `d41_attend_qt2_{table,freq}_256`, `k3_expanded_gather_prefill_256`, `g4_local_prefill_attn_{512_q2,256_q4}*` (`128 -> 80` regs = `16 -> 24w`)
   - `sh_attn_prefill_sparse_union_256` (`cm = 83.9, A = 0.37, B = 0.52, dist = 9.8`) and `idx_score_bf16_paged_*` ([`skl2/kernels/indexer.skl2`](../skl2/kernels/indexer.skl2), `cm = 88.7..89.1`).
4. **Global Compiler Pass in [`skl2/src/sklc_codegen.c`](../skl2/src/sklc_codegen.c) for `cycle_efficiency` (`84.57`)**:
   - Audit hardware SASS operand `.reuse` bit emission (`bits 58..61`) on consecutive `HMMA` / `QMMA` / `OMMA` / `FFMA` / `IADD3` / `IMAD` / `LOP3` instructions sharing a source GPR in the same operand slot (`+reuse_bonus` across all 348 kernels + fewer Blackwell register-bank conflicts), and coalesce redundant `MOV_R` quad-pack copies around `pack_u32x4` / `pack_u32x2` without extending live ranges across loop back-edges (always verify `0` `E_REG_SPILL` across all 1,281 `sm_121a`/`sm_120a` kernels via `test_skl2c.py`).
