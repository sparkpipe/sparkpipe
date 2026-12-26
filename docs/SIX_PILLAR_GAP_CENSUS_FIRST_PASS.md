# Repo-Wide Six-Pillar First-Pass Gap Census (`sparkpipe/sparkpipe` & `experiencenow-ai/centaur`)

Generated via `mesh_scan_repo`, `mesh_ingest_repo`, `mesh_close_repo`, `sp_bh_mesh_inv_ledger`, `sp_bh_synthesize_pillars`, and `sp_bh_mesh_verify_pillars` on isolated clean worktrees:
- **`sparkpipe/sparkpipe` baseline SHA**: `17cd8299dd37358761eb07fe53dd08ceab0468e3`
- **`experiencenow-ai/centaur` baseline SHA**: `6c1b8aa9a2773f7ef5700426d4762b6b7a9325db`

## 1. `sparkpipe/sparkpipe` Per-Subsystem Six-Pillar Baseline Census

| Subsystem | Files | Symbols | Populated Pillars | Maturity (`/18`) | Vertex Files `[EXT, SPEC, INV, PROOF, TEST, CODE]` | Primary Missing Pillars & Owning Track |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `.` | 5503 | 32145 | 5/6 (83.3%) | 14/18 (77.8%) | `[42, 93, 1, 0, 607, 957]` | Missing `BH_V_PROOF` (`0` formal files) & bare-ID `E1..E50` bindings (`github dev`, `models`, `SKL2`) |
| `runtime` | 112 | 3428 | 2/6 (33.3%) | 4/18 (22.2%) | `[1, 0, 0, 0, 0, 110]` | Missing `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, sub-tree `BH_V_TEST` (`models`: `E1..E20`, `E35..E37`) |
| `inference` | 96 | 2408 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 96]` | Missing `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF`, sub-tree `BH_V_TEST` (`models`: `E18..E23`, `E40`) |
| `cache` | 9 | 590 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 9]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`models`: `E24..E27` transactional KV/KDA publish & CoW) |
| `model-families` | 219 | 5147 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 165]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`models`: GLM-5.3, DeepSeek-V4.1, Kimi-K3.1, Ling-3.3 `E1`, `E28`, `E49`) |
| `skl2` | 78 | 3867 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 78]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`SKL2 Compiler`: `K1..K14` & `T1..T4`) |
| `node` | 18 | 819 | 2/6 (33.3%) | 3/18 (16.7%) | `[1, 0, 0, 0, 0, 17]` | Missing `BH_V_SPEC..BH_V_TEST` in sub-tree (`sysadmin`: `F1..F8`, `E31..E32`) |
| `ring` | 10 | 415 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 10]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`models` / `sysadmin`: `E36..E37`, `E50` collectives) |
| `text` | 13 | 329 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 13]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`models`: `E49` tokenizer/EOS contracts) |
| `modules` | 140 | 1306 | 2/6 (33.3%) | 4/18 (22.2%) | `[1, 0, 0, 0, 0, 120]` | Missing `BH_V_SPEC..BH_V_TEST` in sub-tree (`models`: `E28..E29` `weightd` expert leases) |
| `deployment` | 103 | 137 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 9]` | Missing `BH_V_EXT..BH_V_TEST` in sub-tree (`sysadmin`: `E4`, `E33`, `F4` manifests) |
| `tools` | 210 | 3050 | 4/6 (66.7%) | 6/18 (33.3%) | `[1, 1, 0, 0, 1, 140]` | Missing `BH_V_INV`, `BH_V_PROOF` (`github dev` / `sysadmin`: `F9..F10` MCP & `invariant_link_audit.py`) |

## 2. `experiencenow-ai/centaur` Per-Subsystem Six-Pillar Baseline & BugHunter Post-Pass Census

| Subsystem | Files | Symbols | Baseline Pillars | Baseline Maturity | Vertex Files `[EXT, SPEC, INV, PROOF, TEST, CODE]` | Track Status / Missing Gap |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `.` | 5714 | 42697 | 6/6 (100.0%) | 17/18 (94.4%) | `[33, 93, 5, 6, 914, 1491]` | Top-level populated (`6/6`), `0/64` legacy invariants machine-closed prior to bare-ID `E/K/M/B/T/F` rollout |
| `bughunt` | 57 | 4138 | 2/6 (33.3%) | 5/18 (27.8%) | `[0, 0, 0, 0, 10, 46]` | **Upgraded in this pass: `2/6 (33.3%) -> 6/6 (100.0%)`, Maturity `5/18 (27.8%) -> 17/18 (94.4%)`, Level `1 -> 5/5`, `10/10` `B1..B10` proved + earned-tested** |
| `memcore` | 95 | 3072 | 2/6 (33.3%) | 6/18 (33.3%) | `[0, 0, 0, 0, 29, 65]` | Missing `BH_V_EXT`, `BH_V_SPEC`, `BH_V_INV`, `BH_V_PROOF` (`native memcore`: `M1..M12`) |
| `kllm` | 185 | 3713 | 6/6 (100.0%) | 14/18 (77.8%) | `[1, 18, 3, 6, 31, 121]` | `6/6` populated (`14/18` maturity), needs bare-ID `T1..T12` upgrade & `>= 80%` earned `unit/` harnesses (`models` + `SKL2`) |
| `runtime` | 61 | 1978 | 2/6 (33.3%) | 4/18 (22.2%) | `[1, 0, 0, 0, 0, 59]` | Read-only mapped for `models`: `0` local `SPEC`/`INV`/`PROOF`/`TEST` (`E11..E17` slot/fence ownership) |
| `inference` | 115 | 2235 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 112]` | Read-only mapped for `models`: `1/6` (`BH_V_CODE` only, `2,235` syms; needs `E18..E23` specs/proofs/earned tests) |
| `cache` | 14 | 699 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 14]` | Read-only mapped for `models`: `1/6` (`699` syms; needs `E24..E27` snapshot/CoW/24h-TTL proofs & earned tests) |
| `model-families` | 115 | 1592 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 70]` | Read-only mapped for `models`: `1/6` (`1,592` syms; needs `E1`/`E28`/`E49` family contracts & earned tests) |
| `skl2` | 26 | 1821 | 1/6 (16.7%) | 3/18 (16.7%) | `[0, 0, 0, 0, 0, 26]` | `1/6` (`1,821` syms; `SKL2 Compiler`: `K1..K14` ISA/0-spill/barrier proofs) |
| `scheduler` | 2 | 61 | 1/6 (16.7%) | 1/18 (5.6%) | `[0, 0, 0, 0, 0, 2]` | `1/6` (`61` syms; `models`: `E2`, `E20` fair prefill/decode chunking) |
| `node` | 14 | 582 | 2/6 (33.3%) | 3/18 (16.7%) | `[1, 0, 0, 0, 0, 13]` | `2/6` (`582` syms; `sysadmin`: `F1..F8` host/ledger/thermal proofs) |
| `ring` | 11 | 373 | 1/6 (16.7%) | 2/18 (11.1%) | `[0, 0, 0, 0, 0, 11]` | `1/6` (`373` syms; `models`: `E36..E37`, `E50` logical-batch collective chunking) |

## 3. Turnkey Read-Only Gap Map for `models` Track (Ready Immediately After TP4 KV-Bleed Rollout)

Per first-pass dispatch instructions, `models`'s active worktrees were left untouched while we mapped exact symbol, invariant, proof, and earned-test gaps across `runtime/`, `inference/`, `cache/`, `model-families/`, and `kllm/`:

1. **Sub-Tree Pillar Visibility Gap (`runtime/`, `inference/`, `cache/`, `model-families/`)**:
   - Across `sparkpipe`, top-level `tests/` holds `607` test files and `docs/` holds `93` spec files, but sub-tree scans of `runtime/` (`3,428` syms), `inference/` (`2,408` syms), `cache/` (`590` syms), and `model-families/` (`5,147` syms) have **`0` `BH_V_INV`**, **`0` `BH_V_PROOF`**, and **`0` `unit/test_*.c` earned harnesses**.
   - **Action for `models`**: Add `<subsys>/FAMILY_E_INVARIANTS.md` (`E1..E50`), `<subsys>/proofs/*.v` + `*.lean` + `proof_*.c`, and `<subsys>/tests/unit/test_*_unit.c` (`>= 80%` differential mutant kill).
2. **Priority Family `E` Proof & Earned-Test Targets**:
   - **`runtime/` (`E11..E17`)**: Mechanize sequence release-before-reuse (`E12`: `spark_slot_release`, `spark_slot_acquire`), terminal fence lifetime (`E13`: `spark_fence_retire_resources`), ordered completion publish (`E14`), cancellation drain (`E15`), and coordinated generation reset (`E16`). `sp_bh_synthesize_pillars` identified `21` standalone pure lattice-provable functions in `sparkpipe/runtime` and `18` in `centaur/runtime`.
   - **`cache/` (`E24..E27`)**: Mechanize complete KV+KDA+conv+position snapshot restore (`E24`: `SparkStageKvBindingPublishFrame`), logical-vs-physical CoW pin safety (`E25`), generation-checked transactional publish/abort (`E26`), and 24-hour hard TTL continuation equivalence (`E27`).
   - **`inference/` & `ring/` (`E18..E23`, `E35..E37`, `E50`)**: Mechanize arbitrary non-power-of-two batch packing (`E18`), shared weight-read launch verification (`E19`), deterministic fixed-order collective reduction (`E36`), and logical-batch-preserving multi-round chunking (`E50`). `sp_bh_synthesize_pillars` identified `32` pure lattice-provable functions in `sparkpipe/inference` and `11` in `ring/`.
   - **`model-families/` (`E1`, `E28..E29`, `E40`, `E49`)**: Bind strict `.experts` lazy-pack fail-closed checks (`E28`), bounded `weightd` expert working-set leases (`E29`), NaN/Inf numerical gates (`E40`), and mandatory startup EOS metadata validation (`E49`) across GLM-5.3, DeepSeek-V4.1, Kimi-K3.1, and Ling-3.3 (`47` pure lattice-provable functions in `sparkpipe/model-families`).
   - **`centaur/kllm/` (`T3`, `T5..T12`)**: `kllm/` already has `6/6` vertices populated (`6` `.v` files in `kllm/proofs/`, `14` legacy `KLLM-INV-*` entries), but `0/14` are linked under bare-ID `T1..T12` and `sp_bh_mesh_verify_pillars` executed `0` `proofs/proof_*.c` or `tests/unit/test_*.c` earned harnesses. Upgrade `kllm/INVARIANTS.md` to `T1..T12` (`alpha_dom(0) == 0` Step-0 0-KL upcycling `T3`, RAM-resident ZeRO-3 `T5`, `< 1.8 s` dual-slot weight flip `T6`, `loss_mask == 0` trap receipts `T7`, 6-vertex RLVR non-gameability `T8`, `[DEAD-END]`-pruned PUCT `T9`).

## 4. Two Cross-Repo Verifier Audits Uncovered During First-Pass Census

1. **`bughunt/src/bughunt_workspace.c:sp_bh_verify_earned_pillar` Legacy `75%` vs. `B2` `>= 80%` Threshold**:
   - Legacy `sp_bh_verify_earned_pillar` checks `mutants_killed * 4ull >= mutants_tested * 3ull` (`75%`, accommodating `test_bughunt_mesh.c:1954`'s 3-of-4 `clamp_fee` mock probe). `bughunt/src/bughunt_family_b_gates.c:sp_bh_earned_kill_gate` now enforces exact `B2` `mutants_killed * 5ull >= mutants_tested * 4ull` (`>= 80%`), proven in Lean 4 and Rocq 9 to reject `15/20` and `3/4` (`75%`) probes as `SP_BH_GATE_WEAK_REJECTED`.
2. **`bughunt/src/bughunt_mesh.c:is_authored_inv_id` `strlen(cid) < 3u` Filter**:
   - Legacy `is_authored_inv_id` filters out 2-character IDs (`E1..E9`, `K1..K9`, `M1..M9`, `B1..B9`, `T1..T9`, `F1..F9`). `bughunt/` bridges both tools cleanly via `FAMILY_B_INVARIANTS.md` (`B1..B10` for `invariant_link_audit.py`) + `BUGHUNT_INVARIANTS.md` (`B-01..B-09` for `sp_bh_mesh_inv_ledger`), and `bughunt/TECHDEBT.md` schedules `strlen(cid) >= 2u` during the Zero-Ratchet split of `bughunt_mesh.c`.
