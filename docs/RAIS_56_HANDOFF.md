# RAIS v1.2 (56-Model All-Weights) Developer Handoff

**Last Updated:** `2026-12-16`
**Engine Commit Certified on `fleet0`:** `73c53668c` (`Pure C11 + Zero-NVIDIA NVRM + skl2`, `cmetric = 97.02`)
**Latest 56-Model Receipt:** [`qualification/releases/wave7b-v12-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl`](../qualification/releases/wave7b-v12-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl)
**Single-Source Model Catalog:** [`site/models-catalog.json`](../site/models-catalog.json) (`schema_version: 2`, 56 canonical basket models + 4 `-fp8` variants = 60 specs)
**Scorer & Site Generator:** [`tools/rais_score.py`](../tools/rais_score.py), [`tools/site_models.py`](../tools/site_models.py)

---

## 1. Executive Summary & Current Fleet RAIS State

RAIS v1.2 (`basket_id = "v1.2-all-weights"`) scores SparkPipe across **all 56 canonical weight-backed models** on disk (`12` Tier-1 flagships @ `3.31%` each, `21` Tier-2 models @ `1.66%` each, `23` Tier-3 models @ `1.10%` each; weights sum to `100.00%`). Under **Strict Fleet RAIS**, any unrun or `INVALID` model contributes `0.0`, making `0 -> 1` first-light inference bring-up the highest-leverage hill-climb action.

### Current Certified Snapshot (`73c53668c` on `16x-gb10-1x100g`)

| Metric | Pre-Sweep (`19/56`) | Current Certified (`31/56`) | Delta / Note |
| :--- | :---: | :---: | :--- |
| **Certified `VALID` Models** | `19 / 56` (`37.57%` wt) | **`31 / 56` (`58.01%` wt)** | `+12` models certified at single commit `73c53668c` |
| **Strict Fleet RAIS** *(missing = 0)* | `19.60` | **`28.78`** | **`+9.18` (`+46.8%`)** |
| **Covered Mean RAIS** *(across `VALID`)* | `52.17` | **`49.62`** | `12` zero-tuning bring-ups averaged `43.28` out of the box |
| **Historical `v1.0-initial` (`19/19`)** | `51.66 VALID` | **`51.66 VALID`** | Preserved bit-exact (`+1.32` vs W7H CUDA, `+5.51` strict vs W9 CUDA) |
| **Pillars (Covered Weighted Mean)** | `P1 38.9 / P2 70.1 / P3 42.5 / P4 50.1 / P5 63.1` | **`P1 36.23 / P2 69.43 / P3 40.35 / P4 45.35 / P5 65.64`** | `Base R = 40.64`, `30/31` (`96.8%`) batch-invariant, `0` serving errors |

### Support Matrix Across All 56 Canonical Models & Projected Fleet RAIS Trajectory

| Group | Models | Fleet Weight | Effort | Cumulative Strict RAIS Estimate |
| :--- | :---: | :---: | :--- | :---: |
| **1. Certified `VALID` (`73c53668c`)** | **31** | **58.01%** | Done (committed in `wave7b-v12-73c53668c`) | **`28.78`** *(achieved)* |
| **2. Wired on `fleet0`, root-caused bugs** | **3** | **4.42%** | Fix `STAGE-LANES` (`ernie-5.5-flash`, `gigachat4-37b-a4b`) & SWA/group-indexer (`hy4-flash`) | **`~30.8 – 31.2`** |
| **3A. Packed + C11 adapter already built** | **2** | **4.97%** | **Zero C code, zero packing** — wire stage-lane JSON (`motif-3`, `mistral-large-4`) | **`~33.1 – 33.6`** |
| **3B. C11 driver + `sparkpipe_pack` in `main`** | **9** | **16.57%** | **Zero C code** — run `sparkpipe_pack`, rsync to `spark0..sparkf`, wire JSON | **`~41.0 – 42.5`** |
| **4. Tiny (`5–18` line) DRY family macro reuse** | **7** | **10.50%** | Compile-time spec/macro entries on existing `*_stage.h` (`<= 0` net C lines) | **`~46.0 – 48.0`** |
| **5. Moderate architecture extensions** | **4** | **4.97%** | Extend `dsv41_flash_stage.h` (`deepseek-v4-pro`), `gemma4_stage.h`, LongCat | **`~50.0 – 52.0`** *(56/56 bring-up)* |
| **6. Wave 7C shared runtime/wire speedups** | *(all 56)* | *(100%)* | Multi-lane decode chaining + `FP8_B16` prefill wire + `draftd` `8 GiB` pool | **`~58.0 – 61.0`** *(at `cmetric 97`)* |
| **7. SKL2 `cmetric 97.02 -> 100.0`** | *(all 56)* | *(100%)* | Compiler occupancy / QMMA / epilogue scheduling | **`~62.0 – 65.0+`** |

> **Key takeaway on `73c53668c` fast-path:** Because **Groups 3A + 3B (11 models, `21.55%` fleet weight)** require **zero C/SKL2 source edits**, if you pack and wire them against the *already-deployed* `73c53668c` binaries on `fleet0`, you can append their 11 `VALID` receipts directly to the `73c53668c` fleet receipt (`31/56 -> 42/56`, Strict RAIS `28.78 -> ~40+`) **without re-sweeping the 31 already-certified models**! Once you touch C/SKL2 code (Groups 2, 4, 5, 6), bundle those C changes together and run one clean single-SHA full-fleet sweep so `--strict-provenance` passes on the new commit SHA.

---

## 2. Operational Rules, Hardware Governance & Credit Conservation

### A. Single Hardware Owner (Datacenter Ops vs `fleet0`)
1. **Datacenter Fleets (80 Fleet Sparks in Fleets 1–5 + 32 Ad-Hoc Sparks + `omen5090` `draftd`) are owned exclusively by Datacenter Ops:**
   - **NEVER** SSH into Datacenter Sparks to start, stop, or swap engines.
   - **NEVER** hardcode fleet numbers (`fleet1`..`fleet5`), Spark hostnames, IPs, or TCP ports in code or agent configs.
   - **NEVER** touch `/home/spec/dc-*` or port `:8540` (`dc-model_swap.json`) on `rtx5090`.
   - **Maximize Datacenter MCP usage to conserve agent tokens:** Route code audits, root-cause reviews, config comparisons, and multi-model panels through `sparkpipe_ask`, `sparkpipe_fanout`, and `sparkpipe_panel` (`https://sparkpipe.ai/pay/api`, `X-SparkPipe-Fleet: all`) using exact resident model IDs (check live residency via `sparkpipe_status`; e.g. `kimi-k3.1-pro`, `glm-5.3`, `qwen3.8-max`, `deepseek-v4.1-flash`, `qwen3.8-27b-fp8`, `qwen3.8-27b-bf16`). Pass local file ranges (`files: ["/abs/path/file.h:100-320"]`) so files are read directly from disk without spending context tokens, and reuse `session_id` on follow-ups.
   - Need a non-resident model loaded in the datacenter? Open a `model-request` issue (`https://github.com/sparkpipe/datacenter/issues/new?template=model-request.yml`) per `MODEL_GOVERNANCE.md`.

2. **`fleet0` (`rtx5090` `:8440` + `spark0..sparkf` `16x-gb10-1x100g`) is dedicated to `sparkpipe dev` qualification:**
   - Swap controller: `http://127.0.0.1:8440` on `rtx5090` (config: `/home/spec/sparkpipe-swap/model_swap.json`; Bearer token: `/srv/workspace/sparkpipe/swap-controller/token`).
   - **Mandatory `CONNS_8465 == 0` pre-check:** Before deactivating `:8440` or starting a benchmark, verify `ss -tn state established '( sport = :8465 )' | tail -n +2 | wc -l` is `0` on `rtx5090`.
   - **CRITICAL `rtx5090` Host RAM Trap (`draftd-engine` + `draftd-engine-nvrm`):**
     - `rtx5090` has `122 GiB` host RAM. Each `fleet0` hub drafter pair (`sparkpipe-draftd-engine.service` + `sparkpipe-weightd-hub.service` and `sparkpipe-draftd-engine-nvrm.service` + `sparkpipe-weightd-hub-nvrm.service`) pins ~`52–55 GiB` of host RAM via NVRM `OSAllocPages` (invisible in `ps` `RSS`, directly reducing `/proc/meminfo` `MemAvailable`).
     - If **both** pairs stay running simultaneously, `MemAvailable` drops to ~`6.8 GiB`, causing `capacity_exceeded` when activating `qwen4-35b-a3b` or restoring `inkling2-lane` (`18.9 GB` pack + `5.3 GB` margin)!
     - Whenever `:8440` is `idle` (and before restoring `inkling2-lane` or starting a `draftd-engine-nvrm` model), stop idle `fleet0` hub drafter units:
       ```bash
       su - spec -c 'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user stop \
         sparkpipe-draftd-engine.service sparkpipe-weightd-hub.service \
         sparkpipe-draftd-engine-nvrm.service sparkpipe-weightd-hub-nvrm.service 2>/dev/null || true'
       ```
       *(Verified: `/home/spec/dc-*` has zero references to these local `rtx5090` units; `hub_draftd.sh start` starts the needed unit on demand during `:8440` `/activate`.)*
   - **Mandatory `inkling2-lane` (`:8493`) restoration after every `fleet0` session:**
     - Deactivate `:8440`, stop idle `draftd` units above, run:
       ```bash
       su - spec -c 'bash /srv/workspace/sparkpipe/inkling2-lane/launch.sh >/srv/workspace/sparkpipe/inkling2-lane/logs/restore.log 2>&1'
       curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8493/v1/models  # MUST be 200
       ```
   - **Always detach sweeps on `rtx5090` & avoid `pkill -f` self-kill:**
     - Launch sweeps detached via `setsid nohup bash /srv/workspace/sparkpipe/sweep-w7b-allweights/run.sh </dev/null >>.../nohup.log 2>&1 &` so client laptop sleep never kills a running swap.
     - When sending commands with `pkill -f` over SSH, use `ssh -T rtx5090 << 'REMOTE'` (heredoc on stdin) so `bash -c '...'` does not match its own argument string and exit `255`.

### B. `rtx5090` & `spark0..sparkf` Disk Space Map (DO NOT FILL `/srv/workspace` OR `/mnt/cold-raid6`!)

| Host / Mount | Free Space | Policy |
| :--- | :---: | :--- |
| `rtx5090:/srv/workspace` | ~`103–280 GB` (`94%` full) | **NO model packs!** Small logs, configs, and binaries only. |
| `rtx5090:/mnt/cold-raid6` | ~`320 GB` (`99.5%` full) | **READ-ONLY for raw checkpoints!** Never write packs here. |
| `rtx5090:/mnt/flychess` | **`3.0 TB` free NVMe** | **Primary fast staging scratch** for `sparkpipe_pack --out`. |
| `rtx5090:/mnt/cold-raid5/sparkdata` | **`22 TB` free RAID5** | **Long-term archive** for finalized `.tp16` pack directories. |
| `rtx5090:/mnt/sneakerraid/packs` | **`56 TB` free RAID** | **Long-term archive** (already holds `mistral4_1t.mxfp4.tp16`). |
| `spark{0..f}:~/sparkdata/` | **`~669 GB` free / Spark** | **Local per-rank NVMe shard path** (`rank00.pack` on `spark0` .. `rank15.pack` on `sparkf`). Always stage per-rank shards locally so `cold_boot_s` (`P5a`) is `3–12s` instead of `65–100s` over network mounts! |

### C. Stage-Lane KV Capacity Configuration Law (Avoid `P5b` & `262K` `B8_long` Failures)
When creating or editing any stage-lane `deployment.json` (`spark0..sparkf`) and `model_resident.json` (`rtx5090`):
1. **Never leave `kv_physical_page_capacity` / `kv_logical_page_capacity` at smoke values (`2048`, `8192`, `32768`)**:
   - Compute `usable_kv_bytes ≈ (112 GiB - per_rank_pack_bytes - 6 GiB)` and set `kv_physical_page_capacity = floor(usable_kv_bytes / page_bytes)` (aligned down to `1024` pages) with `kv_logical_page_capacity >= kv_physical_page_capacity`.
2. **Always set `"kv_backing_maximum_bytes": 137438953472` (`128 GiB`)** in both `deployment.json` and `model_resident.json`:
   - The default in `runtime/stage_kv_binding.c:279` is `80 GiB` (`85,899,345,920`), which refuses initialization (`status=2`) whenever small/medium models unlock `75–108 GiB/rank` of physical KV RAM!

---

## 3. Repository Hygiene & Strict C11 / SKL2 Engineering Laws

Every PR runs `CI/lanes` and `CI/light-tests`. Follow these invariants strictly:
1. **Zero NVIDIA user-space dependencies:** 100% pure C11 + `skl2` talking directly to Linux open `NVRM` ioctls (`vendor/`). Never link `libcuda`, `libcudart`, `cuBLAS`, `NCCL`, or invoke `nvcc`.
2. **Hard line-count ceilings (`tests/test_code_size.py`):**
   - `inference`: `161,308` | `skl2`: `32,915` | `skl2_train`: `1,800` | `tools`: `41,466` | total ceiling: `237,489`.
   - Always prefer DRY compile-time table/struct parameterization of existing `model-families/*/source/*_stage.h` drivers over duplicating files (`<= 0` net lines whenever possible). Markdown files (`docs/*.md`, `PERFORMANCE_STATUS.md`) and JSON receipts are excluded from `test_code_size.py`.
3. **Strict C style gates (enforced by unit tests):**
   - **Zero comments** (`//` or `/* ... */`) in non-test C/header/SKL2 files.
   - **Zero `#ifndef FOO` / `#define FOO` fallback defaults** in headers — pass explicit config structs or explicit per-target header definitions.
   - **Never put two unbraced `if`/`for` statements on the same line.**
   - **Never modify `tools/rais_bench.py`** prompts, thresholds, or gates to inflate RAIS.
4. **DRY Catalog & Site Sync:**
   - Never hardcode model rooflines or duplicate model lists. Edit [`site/models-catalog.json`](../site/models-catalog.json), score via [`tools/rais_score.py`](../tools/rais_score.py), update [`qualification/rais_history.jsonl`](../qualification/rais_history.jsonl), and run `python3 tools/site_models.py` (verify with `python3 tools/site_models.py --check`).
5. **Local git workspace:**
   - Never work in `/Users/cem/Downloads/sparkpipe`. Use `/Users/cem/sparkpipe` (`main`) and a clean worktree (currently `/tmp/sparkpipe-w7c`), and clean up temporary worktrees after merging.

---

## 4. Root-Caused Bug Fixes for the 3 Failing Wired Lanes (`+4.42%` Weight)

These 3 models are **already packed, distributed to `spark0..sparkf`, and wired in `/home/spec/sparkpipe-swap/model_swap.json`**. Fixing their C bugs unlocks `34/56` coverage (`~+2.1` Strict Fleet RAIS).

### Bug 1 & 2: `ernie-5.5-flash` (`T2`, `1.66%`) & `gigachat4-37b-a4b` (`T3`, `1.10%`) — `STAGE-LANES` `lanes=2` Prefill Crash at `rows=2048`

- **Observed Crash Logs on `spark0`:**
  - `ernie-5.5-flash` (`~/stage-lanes/ernie55_flash/lane0/root/logs/residentd-*.log`):
    ```text
    STAGE-LANES rank=0 lanes=2 rows=2048 split=1024+1024 rounds=423+423 fences=43 whole=0
    NVRM-ERROR op=queue_wait owner=gpu stream 1 code=31 GPU fault 31 (MMU fault, FAULT_PDE at 0x16acbcc000); at an event wait; last kernel launched tp_piece_stage
    model_residentd adapter_submit status=io_error rank=0 stage=0 submission=1000609 kind=1 rows=2048 lanes=1
    ```
  - `gigachat4-37b-a4b` (`~/stage-lanes/gigachat4_37b/lane0/root/logs/residentd-*.log`):
    ```text
    STAGE-LANES rank=0 lanes=2 rows=2048 split=1024+1024 rounds=72+72 fences=32 whole=0
    NVRM-ERROR op=queue_wait owner=gpu stream 1 code=0 no GPU progress for 10 s; at an event record; last kernel launched stage_store_outputs_u32_f32
    model_residentd adapter_submit status=io_error rank=0 stage=0 submission=1000399 kind=1 rows=2048 lanes=1
    ```
- **Exact Root Causes & Fixes:**
  1. **Dual-stream `STAGE-LANES` (`has_lanes = 1u`) shared scratch/collective collision at `rows=2048`:**
     - Both `kE55Spec` (`model-families/ernie55/source/ernie55_stage.h`) and `kG4Spec` (`model-families/gigachat4/source/gigachat4_stage.h`) set `.has_lanes = 1u`, causing `stage_runner` to split `rows=2048` prefill into `lanes=2` (`1024+1024`) concurrent GPU streams without per-lane isolation of collective sequence windows / indexer buffers.
     - **Immediate safe fix (alsos fixes `gigachat4-708b-a41b`!):** Set `.has_lanes = 0u` in `kE55Spec` and `kG4Spec` (matching the certified single-lane TP16 MLA drivers), OR partition collective sequence slots and stage scratch per `lane_id`.
  2. **Additional collective buffer & sequence-count under-allocation in `ernie55_stage.h` (must fix alongside `.has_lanes`):**
     - In `modules/ernie55_tp16_resident_decode_stage/source/spark_ernie55_tp16_stage_serving.c:20`, `Ernie55Tp16CollectiveSequences` reserves only `E55_HIDDEN * 4u` (`8,193` sequences at `rows=2048`), whereas:
       - `E55HcaAttention` (`ernie55_stage.h:233`) calls `ALL_GATHER` on `rows * 2048` per rank (`16 * 2048 = 32,768 = 8 * E55_HIDDEN` elements/row),
       - `E55DsaAttention` (`ernie55_stage.h:345`) calls `ALL_GATHER` on `rows * (4 * 576)` per rank (`16 * 2304 = 36,864 = 9 * E55_HIDDEN` elements/row), and
       - `E55DsaAttention` (`ernie55_stage.h:338`) calls `ALL_GATHER` on `gather_units = 5,248` units (`16 * 5248 = 83,968` sequences!).
       - **Fix:** Replace raw `CudaStageRound(..., ALL_GATHER, ...)` calls with `CudaStageAllGather(base, stream, rows, width, E55_HIDDEN, ...)` and size `Ernie55Tp16CollectiveSequences` for `max(9u * max_rows, 16u * indexing_units_max)`.
     - In `model-families/ernie55/source/ernie55_stage.h:575-576`, `gather_bytes = (uint64_t)s->indexing_units_max * E55_HIDDEN * b2` is missing the `deg *` multiplier (`ALL_GATHER` writes `deg * gather_units * E55_HIDDEN * b2`, overflowing `deg * q_bytes` by up to `128 KiB` when `cand_offset + rows * keep * 8` rounds up to `unit_bytes`). Multiply `gather_bytes` by `deg`.

### Bug 3: `hy4-flash` (`T2`, `1.66%`) — Fast & `0`-Error Run (`raw_rais = 37.99`), Failed Exactness Gates (`prose_exact`, `code_exact`, `prefix_exact`)

- **Observed Metrics:** `pure_boot = 5.55s`, `usable_kv_gib = 92.2 GiB`, `B1 = 40.3 tok/s`, `B1l = 35.6 tok/s`, `B1_spec = 53.1 tok/s`, `B8 = 173.9 tok/s`, `PF8K = 2,460 tok/s`, `errors = 0`, `gates = {'prose_exact': False, 'code_exact': False, 'prefix_exact': False, 'errors': 0}`.
- **Why `hy4-preview` passes `100%` (`45.54 VALID`) while `hy4-flash` fails exactness:** `hy4-flash` activates three flash-only codepaths in `model-families/hy4/source/hy4_stage.h` (`sliding_window = 1024` SWA layers, `index_kpool = 4` compressed group indexer, and latent MoE + `engram_layers = 4`):
  1. **SWA tree-verify slot vs logical position bug (`prose_exact`, `code_exact`):**
     - At `hy4_stage.h:375`, KV is stored into physical `store_pos = step->tree != 0u ? step->slots : step->positions`.
     - However, `hy4_flash_window_list_256` (`hy4_stage.h:390`) and `hy4_split_selected_256` (`hy4_stage.h:511`) build the SWA selected-token table using logical `step->positions` instead of the branch's physical ancestor `step->slots` (`step->fork_positions` / `step->slot_offsets`). Candidate tree branches therefore attend to sibling draft tokens instead of their own tree ancestors!
  2. **`HyKeepRows` corrupts the `index_kpool = 4` compressed group indexer (`prose_exact`, `code_exact`):**
     - At `hy4_stage.h:842-843`, `CudaStageKeepMoveTwoViewsC(..., state->index_views, HyIndexKvLayers(g), ...)` moves `step->slots[r] -> step->positions[r]` across all `2 * index_layers` views. The second half (`grp_view = index_views[index_layers + slot]`) is indexed by **4-token group index `pos / 4`**, not token index `pos`! Only move per-token `raw_view` (`index_layers`) via `KeepMove`, then re-run `hy4_flash_index_pool_group_128` over the touched `(pos / 4)` groups.
  3. **Chunk / prefix boundary pooling (`prefix_exact`):**
     - Audit `hy4_flash_index_pool_group_128` (`hy4_stage.h:383`) when prefill or cached prefix length is not a multiple of `4` (or across `2048`-row chunks), and ensure `HyExperts` latent MoE `HyDense16` uses deterministic accumulation across prefill/decode boundaries (`exact = 1u` or tail-exact split).

---

## 5. Complete Bring-Up Cookbook for All 22 Unwired Basket Models (`37.02%` Weight)

### Standard 4-Step Bring-Up Procedure on `fleet0`
1. **Pack on `rtx5090` (if not already packed):**
   ```bash
   /srv/workspace/sparkpipe/bin/sparkpipe_pack <subcmd> \
     --source <RAW_CHECKPOINT_DIR> \
     --out /mnt/flychess/<pack_name>.tp16 \
     --tp 16 --name <model_contract_name>
   mv /mnt/flychess/<pack_name>.tp16 /mnt/cold-raid5/sparkdata/<pack_name>.tp16
   ```
2. **Distribute rank shards `00..15` to `spark0..sparkf` local NVMe:**
   ```bash
   su - spec -c '
   HEX=(0 1 2 3 4 5 6 7 8 9 a b c d e f)
   for r in $(seq 0 15); do
     rr=$(printf "%02d" $r); h=spark${HEX[$r]}
     ssh -n $h "mkdir -p ~/sparkdata/<pack_name>.tp16"
     rsync -a /mnt/cold-raid5/sparkdata/<pack_name>.tp16/*rank${rr}.pack $h:~/sparkdata/<pack_name>.tp16/ &
   done; wait'
   ```
3. **Provision stage-lane directory & register in `/home/spec/sparkpipe-swap/model_swap.json`:**
   - Clone a sibling lane on `spark0..sparkf` (`~/stage-lanes/<family>/lane0/root/{deployment.json,lane.sh}`) and on `rtx5090` (`/srv/workspace/sparkpipe/<lane>-kv-api/model_resident.json`), point `"adapter_library"` to the `.so` below, set full physical KV pages + `"kv_backing_maximum_bytes": 137438953472`, and add the model entry to `/home/spec/sparkpipe-swap/model_swap.json` (`POST /reload` or restart `:8440` when idle).
4. **Certify on `fleet0`:**
   - Run `/srv/workspace/sparkpipe/sweep-w7b-allweights/run_all_wired.py` (which auto-discovers every canonical model present in `model_swap.json` that does not yet have a `VALID` receipt!).

---

### Group A — 2 Models Already Packed + C11 Adapters Already Built (`4.97%` Weight, ~15 Min)

| Model ID | Tier / Wt | Existing Pack Location | Adapter `.so` & Contract in `main` | Action Needed |
| :--- | :---: | :--- | :--- | :--- |
| `motif-3` | `T2` (`1.66%`) | **Already on `spark0..sparkf`:** `~/sparkdata/motif3.tp16` | `build/libmotif3_tp16_serving_adapter.so`<br>`model_contracts/motif3_authoritative.json` | Only wire stage-lane JSON + `model_swap.json` entry and sweep! |
| `mistral-large-4` | `T1` (`3.31%`) | **Already packed on `rtx5090`:** `/mnt/sneakerraid/packs/mistral4_1t.mxfp4.tp16/*.rank{00..15}.pack` | `build/libmistral4_1t_mxfp4_tp16_serving_adapter.so`<br>`model_contracts/mistral4_1t_authoritative.json` (+ `mistral4_dspark_draft_stage`) | Rsync `rank00..15` to `spark0..sparkf:~/sparkdata/mistral4_1t.mxfp4.tp16/`, wire JSON + `model_swap.json`, and sweep! |

---

### Group B — 9 Models with C11 Drivers + Adapters + `sparkpipe_pack` Already in `main` (`16.57%` Weight, Zero C Changes)

| Model ID | Tier / Wt | Raw Checkpoint Path on `rtx5090` | `sparkpipe_pack` Command | Adapter `.so` Target in `Makefile` |
| :--- | :---: | :--- | :--- | :--- |
| `keye-vl-671b` | `T1` (`3.31%`) | `/mnt/cold-raid5/models/keye-vl-671b-a37b-dfbf86e7942f` | `pack-keye-vl --tp 16 --name keye_vl` | `build/libkeye_vl_tp16_serving_adapter.so` |
| `gigachat4-708b-a41b` | `T1` (`3.31%`) | `/mnt/cold-raid5/models/gigachat4-708b-a41b-4606462222c9` | `pack-gigachat4 --tp 16 --name gigachat4_708b` | `build/libgigachat4_708b_fp8_tp16_serving_adapter.so` *(fix `kG4Spec` `.has_lanes=0u` too)* |
| `beam-1.0-501b` | `T2` (`1.66%`) | `/mnt/cold-raid5/models/beam-1.0-501b-a23b-bf16-d98eeedd9db4` | `pack-beam --tp 16 --dtype fp8 --name beam_501b` | `build/libbeam_fp8_tp16_serving_adapter.so` |
| `intern-s2-397b` | `T2` (`1.66%`) | `/mnt/cold-raid5/models/intern-s2-397b-bf16-85c1f58844e6` | `pack-qwen38 --tp 16 --name intern_s2_397b` | `build/libintern_s2_397b_bf16_tp16_serving_adapter.so` |
| `inkling-2-small` | `T2` (`1.66%`) | `/mnt/cold-raid5/models/inkling-2-small-nvfp4-aac974122acd` | `pack-inkling2 --tp 16 --name inkling2_small` | `build/libinkling2_small_tp16_serving_adapter.so` |
| `lingsante-3.1-flash` | `T2` (`1.66%`) | `/mnt/cold-raid5/models/lingsante-3.1-flash-mxfp4-56229393c303` | `pack-ling --tp 16 --name lingsante31_flash` | `build/liblingsante31_flash_mxfp4_tp16_serving_adapter.so` |
| `lingsante-3.1-air-vl` | `T3` (`1.10%`) | `/mnt/cold-raid5/models/lingsante-3.1-air-vl-mxfp4-be6dd27338cd` | `pack-ling --tp 16 --name lingsante31_air` | `build/liblingsante31_air_mxfp4_tp16_serving_adapter.so` |
| `daisyrose-27b` | `T3` (`1.10%`) | `/mnt/cold-raid5/models/daisyrose-27b-fp8-f0aceacead8b` | `pack-qwen38 --tp 16 --name daisyrose_27b` | `build/libdaisyrose_27b_fp8_tp16_serving_adapter.so` |
| `raon-1-nano` | `T3` (`1.10%`) | `/mnt/cold-raid5/models/krafton-raon-1-nano-b2ad9e4ba2e3` | `pack-raon1 --tp 16 --name raon1_nano` *(also check `/mnt/cold-raid5/sparkdata` for pre-packed nano shards)* | `build/libraon1_nano_tp16_serving_adapter.so` |

---

### Group C — 7 Models Requiring Only `5–18` Line DRY Family Parameterizations (`10.50%` Weight)

1. **`deepseek-prover-v2-671b`** (`T2`, `1.66%`, `/mnt/sneakerraid/models/deepseek-prover-v2-671b-a51f899d0599`):
   - **100% bit-identical transformer & MoE geometry** (`61L`, `H=7168`, `256E` top-8, YaRN `40x`, `FP8`) to `keye_vl_tp16_resident_decode_stage`!
   - **Recipe:** Allow `strcmp(mtype, "deepseek_v3") == 0` in `tools/sparkpipe_pack_keye_vl.h:45`, parameterize `model_id`/`program` in `modules/keye_vl_tp16_resident_decode_stage/source/spark_keye_vl_tp16_stage_serving.c`, and build `libdeepseek_prover_v2_671b_tp16_serving_adapter.so`.
2. **`ling-3.2-flash`** (`T2`, `1.66%`, `/mnt/sneakerraid/models/ling-3.2-flash-2c2bc8b2842a`):
   - **100% identical geometry** (`72L`, `H=4096`, `512E` top-8, `FP8`) to `LING31_FLASH` in `modules/ling3_resident_decode_stage/`!
   - **Recipe:** `sparkpipe_pack pack-ling` already packs this checkpoint with zero changes; add a `LING32_FLASH` target macro binding the contract ID `ling32_flash` in `ling3_resident_decode_stage`.
3. **`mimo-v2.6-distill-qwen-9b`** (`T3`, `1.10%`, `/mnt/cold-raid6/models/mimo-v2.6-distill-qwen-9b`):
   - `Qwen3_5ForConditionalGeneration` hybrid GDN + GQA (`32L`, `H=4096`, `16Q/4KV` `head_dim=256`, GDN `16k/32v`, `BF16`).
   - **Recipe:** `sparkpipe_pack pack-qwen38` already packs it out of the box; parameterize `qwen38_27b_resident_decode_stage` via a small `QwenHybridConfig` spec entry (`32L, H=4096` vs `64L, H=5120`).
4. **`inkling-2-mini`** (`T3`, `1.10%`, `/mnt/sneakerraid/models/inkling-2-mini-7a67ae2314b4`):
   - `inkling2_mini_resident_decode_stage` already runs TP1 live on `rtx5090:8493`!
   - **Recipe:** Parameterize `inkling2_mini_resident_decode_stage` for `TP16` using the exact head-padding pattern already implemented in `spark_inkling2_small_tp16_stage_model.h` + `sparkpipe_pack pack-inkling2 --tp 16`.
5. **`gemma-4-12b`** (`T3`, `1.10%`, `/mnt/cold-raid5/models/gemma-4-12b-it-43c9d014b231`):
   - Standard dense Gemma-4 (`48L`, `H=3840`, `inter=15360`, `16Q`, `sliding_kv=8 dim=256`, `full_kv=1 dim=512`, `k_eq_v=1`) — add a compile-time spec entry to `model-families/gemma4/source/gemma4_stage.h` + `pack-gemma4`.
6. **`deepseek-prover-v2-7b`** (`T3`, `1.10%`, `/mnt/sneakerraid/models/deepseek-prover-v2-7b-a8d9e14432b2`):
   - Standard dense `LlamaForCausalLM` (`30L`, `H=4096`, `inter=11008` [`11008 / 16 = 688`], `32Q/32KV dim=128`, YaRN `16x`) — instantiate via dense `gemma4_stage.h` (`gelu_mlp=0, qk_norm_weighted=0, untied_head=1`).
7. **`joyai-vl-interaction`** (`T3`, `1.10%`, `/mnt/cold-raid5/models/joyai-vl-interaction-86124c620fad`):
   - Standard dense `Qwen3VLForConditionalGeneration` text trunk (`36L`, `H=4096`, `inter=12288` [`12288 / 16 = 768`], `32Q/8KV dim=128`, QK-norm, `rope_theta=5e6`) — instantiate via dense `gemma4_stage.h` (`qk_norm_weighted=1, gelu_mlp=0`).

---

### Group D — 4 Remaining Specialized Checkpoints (`4.97%` Weight)

1. **`deepseek-v4-pro`** (`T1`, `3.31%` — **#1 single unrun `dRAIS` target!**, `/mnt/cold-raid6/models/deepseek-v4-pro-0813-ga`):
   - `DeepseekV4ForCausalLM` (`61L`, `H=7168`, `128H`, `q_lora=1536`, `o_groups=16`, `index_n_heads=64`, `index_topk=1024`, `moe_inter=3072`, `384E` top-6, `FP8+MXFP4`).
   - **Recipe:** Parameterize `model-families/dsv41_flash/source/dsv41_flash_stage.h` + `tools/sparkpipe_pack_dsv41.h` from `40L / H=5120 / 256E` to `61L / H=7168 / 384E`.
2. **`longcat-flash-omni`** (`T2`, `1.66%`, `/mnt/cold-raid5/models/longcat-flash-omni-f65b9038a559`):
   - `28L`, `H=6144`, dual-sublayer MLA (`self_attn.0` / `self_attn.1`) + ScMoE with `zero_expert_num = 256` zero/identity experts (routed weight bypasses compute for indices `>= real_experts`).
3. **`aion-1.0-instruct-2.3b`** (`T3`, `1.10%`, `/mnt/cold-raid5/models/aion-1.0-instruct-2.3b-28902cbfd9f4`):
   - `28L`, `H=2048`, `inter=8192`, `24Q/8KV` — pad `24Q/8KV -> 32Q/16KV` for `TP16` (same zero-head padding as `inkling2_small`) and pass per-layer `layer_window` table in `gemma4_stage.h`.
4. **`gemma-4-e4b`** (`T3`, `1.10%`, `/mnt/cold-raid5/models/gemma-4-e4b-it-4ecc2ba63bca`):
   - `42L`, `H=2560`, `8Q/2KV`, `hidden_size_per_layer_input = 256`, `num_kv_shared_layers = 18` — extend `gemma4_stage.h` with per-layer input projection and shared-layer KV view binding (`last 18 layers` reuse KV views of earlier layers).

---

## 6. Wave 7C Shared Runtime & Collective Speedups (Pushing 56/56 from `~51` -> `60+` RAIS)

Once model coverage is high, every shared runtime improvement multiplies across `100%` of the 56-model weight:

1. **Unclamp Multi-Lane Batch Decode Chaining (`inference/batch/model_batch_engine.c:3214`) — `+4 to +7` `P3` pts fleet-wide:**
   - Currently, when `lane_count > 1u`, a `100 ms` threshold clamps `chain_tokens = 1u`, forcing host round-trips on every decode step at `B8..B64`. Allowing the `2.5 s` chain budget when `lane_count > 1u` unlocks multi-token batch decode chaining across all multi-lane models.
2. **Enable `FP8_B16` Prefill Collective Wire Compression (`inference/runner/stage_runner.c:445` + `mesh_fast_kernels.h:565,580`) — `+3 to +5` `P4` pts fleet-wide:**
   - Relax the stage gate to `stage != SPARK_STAGE_RUNNER_ROUND_BEGIN` at the `65536u`-element prefill threshold, and add a `<512`-row BF16 tail-block wave split so `glm52_stage.h` (`glm-5.3`, `k-exaone-2.0`, `a.x-k2`) uses `FP8_B16` 1-byte wire collectives on full `512`-row tiles while keeping exact BF16 tail parity (`prefix_exact = True`).
3. **Bump `rtx5090` `sparkpipe-weightd-hub-nvrm.service` `--device-bytes-max` from `1 GiB` to `8 GiB`:**
   - In `hub_draftd.sh` on `rtx5090`, `--device-bytes-max` defaults to `1073741824` (`1 GiB`), forcing an eviction/retry cycle when binding larger DFlash2/DSpark drafter packs (`qwen4_35b_dflash2`, `ergo_dspark`, `mistral4_dspark`, `ernie55_dspark`) on the 32 GiB RTX 5090. Bumping `--device-bytes-max` to `8589934592` (`8 GiB`) cuts `cold_boot_s` (`P5a`) and guarantees first-try drafter binding.
4. **Localize `amazon-ergo` (`100.8s` boot) and `minimax-m3.1-flash` (`64.5s` boot) Packs onto `spark0..sparkf:~/sparkdata/`:**
   - Both certified `VALID` (`53.03` and `39.24`), but their packs loaded cold from shared storage (`P5a = 10.6` and `31.8`). Copying their per-rank `.pack` files onto `spark{0..f}:~/sparkdata/` drops `cold_boot_s` to `<10s` (`+4 to +6` model RAIS points on a `3.31%` Tier-1 and `1.66%` Tier-2 model with zero code changes!).
5. **`muse-spark` Batch Invariance (`batch_invariant_exact: False -> True`):**
   - `muse-spark` (`T1`, `3.31%`, `47.11 VALID`) was the **only** model among all 31 certified models with `batch_invariant_exact = False`. Switching its decode/verify row threshold to the row-invariant tile adds `+20` pts on `P5c` (`~+2.0` model RAIS on a `3.31%` flagship).

---

## 7. Appendix: All 31 Certified Models (`73c53668c`) & Top 25 Unrun Bring-Up Targets

### A. 31 Certified `VALID` Models in `wave7b-v12-73c53668c` (`58.01%` Fleet Weight)

| Model | Tier | Wt | Dtype | RAIS | Base R | P1 Dec | P2 Spec | P3 Batch | P4 Prefill | P5 Sys |
| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k-exaone-2.0` | T2 | 1.66% | BF16 | **63.99** | 60.3 | 52.0 | 69.2 | 76.5 | 52.3 | 77.5 |
| `qwen3.8-max` | T1 | 3.31% | BF16+NVFP4 | **60.25** | 52.4 | 48.0 | 71.7 | 53.1 | 56.1 | 87.4 |
| `kimi-k3.1-pro` | T1 | 3.31% | BF16+MXFP4 | **59.28** | 53.7 | 52.7 | 74.2 | 59.6 | 48.9 | 63.3 |
| `solar-open-2` | T2 | 1.66% | BF16 | **58.67** | 54.2 | 43.0 | 62.2 | 66.7 | 52.8 | 81.0 |
| `kimi-k3` | T1 | 3.31% | BF16+MXFP4 | **57.96** | 50.9 | 52.6 | 75.2 | 50.4 | 49.6 | 66.9 |
| `deepseek-v4.1-flash` | T1 | 3.31% | FP8+MXFP4 | **56.36** | 51.3 | 24.1 | 75.8 | 37.0 | 92.6 | 47.1 |
| `muse-glimmer-30b` | T3 | 1.10% | BF16 | **56.12** | 48.7 | 55.4 | 76.6 | 32.4 | 58.4 | 60.0 |
| `sage-s2.1-flash` *(new)* | T2 | 1.66% | FP8 | **55.06** | 46.7 | 35.1 | 69.7 | 51.8 | 53.3 | 78.4 |
| `qwen3.8-27b` | T2 | 1.66% | BF16 | **53.37** | 46.1 | 58.3 | 75.4 | 36.4 | 43.6 | 53.0 |
| `amazon-ergo` *(new)* | T1 | 3.31% | BF16+MXFP4 | **53.03** | 46.7 | 46.6 | 71.0 | 44.4 | 49.1 | 55.4 |
| `gemma-4-31b` | T3 | 1.10% | BF16 | **51.46** | 41.6 | 55.5 | 77.2 | 28.7 | 40.7 | 59.8 |
| `ling-3.0-flash` | T3 | 1.10% | BF16 | **51.20** | 40.9 | 26.9 | 68.0 | 42.3 | 53.5 | 83.0 |
| `glm-5.3-flash` | T1 | 3.31% | FP8 | **49.69** | 41.0 | 32.7 | 70.2 | 39.0 | 51.3 | 62.0 |
| `ling-3.1-flash` *(new)* | T2 | 1.66% | FP8 | **48.60** | 35.8 | 27.2 | 72.3 | 32.4 | 47.6 | 81.9 |
| `mimo-v2.6-pro` | T2 | 1.66% | FP8+MXFP4 | **48.57** | 38.6 | 31.1 | 63.3 | 37.2 | 47.5 | 82.6 |
| `ling-3.0-flash-fin` *(new)* | T3 | 1.10% | BF16 | **48.52** | 40.7 | 25.4 | 57.6 | 42.8 | 54.0 | 80.7 |
| `laguna-s-2.1` | T3 | 1.10% | BF16 | **47.29** | 38.3 | 28.4 | 63.1 | 40.0 | 46.5 | 72.4 |
| `muse-spark` *(new)* | T1 | 3.31% | BF16+NVFP4 | **47.11** | 36.0 | 36.0 | 73.7 | 37.3 | 34.7 | 62.4 |
| `a.x-k2` | T2 | 1.66% | FP8 | **46.50** | 38.5 | 36.7 | 58.4 | 42.1 | 36.8 | 73.5 |
| `hy4-preview` | T2 | 1.66% | MXFP8 | **45.54** | 34.1 | 29.0 | 62.3 | 36.2 | 37.0 | 85.2 |
| `ling-3.2-air` *(new)* | T3 | 1.10% | FP8 | **43.96** | 31.4 | 22.0 | 69.2 | 28.9 | 43.1 | 72.2 |
| `step-5-preview` *(new)* | T2 | 1.66% | FP8 | **42.73** | 33.7 | 26.7 | 51.5 | 38.7 | 35.6 | 84.0 |
| `gemma-4-26b-a4b` | T3 | 1.10% | BF16 | **42.68** | 30.9 | 26.2 | 69.7 | 34.3 | 32.4 | 61.0 |
| `mimo-v2.6-flash` | T3 | 1.10% | FP8+MXFP4 | **42.04** | 31.9 | 25.9 | 60.5 | 28.4 | 41.3 | 69.2 |
| `glm-5.3` | T1 | 3.31% | FP8 | **40.74** | 32.1 | 31.1 | 65.7 | 29.7 | 35.4 | 43.1 |
| `minimax-m3.1-flash` *(new)* | T2 | 1.66% | MXFP8+NVFP4 | **39.24** | 25.4 | 24.9 | 75.6 | 21.6 | 29.9 | 50.5 |
| `nemotron-3.5-super-vl` *(new)* | T2 | 1.66% | BF16+NVFP4 | **37.55** | 25.1 | 26.5 | 69.8 | 29.9 | 18.8 | 49.2 |
| `qwen3.8-flash` | T3 | 1.10% | BF16+FP8 | **35.22** | 21.7 | 16.9 | 67.3 | 23.2 | 25.0 | 54.6 |
| `nemotron-3-nano-omni` *(new)* | T3 | 1.10% | BF16 | **34.75** | 23.4 | 20.9 | 64.5 | 32.5 | 16.9 | 43.9 |
| `qwen4-35b-a3b` *(new)* | T3 | 1.10% | FP8+NVFP4 | **34.75** | 18.7 | 22.5 | 69.9 | 12.9 | 20.6 | 64.1 |
| `raon-1-mini` *(new)* | T3 | 1.10% | MXFP8 | **34.03** | 15.6 | 18.1 | 74.8 | 16.1 | 12.6 | 66.9 |

### B. Verification & Publishing Commands

```bash
# 1. Score a fleet receipt with strict single-commit provenance:
python3 tools/rais_score.py score \
  qualification/releases/wave7b-v12-73c53668c/rais-fleet-16x-gb10-1x100g.jsonl \
  --hardware 16x-gb10-1x100g --expected-commit 73c53668c --strict-provenance

# 2. Regenerate DRY site outputs (pricing.js, fleets.html, fleets-ko.html, rais-data.json):
python3 tools/site_models.py
python3 tools/site_models.py --check

# 3. Run full local CI validation suite before opening a PR:
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_code_size.py
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_rais_score.py
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_site.py
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_site_marketing_audit.py
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_site_legal_audit.py
PATH="/opt/homebrew/bin:$PATH" python3 tests/test_site_app_audit.py
```
