# Internal Fleet Allocation & Zero-Swap Coordination Guide

This document defines the shared model residency, endpoint routing, and **zero-swap policy** across our internal consumers (`sparkpipe dev`, `skl2dev`, `memcore`, and `bughunter`) on MacBook Air, MacBook Pro, Mac Studio, and `rtx5090`.

---

## Core Operating Rules

1. **No Model Swapping on Shared Fleets (`Fleet 1`, `Fleet 2`, and upcoming `Fleet 3`, `Fleet 4`)**:
   - Model swaps unload resident weights (16–79s downtime) and evict/churn hot KV caches across active consumers.
   - `Fleet 1` and `Fleet 2` are served through [pinned_fleet_router.py](../tools/serving/pinned_fleet_router.py), which **never calls `model_swap`** and returns `409 model_not_loaded` if an unpinned model is requested.
2. **Fleet 0 + Lenovos Are Exclusive to `sparkpipe dev`**:
   - `Fleet 0` (`spark0..sparkf` on `10.10.100.10..25` + `lenovo7/8/9`, behind `rtx5090:8433` / `:8440`) is dedicated to `sparkpipe dev` compiler, SKL2 kernel, packer, and swap-controller qualification.
   - `memcore`, `bughunter`, and Antigravity sessions (`sp` / `sparkpipe_endpoints` MCP) **must never route general inference traffic to Fleet 0**.
3. **Automatic Yield to Paying Customers**:
   - Internal traffic over `https://sparkpipe.ai/pay/api` (`SPARKPIPE_INTERNAL_UPSTREAMS`) creates zero market bookings and is immediately preempted (`Guard.recheck` / `GUARD_STEP = 1s`) whenever a customer holds or fails over onto the underlying market Fleet.

---

## Current 3-Fleet Layout (Live Today)

| Fleet | Hardware | Consumer Domain | Pinned Model(s) | `sp` / MCP Endpoint | Gateway / Hub Port |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fleet 0** | `spark0..sparkf` (16 Sparks) + `lenovo7..9` | **`sparkpipe dev` only** (R&D, SKL2/packer qualification, swap gates) | Dynamic (`sparkpipe dev` controlled) | *(Intentionally excluded)* | `rtx5090:8433` (`:8440` swap) |
| **Fleet 1** | `DC-FLEET-SPARKS` (`spark16..spark36`, 16 Sparks) | **`memcore` Stage-2**, **`bughunter` deep verify**, **`skl2dev` audits** | **Permanent `kimi-k3.1-pro`** (`TP16`, `1M` context) | **`fleet1`** *(default)* | `sparkpipe.ai` `18083` -> `rtx5090:8533` -> `:8581` |
| **Fleet 2** | Office/DC Pod 2 (`spark10..spark38`, 16 Sparks) | **`memcore` Stage-1 (`16K–32K`)**, **`bughunter` bulk C11/repo triage**, **`sparkpipe_fanout`** | **Permanent TP1 Small-Model Pool** (least-load balanced across independent GPUs) | **`fleet2`** | `sparkpipe.ai` `18084` -> `rtx5090:8633` -> per-Spark TP1 engines |

### Fleet 2 TP1 Pool: Current Replicas & Remaining 10-GPU Allocation

Currently active on **Fleet 2** (6 / 16 Sparks running, routed via `/home/spec/sparkpipe-fleet-routers/fleet2.json` on `rtx5090`):
- **`qwen3.8-27b-fp8`** (`128K` context, 60 GB KV cache/GPU): **5 parallel TP1 replicas** (`spark10`, `spark12`, `spark13`, `spark35`, `spark38` on `:8610`) — least-in-flight load-balanced (`engine_live_requests + router_inflight`).
- **`inkling-2-mini`** (`32K` context): **1 TP1 replica** (`spark11:8605`).

**Recommended allocation for the remaining 10 Sparks on Fleet 2** (confirm with `memcore` & `bughunter` before lighting up — `fleet2.json` hot-reloads with zero downtime):
- **Option A — All-TP1 High-Throughput Stage-1 & Triage Pool (Recommended if `memcore` can wait until the weekend for `GLM-5.3` on Fleet 3)**:
  - `6× qwen3.8-27b-fp8` (`128K`, strong general Stage-1 reader & code auditor; +1 replica on `spark15`)
  - `4× glm-5.3-flash-fp8` (`128K`, 53.7 tok/s decode, 2,840 tok/s prefill — fast structured extraction & Stage-1 A/B)
  - `3× gemma-4-26b-a4b` or `ling-3.2-air` (97–112 tok/s decode, 5,200–7,700 tok/s prefill — ultra-fast `bughunter` first-pass filter)
  - `3× inkling-2-mini` / `mimo-v2.6-flash` (fast lightweight classification & drafting)
- **Option B — Temporary `GLM-5.3` (Full `TP16`) on Fleet 2 Until Weekend**:
  - Only if `memcore` immediately requires `GLM-5.3` `64K–128K` Stage-2 A/B *before* Fleet 3 comes online this weekend; trades away the 6 TP1 small-model replicas until Fleet 3/4 arrive.

---

## Weekend 5-Fleet Target Layout (When Fleets 3 & 4 Come Online)

Reverse SSH tunnel ports `18085` (`fleet3`) and `18086` (`fleet4`) are already pre-authorized on `sparkpipe.ai`. Once Fleets 3 & 4 come online:

| Fleet | Role | Pinned Model(s) | Why This Split Works |
| :--- | :--- | :--- | :--- |
| **Fleet 0** | `sparkpipe dev` + Lenovos | Dynamic R&D / qualification | Zero interference between engine R&D and agent consumers. |
| **Fleet 1 (`fleet1`)** | Primary Frontier 1M | **Permanent `kimi-k3.1-pro`** (`TP16`, `1M`) | Favorite model for hard coding/auditing tasks & `memcore` Stage-2. |
| **Fleet 2 (`fleet2`)** | **16× TP1 Small-Model Farm** | `6× qwen3.8-27b-fp8`, `4× glm-5.3-flash`, `3× gemma-4-26b-a4b`, `3× ling-3.2-air` / `inkling-2-mini` | 16 independent concurrent engines — saturates `sparkpipe_fanout`, `bughunter` sweeps, and `memcore` `16K–32K` Stage-1 with zero swaps. |
| **Fleet 3 (`fleet3`)** | Second Frontier 1M | **Permanent `glm-5.3`** (`TP16`, `1M`, 24.2 tok/s) | Fast 1M Stage-2 A/B (`BEAM-1M`, `LongBench-v2`) & Seat 2 in `sparkpipe_panel`. |
| **Fleet 4 (`fleet4`)** | Third Frontier / Ultra-Fast 1M Prefill | **Permanent `qwen3.8-max`** *(or `deepseek-v4.1-flash` at 12,014 tok/s prefill)* (`TP16`) | Highest RAIS (56.37 on `qwen3.8-max`) or 10× faster 1M haystack prefill (`deepseek-v4.1-flash`), completing a 3-lab **Kimi + GLM + Qwen/DeepSeek** `sparkpipe_panel`. |

---

## Quick Usage Across MacBook Air, MacBook Pro, and Mac Studio

```bash
# One-command install / update on any dev Mac:
git pull origin main
./tools/agy-plugin-sparkpipe/install.sh

# Check both fleets and live replica counts:
sp status

# Hard reasoning / Stage-2 / deep code audit -> Fleet 1 (Permanent Kimi K3.1 Pro):
sp ask "Verify memory ordering and barrier coverage" -f skl2/kernels/attention.skl2:790-840

# High-throughput Stage-1 / parallel triage -> Fleet 2 (5x Qwen 3.8 27B FP8 + Inkling 2 Mini):
sp ask -e fleet2 "Extract candidate claims from chunk" -m qwen3.8-27b-fp8
```
