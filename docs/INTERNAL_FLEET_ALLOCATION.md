# Internal Fleet Allocation & Zero-Swap Coordination Guide

This document defines the shared model residency, endpoint routing, and **zero-swap policy** across our internal consumers (`sparkpipe dev`, `skl2dev`, `memcore`, and `bughunter`) on MacBook Air, MacBook Pro, Mac Studio, and `rtx5090`.

---

## Core Operating Rules

1. **No Model Swapping on Shared Fleets (`Fleet 1`, `Fleet 2`, `Fleet 3`, `Fleet 4`)**:
   - Model swaps unload resident weights (16–79s downtime) and evict/churn hot KV caches across active consumers.
   - `Fleet 1`–`Fleet 4` and unified `all` are served through [pinned_fleet_router.py](../tools/serving/pinned_fleet_router.py), which **never calls `model_swap`** and returns `409 model_not_loaded` if an unpinned model is requested.
2. **Fleet 0 + Lenovos Are Exclusive to `sparkpipe dev`**:
   - `Fleet 0` (`spark0..sparkf` on `10.10.100.10..25` + `lenovo7/8/9`, behind `rtx5090:8433` / `:8440`) is dedicated to `sparkpipe dev` compiler, SKL2 kernel, packer, and swap-controller qualification.
   - `memcore`, `bughunter`, and Antigravity sessions (`sp` / `sparkpipe_endpoints` MCP) **must never route general inference traffic to Fleet 0**.
3. **Automatic Yield to Paying Customers**:
   - Internal traffic over `https://sparkpipe.ai/pay/api` (`SPARKPIPE_INTERNAL_UPSTREAMS`) creates zero market bookings and is immediately preempted (`Guard.recheck` / `GUARD_STEP = 1s`) whenever a customer holds or fails over onto the underlying market Fleet.

---

## Live 5-Fleet Layout (4 Datacenter Fleets + Fleet 0 Dev)

| Fleet | Hardware | Consumer Domain | Pinned Model(s) | `sp` / MCP Endpoint | Gateway / Hub Port |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fleet 0** | `spark0..sparkf` (16 Sparks) + `lenovo7..9` | **`sparkpipe dev` only** (R&D, SKL2/packer qualification, swap gates) | Dynamic (`sparkpipe dev` controlled) | *(Intentionally excluded)* | `rtx5090:8433` (`:8440` swap) |
| **Fleet 1** | `ciscoa` odd (`spark16..spark36`, 16 Sparks) | **`memcore` Stage-2**, **`bughunter` deep verify**, **`skl2dev` audits** | **Permanent `kimi-k3.1-pro`** (`TP16`, `1M` context) | **`fleet1`** *(default)* | `sparkpipe.ai` `18083` -> `rtx5090:8533` -> `:8581` |
| **Fleet 2** | `cisco8` odd (`spark10..spark42`, 16 Sparks) | **`memcore` Stage-2 A/B**, **`bughunter` multi-family verify**, **`sparkpipe_panel` Seat 2** | **Permanent `glm-5.3` Full** (`TP16`, `1M` context, `glm53full.fp8lin.tp16`) | **`fleet2`** | `sparkpipe.ai` `18084` -> `rtx5090:8633` -> `:8681` |
| **Fleet 3** | `ciscoa` even (`spark14..spark4e`, 16 Sparks) | **Third-family frontier verification & `sparkpipe_panel` Seat 3** | **Permanent `qwen3.8-max`** (`TP16`) | **`fleet3`** | `sparkpipe.ai` `18085` -> `rtx5090:8733` -> `:8781` |
| **Fleet 4** | `cisco8` even (`spark1f..spark51`, 16 Sparks) | **`memcore` Stage-1 (`16K–32K`)**, **`bughunter` bulk C11/repo sweeps**, **`sparkpipe_fanout`** | **Permanent TP4 + TP1 High-Throughput Pool** (`2× deepseek-v4.1-flash` TP4 `262K`, `5× qwen3.8-27b-fp8` `128K`, `1× gemma-4-26b-a4b`, `1× muse-glimmer-30b`, `1× inkling-2-mini`) | **`fleet4`** | `sparkpipe.ai` `18086` -> `rtx5090:8833` -> `:8820/:8821` + TP1 engines |
| **Unified (`all`)** | All active shared fleets (Fleets 1–4) | Cross-fleet single-endpoint routing | All resident models across Fleets 1–4 | **`all`** | `sparkpipe.ai` `18087` -> `rtx5090:8933` |

### Fleet 4 TP4 + TP1 Pool Breakdown (All 16/16 GPUs Active)

Routed via `/home/spec/sparkpipe-fleet-routers/fleet4.json` on `rtx5090` (least-in-flight load-balanced across replicas):
- **`deepseek-v4.1-flash`** (`TP4`, `262K` context, dual-rail 100G RoCE): **2 parallel TP4 replicas (8 GPUs)** — Replica A (`spark4a`, `spark4f`, `spark37`, `spark47` -> `rtx5090:8820`) and Replica B (`spark4c`, `spark46`, `spark4b`, `spark45` -> `rtx5090:8821`).
- **`qwen3.8-27b-fp8`** (`TP1`, `128K` context, 60 GB KV cache/GPU): **5 parallel TP1 replicas** (`spark44`, `spark49`, `spark4d`, `spark48`, `spark51` on `:8610`).
- **`gemma-4-26b-a4b`** (`TP1`, `32K` context): **1 TP1 replica** (`spark43:8603`).
- **`muse-glimmer-30b`** (`TP1`, `32K` context): **1 TP1 replica** (`spark29:8604`).
- **`inkling-2-mini`** (`TP1`, `32K` context): **1 TP1 replica** (`spark1f:8605`, 10G-only node).

*(Future upgrades: once TP1/TP4 `sparkdata` shards for `qwen4_35b` and `glm53_flash` are packed on Cold-RAID5, 2–3 Fleet 4 TP1 GPUs can be hot-swapped into `fleet4.json` with zero downtime.)*

---

## Quick Usage Across MacBook Air, MacBook Pro, and Mac Studio

```bash
# One-command install / update on any dev Mac:
git pull origin main
./tools/agy-plugin-sparkpipe/install.sh

# Check all fleets and live replica counts:
sp status

# Hard reasoning / Stage-2 / deep code audit -> Fleet 1 (Permanent Kimi K3.1 Pro):
sp ask "Verify memory ordering and barrier coverage" -f skl2/kernels/attention.skl2:790-840

# Second-family frontier reasoning / Stage-2 A/B -> Fleet 2 (Permanent GLM-5.3 Full 1M):
sp ask -e fleet2 "Independent race & ABI audit" -f src/runtime.c:100-260
# Or let `sp` auto-route by model name:
sp ask -m glm-5.3 "Independent race & ABI audit" -f src/runtime.c:100-260

# High-throughput Stage-1 / parallel triage -> Fleet 4 (2x DeepSeek V4.1 Flash TP4 + 5x Qwen 3.8 27B FP8):
sp ask -e fleet4 "Fast deep triage" -m deepseek-v4.1-flash
sp ask -e fleet4 "Extract candidate claims from chunk" -m qwen3.8-27b-fp8

# Multi-family adversarial review panel (Kimi + GLM + DeepSeek):
sp panel "Review lock-free ring buffer change" -m fleet1:kimi-k3.1-pro,fleet2:glm-5.3,fleet4:deepseek-v4.1-flash
```
