---
name: sparkpipe-endpoints
description: Delegates coding, bug/race auditing, SASS/C11 analysis, parallel batch reviews, and multi-model architecture panels to pinned SparkPipe Fleets (Fleet 1 permanent Kimi K3.1 Pro 1M, Fleet 2 parallel TP1 small-model pool) via the sparkpipe_* MCP tools. Use when querying SparkPipe/Kimi/Qwen, running a multi-model review panel (replacing mumo without regional restrictions), or offloading file-heavy analysis at zero Antigravity subagent credit cost.
---

# SparkPipe Endpoints

Every Antigravity session connects to pinned, non-swapping SparkPipe Fleets via `https://sparkpipe.ai/pay/api` (`~/.sparkpipe/endpoints.json`) with **zero Antigravity subagent credit cost**, **no Tailscale requirement**, and **no regional restrictions**.

## Pinned Fleet Profiles (No Model Swaps)

| Endpoint | Hardware & Residency | Best For |
| :--- | :--- | :--- |
| **`fleet1`** *(default)* | 16 Sparks (`TP16`), permanent **`kimi-k3.1-pro`** (`1M` context) | Hard reasoning, Stage-2 `64K–1M` synthesis, deep C11/SASS bug & race verification, architecture review. |
| **`fleet2`** | TP1 Small-Model Pool: **`qwen3.8-27b-fp8`** (5× parallel GPUs, `128K` context) + **`inkling-2-mini`** (`32K` context), least-in-flight balanced | High-concurrency `sparkpipe_fanout` (8–16 parallel workers), Stage-1 `16K–32K` filtering, fast repo-wide sweeps. |
| *(Fleet 0)* | `spark0..sparkf` + `lenovo7/8/9` (**isolated — not in `sp`**) | Reserved exclusively for `sparkpipe dev` compiler/kernel/packer qualification. Never route agent queries to Fleet 0. |

## Available MCP Tools

- **`sparkpipe_ask`**: Single-model deep dive or iterative `session_id` conversation. Pass `files: ["/abs/path/file.c:100-350"]` so files are read directly from disk at zero Antigravity context token cost.
- **`sparkpipe_fanout`**: Up to 16 parallel tasks (`endpoint: "fleet2"` fans out across all 5 `qwen3.8-27b-fp8` GPUs simultaneously; `shared_files` + `shared_system` keep prefix caches warm).
- **`sparkpipe_panel`**: 2-round multi-model or 3-lens adversarial deliberation (`models: ["fleet1:kimi-k3.1-pro", "fleet2:qwen3.8-27b-fp8"]`, with Round 2 `KEEP` / `CHALLENGE` / `VERDICT` cross-reactions).
- **`sparkpipe_status` / `sparkpipe_configure`**: Inspect live `/v1/models` residency and replica counts or add upcoming `fleet3` / `fleet4` profiles.
