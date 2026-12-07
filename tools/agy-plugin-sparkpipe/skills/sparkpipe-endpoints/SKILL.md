---
name: sparkpipe-endpoints
description: Delegates coding, bug/race auditing, SASS/C11 analysis, parallel batch reviews, and multi-model architecture panels to pinned SparkPipe Fleets (Fleet 1 permanent Kimi K3.1 Pro 1M, Fleet 2 permanent GLM-5.3 Full 1M, Fleet 3 Qwen 3.8 Max, Fleet 4 DeepSeek V4.1 Flash TP4 + TP1 small-model pool) via the sparkpipe_* MCP tools. Use when querying SparkPipe/Kimi/GLM/Qwen/DeepSeek, running a multi-model review panel (replacing mumo without regional restrictions), or offloading file-heavy analysis at zero Antigravity subagent credit cost.
---

# SparkPipe Endpoints

Every Antigravity session connects to pinned, non-swapping SparkPipe Fleets via `https://sparkpipe.ai/pay/api` (`~/.sparkpipe/endpoints.json`) with **zero Antigravity subagent credit cost**, **no Tailscale requirement**, and **no regional restrictions**.

## Pinned Fleet Profiles (No Model Swaps)

| Endpoint | Hardware & Residency | Best For |
| :--- | :--- | :--- |
| **`fleet1`** *(default)* | 16 Sparks (`TP16`), permanent **`kimi-k3.1-pro`** (`1M` context) | Hard reasoning, Stage-2 `64K–1M` synthesis, deep C11/SASS bug & race verification, architecture review. |
| **`fleet2`** | 16 Sparks (`TP16`), permanent **`glm-5.3`** Full (`1M` context) | Second-family frontier reasoning, Stage-2 `64K–1M` A/B synthesis, and Seat 2 in `sparkpipe_panel`. |
| **`fleet3`** | 16 Sparks (`TP16`), permanent **`qwen3.8-max`** | Third-family frontier reasoning and cross-family bug verification. |
| **`fleet4`** | 16 Sparks (`TP4` + `TP1` pool): **`2× deepseek-v4.1-flash`** (`TP4`, `262K`) + **`5× qwen3.8-27b-fp8`** (`128K`) + **`gemma-4-26b-a4b`** + **`muse-glimmer-30b`** + **`inkling-2-mini`** (`32K`), least-in-flight balanced | High-concurrency `sparkpipe_fanout` (8–16 parallel workers), Stage-1 `16K–32K` filtering, fast repo-wide sweeps, and fast 262K DeepSeek triage. |
| **`all`** | Unified multi-fleet router across Fleets 1–4 | Single endpoint exposing all resident models across every fleet. |
| *(Fleet 0)* | `spark0..sparkf` + `lenovo7/8/9` (**isolated — not in `sp`**) | Reserved exclusively for `sparkpipe dev` compiler/kernel/packer qualification. Never route agent queries to Fleet 0. |

## Available MCP Tools

- **`sparkpipe_ask`**: Single-model deep dive or iterative `session_id` conversation. Pass `files: ["/abs/path/file.c:100-350"]` so files are read directly from disk at zero Antigravity context token cost. Omitting `endpoint` automatically routes pinned models (`glm-5.3` -> `fleet2`, `qwen3.8-max` -> `fleet3`, `deepseek-v4.1-flash` / `qwen3.8-27b-fp8` -> `fleet4`).
- **`sparkpipe_fanout`**: Up to 16 parallel tasks (`endpoint: "fleet4"` fans out across both `deepseek-v4.1-flash` TP4 replicas or all 5 `qwen3.8-27b-fp8` GPUs simultaneously; `shared_files` + `shared_system` keep prefix caches warm).
- **`sparkpipe_panel`**: 2-round multi-model or 3-lens adversarial deliberation (`models: ["fleet1:kimi-k3.1-pro", "fleet2:glm-5.3", "fleet4:deepseek-v4.1-flash"]`, with Round 2 `KEEP` / `CHALLENGE` / `VERDICT` cross-reactions).
- **`sparkpipe_status` / `sparkpipe_configure`**: Inspect live `/v1/models` residency and replica counts across `fleet1..fleet4` / `all`, or add custom LAN/local endpoints.
