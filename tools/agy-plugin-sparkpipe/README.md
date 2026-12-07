# SparkPipe Endpoints Plugin for Antigravity

Global Antigravity plugin (`~/.gemini/config/plugins/sparkpipe/`) giving **every Antigravity session on MacBook Air, MacBook Pro, and Mac Studio** native MCP tools, session rules, and the `sp` CLI over pinned, non-swapping SparkPipe Fleets — **no Tailscale, no model-swap thrashing, no regional restrictions, and zero Antigravity subagent credit cost**.

## Install / Update on Any Mac

```bash
git pull origin main
./tools/agy-plugin-sparkpipe/install.sh
```

`install.sh` installs `~/.gemini/config/plugins/sparkpipe` and `~/.local/bin/sp`, auto-provisions `~/.sparkpipe/keys/pay.key` (`0600`) from `rtx5090` over SSH, configures **`fleet1`**, **`fleet2`**, **`fleet3`**, **`fleet4`**, and unified **`all`**, refreshes Antigravity's live MCP server, and prints live replica/model status.

## Preconfigured Endpoints

- **`fleet1`** *(default)* — **Permanent `kimi-k3.1-pro` (`1M` context, TP16)** for hard reasoning, Stage-2 synthesis, and deep bug/SASS audits:
  ```bash
  sp ask "Audit this function for races" -f skl2/kernels/attention.skl2:790-840
  ```
- **`fleet2`** — **Permanent `glm-5.3` Full (`1M` context, TP16)** for second-family Stage-2 A/B, long-context coding/reviews, and Seat 2 in `sparkpipe_panel`:
  ```bash
  sp ask -e fleet2 "Review this diff for subtle races" -f src/runtime.c:100-260
  # Or omit -e: `sp ask -m glm-5.3 ...` auto-routes to fleet2
  ```
- **`fleet3`** — **Permanent `qwen3.8-max` (TP16)** for third-family verification and multi-family panels (bringing online):
  ```bash
  sp ask -e fleet3 "Cross-check invariants" -m qwen3.8-max
  ```
- **`fleet4`** — **High-Throughput TP4 + TP1 Pool** (`2× deepseek-v4.1-flash` TP4 `262K`, `5× qwen3.8-27b-fp8` TP1 `128K`, `1× gemma-4-26b-a4b`, `1× muse-glimmer-30b`, `1× inkling-2-mini`, least-load balanced) for parallel `sparkpipe_fanout`, Stage-1 sweeps, and fast triage:
  ```bash
  sp ask -e fleet4 "Fast deep triage" -m deepseek-v4.1-flash
  sp ask -e fleet4 "Summarize key claims" -m qwen3.8-27b-fp8
  ```
- **`all`** — Unified multi-fleet router exposing every resident model across all fleets under one endpoint.

See [docs/INTERNAL_FLEET_ALLOCATION.md](../../docs/INTERNAL_FLEET_ALLOCATION.md) for the full 5-Fleet model & consumer allocation across `sparkpipe dev`, `memcore`, and `bughunter`.
