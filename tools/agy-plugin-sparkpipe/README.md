# SparkPipe Endpoints Plugin for Antigravity

Global Antigravity plugin (`~/.gemini/config/plugins/sparkpipe/`) giving **every Antigravity session on MacBook Air, MacBook Pro, and Mac Studio** native MCP tools, session rules, and the `sp` CLI over pinned, non-swapping SparkPipe Fleets — **no Tailscale, no model-swap thrashing, no regional restrictions, and zero Antigravity subagent credit cost**.

## Install / Update on Any Mac

```bash
git pull origin main
./tools/agy-plugin-sparkpipe/install.sh
```

`install.sh` symlinks `~/.gemini/config/plugins/sparkpipe` and `~/.local/bin/sp`, auto-provisions `~/.sparkpipe/keys/pay.key` (`0600`) from `rtx5090` over SSH, configures **`fleet1`** + **`fleet2`**, refreshes Antigravity's live MCP server, and prints live replica/model status.

## Preconfigured Endpoints

- **`fleet1`** *(default)* — **Permanent `kimi-k3.1-pro` (`1M` context, TP16)** for hard reasoning, Stage-2 synthesis, and deep bug/SASS audits:
  ```bash
  sp ask "Audit this function for races" -f skl2/kernels/attention.skl2:790-840
  ```
- **`fleet2`** — **Permanent TP1 Small-Model Pool** (`5× qwen3.8-27b-fp8` + `1× inkling-2-mini`, least-load balanced) for parallel `sparkpipe_fanout`, Stage-1 sweeps, and fast triage:
  ```bash
  sp ask -e fleet2 "Summarize key claims" -m qwen3.8-27b-fp8
  sp ask -e fleet2 "Quick classification" -m inkling-2-mini
  ```

See [docs/INTERNAL_FLEET_ALLOCATION.md](../../docs/INTERNAL_FLEET_ALLOCATION.md) for the full 3-Fleet -> 5-Fleet model & consumer allocation across `sparkpipe dev`, `memcore`, and `bughunter`.
