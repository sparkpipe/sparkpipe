# SparkPipe Endpoints (Global Session Rule)

- Native SparkPipe MCP tools (`sparkpipe_ask`, `sparkpipe_fanout`, `sparkpipe_panel`, `sparkpipe_status`, `sparkpipe_configure`) are available in every session with zero Antigravity subagent credit cost and no regional restrictions:
  - **`fleet1` (default)**: Permanent **`kimi-k3.1-pro`** (1M context, TP16) — use for hard reasoning, architecture reviews, Stage-2 synthesis, and deep C11/SASS audits.
  - **`fleet2`**: Permanent **`glm-5.3`** Full (1M context, TP16) — use for second-family frontier reasoning, Stage-2 A/B synthesis, and multi-family verification (`endpoint: "fleet2"` or `model: "glm-5.3"`).
  - **`fleet3`**: Permanent **`qwen3.8-max`** (TP16) — third-family frontier reasoning and verification (`endpoint: "fleet3"` or `model: "qwen3.8-max"`).
  - **`fleet4`**: Permanent **TP4 + TP1 High-Throughput Pool** (`2× deepseek-v4.1-flash` TP4 262K, `5× qwen3.8-27b-fp8` TP1 128K, `gemma-4-26b-a4b`, `muse-glimmer-30b`, `inkling-2-mini`, least-load balanced) — pass `endpoint: "fleet4"` on `sparkpipe_fanout`, Stage-1 sweeps, and high-concurrency batch triage.
  - **`all`**: Unified multi-fleet endpoint exposing all resident models across Fleets 1–4.
  - **Zero-swap & Fleet 0 policy**: Never swap models on shared Fleets 1–4, and never route general agent traffic to Fleet 0 (`spark0..sparkf` / Lenovos, reserved exclusively for `sparkpipe dev` qualification).
- When asked for a multi-model review/panel (or whenever `mumo` would be used), call `sparkpipe_panel` (e.g. `models: ["fleet1:kimi-k3.1-pro", "fleet2:glm-5.3", "fleet4:deepseek-v4.1-flash"]`).
- Pass local file paths or line ranges in `files` (`["/abs/path/file.c:100-350"]`) so the MCP server reads them directly from disk, and reuse `session_id` on follow-ups to keep KV prefix caches warm.
- Never ask the user to paste API keys in chat; if credentials are missing, run `./tools/agy-plugin-sparkpipe/install.sh` or `sp login` in a terminal.
