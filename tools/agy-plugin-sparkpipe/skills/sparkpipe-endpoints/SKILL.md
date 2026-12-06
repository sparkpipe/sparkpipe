---
name: sparkpipe-endpoints
description: Delegates coding, bug/race auditing, SASS/C11 analysis, parallel batch reviews, and multi-model architecture panels to SparkPipe endpoints (Kimi K3.1 Pro, GLM-5.3, DeepSeek V4.1, Qwen 3.8, or Fleet LAN/SSH gateways) via the sparkpipe_* MCP tools. Use when the user asks to query SparkPipe or Kimi/GLM/DeepSeek, wants a multi-model review panel (replacing mumo without regional restrictions), or wants to offload heavy analysis without spending Antigravity subagent credits.
---

# SparkPipe Endpoints

Every Antigravity session has direct access to SparkPipe inference endpoints through the `sparkpipe_endpoints` MCP server (`~/.sparkpipe/endpoints.json`). Calls run directly against SparkPipe's serving stack (`https://sparkpipe.ai/pay/api` or named Fleet/LAN/SSH endpoints) with **zero Antigravity subagent credit cost** and **no regional restrictions**.

## Available MCP Tools

| Tool | Best For |
| :--- | :--- |
| `sparkpipe_ask` | Single-model deep audit, second opinion, math/SASS/C11 verification, or multi-turn `session_id` follow-up (`kimi-k3.1-pro`, `glm-5.3`, `deepseek-v4.1-flash`, `auto`). |
| `sparkpipe_fanout` | Parallel map-reduce across 2–16 files, kernels, modules, or bug classes (`shared_files` + `shared_system` keep SparkPipe's prefix cache warm across workers). |
| `sparkpipe_panel` | Multi-model or 3-lens adversarial deliberation panel with Round 2 `KEEP` / `CHALLENGE` / `VERDICT` cross-reactions (drop-in replacement for `mumo`). |
| `sparkpipe_status` | Check configured endpoints, masked credential status, and live `/v1/models` residency. |
| `sparkpipe_configure` | Add or switch named endpoints (`pay`, `fleet1`, `fleet2`, `local`), default model, `wire` (`chat_completions` or `messages`), or `fleet` header. |

## Token-Saving Workflow Patterns

1. **Attach files on disk instead of reading/pasting them into context**
   Pass `files: ["/abs/path/to/file.c", "/abs/path/to/kernel.skl2:400-950"]` (supports `:start-end` or `#Lstart-Lend`). The MCP server slices and attaches numbered lines directly from disk so Antigravity spends zero context tokens copying large source files.
2. **Reuse `session_id` for iterative deep dives**
   `sparkpipe_ask` returns `session_id=sp_...` and `cached=<tokens>` in its header. Pass that `session_id` on follow-up questions to hit SparkPipe's resident KV prefix cache without resending `files`.
3. **Stream large reports to `output_file` / `output_dir`**
   When asking for exhaustive audits or running a 8–16 worker `sparkpipe_fanout`, set `output_file` (or `output_dir` in `sparkpipe_fanout`, e.g. under the conversation's `scratch/` directory) so full transcripts are persisted on disk while inline tool output stays compact.
4. **Multi-model / multi-lens deliberation (`sparkpipe_panel`)**
   - Pass `models: ["kimi-k3.1-pro", "glm-5.3", "deepseek-v4.1-flash"]` (or `"fleet1:kimi-k3.1-pro"`) to pit distinct models against each other, OR omit `models` to run a 3-seat adversarial panel (`Systems Architect`, `Adversarial Bug & Security Auditor`, `Performance & Hardware Specialist`) on the resident model.
   - Leave `cross_react: true` (default) so Round 2 challenges weak assumptions and converges on concrete verdicts.

## Credential Hygiene (Never Paste Keys in Chat)

- Credentials live at `~/.sparkpipe/keys/<endpoint>.key` (mode `0600`) or in an environment variable (`SPARKPIPE_API_KEY`).
- If `sparkpipe_status` or `sparkpipe_ask` reports a missing API key, instruct the user to run in their terminal:
  ```bash
  ~/.gemini/config/plugins/sparkpipe/bin/sp login
  ```
  Never ask the user to paste an API key into chat.
- For unauthenticated localhost/LAN/SSH-tunneled SparkPipe Fleet gateways (e.g. `http://127.0.0.1:8080` or `http://10.x.x.x:8080`), register or switch endpoints directly via `sparkpipe_configure`.
