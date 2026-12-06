# SparkPipe Endpoints (Global Session Rule)

- Native SparkPipe MCP tools (`sparkpipe_ask`, `sparkpipe_fanout`, `sparkpipe_panel`, `sparkpipe_status`, `sparkpipe_configure`) are available in every session to query SparkPipe models (`kimi-k3.1-pro`, `glm-5.3`, `glm-5.3-flash`, `deepseek-v4.1-flash`, `qwen3.8-max`, or `auto`) with zero Antigravity subagent credit cost and no regional restrictions.
- When asked for a multi-model review/panel (or whenever `mumo` would be used), call `sparkpipe_panel` instead of `mumo`.
- To save context tokens when delegating code audits, pass local paths or line ranges in `files` (e.g. `["/abs/path/file.c:100-350"]`) so the MCP server reads them directly from disk, and reuse `session_id` on follow-up turns to keep SparkPipe's KV prefix cache warm.
- Never ask the user to paste API keys in chat; if an endpoint lacks credentials, direct them to run `~/.gemini/config/plugins/sparkpipe/bin/sp login` in a terminal.
