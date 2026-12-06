# SparkPipe Endpoints Plugin for Antigravity

Global Antigravity plugin (`~/.gemini/config/plugins/sparkpipe/`) giving **every Antigravity session across all workspaces** native MCP tools, always-on session rules, a skill guide, and the `sp` CLI for calling SparkPipe inference endpoints (`https://sparkpipe.ai/pay/api` idle Fleets, SSH-tunneled `rtx5090:8581` / Fleet gateways, or local proxies) at **zero Antigravity subagent credit cost** and with **no regional restrictions**.

## Install on Any Dev Mac (MacBook Air, MacBook Pro, Mac Studio)

```bash
git pull
./tools/agy-plugin-sparkpipe/install.sh
```

`install.sh` symlinks `~/.gemini/config/plugins/sparkpipe` and `~/.local/bin/sp`, automatically provisions `~/.sparkpipe/keys/pay.key` (`0600`) when `Host rtx5090` is configured in `~/.ssh/config` (or pass `--fetch-key user@host:/path/to/key`), refreshes the live Antigravity MCP server if running inside Antigravity, and prints `sp status` including live `/v1/models` residency.

## Common Endpoint Profiles

```bash
# Default: Idle (non-rented) SparkPipe Fleets via https://sparkpipe.ai/pay/api (no Tailscale needed)
sp use pay -m auto

# Optional: Add an SSH-tunneled rtx5090 / Fleet endpoint alongside 'pay'
sp add rtx5090 http://127.0.0.1:8581 -m kimi-k3.1-pro --no-default

# Manual key setup if ever needed (prompts securely; never paste keys in chat)
sp login pay
```

## Included MCP Tools (Eager in All Sessions)

- `sparkpipe_status`: Inspect configured endpoints, masked auth status, and live `/v1/models` residency.
- `sparkpipe_configure`: Add/update endpoints or switch the global default endpoint/model.
- `sparkpipe_ask`: Query a SparkPipe model (`auto`, `glm-5.3`, `kimi-k3`, `kimi-k3.1-pro`, `deepseek-v4.1-flash`) with direct on-disk `files` (`path` or `path:start-end`) and multi-turn `session_id` KV-cache continuation.
- `sparkpipe_fanout`: Run up to 16 parallel SparkPipe tasks across files/modules/kernels (`shared_files` + `shared_system` keep prefix caches warm across workers).
- `sparkpipe_panel`: Run a 2-round multi-model or 3-lens deliberation panel (`KEEP` / `CHALLENGE` / `VERDICT` cross-reactions).
