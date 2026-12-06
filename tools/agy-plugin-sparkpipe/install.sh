#!/usr/bin/env bash
set -euo pipefail

PLUGIN_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_PLUGINS_DIR="$HOME/.gemini/config/plugins"
TARGET_LINK="$TARGET_PLUGINS_DIR/sparkpipe"
BIN_DIR="$HOME/.local/bin"
KEY_DIR="$HOME/.sparkpipe/keys"
FETCH_SPEC="${SPARKPIPE_KEY_SSH_SOURCE:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --fetch-key)
      shift
      FETCH_SPEC="${1:-auto}"
      [ $# -gt 0 ] && shift || true
      ;;
    *)
      echo "usage: $0 [--fetch-key [user@host:/path/to/key]]" >&2
      exit 1
      ;;
  esac
done

chmod +x "$PLUGIN_DIR/bin/sp" "$PLUGIN_DIR/bin/sparkpipe_mcp.py"
mkdir -p "$TARGET_PLUGINS_DIR" "$BIN_DIR"

if [ -L "$TARGET_LINK" ] || [ ! -e "$TARGET_LINK" ]; then
  ln -sfn "$PLUGIN_DIR" "$TARGET_LINK"
elif [ -d "$TARGET_LINK" ]; then
  rm -rf "$TARGET_LINK"
  ln -sfn "$PLUGIN_DIR" "$TARGET_LINK"
fi

ln -sfn "$PLUGIN_DIR/bin/sp" "$BIN_DIR/sp"

mkdir -p "$HOME/.sparkpipe" "$KEY_DIR"
chmod 700 "$HOME/.sparkpipe" "$KEY_DIR"

# Auto-provision ~/.sparkpipe/keys/pay.key if missing and reachable via configured dev SSH hosts
if [ ! -s "$KEY_DIR/pay.key" ]; then
  if [ -n "$FETCH_SPEC" ] && [ "$FETCH_SPEC" != "auto" ]; then
    HOST_PART="${FETCH_SPEC%%:*}"
    PATH_PART="${FETCH_SPEC#*:}"
    if KEY_VAL="$(ssh -o BatchMode=yes -o ConnectTimeout=4 "$HOST_PART" "cat '$PATH_PART'" 2>/dev/null)" && [ -n "$KEY_VAL" ]; then
      (umask 077; printf '%s\n' "$KEY_VAL" > "$KEY_DIR/pay.key")
      echo "Provisioned ~/.sparkpipe/keys/pay.key (0600) from $HOST_PART"
    fi
  elif [ -f "$HOME/.ssh/config" ] && grep -Eq '^[[:space:]]*Host[[:space:]]+rtx5090([[:space:]]|$)' "$HOME/.ssh/config"; then
    if KEY_VAL="$(ssh -o BatchMode=yes -o ConnectTimeout=4 rtx5090 'cat /root/.sparkpipe/pay_internal.key' 2>/dev/null)" && [ -n "$KEY_VAL" ]; then
      (umask 077; printf '%s\n' "$KEY_VAL" > "$KEY_DIR/pay.key")
      echo "Provisioned ~/.sparkpipe/keys/pay.key (0600) from rtx5090"
    fi
  fi
fi

# Refresh live Antigravity MCP server if running in an Antigravity terminal
if [ -n "${ANTIGRAVITY_CSRF_TOKEN:-}" ]; then
  curl -sf -X POST \
    "http://${ANTIGRAVITY_LS_ADDRESS:-localhost:5387}/exa.language_server_pb.LanguageServerService/RefreshMcpServers" \
    -H "Content-Type: application/json" \
    -H "x-codeium-csrf-token: ${ANTIGRAVITY_CSRF_TOKEN}" \
    -d '{}' >/dev/null 2>&1 || true
fi

echo "Installed Antigravity plugin symlink: $TARGET_LINK -> $PLUGIN_DIR"
echo "Installed CLI symlink:                $BIN_DIR/sp -> $PLUGIN_DIR/bin/sp"
"$PLUGIN_DIR/bin/sp" use fleet1 -m kimi-k3.1-pro >/dev/null 2>&1 || true
"$PLUGIN_DIR/bin/sp" status
