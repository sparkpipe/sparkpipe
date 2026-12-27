#!/usr/bin/env bash
set -euo pipefail

PLUGIN_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_PLUGINS_DIR="$HOME/.gemini/config/plugins"
TARGET_DIR="$TARGET_PLUGINS_DIR/sparkpipe"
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

chmod +x "$PLUGIN_DIR"/bin/*.py "$PLUGIN_DIR/bin/sp"
mkdir -p "$TARGET_PLUGINS_DIR" "$BIN_DIR"

if [ "$PLUGIN_DIR" != "$TARGET_DIR" ]; then
  rm -rf "$TARGET_DIR"
  cp -R "$PLUGIN_DIR" "$TARGET_DIR"
fi

printf '#!/bin/sh\nexec "%s/bin/sp" "$@"\n' "$TARGET_DIR" > "$BIN_DIR/sp"
printf '#!/bin/sh\nexec python3 "%s/bin/sparkpipe_omni_bridge.py" "$@"\n' "$TARGET_DIR" > "$BIN_DIR/sparkpipe_omni_bridge.py"
chmod +x "$BIN_DIR/sp" "$BIN_DIR/sparkpipe_omni_bridge.py"

mkdir -p "$HOME/.sparkpipe" "$KEY_DIR"
chmod 700 "$HOME/.sparkpipe" "$KEY_DIR"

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

if [ -n "${ANTIGRAVITY_CSRF_TOKEN:-}" ]; then
  curl -sf -X POST \
    "http://${ANTIGRAVITY_LS_ADDRESS:-localhost:5387}/exa.language_server_pb.LanguageServerService/RefreshMcpServers" \
    -H "Content-Type: application/json" \
    -H "x-codeium-csrf-token: ${ANTIGRAVITY_CSRF_TOKEN}" \
    -d '{}' >/dev/null 2>&1 || true
fi

echo "Installed Antigravity plugin: $TARGET_DIR"
echo "Installed CLI wrapper:        $BIN_DIR/sp -> $TARGET_DIR/bin/sp"
"$PLUGIN_DIR/bin/sp" add dsv41 https://sparkpipe.ai/pay/api -m deepseek-v4.1-flash --fleet all --key-file "$KEY_DIR/pay.key" --no-default >/dev/null 2>&1 || true
"$PLUGIN_DIR/bin/sp" use all -m kimi-k3.1-pro >/dev/null 2>&1 || true
"$PLUGIN_DIR/bin/sp" status
