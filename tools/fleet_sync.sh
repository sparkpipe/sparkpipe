#!/usr/bin/env bash
set -euo pipefail
ROOTS="${1:?comma-separated runtime root names}"
CMD="${2:-start}"
HUB="${3:-${FLEET_HUB:-spec@100.123.97.61}}"
case "$ROOTS" in ""|*[!A-Za-z0-9._,-]*) echo "fleet_sync: invalid ROOTS: $ROOTS" >&2; exit 2 ;; esac
case "$HUB" in ""|*[!A-Za-z0-9._@:-]*) echo "fleet_sync: invalid HUB: $HUB" >&2; exit 2 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
HOSTS=(spark0 spark1 spark2 spark3 spark4 spark5 spark6 spark7
       spark8 spark9 sparka sparkb sparkc sparkd sparke sparkf)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5)

wait_pids() {
    local rc=0 pid
    for pid in "$@"; do
        wait "$pid" || rc=1
    done
    return "$rc"
}

case "$CMD" in
start)
    pids=()
    for h in "${HOSTS[@]}"; do
        (
            "${SSH[@]}" "$h" "mkdir -p ~/sparkdata/core/bin" &&
            scp -q "$HERE/fleet_node_agent.sh" \
                "$h:sparkdata/core/bin/fleet_node_agent.sh"
        ) &
        pids+=($!)
    done
    wait_pids "${pids[@]}"
    pids=()
    for h in "${HOSTS[@]}"; do
        "${SSH[@]}" "$h" "chmod 755 ~/sparkdata/core/bin/fleet_node_agent.sh && \
            mkdir -p ~/.config/systemd/user && \
            printf '[Unit]\nDescription=fleet release agent\nAfter=network-online.target\n\n[Service]\nExecStart=%%h/sparkdata/core/bin/fleet_node_agent.sh %s %s\nRestart=always\nRestartSec=3\nMemoryMax=512M\n\n[Install]\nWantedBy=default.target\n' \
              '$ROOTS' '$HUB' > ~/.config/systemd/user/fleet-agent.service && \
            systemctl --user daemon-reload && \
            systemctl --user enable fleet-agent.service && \
            systemctl --user restart fleet-agent.service" &
        pids+=($!)
    done
    wait_pids "${pids[@]}"
    echo "release agents running on ${#HOSTS[@]} hosts, roots=$ROOTS, hub=$HUB"
    ;;
stop)
    pids=()
    for h in "${HOSTS[@]}"; do
        "${SSH[@]}" "$h" "systemctl --user stop fleet-agent.service; rm -f ~/.fleet_agent.pid; true" &
        pids+=($!)
    done
    wait_pids "${pids[@]}"
    echo "agents stopped"
    ;;
status)
    "${SSH[@]}" "$HUB" 'for f in current/*.json; do
        [ -f "$f" ] || continue
        h=${f##*/}; h=${h%.json}
        printf "%-8s wd=%s agent=%s %s\n" "$h" \
          "$(grep -o "\"weightd\":\"[^\"]*\"" "$f" | cut -d\" -f4)" \
          "$(grep -o "\"agent\":\"[^\"]*\"" "$f" | cut -d\" -f4)" \
          "$(grep -o "\"roots\":{[^}]*}" "$f" | head -c 200)"
      done' 2>/dev/null || echo "no view on $HUB yet"
    ;;
*)
    echo "unknown command: $CMD (start|stop|status)" >&2
    exit 2
    ;;
esac
