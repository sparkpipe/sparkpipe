#!/usr/bin/env bash
HEX=0123456789abcdef
HUB_WORK=${HUB_WORK:-/srv/workspace/sparkpipe}
SWAP_TOKEN=${SWAP_TOKEN:-$HUB_WORK/swap-controller/token}
hub() { ssh -o BatchMode=yes -o ConnectTimeout=8 rtx5090 "$@" < /dev/null; }
node() { ssh -o BatchMode=yes -o ConnectTimeout=8 "spark${HEX:$1:1}" "$2" < /dev/null; }
fan() { local r; for r in $(seq 0 15); do node "$r" "$1" 2>&1 | awk -v host="spark${HEX:$r:1}: " '{ print host $0; fflush() }' & done; wait; }
fan_all() {
  local out good
  out=$(fan "{ $2 ; } && echo FAN-OK")
  good=$(printf '%s\n' "$out" | grep -c ': FAN-OK$')
  [ "$good" = 16 ] && return 0
  echo "$1 FAILED on $((16 - good)) nodes: $(printf '%s\n' "$out" | grep -v ': FAN-OK$' | cut -d: -f1 | sort -u | tr '\n' ' ')"
  printf '%s\n' "$out" | grep -v ': FAN-OK$' | head -8
  return 1
}
nodes_up() {
  local down="" r
  for r in $(seq 0 15); do node "$r" true > /dev/null 2>&1 || down="$down spark${HEX:$r:1}"; done
  [ -z "$down" ] || { echo "NODE-DOWN:$down"; return 1; }
}
stamp() { echo "== $(date -u +%FT%TZ) $*"; }
hub_space() {
  local free
  free=$(hub "mkdir -p $HUB_WORK && df -Pk $HUB_WORK \$HOME | awk 'NR > 1 {print int(\$4 / 1048576)}'" | tr '\n' ' ')
  set -- $free
  [ "${1:-0}" -ge 20 ] && [ "${2:-0}" -ge 2 ] && return 0
  echo "HUB-SPACE-LOW: $HUB_WORK has ${1:-?} GiB free (needs 20), the hub home has ${2:-?} GiB free (needs 2)"
  return 1
}
swap() { hub "token=\$(cat $SWAP_TOKEN) && printf 'Authorization: Bearer %s\\n' \"\$token\" | curl -sf -H @- $1"; }
controller() { swap localhost:8440/status | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['state'], d['active'], d['error'])"; }
activate() {
  local model="$1" i out
  swap "-X POST localhost:8440/activate -d '{\"model\":\"$model\"}'" > /dev/null || { echo "activate $model: the swap controller refused"; return 2; }
  for i in $(seq 1 120); do
    sleep 5
    out="$(swap localhost:8440/status | python3 -c "
import json, sys
d = json.load(sys.stdin)
h = (d.get('history') or [{}])[-1]
print(d['state'], d['active'], h.get('seconds'), json.dumps(d['error']))" 2>/dev/null)" || continue
    set -- $out
    [ "${1:-}" = failed ] && { echo "activate $model: $out"; return 2; }
    [ "${1:-}" = idle ] || continue
    echo "activate $model: $out"
    [ "$2" = "$model" ] && [ "$4" = null ] && return 0
    return 3
  done
  echo "activate $model: timeout"; return 1
}
deactivate() {
  local i out
  swap "-X POST localhost:8440/deactivate" > /dev/null || { echo "deactivate: the swap controller refused"; return 2; }
  for i in $(seq 1 120); do
    sleep 5
    out="$(controller 2>/dev/null)" || continue
    set -- $out
    [ "${1:-}" = failed ] && { echo "deactivate: $out"; return 2; }
    [ "${1:-}" = idle ] || continue
    echo "deactivate: $out"
    [ "$2" = None ] && return 0
    return 3
  done
  echo "deactivate: timeout"; return 1
}
restore_max() {
  activate qwen3.8-max && return 0
  sleep 30; activate qwen3.8-max && return 0
  echo "RESTORE FAILED: qwen3.8-max is not active"; return 1
}
release_row() { python3 -c 'import json,sys; d,i=sys.argv[1],sys.argv[2]; l=json.load(open(d+"/deployment/lanes.json"))["lanes"][i]; s={m["id"]:m for m in json.load(open(d+"/deployment/hub/model_swap.json"))["models"]}[i]; r=l["runtime_root"].format(host="HOST"); assert r.startswith("/home/HOST/") and r.endswith("/root"); a=l["adapter"]; print(r[11:-5],l.get("firmware_adapter",a),a,l["model"]+"-kv-api",s["health"].split(":")[2].split("/")[0],s["kv_label"])' "$1" "$2" 2>/dev/null; }
