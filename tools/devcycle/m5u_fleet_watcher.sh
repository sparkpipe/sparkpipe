#!/usr/bin/env bash
set -euo pipefail

SPARKPIPE_ROOT="${SPARKPIPE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
QUAL_ROOT="${QUAL_ROOT:-${SPARKPIPE_ROOT}/qualification/metal/rais_7xm5u}"
DOOR_ROOT="${QUAL_ROOT}/.door"
POLL_SECONDS="${POLL_SECONDS:-3}"
AUTO_VALIDATE_SECONDS="${AUTO_VALIDATE_SECONDS:-120}"
RUN_ONCE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
	case "$1" in
		--once)
			RUN_ONCE=1
			shift
			;;
		--dry-run)
			DRY_RUN=1
			shift
			;;
		*)
			printf 'unknown argument: %s\n' "$1" >&2
			exit 2
			;;
	esac
done

mkdir -p "${QUAL_ROOT}" "${DOOR_ROOT}/inbox" "${DOOR_ROOT}/running" "${DOOR_ROOT}/outbox"
PID_FILE="${QUAL_ROOT}/watcher.pid"
LOG_FILE="${QUAL_ROOT}/watcher.log"
STATE_FILE="${QUAL_ROOT}/last_tree_fingerprint.txt"
HEARTBEAT_FILE="${DOOR_ROOT}/heartbeat.json"
PHASE_FILE="${DOOR_ROOT}/phase.txt"
LOCK_DIR="${QUAL_ROOT}/.validate.lock"
printf '%s\n' "$$" > "${PID_FILE}"
printf 'starting\n' > "${PHASE_FILE}"

if [ -d "${LOCK_DIR}" ]; then
	old_lpid=""
	if [ -f "${LOCK_DIR}/pid" ]; then
		old_lpid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
	fi
	if [ -z "${old_lpid}" ] || ! kill -0 "${old_lpid}" 2>/dev/null; then
		rm -rf "${LOCK_DIR}" 2>/dev/null || true
	fi
fi

for rf in "${DOOR_ROOT}/running"/*.json; do
	[ -e "${rf}" ] || break
	mv "${rf}" "${DOOR_ROOT}/inbox/$(basename "${rf}")" 2>/dev/null || true
done
rm -f "${DOOR_ROOT}/running"/*.out "${DOOR_ROOT}/running"/*.err 2>/dev/null || true

if [ "${DRY_RUN}" = "0" ] && [ -f "${DOOR_ROOT}/ssh_route.env" ]; then
	bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_door.sh" enqueue node_exec all "pkill -f 'engram\.pack' 2>/dev/null || true" >/dev/null 2>&1 || true
fi

compute_tree_fingerprint() {
	SPARKPIPE_ROOT="${SPARKPIPE_ROOT}" python3 - <<'PY'
import hashlib, os, subprocess
root = os.environ["SPARKPIPE_ROOT"]
h = hashlib.sha256()
head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
h.update(head.encode("utf-8") + b"\n")
st = subprocess.run(["git", "-C", root, "status", "--porcelain=v1", "-z"], capture_output=True, check=False).stdout
for rec in st.split(b"\0"):
    if not rec:
        continue
    rel = rec[3:].decode("utf-8", "surrogateescape")
    if rel.startswith(("qualification/", "build/", ".git/")):
        continue
    p = os.path.join(root, rel)
    h.update(rel.encode("utf-8", "surrogateescape") + b"\0")
    if os.path.isfile(p) and not os.path.islink(p):
        try:
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
        except OSError:
            pass
print(f"{head[:9]}-{h.hexdigest()[:12]}")
PY
}

write_heartbeat() {
	local phase="$1"
	local fp="$2"
	local route_name="unprobed"
	if [ -f "${DOOR_ROOT}/ssh_route.env" ]; then
		. "${DOOR_ROOT}/ssh_route.env"
		route_name="${M5U_ROUTE_NAME:-unknown}"
	fi
	printf '{"pid":%d,"updated_at":"%s","phase":"%s","tree_fingerprint":"%s","ssh_route":"%s"}\n' \
		"$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${phase}" "${fp}" "${route_name}" > "${HEARTBEAT_FILE}.tmp"
	mv "${HEARTBEAT_FILE}.tmp" "${HEARTBEAT_FILE}"
}

set_phase() {
	printf '%s\n' "$1" > "${PHASE_FILE}"
	write_heartbeat "$1" "$2"
}

HB_TICKER_PID=""
if [ "${RUN_ONCE}" = "0" ] && [ "${DRY_RUN}" = "0" ]; then
	(
		while kill -0 "$$" 2>/dev/null; do
			cur_p="$(cat "${PHASE_FILE}" 2>/dev/null || printf polling_door)"
			cur_fp="$(cat "${STATE_FILE}" 2>/dev/null || printf active)"
			write_heartbeat "${cur_p}" "${cur_fp}" 2>/dev/null || true
			sleep 10
		done
	) &
	HB_TICKER_PID="$!"
fi

cleanup() {
	if [ -n "${HB_TICKER_PID}" ]; then
		kill "${HB_TICKER_PID}" 2>/dev/null || true
	fi
	rm -f "${PID_FILE}" "${PHASE_FILE}"
}
trap cleanup EXIT

run_validation_if_changed() {
	if [ -f "${DOOR_ROOT}/pause_auto" ]; then
		return 0
	fi
	local queued_any=0 jf
	for jf in "${DOOR_ROOT}/inbox"/*.json; do
		if [ -e "${jf}" ]; then
			queued_any=1
			break
		fi
	done
	if [ "${queued_any}" = "1" ]; then
		return 0
	fi
	local fp
	fp="$(compute_tree_fingerprint)"
	local prev_fp=""
	if [ -f "${STATE_FILE}" ]; then
		prev_fp="$(cat "${STATE_FILE}")"
	fi
	set_phase "idle" "${fp}"
	if [ "${fp}" = "${prev_fp}" ] && [ "${RUN_ONCE}" = "0" ]; then
		return 0
	fi
	set_phase "validating" "${fp}"
	printf '%s start tree=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${fp}" >> "${LOG_FILE}"
	if [ "${DRY_RUN}" = "1" ]; then
		bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_validate.sh" --all --dry-run >> "${LOG_FILE}" 2>&1
	else
		bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_validate.sh" --all --parallel-pack >> "${LOG_FILE}" 2>&1 || true
	fi
	printf '%s\n' "${fp}" > "${STATE_FILE}"
	printf '%s done tree=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${fp}" >> "${LOG_FILE}"
	set_phase "idle" "${fp}"
}

last_auto=0
while true; do
	fp="$(compute_tree_fingerprint)"
	set_phase "polling_door" "${fp}"
	if [ "${DRY_RUN}" != "1" ]; then
		bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_door.sh" drain-once >> "${LOG_FILE}" 2>&1 || true
	fi
	now_s="$(date +%s)"
	if [ $((now_s - last_auto)) -ge "${AUTO_VALIDATE_SECONDS}" ] || [ "${RUN_ONCE}" = "1" ]; then
		run_validation_if_changed
		last_auto="$(date +%s)"
	fi
	if [ "${RUN_ONCE}" = "1" ]; then
		break
	fi
	sleep "${POLL_SECONDS}"
done
