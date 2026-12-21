#!/usr/bin/env bash
set -euo pipefail

SPARKPIPE_ROOT="${SPARKPIPE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATACENTER_ROOT="${DATACENTER_ROOT:-$(dirname "${SPARKPIPE_ROOT}")/datacenter}"
QUAL_ROOT="${QUAL_ROOT:-${SPARKPIPE_ROOT}/qualification/metal/rais_7xm5u}"
DOOR_ROOT="${QUAL_ROOT}/.door"
INBOX_DIR="${DOOR_ROOT}/inbox"
RUNNING_DIR="${DOOR_ROOT}/running"
OUTBOX_DIR="${DOOR_ROOT}/outbox"
HEARTBEAT_FILE="${DOOR_ROOT}/heartbeat.json"
ROUTE_CACHE_FILE="${DOOR_ROOT}/ssh_route.env"

mkdir -p "${INBOX_DIR}" "${RUNNING_DIR}" "${OUTBOX_DIR}"

utc_now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

resolve_m5u_pairs() {
	DATACENTER_ROOT="${DATACENTER_ROOT}" python3 - <<'PY'
import json, os, subprocess
root = os.environ["DATACENTER_ROOT"]
cfg_path = os.path.join(root, "config", "m5u_cluster.json")
raw = None
if os.path.isfile(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
else:
    proc = subprocess.run(["git", "-C", root, "show", "origin/main:config/m5u_cluster.json"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        raw = proc.stdout
if raw:
    data = json.loads(raw)
    nodes = sorted(data.get("nodes", []), key=lambda n: n.get("rank", 0))
    pairs = [f"{n.get('host','m5u'+str(i+1))}:{n.get('lan_ip') or n.get('host')}" for i, n in enumerate(nodes)]
    if pairs:
        print(" ".join(pairs))
        raise SystemExit(0)
print(os.environ.get("M5U_FLEET_PAIRS", "m5u1:m5u1 m5u2:m5u2 m5u3:m5u3 m5u4:m5u4 m5u5:m5u5 m5u6:m5u6 m5u7:m5u7"))
PY
}

discover_ssh_route() {
	local pairs
	pairs="$(resolve_m5u_pairs)"
	ROUTE_CACHE_FILE="${ROUTE_CACHE_FILE}" M5U_PAIRS="${pairs}" python3 - <<'PY'
import concurrent.futures, os, shlex, subprocess, sys

route_file = os.environ["ROUTE_CACHE_FILE"]
pairs = [p.split(":", 1) for p in os.environ["M5U_PAIRS"].split() if ":" in p]
first_name, first_ip = pairs[0]
home = os.path.expanduser("~")
owner_home = os.path.dirname(os.environ.get("SPARKPIPE_ROOT", home))
cand_keys = []
for base in (home, owner_home):
    for fn in ("id_ed25519.laptop", "id_ed25519"):
        kp = os.path.join(base, ".ssh", fn)
        if os.path.isfile(kp) and kp not in cand_keys:
            cand_keys.append(kp)
key_modes = cand_keys + [""]
jumps = [("direct_cfg", "", "host"), ("direct_ip", "", "ip")]
if os.environ.get("M5U_SSH_JUMP_CANDIDATES"):
    for idx_j, jspec in enumerate(os.environ["M5U_SSH_JUMP_CANDIDATES"].split(",")):
        if jspec.strip():
            jumps.append((f"jump{idx_j}", f"-J {jspec.strip()}", "ip"))
users = ["__CONFIG__", "__HOST__", os.environ.get("USER", "sparkpipe"), "sparkpipe"]

def build_cmd(key_path, jump_str, user_mode, tmode):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
    if key_path:
        cmd.extend(["-i", key_path, "-o", "IdentitiesOnly=yes"])
    if jump_str:
        cmd.extend(jump_str.split())
    host_str = first_name if tmode == "host" else first_ip
    if user_mode == "__CONFIG__":
        target = host_str
    elif user_mode == "__HOST__":
        target = f"{first_name}@{host_str}"
    else:
        target = f"{user_mode}@{host_str}"
    cmd.extend([target, "true"])
    return cmd

if os.path.isfile(route_file):
    env_map = {}
    with open(route_file, "r", encoding="utf-8") as fh:
        for ln in fh:
            if "=" in ln:
                k, v = ln.strip().split("=", 1)
                env_map[k] = shlex.split(v)[0] if v else ""
    if env_map.get("M5U_ROUTE_NAME"):
        c = build_cmd(env_map.get("M5U_SSH_KEY", ""), env_map.get("M5U_SSH_JUMP", ""), env_map.get("M5U_SSH_USER", "__CONFIG__"), env_map.get("M5U_TARGET_MODE", "ip"))
        r = subprocess.run(c, capture_output=True, text=True, timeout=7)
        if r.returncode == 0:
            raise SystemExit(0)

tasks = []
idx = 0
for jname, jstr, tmode in jumps:
    u_list = ["__CONFIG__", "__HOST__"] if tmode == "host" else users
    for um in u_list:
        for kp in key_modes:
            tasks.append((idx, jname, jstr, um, tmode, kp))
            idx += 1

def probe_one(item):
    prio, jname, jstr, um, tmode, kp = item
    cmd = build_cmd(kp, jstr, um, tmode)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7)
        return (r.returncode == 0, prio, jname, jstr, um, tmode, kp, (r.stderr or "").strip()[-160:])
    except Exception as exc:
        return (False, prio, jname, jstr, um, tmode, kp, str(exc)[-160:])

wins = []
errs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
    for res in pool.map(probe_one, tasks):
        if res[0]:
            wins.append(res)
        elif res[7] and len(errs) < 8:
            errs.append(f"{res[2]}/{res[4]}/{os.path.basename(res[6]) or 'default'}: {res[7]}")

if not wins:
    sys.stderr.write("no SSH route discovered; samples: " + " | ".join(errs) + "\n")
    raise SystemExit(1)

wins.sort(key=lambda x: x[1])
_, _, jname, jstr, um, tmode, kp, _ = wins[0]
with open(route_file, "w", encoding="utf-8") as fh:
    fh.write(f"M5U_ROUTE_NAME={shlex.quote(jname)}\n")
    fh.write(f"M5U_SSH_USER={shlex.quote(um)}\n")
    fh.write(f"M5U_SSH_JUMP={shlex.quote(jstr)}\n")
    fh.write(f"M5U_SSH_KEY={shlex.quote(kp)}\n")
    fh.write(f"M5U_TARGET_MODE={shlex.quote(tmode)}\n")
PY
}

m5u_exec_pair() {
	local pair="$1"
	shift
	local hname="${pair%%:*}" hip="${pair#*:}"
	. "${ROUTE_CACHE_FILE}"
	local cmd=(ssh -o BatchMode=yes -o ConnectTimeout=6 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
	if [ -n "${M5U_SSH_KEY:-}" ]; then
		cmd+=(-i "${M5U_SSH_KEY}" -o IdentitiesOnly=yes)
	fi
	if [ -n "${M5U_SSH_JUMP:-}" ]; then
		local j_arr=()
		read -r -a j_arr <<< "${M5U_SSH_JUMP}"
		cmd+=(${j_arr[@]+"${j_arr[@]}"})
	fi
	local dst_host="${hip}"
	if [ "${M5U_TARGET_MODE:-ip}" = "host" ]; then
		dst_host="${hname}"
	fi
	local target="${dst_host}"
	if [ "${M5U_SSH_USER:-__CONFIG__}" = "__HOST__" ]; then
		target="${hname}@${dst_host}"
	elif [ "${M5U_SSH_USER:-__CONFIG__}" != "__CONFIG__" ]; then
		target="${M5U_SSH_USER}@${dst_host}"
	fi
	"${cmd[@]}" "${target}" "$@"
}

door_enqueue() {
	local kind="$1"
	shift
	local py_code='import datetime as dt, json, os, sys, uuid
inbox, kind = os.environ["DOOR_INBOX"], os.environ["JOB_KIND"]
ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
job_id = f"{ts}_{kind}_{uuid.uuid4().hex[:8]}"
payload = {"id": job_id, "kind": kind, "args": sys.argv[1:], "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
tmp_path = os.path.join(inbox, f".{job_id}.tmp")
with open(tmp_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
os.replace(tmp_path, os.path.join(inbox, f"{job_id}.json"))
print(job_id)'
	if [ $# -gt 0 ]; then
		DOOR_INBOX="${INBOX_DIR}" JOB_KIND="${kind}" python3 -c "${py_code}" "$@"
	else
		DOOR_INBOX="${INBOX_DIR}" JOB_KIND="${kind}" python3 -c "${py_code}"
	fi
}

door_wait() {
	local job_id="$1" wait_s="${2:-10}" elapsed=0
	local out_file="${OUTBOX_DIR}/${job_id}.json"
	while [ "${elapsed}" -lt "${wait_s}" ]; do
		if [ -f "${out_file}" ]; then
			cat "${out_file}"
			return 0
		fi
		sleep 1
		elapsed=$((elapsed + 1))
	done
	printf '{"id":"%s","status":"queued_or_running","heartbeat_present":%s}\n' "${job_id}" "$( [ -f "${HEARTBEAT_FILE}" ] && printf true || printf false )"
}

door_status() {
	DOOR_ROOT="${DOOR_ROOT}" QUAL_ROOT="${QUAL_ROOT}" python3 - <<'PY'
import datetime as dt, glob, json, os
door, qual = os.environ["DOOR_ROOT"], os.environ["QUAL_ROOT"]
hb, daemon_live = None, False
hb_path = os.path.join(door, "heartbeat.json")
if os.path.isfile(hb_path):
    try:
        with open(hb_path, "r", encoding="utf-8") as fh:
            hb = json.load(fh)
        ts = dt.datetime.strptime(hb["updated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        age_s = (dt.datetime.now(dt.timezone.utc) - ts).total_seconds()
        hb["age_seconds"] = round(age_s, 1)
        daemon_live = age_s < 180.0
    except Exception:
        pass
statuses = []
for sf in sorted(glob.glob(os.path.join(qual, "*", "status.json"))):
    try:
        with open(sf, "r", encoding="utf-8") as fh:
            statuses.append(json.load(fh))
    except Exception:
        pass
passed = [s["slug"] for s in statuses if s.get("exit_code") == 0]
failed = [{"slug": s.get("slug"), "exit_code": s.get("exit_code"), "reason": s.get("reason", "")} for s in statuses if s.get("exit_code", 1) != 0]
score_summary = None
score_json = os.path.join(qual, "score_7xm5u.json")
if os.path.isfile(score_json):
    try:
        with open(score_json, "r", encoding="utf-8") as fh:
            rep = json.load(fh)
        score_summary = {
            "fleet_status": rep.get("fleet_status"),
            "valid_models": rep.get("valid_models"),
            "total_models": rep.get("total_models"),
            "fleet_rais_strict": rep.get("fleet_rais_strict"),
            "fleet_rais_covered": rep.get("fleet_rais_covered"),
            "top_roi": rep.get("fleet_roi_top", [])[:5],
        }
    except Exception:
        pass
kg_log = os.path.join(qual, "kernel_gates_m5u1.log")
tb5_log = os.path.join(qual, "tb5_k7_bench.log")
kg_summary = None
if os.path.isfile(kg_log):
    with open(kg_log, "r", encoding="utf-8", errors="replace") as fh:
        kg_summary = [ln for ln in fh.read().splitlines() if "PASS" in ln or "FAIL" in ln or "skl2bin" in ln][-12:]
tb5_summary = []
if os.path.isfile(tb5_log):
    with open(tb5_log, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh.read().splitlines():
            if ln.startswith('{"tp":'):
                try:
                    tb5_summary.append(json.loads(ln))
                except Exception:
                    pass
print(json.dumps({
    "daemon_live": daemon_live,
    "heartbeat": hb,
    "inbox_queued": len(glob.glob(os.path.join(door, "inbox", "*.json"))),
    "running_jobs": len(glob.glob(os.path.join(door, "running", "*.json"))),
    "completed_jobs": len(glob.glob(os.path.join(door, "outbox", "*.json"))),
    "kernel_gates_m5u1": kg_summary,
    "tb5_k7_bench": tb5_summary,
    "models_attempted": len(statuses),
    "models_passed_count": len(passed),
    "models_passed": passed,
    "models_failed_count": len(failed),
    "models_failed": failed[:12],
    "rais_7xm5u": score_summary,
}, indent=2))
PY
}

run_tb5_bench_job() {
	local tp="${1:-7}" port="${2:-48100}" force_tcp="${3:-0}" missing_chord="${4:-none}"
	discover_ssh_route
	local pairs_str
	pairs_str="$(resolve_m5u_pairs)"
	local pair_arr=()
	read -r -a pair_arr <<< "${pairs_str}"
	if [ "${tp}" -gt "${#pair_arr[@]}" ]; then
		tp="${#pair_arr[@]}"
	fi
	local sub_ips=() sub_pairs=() r
	for (( r = 0; r < tp; r++ )); do
		sub_pairs+=("${pair_arr[$r]}")
		sub_ips+=("${pair_arr[$r]#*:}")
	done
	local hosts_csv
	hosts_csv="$(IFS=,; printf '%s' "${sub_ips[*]}")"
	local tmp_dir="${RUNNING_DIR}/tb5_${tp}_${port}"
	mkdir -p "${tmp_dir}"
	local pids=() rc=0
	for (( r = 0; r < tp; r++ )); do
		m5u_exec_pair "${sub_pairs[$r]}" \
			"SPARK_TB5_FORCE_TCP='${force_tcp}' SPARK_TB5_MISSING_CHORD='${missing_chord}' \"\$HOME/sparkpipe/build/tb5_allreduce_bench\" --tp '${tp}' --rank '${r}' --hosts '${hosts_csv}' --port '${port}' --iters 40 --warmup 8" \
			> "${tmp_dir}/rank${r}.log" 2>&1 &
		pids+=("$!")
	done
	local pid
	for pid in "${pids[@]}"; do
		if ! wait "${pid}"; then
			rc=1
		fi
	done
	for (( r = 0; r < tp; r++ )); do
		if [ "${r}" -eq 0 ] || [ "${rc}" -ne 0 ]; then
			printf '=== rank %d (%s) ===\n' "${r}" "${sub_pairs[$r]}"
			cat "${tmp_dir}/rank${r}.log" 2>/dev/null || true
		fi
	done
	rm -rf "${tmp_dir}"
	return "${rc}"
}

run_test_kernels_job() {
	discover_ssh_route
	local pairs_str
	pairs_str="$(resolve_m5u_pairs)"
	local pair_arr=()
	read -r -a pair_arr <<< "${pairs_str}"
	m5u_exec_pair "${pair_arr[0]}" "cd \"\$HOME/sparkpipe\" && ./build/test_metal_bf16_convert && ./build/test_device_contract_metal && ./build/test_metal_kernels && ./build/skl2c --arch metal4.0 --primitive std.norm_rope@latest --emit-bundle build/metal/NormSkl2_m5u.skl2bin skl2/stdlib/concepts.skl2 skl2/kernels/head.skl2 skl2/kernels/hyperconn.skl2 skl2/kernels/norm_rope.skl2 && ls -lh build/metal/NormSkl2_m5u.skl2bin"
}

run_node_exec_job() {
	local target_sel="${1:-m5u1}"
	shift || true
	local cmd_str="$*"
	discover_ssh_route
	if [ "${target_sel}" = "host" ]; then
		bash -c "${cmd_str}"
		return $?
	fi
	local pairs_str
	pairs_str="$(resolve_m5u_pairs)"
	local pair_arr=() p rc=0
	read -r -a pair_arr <<< "${pairs_str}"
	for p in "${pair_arr[@]}"; do
		local hn="${p%%:*}"
		if [ "${target_sel}" = "all" ] || [ "${target_sel}" = "${hn}" ] || [ "${target_sel}" = "${p}" ]; then
			printf '=== %s ===\n' "${p}"
			m5u_exec_pair "${p}" "${cmd_str}" || rc=$?
		fi
	done
	return "${rc}"
}

execute_job_file() {
	local job_file="$1"
	local base_name
	base_name="$(basename "${job_file}")"
	local run_file="${RUNNING_DIR}/${base_name}"
	mv "${job_file}" "${run_file}" 2>/dev/null || return 0
	local parsed
	parsed="$(python3 - "${run_file}" <<'PY'
import json, shlex, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    j = json.load(fh)
print(f"JOB_ID={shlex.quote(j['id'])}")
print(f"JOB_KIND={shlex.quote(j['kind'])}")
args = j.get("args") or []
print("JOB_ARGS=(" + " ".join(shlex.quote(str(a)) for a in args) + ")")
PY
)"
	local JOB_ID="" JOB_KIND=""
	local JOB_ARGS=()
	eval "${parsed}"
	local started_at
	started_at="$(utc_now)"
	local out_log="${RUNNING_DIR}/${JOB_ID}.out" err_log="${RUNNING_DIR}/${JOB_ID}.err" rc=0
	case "${JOB_KIND}" in
		probe)
			if discover_ssh_route > "${out_log}" 2> "${err_log}"; then
				cat "${ROUTE_CACHE_FILE}" >> "${out_log}"
				local pairs p
				pairs="$(resolve_m5u_pairs)"
				for p in ${pairs}; do
					m5u_exec_pair "${p}" \
						"printf '=== %s (%s) ===\n' \"\$(hostname)\" \"\$(id -un)\"; uname -mr; sw_vers -productVersion 2>/dev/null || true; df -h / | tail -n 1; xcrun --find metal 2>/dev/null || true; rdma_ctl status 2>/dev/null || true; ls -la /etc/sparkpipe 2>/dev/null || true; find -P \"\$HOME/models\" /Users/*/models /opt/sparkpipe/models -maxdepth 3 \\( -name '*.pack' -o -name '*.sparkpack' -o -name '*.safetensors' \\) 2>/dev/null | head -n 40 || true" \
						>> "${out_log}" 2>> "${err_log}" || rc=$?
				done
			else
				rc=1
			fi
			;;
		build_remote)
			bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_validate.sh" --build-only > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		test_kernels)
			run_test_kernels_job > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		tb5_bench)
			run_tb5_bench_job ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		node_exec)
			run_node_exec_job ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		validate_model)
			local m_slug="${JOB_ARGS[0]:-qwen3.8-27b}"
			local extra_args=()
			if [ "${#JOB_ARGS[@]}" -gt 1 ]; then
				extra_args=("${JOB_ARGS[@]:1}")
			fi
			bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_validate.sh" --model "${m_slug}" ${extra_args[@]+"${extra_args[@]}"} > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		validate_all)
			bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_validate.sh" --all ${JOB_ARGS[@]+"${JOB_ARGS[@]}"} > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		score)
			python3 "${SPARKPIPE_ROOT}/tools/devcycle/metal_to_rais_jsonl.py" fleet "${QUAL_ROOT}" --hardware 7x-m5-ultra > "${out_log}" 2> "${err_log}" || rc=$?
			;;
		*)
			printf 'unknown job kind: %s\n' "${JOB_KIND}" > "${err_log}"
			rc=2
			;;
	esac
	local finished_at
	finished_at="$(utc_now)"
	python3 - "${JOB_ID}" "${JOB_KIND}" "${rc}" "${started_at}" "${finished_at}" "${out_log}" "${err_log}" "${OUTBOX_DIR}/${JOB_ID}.json" <<'PY'
import json, os, sys
job_id, kind, rc, started, finished, out_p, err_p, dst_p = sys.argv[1:]
def rd(p):
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()[-48000:]
    except FileNotFoundError:
        return ""
res = {"id": job_id, "kind": kind, "exit_code": int(rc), "started_at": started, "finished_at": finished, "stdout": rd(out_p), "stderr": rd(err_p)}
tmp_p = dst_p + ".tmp"
with open(tmp_p, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
os.replace(tmp_p, dst_p)
PY
	rm -f "${run_file}" "${out_log}" "${err_log}"
}

drain_inbox() {
	local jf
	for jf in "${INBOX_DIR}"/*.json; do
		[ -e "${jf}" ] || break
		execute_job_file "${jf}"
	done
}

install_daemon() {
	local real_home
	real_home="$(dirname "${SPARKPIPE_ROOT}")"
	if [ -d "${HOME}/Library/LaunchAgents" ]; then
		real_home="${HOME}"
	fi
	local plist_dir="${real_home}/Library/LaunchAgents"
	local plist_path="${plist_dir}/ai.sparkpipe.m5u-watcher.plist"
	mkdir -p "${plist_dir}" "${QUAL_ROOT}"
	cat > "${plist_path}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key><string>ai.sparkpipe.m5u-watcher</string>
	<key>ProgramArguments</key>
	<array><string>/bin/bash</string><string>${SPARKPIPE_ROOT}/tools/devcycle/m5u_fleet_watcher.sh</string></array>
	<key>WorkingDirectory</key><string>${SPARKPIPE_ROOT}</string>
	<key>RunAtLoad</key><true/>
	<key>KeepAlive</key><true/>
	<key>StandardOutPath</key><string>${QUAL_ROOT}/launchd.out.log</string>
	<key>StandardErrorPath</key><string>${QUAL_ROOT}/launchd.err.log</string>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
		<key>HOME</key><string>${real_home}</string>
	</dict>
</dict>
</plist>
EOF
	launchctl bootout "gui/$(id -u)/ai.sparkpipe.m5u-watcher" >/dev/null 2>&1 || true
	pkill -f 'm5u_fleet_validate\.sh' 2>/dev/null || true
	pkill -f 'm5u_fleet_watcher\.sh' 2>/dev/null || true
	pkill -f 'tb5_allreduce_bench' 2>/dev/null || true
	if discover_ssh_route >/dev/null 2>&1; then
		local p
		for p in $(resolve_m5u_pairs); do
			m5u_exec_pair "${p}" "pkill -f tb5_allreduce_bench 2>/dev/null || true" >/dev/null 2>&1 || true
		done
	fi
	rm -rf "${QUAL_ROOT}/.validate.lock" "${DOOR_ROOT}/pause_auto" "${RUNNING_DIR}"/* "${INBOX_DIR}"/* 2>/dev/null || true
	rm -f "${QUAL_ROOT}/last_tree_fingerprint.txt" 2>/dev/null || true
	launchctl bootstrap "gui/$(id -u)" "${plist_path}"
	printf 'installed and restarted LaunchAgent: %s\n' "${plist_path}"
	sleep 3
	cat "${HEARTBEAT_FILE}" 2>/dev/null || true
}

cmd="${1:-status}"
shift || true
case "${cmd}" in
	status) door_status ;;
	enqueue)
		if [ $# -gt 0 ]; then door_enqueue "$@"; else exit 2; fi
		;;
	call)
		wait_s=10
		if [ "${1:-}" = "--wait" ]; then
			wait_s="${2:-10}"
			shift 2
		fi
		jid="$(door_enqueue "$@")"
		door_wait "${jid}" "${wait_s}"
		;;
	drain-once) drain_inbox ;;
	discover-ssh)
		discover_ssh_route
		cat "${ROUTE_CACHE_FILE}"
		;;
	install-daemon) install_daemon ;;
	*)
		printf 'usage: %s {status|enqueue <kind> [args...]|call [--wait S] <kind> [args...]|drain-once|discover-ssh|install-daemon}\n' "$0" >&2
		exit 2
		;;
esac
