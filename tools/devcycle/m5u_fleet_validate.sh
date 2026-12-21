#!/usr/bin/env bash
set -euo pipefail

SPARKPIPE_ROOT="${SPARKPIPE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATACENTER_ROOT="${DATACENTER_ROOT:-$(dirname "${SPARKPIPE_ROOT}")/datacenter}"
QUAL_ROOT="${QUAL_ROOT:-${SPARKPIPE_ROOT}/qualification/metal/rais_7xm5u}"
REMOTE_SUBDIR="${REMOTE_SUBDIR:-sparkpipe}"
REMOTE_MODEL_DIRS="${REMOTE_MODEL_DIRS:-/opt/sparkpipe/models}"
SSH_BIN="${SSH_BIN:-ssh}"
METAL_STD="${METAL_STD:-metal4.0}"
SPARK_TB5_MISSING_CHORD="${SPARK_TB5_MISSING_CHORD:-none}"
TP_DEGREE="${TP_DEGREE:-auto}"
TB5_PORT="${TB5_PORT:-47100}"
RUN_MODE="${RUN_MODE:-full}"
SYNC_FLEET="${SYNC_FLEET:-1}"
DRY_RUN="${DRY_RUN:-0}"
BUILD_ONLY=0
PARALLEL_PACK=0
MODEL_FILTER=""
RUN_ALL=0

while [ $# -gt 0 ]; do
	case "$1" in
		--model) MODEL_FILTER="${2:-}"; shift 2 ;;
		--all) RUN_ALL=1; shift ;;
		--tp) TP_DEGREE="${2:-auto}"; shift 2 ;;
		--mode) RUN_MODE="${2:-full}"; shift 2 ;;
		--parallel-pack) PARALLEL_PACK=1; shift ;;
		--build-only) BUILD_ONLY=1; shift ;;
		--rebuild) SYNC_FLEET=1; shift ;;
		--no-sync) SYNC_FLEET=0; shift ;;
		--dry-run) DRY_RUN=1; shift ;;
		*) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
	esac
done

resolve_fleet_pairs() {
	if [ -n "${FLEET_PAIRS:-}" ]; then
		printf '%s\n' "${FLEET_PAIRS}"
		return 0
	fi
	if [ -n "${FLEET_HOSTS:-}" ]; then
		local idx=1 h out=()
		for h in ${FLEET_HOSTS}; do
			out+=("m5u${idx}:${h}")
			idx=$((idx + 1))
		done
		printf '%s\n' "${out[*]}"
		return 0
	fi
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

PAIR_STR="$(resolve_fleet_pairs)"
read -r -a PAIR_ARR <<< "${PAIR_STR}"
HOST_ARR=()
NAME_ARR=()
for _p in "${PAIR_ARR[@]}"; do
	NAME_ARR+=("${_p%%:*}")
	HOST_ARR+=("${_p#*:}")
done
FLEET_COUNT="${#HOST_ARR[@]}"

mkdir -p "${QUAL_ROOT}" "${QUAL_ROOT}/.prompts"
LOCK_DIR="${QUAL_ROOT}/.validate.lock"
if [ "${DRY_RUN}" != "1" ]; then
	if [ -d "${LOCK_DIR}" ]; then
		lock_pid=""
		if [ -f "${LOCK_DIR}/pid" ]; then
			lock_pid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
		fi
		if [ -z "${lock_pid}" ] || ! kill -0 "${lock_pid}" 2>/dev/null; then
			rm -rf "${LOCK_DIR}" 2>/dev/null || true
		fi
	fi
	if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
		printf 'validation already running (lock: %s)\n' "${LOCK_DIR}" >&2
		exit 1
	fi
	printf '%s\n' "$$" > "${LOCK_DIR}/pid"
	cleanup() { rm -rf "${LOCK_DIR}" 2>/dev/null || true; }
	trap cleanup EXIT
fi

cd "${SPARKPIPE_ROOT}"
COMMIT_SHA="$(git rev-parse --short=9 HEAD 2>/dev/null || printf unknown)"

M5U_SSH_USER="${M5U_SSH_USER:-__CONFIG__}"
M5U_SSH_JUMP="${M5U_SSH_JUMP:-}"
M5U_SSH_KEY="${M5U_SSH_KEY:-}"
M5U_TARGET_MODE="${M5U_TARGET_MODE:-host}"

setup_ssh_route() {
	if [ "${DRY_RUN}" = "1" ]; then
		return 0
	fi
	local route_env="${QUAL_ROOT}/.door/ssh_route.env"
	if ! bash "${SPARKPIPE_ROOT}/tools/devcycle/m5u_door.sh" discover-ssh >/dev/null; then
		printf 'error: unable to establish SSH route to M5 Ultra cluster\n' >&2
		return 1
	fi
	if [ -f "${route_env}" ]; then
		. "${route_env}"
	fi
}

host_name_for_ip() {
	local q="$1" i
	for (( i = 0; i < FLEET_COUNT; i++ )); do
		if [ "${HOST_ARR[$i]}" = "${q}" ] || [ "${NAME_ARR[$i]}" = "${q}" ]; then
			printf '%s' "${NAME_ARR[$i]}"
			return 0
		fi
	done
	printf '%s' "${q}"
}

m5u_ssh() {
	local host_ip="$1"
	shift
	local hname
	hname="$(host_name_for_ip "${host_ip}")"
	local cmd=("${SSH_BIN}" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8)
	if [ -n "${M5U_SSH_KEY:-}" ]; then
		cmd+=(-i "${M5U_SSH_KEY}" -o IdentitiesOnly=yes)
	fi
	if [ -n "${M5U_SSH_JUMP:-}" ]; then
		local jump_opts=()
		read -r -a jump_opts <<< "${M5U_SSH_JUMP}"
		cmd+=(${jump_opts[@]+"${jump_opts[@]}"})
	fi
	local dst="${host_ip}"
	if [ "${M5U_TARGET_MODE:-ip}" = "host" ]; then
		dst="${hname}"
	fi
	local target="${dst}"
	if [ "${M5U_SSH_USER:-__CONFIG__}" = "__HOST__" ]; then
		target="${hname}@${dst}"
	elif [ "${M5U_SSH_USER:-__CONFIG__}" != "__CONFIG__" ]; then
		target="${M5U_SSH_USER}@${dst}"
	fi
	"${cmd[@]}" "${target}" "$@"
}

plan_model_execution() {
	local slug="$1" req_tp="$2"
	PYTHONPATH="${SPARKPIPE_ROOT}" QUAL_ROOT="${QUAL_ROOT}" SPARKPIPE_ROOT="${SPARKPIPE_ROOT}" python3 - "${slug}" "${req_tp}" "${FLEET_COUNT}" <<'PY'
import json, os, shlex, sys
import tools.rais_score as r

slug = r.resolve_model_name(sys.argv[1])
req_tp = sys.argv[2]
fleet_count = int(sys.argv[3])
spec = r.MODEL_SPECS[slug]
wt_gib = spec.total_weight_bytes / float(1 << 30)

if req_tp == "auto":
    if wt_gib <= 165.0:
        tp = 1
    elif wt_gib <= 350.0 and fleet_count >= 2:
        tp = 2
    elif wt_gib > 760.0 and fleet_count >= 8:
        tp = 8
    elif fleet_count >= 4:
        tp = 4
    else:
        tp = 1
else:
    tp = int(req_tp)
    if tp not in (1, 2, 4, 8):
        raise SystemExit(f"invalid TP degree {tp}: must be 1, 2, 4, or 8")
    if tp > fleet_count:
        tp = 4 if fleet_count >= 4 else (2 if fleet_count >= 2 else 1)

stream = 1 if (wt_gib / float(tp)) > 190.0 else 0
root = os.environ["SPARKPIPE_ROOT"]
qual_root = os.environ["QUAL_ROOT"]
prompt_dir = os.path.join(qual_root, ".prompts")
os.makedirs(prompt_dir, exist_ok=True)

family_map = {
    "qwen38": "qwen38_27b", "gemma4": "gemma4_26b", "mimo26": "mimo26_flash",
    "ling": "ling", "glm5_next": "glm53flash", "glm52": "glm53full",
    "hy4": "hy4", "dsv41_flash": "dsv41_flash", "k3": "k3", "motif": "motif3",
}
slug_overrides = {
    "a.x-k2": "axk2", "gemma-4-31b": "gemma4", "gemma-4-12b": "gemma4",
    "gemma-4-e4b": "gemma4", "k-exaone-2.0": "kexaone2", "laguna-s-2.1": "laguna",
    "muse-glimmer-30b": "muse_glimmer", "qwen3.8-max": "qwen38_max", "solar-open-2": "solar_open2",
}
pdir_name = slug_overrides.get(slug) or family_map.get(spec.family)
gate_src = os.path.join(root, "qualification", "metal", pdir_name, "gate_prompts.json") if pdir_name else ""
spec_src = os.path.join(root, "qualification", "metal", pdir_name, "spec_prompts.json") if pdir_name else ""

if not os.path.isfile(gate_src):
    gate_src = os.path.join(prompt_dir, f"{slug}_gate_prompts.json")
    if not os.path.isfile(gate_src):
        base_toks = [((i * 131 + 17) % 32000) + 10 for i in range(1024)]
        payload = {"prompts": [
            {"name": "prose", "prompt_token_ids": base_toks[:256]},
            {"name": "code", "prompt_token_ids": base_toks[128:640]},
            {"name": "design", "prompt_token_ids": base_toks[:512]},
            {"name": "rules", "prompt_token_ids": base_toks[:768]},
        ]}
        with open(gate_src, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

if not os.path.isfile(spec_src):
    spec_src = os.path.join(prompt_dir, f"{slug}_spec_prompts.json")
    if not os.path.isfile(spec_src):
        base_toks = [((i * 73 + 29) % 32000) + 10 for i in range(512)]
        rep_toks = (base_toks[:64] * 6)[:384]
        payload = {"prompts": [{"name": "rewrite", "prompt_token_ids": rep_toks}, {"name": "prose", "prompt_token_ids": base_toks[:128]}]}
        with open(spec_src, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

print(f"CANON_SLUG={shlex.quote(slug)}")
print(f"EFF_TP={tp}")
print(f"EFF_STREAM={stream}")
print("SUPPORTS_SPEC=1")
print(f"WEIGHT_GIB={wt_gib:.2f}")
print(f"LOCAL_GATE_PROMPTS={shlex.quote(gate_src)}")
print(f"LOCAL_SPEC_PROMPTS={shlex.quote(spec_src)}")
PY
}

list_basket_models() {
	PYTHONPATH="${SPARKPIPE_ROOT}" python3 - <<'PY'
import tools.rais_score as r
weights = r.BASKETS[r.DEFAULT_BASKET_ID]["weights"]
for slug in sorted(weights.keys(), key=lambda s: (r.MODEL_SPECS[s].total_weight_bytes, s)):
    print(slug)
PY
}

sync_and_build_fleet() {
	if [ "${SYNC_FLEET}" != "1" ] || [ "${DRY_RUN}" = "1" ]; then
		return 0
	fi
	local primary="${HOST_ARR[0]}"
	local idx
	for (( idx = 0; idx < FLEET_COUNT; idx++ )); do
		m5u_ssh "${HOST_ARR[$idx]}" "pkill -f 'engram\.pack' 2>/dev/null || true; pkill -f 'tb5_allreduce_bench' 2>/dev/null || true" >/dev/null 2>&1 || true
	done
	printf 'syncing worktree sources to primary M5U node %s:~/%s ...\n' "${primary}" "${REMOTE_SUBDIR}"
	m5u_ssh "${primary}" "mkdir -p \"\$HOME/${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/.prompts\""
	git -C "${SPARKPIPE_ROOT}" ls-files -z --cached --others --exclude-standard \
		| grep -zv '^qualification/' \
		| grep -zv '^build/' \
		| tar -C "${SPARKPIPE_ROOT}" --null -T - -czf - \
		| m5u_ssh "${primary}" "tar -C \"\$HOME/${REMOTE_SUBDIR}\" -xzf -"

	printf 'building Metal 4.0 kernels + metal_stage_run + tb5_allreduce_bench on %s ...\n' "${primary}"
	m5u_ssh "${primary}" "cd \"\$HOME/${REMOTE_SUBDIR}\" && make -j8 build/runtime_libs/sparkpipe_kernels.metallib build/runtime_libs/libsparkpipe_device_metal.dylib build/skl2c && python3 - <<'PY'
import os, re
units = [
    'inference/kernels/metal/norm.metal',
    'inference/kernels/metal/gemv.metal',
    'inference/kernels/metal/gemm.metal',
    'inference/kernels/metal/recurrent.metal',
    'inference/kernels/metal/attention.metal',
    'inference/kernels/metal/elementwise.metal',
    'inference/kernels/metal/hyper.metal',
    'inference/kernels/metal/ngram.metal',
    'inference/kernels/metal/collective.metal',
    'inference/kernels/metal/sample.metal',
    'inference/kernels/metal/indexer.metal',
]
inc_re = re.compile(r'^\s*#\s*include\s+\"([^\"]+)\"\s*$')
def bundle(files, dst):
    if os.path.isfile(dst):
        with open(dst, 'rb') as fh:
            if fh.read(4) == b'MTLB':
                return
    seen, out = set(), []
    def expand(path):
        norm = os.path.normpath(path)
        if norm in seen:
            return
        if norm.endswith(('.h', 'common.metal')):
            seen.add(norm)
        with open(norm, 'r', encoding='utf-8') as fh:
            for line in fh:
                if line.strip() == '#pragma once':
                    continue
                m = inc_re.match(line)
                if m:
                    cand = m.group(1)
                    if not os.path.isfile(cand):
                        cand = os.path.join(os.path.dirname(norm), cand)
                    expand(cand)
                else:
                    out.append(line)
        out.append('\n')
    for f in files:
        expand(f)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'w', encoding='utf-8') as fh:
        fh.write(''.join(out))
bundle(units, 'build/runtime_libs/sparkpipe_kernels.metallib')
bundle(['tests/device_contract_kernels.metal'], 'build/metal/test_device_kernels.metallib')
bundle(['tests/bf16_convert_kernels.metal'], 'build/metal/test_bf16_kernels.metallib')
PY
cd \"\$HOME/${REMOTE_SUBDIR}\" && make -j8 build/runtime_libs/NormSkl2.skl2bin build/runtime_libs/LinearSkl2.skl2bin build/metal_stage_run build/tb5_allreduce_bench build/test_metal_kernels build/test_device_contract_metal build/test_metal_bf16_convert"

	for (( idx = 1; idx < FLEET_COUNT; idx++ )); do
		local peer="${HOST_ARR[$idx]}"
		printf 'distributing built Metal binaries to rank %d (%s) ...\n' "${idx}" "${peer}"
		m5u_ssh "${peer}" "mkdir -p \"\$HOME/${REMOTE_SUBDIR}/build/runtime_libs\" \"\$HOME/${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/.prompts\""
		m5u_ssh "${primary}" "tar -C \"\$HOME/${REMOTE_SUBDIR}\" -czf - build/metal_stage_run build/tb5_allreduce_bench build/runtime_libs" \
			| m5u_ssh "${peer}" "tar -C \"\$HOME/${REMOTE_SUBDIR}\" -xzf -"
	done
}

run_hardware_gates() {
	if [ "${SYNC_FLEET}" != "1" ] || [ "${DRY_RUN}" = "1" ]; then
		return 0
	fi
	local primary="${HOST_ARR[0]}"
	local inv_log="${QUAL_ROOT}/cluster_inventory.txt"
	local kg_log="${QUAL_ROOT}/kernel_gates_m5u1.log"
	local tb5_log="${QUAL_ROOT}/tb5_k7_bench.log"
	: > "${inv_log}"
	local idx
	for (( idx = 0; idx < FLEET_COUNT; idx++ )); do
		m5u_ssh "${HOST_ARR[$idx]}" \
			"printf '=== rank %d: %s (%s) ===\n' '${idx}' \"\$(hostname)\" \"\$(id -un)\"; uname -mr; sw_vers -productVersion 2>/dev/null || true; sysctl -n hw.memsize iogpu.wired_limit_mb 2>/dev/null || true; df -h / | tail -n 1; rdma_ctl status 2>/dev/null || true; find -P \"\$HOME/models\" /Users/*/models /opt/sparkpipe/models -maxdepth 3 \\( -name '*.pack' -o -name '*.sparkpack' -o -name '*.safetensors' \\) 2>/dev/null | head -n 40 || true" \
			>> "${inv_log}" 2>&1 || true
	done
	printf 'running Metal 4.0 kernel + device contract + SKL2 gates on %s ...\n' "${primary}"
	m5u_ssh "${primary}" \
		"cd \"\$HOME/${REMOTE_SUBDIR}\" && ./build/test_metal_bf16_convert && ./build/test_device_contract_metal && SPARK_SKL2_METAL_STATS=1 ./build/test_metal_kernels && ls -lh build/runtime_libs/NormSkl2.skl2bin build/runtime_libs/LinearSkl2.skl2bin" \
		> "${kg_log}" 2>&1 || true
	printf 'running TB5 K7 RDMA collective benchmarks (TP=2, TP=4, TP=7) ...\n'
	: > "${tb5_log}"
	local deg bport=48200
	for deg in 2 4 "${FLEET_COUNT}"; do
		if [ "${deg}" -le "${FLEET_COUNT}" ] && [ "${deg}" -ge 2 ]; then
			local sub_ips=() r
			for (( r = 0; r < deg; r++ )); do
				sub_ips+=("${HOST_ARR[$r]}")
			done
			local csv
			csv="$(IFS=,; printf '%s' "${sub_ips[*]}")"
			printf '=== TB5 collective bench TP=%d ===\n' "${deg}" >> "${tb5_log}"
			local tmp_b="${QUAL_ROOT}/.tb5_${deg}"
			mkdir -p "${tmp_b}"
			local pids=()
			for (( r = 0; r < deg; r++ )); do
				m5u_ssh "${HOST_ARR[$r]}" \
					"\"\$HOME/${REMOTE_SUBDIR}/build/tb5_allreduce_bench\" --tp '${deg}' --rank '${r}' --hosts '${csv}' --port '${bport}' --iters 40 --warmup 8" \
					> "${tmp_b}/r${r}.log" 2>&1 &
				pids+=("$!")
			done
			local bp
			for bp in "${pids[@]}"; do
				wait "${bp}" || true
			done
			cat "${tmp_b}/r0.log" >> "${tb5_log}" 2>/dev/null || true
			rm -rf "${tmp_b}"
			bport=$((bport + 20))
		fi
	done
}

resolve_remote_pack() {
	local host="$1" slug="$2" tp="$3"
	local alt_slug="${slug//./}"
	alt_slug="${alt_slug//-/_}"
	m5u_ssh "${host}" "python3 - '${slug}' '${alt_slug}' '${tp}' '${REMOTE_MODEL_DIRS}' <<'PY'
import glob, os, sys
slug, alt, tp, dirs_raw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
roots = []
cands = [os.path.expanduser('~/models'), os.path.expanduser('~/work')] + dirs_raw.split(':') + glob.glob('/Users/*/models')
if os.path.isdir('/Volumes'):
    for entry in sorted(os.listdir('/Volumes')):
        vp = os.path.join('/Volumes', entry)
        if not os.path.islink(vp) and os.path.isdir(vp) and os.path.realpath(vp) != '/':
            cands.extend([os.path.join(vp, 'models'), vp])
for cand in cands:
    if cand and not os.path.islink(cand) and os.path.isdir(cand):
        rp = os.path.realpath(cand)
        if rp != '/' and rp not in roots:
            roots.append(rp)
files = []
for r in roots:
    base_depth = r.rstrip(os.sep).count(os.sep)
    for cur, dnames, fnames in os.walk(r, followlinks=False):
        dnames[:] = [d for d in sorted(dnames) if not d.startswith('.') and not os.path.islink(os.path.join(cur, d))]
        if cur.rstrip(os.sep).count(os.sep) - base_depth >= 3:
            dnames[:] = []
        for fn in sorted(fnames):
            if (fn.endswith('.pack') or fn.endswith('.sparkpack')) and not fn.endswith('.engram.pack'):
                files.append(os.path.join(cur, fn))
checks = [
    lambda rel: slug in rel and f'tp{tp}' in rel and 'rank00' in rel and rel.endswith('.pack'),
    lambda rel: alt in rel and f'tp{tp}' in rel and 'rank00' in rel and rel.endswith('.pack'),
    lambda rel: (rel.endswith(f'{slug}/rank00.sparkpack') or rel.endswith(f'{alt}/rank00.sparkpack')),
    lambda rel: (slug in rel or alt in rel) and 'rank00' in rel and rel.endswith('.sparkpack'),
]
if tp == '1':
    checks.extend([
        lambda rel: slug in rel and rel.endswith('.pack'),
        lambda rel: alt in rel and rel.endswith('.pack'),
    ])
for chk in checks:
    for fp in files:
        if chk(fp.lower()):
            print(fp)
            raise SystemExit(0)
raise SystemExit(1)
PY"
}

run_single_mode() {
	local slug="$1" mode="$2" eff_tp="$3" eff_stream="$4" start_node="$5" port="$6" pack_path="$7" remote_gate="$8" remote_spec="$9" remote_out="${10}" local_out="${11}"
	local sub_hosts=() r
	for (( r = 0; r < eff_tp; r++ )); do
		sub_hosts+=("${HOST_ARR[$((start_node + r))]}")
	done
	local tp_csv
	tp_csv="$(IFS=,; printf '%s' "${sub_hosts[*]}")"
	local extra_flags="--prefill-rows 2048"
	if [ "${eff_stream}" = "1" ]; then
		extra_flags="${extra_flags} --stream-weights"
	fi
	case "${mode}" in
		bench) extra_flags="${extra_flags} --new-tokens 128 --repeats 3 --bench-long-tokens 8192" ;;
		ladder) extra_flags="${extra_flags} --prompt-tokens 256 --new-tokens 64 --repeats 2 --batches 1,4,8,16,32,64" ;;
		spec) extra_flags="${extra_flags} --new-tokens 128 --repeats 2 --spec-prompts \"\$HOME/${remote_spec}\"" ;;
		greedy) extra_flags="${extra_flags} --new-tokens 128" ;;
	esac
	local rc=0
	if [ "${eff_tp}" = "1" ]; then
		m5u_ssh "${sub_hosts[0]}" \
			"mkdir -p \"\$HOME/${remote_out}\" && SPARK_TB5_MISSING_CHORD=${SPARK_TB5_MISSING_CHORD} SPARK_METAL_STD=${METAL_STD} \"\$HOME/${REMOTE_SUBDIR}/build/metal_stage_run\" --model ${slug} --pack '${pack_path}' --prompts \"\$HOME/${remote_gate}\" --mode ${mode} --out \"\$HOME/${remote_out}\" ${extra_flags}" \
			> "${local_out}/${mode}_rank00.log" 2>&1 || rc=$?
	else
		local pids=()
		for (( r = 0; r < eff_tp; r++ )); do
			local r_pack="${pack_path/rank00/rank0${r}}"
			m5u_ssh "${sub_hosts[$r]}" \
				"mkdir -p \"\$HOME/${remote_out}\" && SPARK_TB5_MISSING_CHORD=${SPARK_TB5_MISSING_CHORD} SPARK_METAL_STD=${METAL_STD} \"\$HOME/${REMOTE_SUBDIR}/build/metal_stage_run\" --model ${slug} --pack '${r_pack}' --prompts \"\$HOME/${remote_gate}\" --mode ${mode} --out \"\$HOME/${remote_out}\" ${extra_flags} --tp ${eff_tp} --rank ${r} --tp-hosts ${tp_csv} --tp-port ${port}" \
				> "${local_out}/${mode}_rank0${r}.log" 2>&1 &
			pids+=("$!")
		done
		local pid
		for pid in "${pids[@]}"; do
			if ! wait "${pid}"; then
				rc=1
			fi
		done
	fi
	cat "${local_out}/${mode}_rank00.log" >> "${local_out}/rank00.log" 2>/dev/null || true
	return "${rc}"
}

validate_one_model() {
	local raw_slug="$1" start_node="${2:-0}" port="${3:-${TB5_PORT}}"
	local plan CANON_SLUG="" EFF_TP=1 EFF_STREAM=0 SUPPORTS_SPEC=1 WEIGHT_GIB="0" LOCAL_GATE_PROMPTS="" LOCAL_SPEC_PROMPTS=""
	plan="$(plan_model_execution "${raw_slug}" "${TP_DEGREE}")"
	eval "${plan}"
	local out_dir="${QUAL_ROOT}/${CANON_SLUG}" status_file="${QUAL_ROOT}/${CANON_SLUG}/status.json"
	mkdir -p "${out_dir}"
	local sub_hosts=() r
	for (( r = 0; r < EFF_TP; r++ )); do
		sub_hosts+=("${HOST_ARR[$((start_node + r))]}")
	done
	local tp_csv
	tp_csv="$(IFS=,; printf '%s' "${sub_hosts[*]}")"
	if [ "${DRY_RUN}" = "1" ]; then
		printf 'DRY_RUN slug=%s weight_gib=%s commit=%s tp=%s stream=%s spec=%s mode=%s hosts=%s prompts=%s out=%s\n' \
			"${CANON_SLUG}" "${WEIGHT_GIB}" "${COMMIT_SHA}" "${EFF_TP}" "${EFF_STREAM}" "${SUPPORTS_SPEC}" "${RUN_MODE}" "${tp_csv}" "${LOCAL_GATE_PROMPTS}" "${out_dir}"
		return 0
	fi
	local started_at pack_path=""
	started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	if ! pack_path="$(resolve_remote_pack "${sub_hosts[0]}" "${CANON_SLUG}" "${EFF_TP}" 2>/dev/null)"; then
		local finished_at
		finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
		printf '{"slug":"%s","commit":"%s","tp":%d,"mode":"%s","exit_code":2,"reason":"pack_missing","started_at":"%s","finished_at":"%s"}\n' \
			"${CANON_SLUG}" "${COMMIT_SHA}" "${EFF_TP}" "${RUN_MODE}" "${started_at}" "${finished_at}" > "${status_file}"
		return 0
	fi
	local remote_out="${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/${CANON_SLUG}"
	local remote_gate="${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/.prompts/${CANON_SLUG}_gate.json"
	local remote_spec="${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/.prompts/${CANON_SLUG}_spec.json"
	for (( r = 0; r < EFF_TP; r++ )); do
		cat "${LOCAL_GATE_PROMPTS}" | m5u_ssh "${sub_hosts[$r]}" "mkdir -p \"\$HOME/${REMOTE_SUBDIR}/qualification/metal/rais_7xm5u/.prompts\" && cat > \"\$HOME/${remote_gate}\""
		cat "${LOCAL_SPEC_PROMPTS}" | m5u_ssh "${sub_hosts[$r]}" "cat > \"\$HOME/${remote_spec}\""
	done
	: > "${out_dir}/rank00.log"
	local rc=0 modes=()
	if [ "${RUN_MODE}" = "full" ]; then
		modes=(bench ladder)
		if [ "${SUPPORTS_SPEC}" = "1" ]; then modes+=(spec); else modes+=(greedy); fi
	else
		modes=("${RUN_MODE}")
	fi
	local m
	for m in "${modes[@]}"; do
		if ! run_single_mode "${CANON_SLUG}" "${m}" "${EFF_TP}" "${EFF_STREAM}" "${start_node}" "${port}" "${pack_path}" "${remote_gate}" "${remote_spec}" "${remote_out}" "${out_dir}"; then
			rc=1
			break
		fi
	done
	m5u_ssh "${sub_hosts[0]}" "tar -C \"\$HOME/${remote_out}\" -czf - ." | tar -C "${out_dir}" -xzf - 2>/dev/null || true
	local finished_at
	finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	printf '{"slug":"%s","commit":"%s","tp":%d,"stream_weights":%d,"pack":"%s","mode":"%s","exit_code":%d,"reason":"%s","started_at":"%s","finished_at":"%s"}\n' \
		"${CANON_SLUG}" "${COMMIT_SHA}" "${EFF_TP}" "${EFF_STREAM}" "${pack_path}" "${RUN_MODE}" "${rc}" "$( [ "${rc}" -eq 0 ] && printf ok || printf runtime_error )" "${started_at}" "${finished_at}" > "${status_file}"
	if [ "${rc}" -eq 0 ]; then
		python3 "${SPARKPIPE_ROOT}/tools/devcycle/metal_to_rais_jsonl.py" model "${out_dir}" --slug "${CANON_SLUG}" --hardware 7x-m5-ultra --commit "${COMMIT_SHA}" >/dev/null 2>&1 || true
		python3 "${SPARKPIPE_ROOT}/tools/devcycle/metal_to_rais_jsonl.py" fleet "${QUAL_ROOT}" --hardware 7x-m5-ultra --commit "${COMMIT_SHA}" >/dev/null 2>&1 || true
	fi
}

run_parallel_packed_all() {
	local tp4_models=() tp2_models=() tp1_models=() slug
	while IFS= read -r slug; do
		[ -n "${slug}" ] || continue
		local plan CANON_SLUG="" EFF_TP=1 EFF_STREAM=0 SUPPORTS_SPEC=1 WEIGHT_GIB="0" LOCAL_GATE_PROMPTS="" LOCAL_SPEC_PROMPTS=""
		plan="$(plan_model_execution "${slug}" "auto")"
		eval "${plan}"
		if [ "${EFF_TP}" -eq 4 ]; then tp4_models+=("${CANON_SLUG}"); elif [ "${EFF_TP}" -eq 2 ]; then tp2_models+=("${CANON_SLUG}"); else tp1_models+=("${CANON_SLUG}"); fi
	done < <(list_basket_models)
	( for s in ${tp4_models[@]+"${tp4_models[@]}"}; do validate_one_model "${s}" 0 47100; done ) &
	local pid4=$!
	( for s in ${tp2_models[@]+"${tp2_models[@]}"}; do validate_one_model "${s}" 4 47200; done ) &
	local pid2=$!
	( for s in ${tp1_models[@]+"${tp1_models[@]}"}; do validate_one_model "${s}" 6 47300; done ) &
	local pid1=$!
	wait "${pid4}" "${pid2}" "${pid1}" || true
}

setup_ssh_route
sync_and_build_fleet
run_hardware_gates

if [ "${BUILD_ONLY}" = "1" ]; then
	exit 0
fi

if [ -n "${MODEL_FILTER}" ]; then
	validate_one_model "${MODEL_FILTER}" 0 "${TB5_PORT}"
elif [ "${RUN_ALL}" = "1" ]; then
	if [ "${PARALLEL_PACK}" = "1" ] && [ "${FLEET_COUNT}" -ge 7 ] && [ "${DRY_RUN}" != "1" ]; then
		run_parallel_packed_all
	else
		while IFS= read -r slug; do
			[ -n "${slug}" ] || continue
			validate_one_model "${slug}" 0 "${TB5_PORT}"
		done < <(list_basket_models)
	fi
else
	printf 'usage: %s (--model <slug> | --all | --build-only) [--tp auto|1|2|4] [--mode full|bench|ladder|spec|greedy|teacher] [--parallel-pack] [--dry-run]\n' "$0" >&2
	exit 2
fi

if [ "${DRY_RUN}" != "1" ]; then
	python3 "${SPARKPIPE_ROOT}/tools/devcycle/metal_to_rais_jsonl.py" fleet "${QUAL_ROOT}" --hardware 7x-m5-ultra --commit "${COMMIT_SHA}" || true
fi
