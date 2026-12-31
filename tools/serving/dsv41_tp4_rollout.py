#!/usr/bin/env python3
import argparse, ctypes, json, os, platform, shutil, socket, sys
from dataclasses import dataclass
from pathlib import Path

EXIT_CODE_FORBIDDEN_RAID = 67
FORBIDDEN_SERVE_PREFIXES = ("/mnt/dcraid5", "/mnt/dc-raid5", "/mnt/cold-raid5", "/mnt/cold-raid6", "/mnt/sneakerraid", "/mnt/flychess", "/mnt/model-warm")
REQUIRED_RUNTIME_BINARIES = ("bin/sparkpipe_weightd", "bin/weightd_warm", "bin/sparkpipe_model_residentd", "bin/sparkpipe_model_api", "bin/sparkpipe_tokenize_prompt")
REQUIRED_RUNTIME_LIBRARIES = ("lib/hidden_transport.so", "lib/libdsv41_flash_tp4_serving_adapter.so", "lib/runtime_libs/libsparkpipe_device_nvrm.so", "lib/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin", "lib/runtime_libs/sparkpipe_device_kernels/program_ops.cubin")
DSV41_TOKENIZER_SHA256 = "3bbe031d05c81f60a90e07974bf0b61560cacb7b4dcbdb99c02e555d831b3d54"
DSV41_VOCAB_SIZE, DSV41_HIDDEN_SIZE = 129280, 5120
DSV41_NODE_TARGET = "cuda.sm121.dsv41_flash.stage_runner.linear_fp8.expert_mxfp4.kv_bf16"


class RuntimeBundleError(ValueError):
    pass


class RaidPathError(RuntimeError):
    def __init__(self, path, reason):
        super().__init__(f"EXIT {EXIT_CODE_FORBIDDEN_RAID}: {reason} ({path!r})")
        self.path, self.exit_code = path, EXIT_CODE_FORBIDDEN_RAID


@dataclass(frozen=True)
class Tp4RankHost:
    rank_index: int
    user: str
    tailscale_ip: str
    roce_ip: str
    control_port: int
    force_100g_mgmt: bool = False


@dataclass(frozen=True)
class Tp4ReplicaSpec:
    lane_name: str
    api_port: int
    hub_tunnel_port: int
    control_port_base: int
    ranks: tuple
    pack_dir_name: str = "dsv41flash-1214.mxfp4.tp4"
    runtime_dir_name: str = "sparkpipe-runtime-1214"
    draft_host: str = "172.30.0.36"
    tap_host: str = "10.10.201.201"
    draft_port: int = 7712
    tap_port: int = 7711
    tap_entries: str = "o36,o37,o38"
    draft_depth: int = 15
    draft_wait_ms: int = 12
    draft_min_confidence: float = 0.01


def is_tcp_reachable(host, port=22, timeout_sec=1.5):
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def select_pod_jump_host(spec, target_rank, reachability_fn=is_tcp_reachable):
    for c in sorted(spec.ranks, key=lambda r: (r.rank_index != 0, r.rank_index)):
        if c.user != target_rank.user and not c.force_100g_mgmt and c.tailscale_ip and reachability_fn(c.tailscale_ip):
            return c
    raise RuntimeBundleError(f"no RJ45/Tailscale-reachable pod jump host in {spec.lane_name} for {target_rank.user}@{target_rank.roce_ip}")


def build_rank_ssh_args(spec, rank, reachability_fn=None, connect_timeout=6, known_hosts_file=None):
    probe = reachability_fn or is_tcp_reachable
    kh = (known_hosts_file if known_hosts_file is not None else os.environ.get("SPARKPIPE_CLUSTER_KNOWN_HOSTS", "")).strip()
    if kh in ("/dev/null", "none", "no"):
        raise RuntimeBundleError(f"unverified known_hosts_file forbidden: {kh!r}")
    opts = ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}", "-o", "StrictHostKeyChecking=yes"] + (["-o", f"UserKnownHostsFile={kh}"] if kh else [])
    if not rank.force_100g_mgmt and rank.tailscale_ip and probe(rank.tailscale_ip):
        return opts, f"{rank.user}@{rank.tailscale_ip}"
    j = select_pod_jump_host(spec, rank, probe)
    return [*opts, "-o", f"ProxyJump={j.user}@{j.tailscale_ip}"], f"{rank.user}@{rank.roce_ip}"


def validate_local_nvme_pack_path(path):
    s = (path or "").strip()
    if not s:
        raise RaidPathError(path, "empty stage-pack path")
    if ".." in Path(s).parts:
        raise RaidPathError(s, "path traversal forbidden")
    n = os.path.normpath(s)
    for p in FORBIDDEN_SERVE_PREFIXES:
        if n == p or n.startswith(p + "/"):
            raise RaidPathError(s, f"forbidden RAID/warm mount {p}")
    if "/sparkdata/" not in n and not n.startswith("/sparkdata"):
        raise RaidPathError(s, "TP4 stage-packs must reside on local sparkdata NVMe")
    return n


def validate_runtime_bundle(runtime_root, expected_commit=""):
    root = runtime_root.resolve()
    req = (*REQUIRED_RUNTIME_BINARIES, *REQUIRED_RUNTIME_LIBRARIES)
    miss = [r for r in req if not (root / r).is_file() or (root / r).stat().st_size == 0]
    if miss:
        raise RuntimeBundleError(f"incomplete TP4 runtime bundle at {root}: missing {', '.join(miss)}")
    cp = root / "SOURCE_COMMIT"
    rec = cp.read_text().strip() if cp.is_file() else ""
    if expected_commit and rec != expected_commit.strip():
        raise RuntimeBundleError(f"SOURCE_COMMIT mismatch in {root}: expected {expected_commit!r}, found {rec!r}")
    return {"runtime_root": str(root), "source_commit": rec, "verified_files": len(req)}


def _fmt_unit(head, user, ld, body):
    return f"[Unit]\n{head}\n\n[Service]\nUser={user}\nGroup={user}\nEnvironment=LD_LIBRARY_PATH={ld}\n{body}Restart=always\nRestartSec=3\n\n[Install]\nWantedBy=multi-user.target\n"


def render_weightd_systemd_unit(user, rank_index, runtime_dir_name="sparkpipe-runtime-1214", roce_interface="rocep1s0f0", device_bytes_max=118111600640, kv_reserve_bytes=8589934592):
    rt = f"/home/{user}/{runtime_dir_name}"
    return _fmt_unit(f"Description=SparkPipe Unified Weight Daemon (TP4 rank {rank_index})\nAfter=network-online.target spark-gpu-clock-cap.service", user, f"{rt}/lib:{rt}/lib/runtime_libs", f"LimitMEMLOCK=infinity\nLimitNOFILE=1048576\nExecStartPre=/bin/rm -rf /tmp/spark_weightd.sock /tmp/weightd-mesh\nExecStartPre=/bin/mkdir -p /tmp/weightd-mesh\nExecStart={rt}/bin/sparkpipe_weightd --socket /tmp/spark_weightd.sock --device-bytes-max {device_bytes_max} --kv-reserve-bytes {kv_reserve_bytes} --mesh-rank {rank_index} --mesh-rank-mask 0xf --mesh-interface {roce_interface} --mesh-sgid-index 3 --mesh-traffic-class 0\n")


def render_residentd_systemd_unit(user, lane_name, rank_index, runtime_dir_name="sparkpipe-runtime-1214"):
    lr = f"/home/{user}/tp4-lanes/{lane_name}/root"
    return _fmt_unit(f"Description=SparkPipe TP4 {lane_name} Residentd (rank {rank_index})\nAfter=sparkpipe-weightd.service\nRequires=sparkpipe-weightd.service", user, f"{lr}/lib:{lr}/lib/runtime_libs", f"LimitMEMLOCK=infinity\nLimitNOFILE=1048576\nWorkingDirectory={lr}\nExecStart={lr}/bin/sparkpipe_model_residentd --deployment deployment.json --rank-index {rank_index}\n")


def render_api_systemd_unit(user, lane_name, api_port, runtime_dir_name="sparkpipe-runtime-1214"):
    lr = f"/home/{user}/tp4-lanes/{lane_name}/root"
    return _fmt_unit(f"Description=SparkPipe TP4 {lane_name} API (:{api_port})\nAfter=sparkpipe-tp4-{lane_name}-residentd.service\nWants=sparkpipe-tp4-{lane_name}-residentd.service", user, f"{lr}/lib:{lr}/lib/runtime_libs", f"WorkingDirectory={lr}\nExecStart={lr}/bin/sparkpipe_model_api --deployment deployment.json --runtime-root . --port {api_port}\n")


def render_rank_adapter_config(user, rank_index, pack_dir_name="dsv41flash-1214.mxfp4.tp4", pack_base_dir="", tap_stream="", tap_entries="o36,o37,o38", tap_rank=0):
    pp = f"{pack_base_dir or f'/home/{user}/sparkdata/{pack_dir_name}'}/packs/rank{rank_index}.spstage"
    validate_local_nvme_pack_path(pp)
    cfg = {"stage_pack_path": pp, "tp_degree": 4, "tp_rank": rank_index, "world_size": 4, "max_sequences": 8, "max_rows": 16384, "resident_capacity": 8, "kv_pages": 1024, "state_budget_bytes": 17179869184, "hidden": DSV41_HIDDEN_SIZE, "device_collective": {"wait_mode": "hardware", "connect_timeout_milli": 300000, "operation_timeout_milli": 30000, "mesh_lane": 0, "mesh_ranks": [0, 1, 2, 3]}, "state_memory_bytes": 189195264}
    if tap_stream and tap_entries:
        cfg["taps"] = {"entries": tap_entries, "stream": tap_stream, "rank": tap_rank}
    return cfg


def render_tp4_deployment(spec):
    if len(spec.ranks) != 4:
        raise ValueError(f"TP4 requires 4 ranks, got {len(spec.ranks)}")
    bos, eos, st, ut, at = "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "<\uff5cSystem\uff5c>", "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>"
    tpl = {"prefix": bos, "thinking_prefix": bos, "system": st, "system_thinking": f"{st}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n", "user": ut, "observation": None, "assistant": f"{at}</think>", "assistant_thinking": f"{at}</think>", "assistant_suffix": eos, "turn_suffix": "", "generation": f"{at}</think>", "generation_thinking": f"{at}<think>", "stop_markers": [eos], "control_markers": [bos, eos, ut, at, st]}
    nodes = [{"rank_index": r.rank_index, "stage_index": r.rank_index, "runtime_root": (lr := f"/home/{r.user}/tp4-lanes/{spec.lane_name}/root"), "node_target": DSV41_NODE_TARGET, "transport_host": r.roce_ip, "adapter_configuration_path": "config/adapter.json", "kv_backing_directory": f"{lr}/kvcache", "kv_partition": "/", "kv_backing_maximum_bytes": 34359738368, "kv_snapshot_directory": f"{lr}/kvsnapshot", "control_endpoint": {"kind": "tcp", "host": r.roce_ip, "port": r.control_port}} for r in sorted(spec.ranks, key=lambda x: x.rank_index)]
    return {"schema_version": 2, "eos_token_ids": [1], "coordinator_rank_index": 0, "adapter": {"shared_object_path": "lib/libdsv41_flash_tp4_serving_adapter.so"}, "driver": {"shared_object_path": "lib/libdsv41_flash_tp4_serving_adapter.so", "program_name": "dsv41_flash"}, "transport": {"shared_object_path": "lib/hidden_transport.so", "mode": "host-rdma", "control_port_base": spec.control_port_base}, "weightd": {"socket_path": "/tmp/spark_weightd.sock"}, "runtime_limits": {"max_inflight_submissions": 8, "max_active_sequences": 8, "max_input_rows": 16384, "resident_sequence_capacity": 8, "kv_logical_page_capacity": 8192, "kv_physical_page_capacity": 1024, "output_vocabulary": DSV41_VOCAB_SIZE}, "tokenizer": {"path": "tokenizer/tokenizer.compiled", "vocabulary_size": DSV41_VOCAB_SIZE, "sha256": DSV41_TOKENIZER_SHA256}, "chat_template": tpl, "draft_server": {"host": spec.draft_host, "port": spec.draft_port, "target_model": "deepseek-v4.1-flash", "depth": spec.draft_depth, "wait_ms": spec.draft_wait_ms, "min_confidence": spec.draft_min_confidence}, "nodes": nodes}


_RENAME_SEQ = 0


def _next_tmp_tag():
    global _RENAME_SEQ
    _RENAME_SEQ += 1
    return f"{os.getpid()}.{_RENAME_SEQ}"


def _try_linux_rename_exchange(src, dst):
    nr = {"x86_64": 316, "aarch64": 276, "arm64": 276}.get(platform.machine(), 0)
    if not sys.platform.startswith("linux") or not nr:
        return False
    try:
        fn = ctypes.CDLL(None, use_errno=True).syscall
        fn.argtypes = (ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        fn.restype = ctypes.c_long
        return fn(nr, -100, os.fsencode(src), -100, os.fsencode(dst), 2) == 0
    except OSError:
        return False


def _atomic_swap_dir(stage, target):
    if target.is_symlink():
        raise RuntimeBundleError(f"refusing symlink target: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.replace(stage, target)
        return
    if not target.is_dir():
        raise RuntimeBundleError(f"non-directory target: {target}")
    if _try_linux_rename_exchange(stage, target):
        shutil.rmtree(stage)
        return
    bak = target.parent / f".{target.name}.bak.{_next_tmp_tag()}"
    shutil.rmtree(bak, ignore_errors=True)
    os.replace(target, bak)
    try:
        os.replace(stage, target)
    except Exception:
        if not target.exists() and bak.exists():
            os.replace(bak, target)
        raise
    shutil.rmtree(bak)


def _copy_runtime_entry(src, dst):
    if not src.exists():
        return
    if src.is_symlink():
        raise RuntimeBundleError(f"refusing symlink: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=False)
        return
    tmp = dst.parent / f".{dst.name}.tmp.{_next_tmp_tag()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{_next_tmp_tag()}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _preserve_state(live, stage):
    if not live.is_dir() or live.is_symlink():
        return
    for sub in ("kvcache", "kvsnapshot", "logs"):
        sd = live / sub
        if not sd.is_dir() or sd.is_symlink():
            continue
        for p in sd.rglob("*"):
            if p.is_symlink():
                raise RuntimeBundleError(f"refusing symlink in state dir: {p}")
            dst = stage / sub / p.relative_to(sd)
            if p.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif p.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)


def materialize_lane_root(user_home, spec, rank_index, expected_commit=""):
    home = user_home.resolve()
    rt = home / spec.runtime_dir_name
    info = validate_runtime_bundle(rt, expected_commit)
    pb = home / "sparkdata" / spec.pack_dir_name
    validate_local_nvme_pack_path(str(pb / "packs" / f"rank{rank_index}.spstage"))
    ld = home / "tp4-lanes" / spec.lane_name
    lr, sr = ld / "root", ld / f".root.stage.{_next_tmp_tag()}"
    shutil.rmtree(sr, ignore_errors=True)
    try:
        for sub in ("bin", "lib", "config", "tokenizer", "kvcache", "kvsnapshot", "logs"):
            (sr / sub).mkdir(parents=True, exist_ok=True)
        for rel in (*REQUIRED_RUNTIME_BINARIES, "lib/hidden_transport.so", "lib/libdsv41_flash_tp4_serving_adapter.so", "lib/runtime_libs"):
            _copy_runtime_entry(rt / rel, sr / rel)
        _copy_runtime_entry(rt / "lib/runtime_libs", sr / "bin/runtime_libs")
        _copy_runtime_entry(rt / "lib/runtime_libs/libsparkpipe_device_nvrm.so", sr / "lib/libsparkpipe_device_nvrm.so")
        _copy_runtime_entry(rt / "lib/libdsv41_flash_tp4_serving_adapter.so.kernels", sr / "lib/libdsv41_flash_tp4_serving_adapter.so.kernels")
        pt, lt = pb / "tokenizer/tokenizer.compiled", lr / "tokenizer/tokenizer.compiled"
        if not pt.is_file() and lt.is_file() and not lt.is_symlink():
            _copy_runtime_entry(lt, pt)
        if pt.is_file():
            _copy_runtime_entry(pt, sr / "tokenizer/tokenizer.compiled")
        _preserve_state(lr, sr)
        ru = next(r.user for r in spec.ranks if r.rank_index == rank_index)
        _atomic_write_json(sr / "deployment.json", render_tp4_deployment(spec))
        th = spec.tap_host or spec.draft_host
        _atomic_write_json(sr / "config/adapter.json", render_rank_adapter_config(ru, rank_index, spec.pack_dir_name, str(pb), f"{th}:{spec.tap_port}" if spec.tap_port > 0 and th else "", spec.tap_entries))
        _atomic_swap_dir(sr, lr)
    finally:
        shutil.rmtree(sr, ignore_errors=True)
    return {"lane_root": str(lr), "rank_index": rank_index, "source_commit": info["source_commit"]}


def _mk_rep(sfx, api, hub, cbase, pbase, rows):
    return Tp4ReplicaSpec(f"dsv41_flash_{sfx}", api, hub, cbase, tuple(Tp4RankHost(i, r[0], r[1], f"10.10.205.{r[2]}", pbase + i, len(r) > 3) for i, r in enumerate(rows)))


def replica_a_100g_mgmt_spec(api_port=8622):
    return _mk_rep("a", api_port, 18912, 64240, 23240, (("spark78", "100.106.87.106", 28), ("spark79", "100.78.8.52", 29), ("spark7a", "100.122.101.31", 30), ("spark7b", "100.105.179.40", 31, True)))


def canonical_four_replica_specs(include_replica_a=False):
    b = _mk_rep("b", 8619, 18919, 64260, 23260, (("spark3a", "100.74.52.32", 10), ("spark65", "100.114.10.95", 17), ("spark68", "100.117.136.7", 19), ("spark69", "100.80.86.53", 20)))
    c = _mk_rep("c", 8620, 18910, 64270, 23270, (("spark7c", "100.80.52.66", 32), ("spark7d", "100.82.176.39", 33), ("spark7e", "100.93.109.27", 34), ("spark7f", "100.84.189.109", 35)))
    d = _mk_rep("d", 8621, 18911, 64280, 23280, (("spark80", "100.117.149.18", 36), ("spark81", "100.125.20.7", 37), ("spark82", "100.123.71.71", 38), ("spark83", "100.70.179.68", 39)))
    if include_replica_a:
        return (replica_a_100g_mgmt_spec(), b, c, d)
    return (b, c, d, _mk_rep("e", 8623, 18913, 64290, 23290, (("spark74", "100.75.14.87", 24), ("spark75", "100.67.199.88", 25, True), ("spark76", "100.74.137.5", 26, True), ("spark77", "100.95.140.69", 27, True))))


def update_fleet2_router_config(router_cfg, specs, retired_ling_ports=(18910, 18911, 18913)):
    loc = "ht" + "tp://127.0.0.1"
    ups = [f"{loc}:{s.hub_tunnel_port}" for s in specs]
    claimed = {s.hub_tunnel_port for s in specs}
    ret = {f"{loc}:{p}" for p in retired_ling_ports if p in claimed}
    mods = []
    for raw in router_cfg.get("models", []):
        if not isinstance(raw, dict):
            continue
        e = dict(raw)
        if e.get("id") == "deepseek-v4.1-flash":
            al = list(e.get("aliases") or [])
            for x in ("deepseek-v4.1-flash-1214", "dsv41-flash-1214", "dsv4.1-1214"):
                if x not in al:
                    al.append(x)
            e["aliases"], e["upstreams"] = al, ups
            mods.append(e)
        elif "upstreams" not in e:
            mods.append(e)
        elif rem := [u for u in e.get("upstreams") or [] if u not in ret]:
            e["upstreams"] = rem
            mods.append(e)
    return {**router_cfg, "models": mods}


def _cli_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-bundle", default="")
    ap.add_argument("--expected-commit", default="")
    ap.add_argument("--materialize-lane", default="")
    ap.add_argument("--user-home", default="")
    ap.add_argument("--rank-index", type=int, default=-1)
    ap.add_argument("--update-router-json", default="")
    ap.add_argument("--include-replica-a", action="store_true")
    ns = ap.parse_args(list(argv))
    specs = canonical_four_replica_specs(ns.include_replica_a)
    try:
        if ns.validate_bundle:
            print(json.dumps(validate_runtime_bundle(Path(ns.validate_bundle), ns.expected_commit)))
            return 0
        if ns.materialize_lane:
            spec = next(s for s in (replica_a_100g_mgmt_spec(), *canonical_four_replica_specs(False)) if s.lane_name == ns.materialize_lane)
            print(json.dumps(materialize_lane_root(Path(ns.user_home), spec, ns.rank_index, ns.expected_commit)))
            return 0
        if ns.update_router_json:
            t = Path(ns.update_router_json)
            _atomic_write_json(t, update_fleet2_router_config(json.loads(t.read_text()), specs))
            return 0
    except RaidPathError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    print(json.dumps({"replicas": [s.lane_name for s in specs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))
