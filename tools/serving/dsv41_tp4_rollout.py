#!/usr/bin/env python3
"""Generation-matched runtime bundle, 100G ProxyJump management, and TP4 rollout for DSV4.1-Flash.

Prevents split-ABI pairings between `sparkpipe_model_residentd` and `sparkpipe_weightd`,
routes management SSH/rollout/probes over the `100 Gbps` fabric (`10.10.205.x` via pod-head
`ProxyJump`) whenever a node's RJ45 management link is down (e.g. `spark7b` at `10.10.205.31`
via `spark78@100.106.87.106`), and materializes 4-rank TP4 replicas behind `rtx5090:8633`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import socket
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

EXIT_CODE_FORBIDDEN_RAID: int = 67
FORBIDDEN_SERVE_PREFIXES: Tuple[str, ...] = (
    "/mnt/dcraid5",
    "/mnt/dc-raid5",
    "/mnt/cold-raid5",
    "/mnt/cold-raid6",
    "/mnt/sneakerraid",
    "/mnt/flychess",
    "/mnt/model-warm",
)

REQUIRED_RUNTIME_BINARIES: Tuple[str, ...] = (
    "bin/sparkpipe_weightd",
    "bin/weightd_warm",
    "bin/sparkpipe_model_residentd",
    "bin/sparkpipe_model_api",
    "bin/sparkpipe_tokenize_prompt",
)

REQUIRED_RUNTIME_LIBRARIES: Tuple[str, ...] = (
    "lib/hidden_transport.so",
    "lib/libdsv41_flash_tp4_serving_adapter.so",
    "lib/runtime_libs/libsparkpipe_device_nvrm.so",
    "lib/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin",
    "lib/runtime_libs/sparkpipe_device_kernels/program_ops.cubin",
)

DSV41_TOKENIZER_SHA256 = (
    "3bbe031d05c81f60a90e07974bf0b61560cacb7b4dcbdb99c02e555d831b3d54"
)
DSV41_VOCAB_SIZE = 129280
DSV41_HIDDEN_SIZE = 5120
DSV41_NODE_TARGET = (
    "cuda.sm121.dsv41_flash.stage_runner.linear_fp8.expert_mxfp4.kv_bf16"
)


class RuntimeBundleError(ValueError):
    """Raised when a TP4 runtime directory is incomplete or generation-mismatched."""


class RaidPathError(RuntimeError):
    """Raised with exit_code=67 if any TP4 serving path points to RAID/warm storage."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"EXIT {EXIT_CODE_FORBIDDEN_RAID}: {reason} ({path!r})")
        self.path = path
        self.exit_code = EXIT_CODE_FORBIDDEN_RAID


@dataclass(frozen=True)
class Tp4RankHost:
    """Physical Spark rank participating in a 4-rank DeepSeek-V4.1-Flash TP4 replica."""

    rank_index: int
    user: str
    tailscale_ip: str
    roce_ip: str
    control_port: int
    force_100g_mgmt: bool = False


@dataclass(frozen=True)
class Tp4ReplicaSpec:
    """Complete specification for a 4-Spark TP4 DeepSeek-V4.1-Flash-1214 replica."""

    lane_name: str
    api_port: int
    hub_tunnel_port: int
    control_port_base: int
    ranks: Tuple[Tp4RankHost, ...]
    pack_dir_name: str = "dsv41flash-1214.mxfp4.tp4"
    runtime_dir_name: str = "sparkpipe-runtime-1214"
    draft_host: str = "172.30.3.235"
    draft_port: int = 7712
    tap_port: int = 7711
    draft_depth: int = 15
    draft_wait_ms: int = 12
    draft_min_confidence: float = 0.01


def is_tcp_reachable(host: str, port: int = 22, timeout_sec: float = 1.5) -> bool:
    """Return True if host:port accepts a TCP handshake within timeout_sec."""
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def select_pod_jump_host(
    spec: Tp4ReplicaSpec,
    target_rank: Tp4RankHost,
    reachability_fn: Callable[[str], bool] = is_tcp_reachable,
) -> Tp4RankHost:
    """Pick a healthy RJ45/Tailscale-reachable pod peer to ProxyJump onto 100G 10.10.x.y."""
    ordered = sorted(spec.ranks, key=lambda r: (0 if r.rank_index == 0 else 1, r.rank_index))
    for candidate in ordered:
        if candidate.user == target_rank.user or candidate.force_100g_mgmt:
            continue
        if candidate.tailscale_ip and reachability_fn(candidate.tailscale_ip):
            return candidate
    raise RuntimeBundleError(
        f"no RJ45/Tailscale-reachable pod jump host available in {spec.lane_name} "
        f"to reach {target_rank.user}@{target_rank.roce_ip}"
    )


def build_rank_ssh_args(
    spec: Tp4ReplicaSpec,
    rank: Tp4RankHost,
    reachability_fn: Optional[Callable[[str], bool]] = None,
    connect_timeout: int = 6,
) -> Tuple[List[str], str]:
    """Build OpenSSH args, automatically routing via 100G fabric IP + pod-head ProxyJump if RJ45 is down."""
    probe = reachability_fn or is_tcp_reachable
    base_opts = [
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "StrictHostKeyChecking=no",
    ]
    use_direct = (
        not rank.force_100g_mgmt
        and bool(rank.tailscale_ip)
        and probe(rank.tailscale_ip)
    )
    if use_direct:
        return base_opts, f"{rank.user}@{rank.tailscale_ip}"

    jump = select_pod_jump_host(spec, rank, reachability_fn=probe)
    proxy_opts = [
        *base_opts,
        "-o",
        f"ProxyJump={jump.user}@{jump.tailscale_ip}",
    ]
    return proxy_opts, f"{rank.user}@{rank.roce_ip}"


def validate_local_nvme_pack_path(path: str) -> str:
    """Fail closed with exit code 67 if a stage-pack path touches RAID or warm mounts."""
    cleaned = (path or "").strip()
    if not cleaned:
        raise RaidPathError(path, "empty stage-pack path")
    if ".." in Path(cleaned).parts:
        raise RaidPathError(cleaned, "path traversal forbidden in stage-pack path")
    normalized = os.path.normpath(cleaned)
    for prefix in FORBIDDEN_SERVE_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + "/"):
            raise RaidPathError(
                cleaned, f"forbidden RAID/warm mount {prefix} in TP4 serving path"
            )
    if "/sparkdata/" not in normalized and not normalized.startswith("/sparkdata"):
        raise RaidPathError(cleaned, "TP4 stage-packs must reside on local sparkdata NVMe")
    return normalized


def validate_runtime_bundle(
    runtime_root: Path, expected_commit: str = ""
) -> Dict[str, Any]:
    """Verify runtime-1214 carries a matched weightd, residentd, api, and adapter set."""
    root = runtime_root.resolve()
    missing: List[str] = []
    for rel in (*REQUIRED_RUNTIME_BINARIES, *REQUIRED_RUNTIME_LIBRARIES):
        candidate = root / rel
        if not candidate.is_file() or candidate.stat().st_size == 0:
            missing.append(rel)
    if missing:
        raise RuntimeBundleError(
            f"incomplete TP4 runtime bundle at {root}: missing {', '.join(missing)}"
        )
    commit_path = root / "SOURCE_COMMIT"
    recorded_commit = (
        commit_path.read_text(encoding="utf-8").strip()
        if commit_path.is_file()
        else ""
    )
    if expected_commit and recorded_commit != expected_commit.strip():
        raise RuntimeBundleError(
            f"SOURCE_COMMIT mismatch in {root}: expected {expected_commit!r}, "
            f"found {recorded_commit!r}"
        )
    return {
        "runtime_root": str(root),
        "source_commit": recorded_commit,
        "verified_files": len(REQUIRED_RUNTIME_BINARIES) + len(REQUIRED_RUNTIME_LIBRARIES),
    }


def _fmt_unit(head: str, user: str, rt_dir: str, body: str) -> str:
    return (
        f"[Unit]\n{head}\n\n[Service]\nUser={user}\nGroup={user}\n"
        f"Environment=LD_LIBRARY_PATH=/home/{user}/{rt_dir}/lib/runtime_libs\n{body}"
        "Restart=always\nRestartSec=3\n\n[Install]\nWantedBy=multi-user.target\n"
    )


def render_weightd_systemd_unit(
    user: str,
    rank_index: int,
    runtime_dir_name: str = "sparkpipe-runtime-1214",
    roce_interface: str = "rocep1s0f0",
    device_bytes_max: int = 118_111_600_640,
    kv_reserve_bytes: int = 8_589_934_592,
) -> str:
    rt = f"/home/{user}/{runtime_dir_name}"
    return _fmt_unit(
        f"Description=SparkPipe Unified Weight Daemon (TP4 RoCEv2 Mesh rank {rank_index})\n"
        "After=network-online.target spark-gpu-clock-cap.service",
        user,
        runtime_dir_name,
        "LimitMEMLOCK=infinity\nLimitNOFILE=1048576\n"
        "ExecStartPre=/bin/rm -rf /tmp/spark_weightd.sock /tmp/weightd-mesh\n"
        "ExecStartPre=/bin/mkdir -p /tmp/weightd-mesh\n"
        f"ExecStart={rt}/bin/sparkpipe_weightd --socket /tmp/spark_weightd.sock "
        f"--device-bytes-max {device_bytes_max} --kv-reserve-bytes {kv_reserve_bytes} "
        f"--mesh-rank {rank_index} --mesh-rank-mask 0xf "
        f"--mesh-interface {roce_interface} --mesh-sgid-index 3 --mesh-traffic-class 0\n",
    )


def render_residentd_systemd_unit(
    user: str, lane_name: str, rank_index: int, runtime_dir_name: str = "sparkpipe-runtime-1214"
) -> str:
    lr = f"/home/{user}/tp4-lanes/{lane_name}/root"
    return _fmt_unit(
        f"Description=SparkPipe TP4 {lane_name} Residentd (rank {rank_index})\n"
        "After=sparkpipe-weightd.service\nRequires=sparkpipe-weightd.service",
        user,
        runtime_dir_name,
        f"LimitMEMLOCK=infinity\nLimitNOFILE=1048576\nWorkingDirectory={lr}\n"
        f"ExecStart={lr}/bin/sparkpipe_model_residentd --deployment deployment.json --rank-index {rank_index}\n",
    )


def render_api_systemd_unit(
    user: str, lane_name: str, api_port: int, runtime_dir_name: str = "sparkpipe-runtime-1214"
) -> str:
    lr = f"/home/{user}/tp4-lanes/{lane_name}/root"
    return _fmt_unit(
        f"Description=SparkPipe TP4 {lane_name} API (:{api_port})\n"
        f"After=sparkpipe-tp4-{lane_name}-residentd.service\nWants=sparkpipe-tp4-{lane_name}-residentd.service",
        user,
        runtime_dir_name,
        f"WorkingDirectory={lr}\nExecStart={lr}/bin/sparkpipe_model_api --deployment deployment.json --runtime-root . --port {api_port}\n",
    )


def render_rank_adapter_config(
    user: str,
    rank_index: int,
    pack_dir_name: str = "dsv41flash-1214.mxfp4.tp4",
    pack_base_dir: str = "",
) -> Dict[str, Any]:
    """Build config/adapter.json for a single TP4 rank on local sparkdata NVMe."""
    base = pack_base_dir or f"/home/{user}/sparkdata/{pack_dir_name}"
    pack_path = f"{base}/packs/rank{rank_index}.spstage"
    validate_local_nvme_pack_path(pack_path)
    return {
        "stage_pack_path": pack_path,
        "tp_degree": 4,
        "tp_rank": rank_index,
        "world_size": 4,
        "max_sequences": 8,
        "max_rows": 16384,
        "resident_capacity": 8,
        "kv_pages": 1024,
        "state_budget_bytes": 17_179_869_184,
        "hidden": DSV41_HIDDEN_SIZE,
        "device_collective": {
            "wait_mode": "hardware",
            "connect_timeout_milli": 300000,
            "operation_timeout_milli": 30000,
            "mesh_lane": 0,
            "mesh_ranks": [0, 1, 2, 3],
        },
        "state_memory_bytes": 189_195_264,
    }


def _dsv41_chat_template() -> Dict[str, Any]:
    bos = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
    eos = "<\uff5cend\u2581of\u2581sentence\uff5c>"
    sys_tok = "<\uff5cSystem\uff5c>"
    usr_tok = "<\uff5cUser\uff5c>"
    ast_tok = "<\uff5cAssistant\uff5c>"
    return {
        "prefix": bos,
        "thinking_prefix": bos,
        "system": sys_tok,
        "system_thinking": (
            f"{sys_tok}Reasoning Effort: 75 "
            "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ),
        "user": usr_tok,
        "observation": None,
        "assistant": f"{ast_tok}</think>",
        "assistant_thinking": f"{ast_tok}</think>",
        "assistant_suffix": eos,
        "turn_suffix": "",
        "generation": f"{ast_tok}</think>",
        "generation_thinking": f"{ast_tok}<think>",
        "stop_markers": [eos],
        "control_markers": [bos, eos, usr_tok, ast_tok, sys_tok],
    }


def render_tp4_deployment(spec: Tp4ReplicaSpec) -> Dict[str, Any]:
    """Build schema_version=2 deployment.json for a 4-rank DeepSeek-V4.1-Flash replica."""
    if len(spec.ranks) != 4:
        raise ValueError(f"TP4 replica requires exactly 4 ranks, got {len(spec.ranks)}")
    nodes: List[Dict[str, Any]] = []
    for rank in sorted(spec.ranks, key=lambda r: r.rank_index):
        lane_root = f"/home/{rank.user}/tp4-lanes/{spec.lane_name}/root"
        nodes.append(
            {
                "rank_index": rank.rank_index,
                "stage_index": rank.rank_index,
                "runtime_root": lane_root,
                "node_target": DSV41_NODE_TARGET,
                "transport_host": rank.roce_ip,
                "adapter_configuration_path": "config/adapter.json",
                "kv_backing_directory": f"{lane_root}/kvcache",
                "kv_partition": "/",
                "kv_backing_maximum_bytes": 34_359_738_368,
                "kv_snapshot_directory": f"{lane_root}/kvsnapshot",
                "control_endpoint": {
                    "kind": "tcp",
                    "host": rank.roce_ip,
                    "port": rank.control_port,
                },
            }
        )
    return {
        "schema_version": 2,
        "eos_token_ids": [1],
        "coordinator_rank_index": 0,
        "adapter": {"shared_object_path": "lib/libdsv41_flash_tp4_serving_adapter.so"},
        "driver": {
            "shared_object_path": "lib/libdsv41_flash_tp4_serving_adapter.so",
            "program_name": "dsv41_flash",
        },
        "transport": {
            "shared_object_path": "lib/hidden_transport.so",
            "mode": "host-rdma",
            "control_port_base": spec.control_port_base,
        },
        "weightd": {"socket_path": "/tmp/spark_weightd.sock"},
        "runtime_limits": {
            "max_inflight_submissions": 8,
            "max_active_sequences": 8,
            "max_input_rows": 16384,
            "resident_sequence_capacity": 8,
            "kv_logical_page_capacity": 8192,
            "kv_physical_page_capacity": 1024,
            "output_vocabulary": DSV41_VOCAB_SIZE,
        },
        "tokenizer": {
            "path": "tokenizer/tokenizer.compiled",
            "vocabulary_size": DSV41_VOCAB_SIZE,
            "sha256": DSV41_TOKENIZER_SHA256,
        },
        "chat_template": _dsv41_chat_template(),
        "draft_server": {"host": spec.draft_host, "port": spec.draft_port, "target_model": "deepseek-v4.1-flash", "depth": spec.draft_depth, "wait_ms": spec.draft_wait_ms, "min_confidence": spec.draft_min_confidence},
        "nodes": nodes,
    }


def _copy_runtime_entry(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp_path)
    os.replace(tmp_path, dst)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _sync_tokenizer_file(pack_base: Path, lane_root: Path) -> None:
    pack_tok = pack_base / "tokenizer" / "tokenizer.compiled"
    lane_tok = lane_root / "tokenizer" / "tokenizer.compiled"
    if not pack_tok.is_file() and lane_tok.is_file():
        pack_tok.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lane_tok, pack_tok)
    if pack_tok.is_file():
        _copy_runtime_entry(pack_tok, lane_tok)


def materialize_lane_root(
    user_home: Path,
    spec: Tp4ReplicaSpec,
    rank_index: int,
    expected_commit: str = "",
) -> Dict[str, Any]:
    """Materialize ~/tp4-lanes/<lane>/root with single-generation runtime binaries and configs."""
    home = user_home.resolve()
    rt_root = home / spec.runtime_dir_name
    bundle_info = validate_runtime_bundle(rt_root, expected_commit=expected_commit)
    pack_base = home / "sparkdata" / spec.pack_dir_name
    validate_local_nvme_pack_path(str(pack_base / "packs" / f"rank{rank_index}.spstage"))

    lane_root = home / "tp4-lanes" / spec.lane_name / "root"
    for sub in ("bin", "lib", "config", "tokenizer", "kvcache", "kvsnapshot", "logs"):
        (lane_root / sub).mkdir(parents=True, exist_ok=True)

    for bin_name in (
        "sparkpipe_weightd",
        "weightd_warm",
        "sparkpipe_model_residentd",
        "sparkpipe_model_api",
        "sparkpipe_tokenize_prompt",
    ):
        _copy_runtime_entry(rt_root / "bin" / bin_name, lane_root / "bin" / bin_name)
    _copy_runtime_entry(rt_root / "lib" / "runtime_libs", lane_root / "bin" / "runtime_libs")

    for lib_name in (
        "hidden_transport.so",
        "libdsv41_flash_tp4_serving_adapter.so",
        "runtime_libs",
    ):
        _copy_runtime_entry(rt_root / "lib" / lib_name, lane_root / "lib" / lib_name)
    _copy_runtime_entry(
        rt_root / "lib" / "runtime_libs" / "libsparkpipe_device_nvrm.so",
        lane_root / "lib" / "libsparkpipe_device_nvrm.so",
    )
    kernels_dir = rt_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so.kernels"
    if kernels_dir.exists():
        _copy_runtime_entry(kernels_dir, lane_root / "lib" / kernels_dir.name)

    _sync_tokenizer_file(pack_base, lane_root)

    rank_user = next(r.user for r in spec.ranks if r.rank_index == rank_index)
    _atomic_write_json(lane_root / "deployment.json", render_tp4_deployment(spec))
    _atomic_write_json(
        lane_root / "config" / "adapter.json",
        render_rank_adapter_config(
            rank_user,
            rank_index,
            pack_dir_name=spec.pack_dir_name,
            pack_base_dir=str(pack_base),
        ),
    )
    return {
        "lane_root": str(lane_root),
        "rank_index": rank_index,
        "source_commit": bundle_info["source_commit"],
    }


def _mk_rep(sfx: str, api: int, hub: int, cbase: int, pbase: int, rows: Sequence[Tuple[Any, ...]]) -> Tp4ReplicaSpec:
    ranks = tuple(Tp4RankHost(i, r[0], r[1], f"10.10.205.{r[2]}", pbase + i, len(r) > 3) for i, r in enumerate(rows))
    return Tp4ReplicaSpec(f"dsv41_flash_{sfx}", api, hub, cbase, ranks)


def replica_a_100g_mgmt_spec(api_port: int = 8622) -> Tp4ReplicaSpec:
    return _mk_rep("a", api_port, 18912, 64240, 23240, (
        ("spark78", "100.106.87.106", 28), ("spark79", "100.78.8.52", 29),
        ("spark7a", "100.122.101.31", 30), ("spark7b", "100.105.179.40", 31, True),
    ))


def canonical_four_replica_specs(include_replica_a: bool = False) -> Tuple[Tp4ReplicaSpec, ...]:
    rep_b = _mk_rep("b", 8619, 18919, 64260, 23260, (
        ("spark3a", "100.74.52.32", 10), ("spark65", "100.114.10.95", 17),
        ("spark68", "100.117.136.7", 19), ("spark69", "100.80.86.53", 20),
    ))
    rep_c = _mk_rep("c", 8620, 18910, 64270, 23270, (
        ("spark7c", "100.80.52.66", 32), ("spark7d", "100.82.176.39", 33),
        ("spark7e", "100.93.109.27", 34), ("spark7f", "100.84.189.109", 35),
    ))
    rep_d = _mk_rep("d", 8621, 18911, 64280, 23280, (
        ("spark80", "100.117.149.18", 36), ("spark81", "100.125.20.7", 37),
        ("spark82", "100.123.71.71", 38), ("spark83", "100.70.179.68", 39),
    ))
    if include_replica_a:
        return (replica_a_100g_mgmt_spec(), rep_b, rep_c, rep_d)
    rep_e = _mk_rep("e", 8623, 18913, 64290, 23290, (
        ("spark74", "100.75.14.87", 24), ("spark75", "100.67.199.88", 25, True),
        ("spark76", "100.74.137.5", 26, True), ("spark77", "100.95.140.69", 27, True),
    ))
    return (rep_b, rep_c, rep_d, rep_e)


def update_fleet2_router_config(
    router_cfg: Mapping[str, Any],
    specs: Sequence[Tp4ReplicaSpec],
    retired_ling_ports: Sequence[int] = (18910, 18911, 18913),
) -> Dict[str, Any]:
    """Update fleet2.json/all_scheduler.json to route deepseek-v4.1-flash across 4 TP4 replicas."""
    upstreams = [f"http://127.0.0.1:{s.hub_tunnel_port}" for s in specs]
    claimed_ports = {s.hub_tunnel_port for s in specs}
    retired_urls = {
        f"http://127.0.0.1:{p}" for p in retired_ling_ports if p in claimed_ports
    }
    updated_models: List[Dict[str, Any]] = []
    for raw_entry in router_cfg.get("models", []):
        if not isinstance(raw_entry, dict):
            continue
        entry = dict(raw_entry)
        if entry.get("id") == "deepseek-v4.1-flash":
            aliases = list(entry.get("aliases") or [])
            for extra in ("deepseek-v4.1-flash-1214", "dsv41-flash-1214", "dsv4.1-1214"):
                if extra not in aliases:
                    aliases.append(extra)
            entry["aliases"] = aliases
            entry["upstreams"] = upstreams
            updated_models.append(entry)
        else:
            if "upstreams" not in entry:
                updated_models.append(entry)
                continue
            rem_ups = [u for u in (entry.get("upstreams") or []) if u not in retired_urls]
            if rem_ups:
                entry["upstreams"] = rem_ups
                updated_models.append(entry)
    out = dict(router_cfg)
    out["models"] = updated_models
    return out


def _all_known_replica_specs() -> Tuple[Tp4ReplicaSpec, ...]:
    return (replica_a_100g_mgmt_spec(), *canonical_four_replica_specs(False))


def _cli_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 TP4 rollout planner")
    parser.add_argument("--validate-bundle", default="", help="Validate runtime-1214 root")
    parser.add_argument("--expected-commit", default="", help="Expected SOURCE_COMMIT")
    parser.add_argument("--materialize-lane", default="", help="Lane name to materialize")
    parser.add_argument("--user-home", default="", help="Spark user home directory")
    parser.add_argument("--rank-index", type=int, default=-1, help="TP4 rank index (0..3)")
    parser.add_argument("--update-router-json", default="", help="Path to fleet2.json to update")
    parser.add_argument("--include-replica-a", action="store_true", help="Include dsv41_flash_a")
    args = parser.parse_args(list(argv))

    specs = canonical_four_replica_specs(include_replica_a=args.include_replica_a)
    try:
        if args.validate_bundle:
            res = validate_runtime_bundle(Path(args.validate_bundle), args.expected_commit)
            print(json.dumps(res))
            return 0
        if args.materialize_lane:
            spec = next(
                s for s in _all_known_replica_specs() if s.lane_name == args.materialize_lane
            )
            res = materialize_lane_root(
                Path(args.user_home), spec, args.rank_index, args.expected_commit
            )
            print(json.dumps(res))
            return 0
        if args.update_router_json:
            target = Path(args.update_router_json)
            raw = json.loads(target.read_text(encoding="utf-8"))
            _atomic_write_json(target, update_fleet2_router_config(raw, specs))
            return 0
    except RaidPathError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    print(json.dumps({"replicas": [s.lane_name for s in specs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))
