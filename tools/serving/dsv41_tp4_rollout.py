#!/usr/bin/env python3
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
import os
import ctypes
from pathlib import Path
import platform
import shutil
import socket
import sys
from typing import Tuple
EXIT_CODE_FORBIDDEN_RAID = 67
FORBIDDEN_SERVE_PREFIXES = ('/mnt/dcraid5', '/mnt/dc-raid5', '/mnt/cold-raid5', '/mnt/cold-raid6', '/mnt/sneakerraid', '/mnt/flychess', '/mnt/model-warm')
REQUIRED_RUNTIME_BINARIES = ('bin/sparkpipe_weightd', 'bin/weightd_warm', 'bin/sparkpipe_model_residentd', 'bin/sparkpipe_model_api', 'bin/sparkpipe_tokenize_prompt')
REQUIRED_RUNTIME_LIBRARIES = ('lib/hidden_transport.so', 'lib/libdsv41_flash_tp4_serving_adapter.so', 'lib/runtime_libs/libsparkpipe_device_nvrm.so', 'lib/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin', 'lib/runtime_libs/sparkpipe_device_kernels/program_ops.cubin')
DSV41_TOKENIZER_SHA256 = '3bbe031d05c81f60a90e07974bf0b61560cacb7b4dcbdb99c02e555d831b3d54'
DSV41_VOCAB_SIZE = 129280
DSV41_HIDDEN_SIZE = 5120
DSV41_NODE_TARGET = 'cuda.sm121.dsv41_flash.stage_runner.linear_fp8.expert_mxfp4.kv_bf16'

class RuntimeBundleError(ValueError):
    pass

class RaidPathError(RuntimeError):

    def __init__(self, path, reason):
        super().__init__(f'EXIT {EXIT_CODE_FORBIDDEN_RAID}: {reason} ({path!r})')
        self.path = path
        self.exit_code = EXIT_CODE_FORBIDDEN_RAID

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
    ranks: Tuple[Tp4RankHost, ...]
    pack_dir_name: str = 'dsv41flash-1214.mxfp4.tp4'
    runtime_dir_name: str = 'sparkpipe-runtime-1214'
    draft_host: str = '172.30.0.36'
    tap_host: str = '10.10.201.201'
    draft_port: int = 7712
    tap_port: int = 7711
    tap_entries: str = 'o36,o37,o38'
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
    ordered = sorted(spec.ranks, key=lambda r: (0 if r.rank_index == 0 else 1, r.rank_index))
    for candidate in ordered:
        if candidate.user == target_rank.user or candidate.force_100g_mgmt:
            continue
        if candidate.tailscale_ip and reachability_fn(candidate.tailscale_ip):
            return candidate
    raise RuntimeBundleError(f'no RJ45/Tailscale-reachable pod jump host available in {spec.lane_name} to reach {target_rank.user}@{target_rank.roce_ip}')

def build_rank_ssh_args(spec, rank, reachability_fn=None, connect_timeout=6, known_hosts_file=None):
    probe = reachability_fn or is_tcp_reachable
    kh = (known_hosts_file if known_hosts_file is not None else os.environ.get('SPARKPIPE_CLUSTER_KNOWN_HOSTS', '')).strip()
    if kh in ('/dev/null', 'none', 'no'):
        raise RuntimeBundleError(f'unverified known_hosts_file forbidden: {kh!r}')
    base_opts = ['-o', 'BatchMode=yes', '-o', f'ConnectTimeout={connect_timeout}', '-o', 'StrictHostKeyChecking=yes']
    if kh:
        base_opts.extend(['-o', f'UserKnownHostsFile={kh}'])
    use_direct = not rank.force_100g_mgmt and bool(rank.tailscale_ip) and probe(rank.tailscale_ip)
    if use_direct:
        return (base_opts, f'{rank.user}@{rank.tailscale_ip}')
    jump = select_pod_jump_host(spec, rank, reachability_fn=probe)
    proxy_opts = [*base_opts, '-o', f'ProxyJump={jump.user}@{jump.tailscale_ip}']
    return (proxy_opts, f'{rank.user}@{rank.roce_ip}')

def validate_local_nvme_pack_path(path):
    cleaned = (path or '').strip()
    if not cleaned:
        raise RaidPathError(path, 'empty stage-pack path')
    if '..' in Path(cleaned).parts:
        raise RaidPathError(cleaned, 'path traversal forbidden in stage-pack path')
    normalized = os.path.normpath(cleaned)
    for prefix in FORBIDDEN_SERVE_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + '/'):
            raise RaidPathError(cleaned, f'forbidden RAID/warm mount {prefix} in TP4 serving path')
    if '/sparkdata/' not in normalized and (not normalized.startswith('/sparkdata')):
        raise RaidPathError(cleaned, 'TP4 stage-packs must reside on local sparkdata NVMe')
    return normalized

def validate_runtime_bundle(runtime_root, expected_commit=''):
    root = runtime_root.resolve()
    missing = []
    for rel in (*REQUIRED_RUNTIME_BINARIES, *REQUIRED_RUNTIME_LIBRARIES):
        candidate = root / rel
        if not candidate.is_file() or candidate.stat().st_size == 0:
            missing.append(rel)
    if missing:
        raise RuntimeBundleError(f"incomplete TP4 runtime bundle at {root}: missing {', '.join(missing)}")
    commit_path = root / 'SOURCE_COMMIT'
    recorded_commit = commit_path.read_text(encoding='utf-8').strip() if commit_path.is_file() else ''
    if expected_commit and recorded_commit != expected_commit.strip():
        raise RuntimeBundleError(f'SOURCE_COMMIT mismatch in {root}: expected {expected_commit!r}, found {recorded_commit!r}')
    return {'runtime_root': str(root), 'source_commit': recorded_commit, 'verified_files': len(REQUIRED_RUNTIME_BINARIES) + len(REQUIRED_RUNTIME_LIBRARIES)}

def _fmt_unit(head, user, ld_library_path, body):
    return f'[Unit]\n{head}\n\n[Service]\nUser={user}\nGroup={user}\nEnvironment=LD_LIBRARY_PATH={ld_library_path}\n{body}Restart=always\nRestartSec=3\n\n[Install]\nWantedBy=multi-user.target\n'

def render_weightd_systemd_unit(user, rank_index, runtime_dir_name='sparkpipe-runtime-1214', roce_interface='rocep1s0f0', device_bytes_max=118111600640, kv_reserve_bytes=8589934592):
    rt = f'/home/{user}/{runtime_dir_name}'
    ld_path = f'{rt}/lib:{rt}/lib/runtime_libs'
    return _fmt_unit(f'Description=SparkPipe Unified Weight Daemon (TP4 RoCEv2 Mesh rank {rank_index})\nAfter=network-online.target spark-gpu-clock-cap.service', user, ld_path, f'LimitMEMLOCK=infinity\nLimitNOFILE=1048576\nExecStartPre=/bin/rm -rf /tmp/spark_weightd.sock /tmp/weightd-mesh\nExecStartPre=/bin/mkdir -p /tmp/weightd-mesh\nExecStart={rt}/bin/sparkpipe_weightd --socket /tmp/spark_weightd.sock --device-bytes-max {device_bytes_max} --kv-reserve-bytes {kv_reserve_bytes} --mesh-rank {rank_index} --mesh-rank-mask 0xf --mesh-interface {roce_interface} --mesh-sgid-index 3 --mesh-traffic-class 0\n')

def render_residentd_systemd_unit(user, lane_name, rank_index, runtime_dir_name='sparkpipe-runtime-1214'):
    lr = f'/home/{user}/tp4-lanes/{lane_name}/root'
    return _fmt_unit(f'Description=SparkPipe TP4 {lane_name} Residentd (rank {rank_index})\nAfter=sparkpipe-weightd.service\nRequires=sparkpipe-weightd.service', user, f'{lr}/lib:{lr}/lib/runtime_libs', f'LimitMEMLOCK=infinity\nLimitNOFILE=1048576\nWorkingDirectory={lr}\nExecStart={lr}/bin/sparkpipe_model_residentd --deployment deployment.json --rank-index {rank_index}\n')

def render_api_systemd_unit(user, lane_name, api_port, runtime_dir_name='sparkpipe-runtime-1214'):
    lr = f'/home/{user}/tp4-lanes/{lane_name}/root'
    return _fmt_unit(f'Description=SparkPipe TP4 {lane_name} API (:{api_port})\nAfter=sparkpipe-tp4-{lane_name}-residentd.service\nWants=sparkpipe-tp4-{lane_name}-residentd.service', user, f'{lr}/lib:{lr}/lib/runtime_libs', f'WorkingDirectory={lr}\nExecStart={lr}/bin/sparkpipe_model_api --deployment deployment.json --runtime-root . --port {api_port}\n')

def render_rank_adapter_config(user, rank_index, pack_dir_name='dsv41flash-1214.mxfp4.tp4', pack_base_dir='', tap_stream='', tap_entries='o36,o37,o38', tap_rank=0):
    base = pack_base_dir or f'/home/{user}/sparkdata/{pack_dir_name}'
    pack_path = f'{base}/packs/rank{rank_index}.spstage'
    validate_local_nvme_pack_path(pack_path)
    cfg = {'stage_pack_path': pack_path, 'tp_degree': 4, 'tp_rank': rank_index, 'world_size': 4, 'max_sequences': 8, 'max_rows': 16384, 'resident_capacity': 8, 'kv_pages': 1024, 'state_budget_bytes': 17179869184, 'hidden': DSV41_HIDDEN_SIZE, 'device_collective': {'wait_mode': 'hardware', 'connect_timeout_milli': 300000, 'operation_timeout_milli': 30000, 'mesh_lane': 0, 'mesh_ranks': [0, 1, 2, 3]}, 'state_memory_bytes': 189195264}
    if tap_stream and tap_entries:
        cfg['taps'] = {'entries': tap_entries, 'stream': tap_stream, 'rank': tap_rank}
    return cfg

def _dsv41_chat_template():
    bos = '<｜begin▁of▁sentence｜>'
    eos = '<｜end▁of▁sentence｜>'
    sys_tok = '<｜System｜>'
    usr_tok = '<｜User｜>'
    ast_tok = '<｜Assistant｜>'
    return {'prefix': bos, 'thinking_prefix': bos, 'system': sys_tok, 'system_thinking': f'{sys_tok}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n', 'user': usr_tok, 'observation': None, 'assistant': f'{ast_tok}</think>', 'assistant_thinking': f'{ast_tok}</think>', 'assistant_suffix': eos, 'turn_suffix': '', 'generation': f'{ast_tok}</think>', 'generation_thinking': f'{ast_tok}<think>', 'stop_markers': [eos], 'control_markers': [bos, eos, usr_tok, ast_tok, sys_tok]}

def render_tp4_deployment(spec):
    if len(spec.ranks) != 4:
        raise ValueError(f'TP4 replica requires exactly 4 ranks, got {len(spec.ranks)}')
    nodes = []
    for rank in sorted(spec.ranks, key=lambda r: r.rank_index):
        lane_root = f'/home/{rank.user}/tp4-lanes/{spec.lane_name}/root'
        nodes.append({'rank_index': rank.rank_index, 'stage_index': rank.rank_index, 'runtime_root': lane_root, 'node_target': DSV41_NODE_TARGET, 'transport_host': rank.roce_ip, 'adapter_configuration_path': 'config/adapter.json', 'kv_backing_directory': f'{lane_root}/kvcache', 'kv_partition': '/', 'kv_backing_maximum_bytes': 34359738368, 'kv_snapshot_directory': f'{lane_root}/kvsnapshot', 'control_endpoint': {'kind': 'tcp', 'host': rank.roce_ip, 'port': rank.control_port}})
    return {'schema_version': 2, 'eos_token_ids': [1], 'coordinator_rank_index': 0, 'adapter': {'shared_object_path': 'lib/libdsv41_flash_tp4_serving_adapter.so'}, 'driver': {'shared_object_path': 'lib/libdsv41_flash_tp4_serving_adapter.so', 'program_name': 'dsv41_flash'}, 'transport': {'shared_object_path': 'lib/hidden_transport.so', 'mode': 'host-rdma', 'control_port_base': spec.control_port_base}, 'weightd': {'socket_path': '/tmp/spark_weightd.sock'}, 'runtime_limits': {'max_inflight_submissions': 8, 'max_active_sequences': 8, 'max_input_rows': 16384, 'resident_sequence_capacity': 8, 'kv_logical_page_capacity': 8192, 'kv_physical_page_capacity': 1024, 'output_vocabulary': DSV41_VOCAB_SIZE}, 'tokenizer': {'path': 'tokenizer/tokenizer.compiled', 'vocabulary_size': DSV41_VOCAB_SIZE, 'sha256': DSV41_TOKENIZER_SHA256}, 'chat_template': _dsv41_chat_template(), 'draft_server': {'host': spec.draft_host, 'port': spec.draft_port, 'target_model': 'deepseek-v4.1-flash', 'depth': spec.draft_depth, 'wait_ms': spec.draft_wait_ms, 'min_confidence': spec.draft_min_confidence}, 'nodes': nodes}

_RENAME_SEQ = 0

def _next_tmp_tag():
    global _RENAME_SEQ
    _RENAME_SEQ += 1
    return f'{os.getpid()}.{_RENAME_SEQ}'

def _try_linux_rename_exchange(src_dir, dst_dir):
    nr = {'x86_64': 316, 'aarch64': 276, 'arm64': 276}.get(platform.machine(), 0)
    if not sys.platform.startswith('linux') or not nr:
        return False
    try:
        fn = ctypes.CDLL(None, use_errno=True).syscall
        fn.argtypes = (ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        fn.restype = ctypes.c_long
        return fn(nr, -100, os.fsencode(src_dir), -100, os.fsencode(dst_dir), 2) == 0
    except OSError:
        return False

def _atomic_swap_dir(stage_dir, target_dir):
    if target_dir.is_symlink():
        raise RuntimeBundleError(f'refusing symlink target directory: {target_dir}')
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        os.replace(stage_dir, target_dir)
        return
    if not target_dir.is_dir():
        raise RuntimeBundleError(f'cannot swap onto non-directory: {target_dir}')
    if _try_linux_rename_exchange(stage_dir, target_dir):
        shutil.rmtree(stage_dir)
        return
    bak = target_dir.parent / f'.{target_dir.name}.bak.{_next_tmp_tag()}'
    shutil.rmtree(bak, ignore_errors=True)
    os.replace(target_dir, bak)
    try:
        os.replace(stage_dir, target_dir)
    except Exception:
        if not target_dir.exists() and bak.exists():
            os.replace(bak, target_dir)
        raise
    shutil.rmtree(bak)

def _copy_runtime_entry(src, dst):
    if not src.exists():
        return
    if src.is_symlink():
        raise RuntimeBundleError(f'refusing symlink runtime entry: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=False)
        return
    tmp = dst.parent / f'.{dst.name}.tmp.{_next_tmp_tag()}'
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.tmp.{_next_tmp_tag()}'
    tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def _sync_tokenizer_file(pack_base, stage_root, live_root=None):
    pack_tok = pack_base / 'tokenizer' / 'tokenizer.compiled'
    prev_tok = (live_root or stage_root) / 'tokenizer' / 'tokenizer.compiled'
    if not pack_tok.is_file() and prev_tok.is_file() and not prev_tok.is_symlink():
        _copy_runtime_entry(prev_tok, pack_tok)
    if pack_tok.is_file():
        _copy_runtime_entry(pack_tok, stage_root / 'tokenizer' / 'tokenizer.compiled')

def _preserve_state_subdirs(live_root, stage_root):
    if not live_root.is_dir() or live_root.is_symlink():
        return
    for sub in ('kvcache', 'kvsnapshot', 'logs'):
        src_sub = live_root / sub
        if not src_sub.is_dir() or src_sub.is_symlink():
            continue
        for p in src_sub.rglob('*'):
            if p.is_symlink():
                raise RuntimeBundleError(f'refusing symlink in state dir: {p}')
            dst = stage_root / sub / p.relative_to(src_sub)
            if p.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif p.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)

def materialize_lane_root(user_home, spec, rank_index, expected_commit=''):
    home = user_home.resolve()
    rt_root = home / spec.runtime_dir_name
    info = validate_runtime_bundle(rt_root, expected_commit=expected_commit)
    pack_base = home / 'sparkdata' / spec.pack_dir_name
    validate_local_nvme_pack_path(str(pack_base / 'packs' / f'rank{rank_index}.spstage'))
    lane_dir = home / 'tp4-lanes' / spec.lane_name
    lane_root = lane_dir / 'root'
    stage_root = lane_dir / f'.root.stage.{_next_tmp_tag()}'
    shutil.rmtree(stage_root, ignore_errors=True)
    try:
        for sub in ('bin', 'lib', 'config', 'tokenizer', 'kvcache', 'kvsnapshot', 'logs'):
            (stage_root / sub).mkdir(parents=True, exist_ok=True)
        for rel in (*REQUIRED_RUNTIME_BINARIES, 'lib/hidden_transport.so', 'lib/libdsv41_flash_tp4_serving_adapter.so', 'lib/runtime_libs'):
            _copy_runtime_entry(rt_root / rel, stage_root / rel)
        _copy_runtime_entry(rt_root / 'lib/runtime_libs', stage_root / 'bin/runtime_libs')
        _copy_runtime_entry(rt_root / 'lib/runtime_libs/libsparkpipe_device_nvrm.so', stage_root / 'lib/libsparkpipe_device_nvrm.so')
        _copy_runtime_entry(rt_root / 'lib/libdsv41_flash_tp4_serving_adapter.so.kernels', stage_root / 'lib/libdsv41_flash_tp4_serving_adapter.so.kernels')
        _sync_tokenizer_file(pack_base, stage_root, lane_root)
        _preserve_state_subdirs(lane_root, stage_root)
        r_user = next((r.user for r in spec.ranks if r.rank_index == rank_index))
        _atomic_write_json(stage_root / 'deployment.json', render_tp4_deployment(spec))
        tap_ep = f'{spec.tap_host or spec.draft_host}:{spec.tap_port}' if spec.tap_port > 0 and (spec.tap_host or spec.draft_host) else ''
        _atomic_write_json(stage_root / 'config/adapter.json', render_rank_adapter_config(r_user, rank_index, spec.pack_dir_name, str(pack_base), tap_ep, spec.tap_entries))
        _atomic_swap_dir(stage_root, lane_root)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return {'lane_root': str(lane_root), 'rank_index': rank_index, 'source_commit': info['source_commit']}

def _mk_rep(sfx, api, hub, cbase, pbase, rows):
    ranks = tuple((Tp4RankHost(i, r[0], r[1], f'10.10.205.{r[2]}', pbase + i, len(r) > 3) for i, r in enumerate(rows)))
    return Tp4ReplicaSpec(f'dsv41_flash_{sfx}', api, hub, cbase, ranks)

def replica_a_100g_mgmt_spec(api_port=8622):
    return _mk_rep('a', api_port, 18912, 64240, 23240, (('spark78', '100.106.87.106', 28), ('spark79', '100.78.8.52', 29), ('spark7a', '100.122.101.31', 30), ('spark7b', '100.105.179.40', 31, True)))

def canonical_four_replica_specs(include_replica_a=False):
    rep_b = _mk_rep('b', 8619, 18919, 64260, 23260, (('spark3a', '100.74.52.32', 10), ('spark65', '100.114.10.95', 17), ('spark68', '100.117.136.7', 19), ('spark69', '100.80.86.53', 20)))
    rep_c = _mk_rep('c', 8620, 18910, 64270, 23270, (('spark7c', '100.80.52.66', 32), ('spark7d', '100.82.176.39', 33), ('spark7e', '100.93.109.27', 34), ('spark7f', '100.84.189.109', 35)))
    rep_d = _mk_rep('d', 8621, 18911, 64280, 23280, (('spark80', '100.117.149.18', 36), ('spark81', '100.125.20.7', 37), ('spark82', '100.123.71.71', 38), ('spark83', '100.70.179.68', 39)))
    if include_replica_a:
        return (replica_a_100g_mgmt_spec(), rep_b, rep_c, rep_d)
    rep_e = _mk_rep('e', 8623, 18913, 64290, 23290, (('spark74', '100.75.14.87', 24), ('spark75', '100.67.199.88', 25, True), ('spark76', '100.74.137.5', 26, True), ('spark77', '100.95.140.69', 27, True)))
    return (rep_b, rep_c, rep_d, rep_e)

def update_fleet2_router_config(router_cfg, specs, retired_ling_ports=(18910, 18911, 18913)):
    upstreams = [f'http://127.0.0.1:{s.hub_tunnel_port}' for s in specs]
    claimed_ports = {s.hub_tunnel_port for s in specs}
    retired_urls = {f'http://127.0.0.1:{p}' for p in retired_ling_ports if p in claimed_ports}
    updated_models = []
    for raw_entry in router_cfg.get('models', []):
        if not isinstance(raw_entry, dict):
            continue
        entry = dict(raw_entry)
        if entry.get('id') == 'deepseek-v4.1-flash':
            aliases = list(entry.get('aliases') or [])
            for extra in ('deepseek-v4.1-flash-1214', 'dsv41-flash-1214', 'dsv4.1-1214'):
                if extra not in aliases:
                    aliases.append(extra)
            entry['aliases'] = aliases
            entry['upstreams'] = upstreams
            updated_models.append(entry)
        else:
            if 'upstreams' not in entry:
                updated_models.append(entry)
                continue
            rem_ups = [u for u in entry.get('upstreams') or [] if u not in retired_urls]
            if rem_ups:
                entry['upstreams'] = rem_ups
                updated_models.append(entry)
    out = dict(router_cfg)
    out['models'] = updated_models
    return out

def _all_known_replica_specs():
    return (replica_a_100g_mgmt_spec(), *canonical_four_replica_specs(False))

def _cli_main(argv):
    parser = argparse.ArgumentParser(description='DeepSeek-V4.1-Flash-1214 TP4 rollout planner')
    parser.add_argument('--validate-bundle', default='')
    parser.add_argument('--expected-commit', default='')
    parser.add_argument('--materialize-lane', default='')
    parser.add_argument('--user-home', default='')
    parser.add_argument('--rank-index', type=int, default=-1)
    parser.add_argument('--update-router-json', default='')
    parser.add_argument('--include-replica-a', action='store_true')
    args = parser.parse_args(list(argv))
    specs = canonical_four_replica_specs(include_replica_a=args.include_replica_a)
    try:
        if args.validate_bundle:
            res = validate_runtime_bundle(Path(args.validate_bundle), args.expected_commit)
            print(json.dumps(res))
            return 0
        if args.materialize_lane:
            spec = next((s for s in _all_known_replica_specs() if s.lane_name == args.materialize_lane))
            res = materialize_lane_root(Path(args.user_home), spec, args.rank_index, args.expected_commit)
            print(json.dumps(res))
            return 0
        if args.update_router_json:
            target = Path(args.update_router_json)
            raw = json.loads(target.read_text(encoding='utf-8'))
            _atomic_write_json(target, update_fleet2_router_config(raw, specs))
            return 0
    except RaidPathError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    print(json.dumps({'replicas': [s.lane_name for s in specs]}))
    return 0
if __name__ == '__main__':
    raise SystemExit(_cli_main(sys.argv[1:]))
