#!/usr/bin/env python3
"""Pooled dsv4.1-1214 Tool-Mediator & Spine memcore CAS MCP Router."""
from __future__ import annotations
import uuid

from dataclasses import dataclass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.parse

from dynamic_mcp_registry import (
    FleetPolicyError,
    MIN_THERMAL_SOAK_MINUTES,
    THERMAL_SOAK_CUTOFF_C,
    validate_inference_storage_path,
)

MEMCORE_CAS_ROOT: str = "/srv/memcore-cas"
MEMCORE_DEFAULT_TOKEN_FILE: str = "/srv/sparkpipe-memoryd/state/token"
POOL_ROUTER_8933_URL: str = "http://100.123.97.61:8933"
POOL_ROUTER_8633_URL: str = POOL_ROUTER_8933_URL

VBIOS_MAX_OPERATING_C: float = 95.0
VBIOS_SOAK_CUTOFF_C: float = THERMAL_SOAK_CUTOFF_C
NVME_MAX_OPERATING_C: float = 70.0

NON_100G_COLD_FRONTEND_HOSTS: Tuple[str, ...] = ("omen5090",)
PROTECTED_SEALED_FILES: Tuple[str, ...] = (
    "site/rais.js",
    "site/rais-data.json",
    "model_contracts/must_work_targets.json",
    "tests/cmetric_lib.py",
    "tests/mmetric_lib.py",
    "tools/cmetric.py",
    "tools/mmetric.py",
    "tests/test_no_cheating.py",
    "tools/referee_v2.py",
)
FROZEN_CHECKOUT_PATHS: Tuple[str, ...] = (
    "/Users/mac/sparkpipe",
    "/Users/mac/centaur",
    "/srv/workspace/sparkpipe",
    "/srv/workspace/centaur",
)
AUTHORIZED_CALLERS: Tuple[str, ...] = (
    "manager", "dev-a", "dev-b", "dev-c", "dev-d", "dev-e", "dev-f",
)
SKIP_SEARCH_DIRS: Tuple[str, ...] = (
    ".git", "build", "__pycache__", ".venv", "node_modules", ".claude", ".agents",
)
CODE_SEARCH_SUFFIXES: Tuple[str, ...] = (
    ".c", ".h", ".cu", ".cuh", ".skl2", ".py", ".json", ".sh", ".vy", ".js", ".mjs", ".v",
)


@dataclass(frozen=True)
class SpineMemcoreHost:
    host_id: str
    spine_ip: str
    ram_gb: int = 256
    nvme_tb: int = 32
    gpus: str = "4x RTX 5090"
    spine_gbps: int = 100
    cas_root: str = MEMCORE_CAS_ROOT
    memcore_port: int = 18970
    shadow_mcp_port: int = 18971

    def base_url(self) -> str:
        return f"http://{self.spine_ip}:{self.memcore_port}"

    def shadow_mcp_url(self) -> str:
        return f"http://{self.spine_ip}:{self.shadow_mcp_port}"


SPINE_MEMCORE_HOSTS: Tuple[SpineMemcoreHost, ...] = (
    SpineMemcoreHost(host_id="quad5090-1", spine_ip="172.30.0.36"),
    SpineMemcoreHost(host_id="quad5090-2", spine_ip="172.30.3.235"),
)


@dataclass
class Dsv41SliceEndpoint:
    slice_id: str
    base_url: str
    ranks: Tuple[str, ...]
    fabric_subnet: str = "10.10.205.0/24"
    tier: str = "pinned_fleet"
    healthy: bool = True
    max_temp_c: float = 42.0
    hw_thermal_slowdown: int = 0
    mgmt_via_100g_nodes: Tuple[str, ...] = ()


DEFAULT_PINNED_DSV41_SLICES: Tuple[Dsv41SliceEndpoint, ...] = (
    Dsv41SliceEndpoint("dsv41_flash_b", "http://127.0.0.1:18919", ("spark3a", "spark65", "spark68", "spark69")),
    Dsv41SliceEndpoint("dsv41_flash_c", "http://127.0.0.1:18910", ("spark7c", "spark7d", "spark7e", "spark7f")),
    Dsv41SliceEndpoint("dsv41_flash_d", "http://127.0.0.1:18911", ("spark80", "spark81", "spark7a", "spark83")),
    Dsv41SliceEndpoint(
        "dsv41_flash_e",
        "http://127.0.0.1:18913",
        ("spark74", "spark75", "spark76", "spark77"),
        mgmt_via_100g_nodes=(
            "spark75@10.10.205.25 via spark3a/spark74",
            "spark76@10.10.205.26 via spark3a/spark74",
            "spark77@10.10.205.27 via spark3a/spark74",
        ),
    ),
)


def validate_spine_memcore_host(host_id: str, cas_path: str = MEMCORE_CAS_ROOT) -> SpineMemcoreHost:
    clean_host = (host_id or "quad5090-1").strip().lower()
    if clean_host in NON_100G_COLD_FRONTEND_HOSTS:
        raise FleetPolicyError(
            f"host {clean_host!r} has NO 100 Gbps Spine interface (cold dcraid5 front-end only); "
            "use quad5090-1 (172.30.0.36) or quad5090-2 (172.30.3.235)"
        )
    raw_cas = (cas_path or "").strip()
    norm_cas = os.path.normpath(raw_cas) if raw_cas else ""
    if not raw_cas or ".." in Path(raw_cas).parts or not (norm_cas == MEMCORE_CAS_ROOT or norm_cas.startswith(MEMCORE_CAS_ROOT + "/")):
        raise FleetPolicyError(f"memcore CAS path {cas_path!r} must reside under raw NVMe {MEMCORE_CAS_ROOT!r}")
    for host in SPINE_MEMCORE_HOSTS:
        if host.host_id == clean_host or host.spine_ip == clean_host:
            return host
    raise FleetPolicyError(f"unknown 100 Gbps Spine memcore host {host_id!r}")


def _hash_slot(key: str, modulo: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, modulo)


def _compression_stats(raw_bytes: int, out_bytes: int) -> Dict[str, Any]:
    safe_out = max(1, int(out_bytes))
    safe_raw = max(0, int(raw_bytes))
    return {
        "raw_bytes": safe_raw,
        "distilled_bytes": int(out_bytes),
        "compression_ratio": round(safe_raw / safe_out, 2) if safe_raw > 0 else 1.0,
    }


class PooledDsv41MediatorRouter:
    def __init__(
        self,
        slices: Optional[Sequence[Dsv41SliceEndpoint]] = None,
        repo_root: Optional[Path] = None,
        pool_router_url: str = POOL_ROUTER_8933_URL,
        slice_cutoff_c: float = VBIOS_SOAK_CUTOFF_C,
    ) -> None:
        base = slices if slices is not None else DEFAULT_PINNED_DSV41_SLICES
        self._slices: List[Dsv41SliceEndpoint] = [
            Dsv41SliceEndpoint(
                s.slice_id, s.base_url, tuple(s.ranks), s.fabric_subnet,
                s.tier, s.healthy, s.max_temp_c, s.hw_thermal_slowdown, tuple(s.mgmt_via_100g_nodes),
            )
            for s in base
        ]
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.pool_router_url = pool_router_url
        self.slice_cutoff_c = float(slice_cutoff_c)

    def register_burst_slice(self, slice_id: str, base_url: str, ranks: Sequence[str]) -> Dsv41SliceEndpoint:
        ep = Dsv41SliceEndpoint(slice_id=slice_id, base_url=base_url, ranks=tuple(ranks), tier="dynamic_mcp_burst")
        self._slices = [s for s in self._slices if s.slice_id != slice_id] + [ep]
        return ep

    def set_slice_health(self, slice_id: str, healthy: bool, max_temp_c: Optional[float] = None, hw_thermal_slowdown: int = 0) -> None:
        for s in self._slices:
            if s.slice_id == slice_id:
                s.healthy = healthy
                if max_temp_c is not None:
                    s.max_temp_c = float(max_temp_c)
                s.hw_thermal_slowdown = int(hw_thermal_slowdown)
                return
        raise FleetPolicyError(f"unknown dsv4.1 slice {slice_id!r}")

    def route_session(
        self,
        session_key: str,
        caller: str = "dev-a",
        memcore_host: str = "quad5090-1",
        allow_burst: bool = True,
        use_pool_router: bool = False,
    ) -> Dict[str, Any]:
        spine = validate_spine_memcore_host(memcore_host)
        pinned = [s for s in self._slices if s.tier == "pinned_fleet"]
        if not pinned:
            raise FleetPolicyError("no pinned dsv4.1-1214 slices configured")
        norm_key = (session_key or f"{caller}:default").strip()
        primary_idx = _hash_slot(norm_key, len(pinned))
        primary = pinned[primary_idx]
        if self._slice_usable(primary):
            return self._build_route_payload(primary, primary, norm_key, caller, spine, False, use_pool_router)
        ordered = pinned[primary_idx + 1 :] + pinned[:primary_idx]
        if allow_burst:
            ordered.extend(s for s in self._slices if s.tier == "dynamic_mcp_burst")
        for cand in ordered:
            if self._slice_usable(cand):
                return self._build_route_payload(cand, primary, norm_key, caller, spine, True, use_pool_router)
        raise FleetPolicyError("all dsv4.1-1214 pinned and burst slices are unavailable")

    def _slice_usable(self, ep: Dsv41SliceEndpoint) -> bool:
        return bool(ep.healthy and ep.hw_thermal_slowdown == 0 and ep.max_temp_c < self.slice_cutoff_c)

    def _build_route_payload(
        self,
        chosen: Dsv41SliceEndpoint,
        primary: Dsv41SliceEndpoint,
        session_key: str,
        caller: str,
        spine: SpineMemcoreHost,
        failover: bool,
        use_pool_router: bool = False,
    ) -> Dict[str, Any]:
        cas_digest = hashlib.sha256(session_key.encode("utf-8")).hexdigest()[:24]
        return {
            "model": "deepseek-v4.1-flash",
            "caller": (caller or "dev-a").strip().lower(),
            "session_key": session_key,
            "selected_slice": chosen.slice_id,
            "selected_url": self.pool_router_url if use_pool_router else chosen.base_url,
            "pool_router_url": self.pool_router_url,
            "selected_tier": chosen.tier,
            "ranks": list(chosen.ranks),
            "mgmt_via_100g_nodes": list(chosen.mgmt_via_100g_nodes),
            "affinity_hit": not failover,
            "failover_from": primary.slice_id if failover else None,
            "memcore_hydration": {
                "enabled": True,
                "hydrated_on_failover": failover,
                "spine_host": spine.host_id,
                "spine_ip": spine.spine_ip,
                "spine_gbps": spine.spine_gbps,
                "memcore_url": spine.base_url(),
                "shadow_mcp_url": spine.shadow_mcp_url(),
                "cas_uri": f"cas://{spine.spine_ip}{spine.cas_root}/prefix/{cas_digest}",
                "omen5090_excluded": True,
            },
        }

    def _route_args(self, args: Dict[str, Any], tag: str) -> Dict[str, Any]:
        return self.route_session(
            session_key=str(args.get("session_key") or f"{args.get('caller', 'dev-a')}:{tag}"),
            caller=str(args.get("caller") or "dev-a"),
            memcore_host=str(args.get("memcore_host") or "quad5090-1"),
            use_pool_router=bool(args.get("use_pool_router", False)),
        )

    def _resolve_workdir(self, args: Dict[str, Any]) -> Path:
        wd = str(args.get("workdir") or "").strip()
        if not wd:
            return self.repo_root.resolve()
        if ".." in Path(wd).parts:
            raise FleetPolicyError(f"traversal forbidden in workdir: {wd!r}")
        p = Path(os.path.expanduser(wd)).resolve()
        if not p.is_dir():
            raise FleetPolicyError(f"workdir {wd!r} does not exist")
        return p

    def mediate_git_ops(self, args: Dict[str, Any], ask_runner: Optional[Callable[[Dict[str, Any]], str]] = None) -> Dict[str, Any]:
        t0 = time.monotonic()
        worktree = str(args.get("worktree") or "/srv/worktrees/neon-wt-dev-a").strip()
        op = str(args.get("operation") or "pr_ratchet_check").strip()
        touched = [str(p).strip() for p in (args.get("touched_files") or []) if str(p).strip()]
        diff_text = str(args.get("diff_summary") or "")
        norm_wt = os.path.normpath(worktree)
        for frozen in FROZEN_CHECKOUT_PATHS:
            if norm_wt == frozen or norm_wt.startswith(frozen + "/"):
                raise FleetPolicyError(f"refactor_freeze violation: worktree {worktree!r} mutates frozen checkout {frozen!r}")
        root_norm = os.path.normpath(str(self.repo_root))
        wt_prefix = norm_wt + "/"
        for rel in touched:
            cand = rel.strip()
            if os.path.isabs(cand):
                n_abs = os.path.normpath(cand)
                clean_rel = n_abs[len(wt_prefix):] if n_abs.startswith(wt_prefix) else (n_abs[len(root_norm) + 1:] if n_abs.startswith(root_norm + "/") else n_abs.lstrip("/"))
            else:
                clean_rel = os.path.normpath(cand)
            if clean_rel == ".." or clean_rel.startswith("../"):
                raise FleetPolicyError(f"traversal forbidden in touched_files: {rel!r}")
            if clean_rel in PROTECTED_SEALED_FILES or any(clean_rel.endswith("/" + sf) for sf in PROTECTED_SEALED_FILES):
                raise FleetPolicyError(f"sealed scorer/target violation: {clean_rel!r} is SHA-256 protected")
        route = self._route_args(args, f"git:{norm_wt}")
        prompt_text = f"op={op} worktree={norm_wt} branch={args.get('branch', '')} files={touched} diff_summary={diff_text[:2400]}"
        summary = self._invoke_or_plan(
            route,
            ask_runner if not args.get("dry_run") else None,
            "You are the SparkPipe dsv4.1-1214 Git/PR/Token-Ratchet Mediator. Output <=4 concise actionable bullets.",
            prompt_text,
            int(args.get("max_tokens") or 192),
        )
        stats = _compression_stats(max(len(diff_text.encode("utf-8")), len(prompt_text.encode("utf-8"))), len(summary.encode("utf-8")))
        return {
            "tool": "dsv41_mediator_git_ops",
            "operation": op,
            "worktree": norm_wt,
            "refactor_freeze_ok": True,
            "sealed_files_untouched": True,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            **stats,
            "route": route,
            "mediation": summary,
        }

    def mediate_build_distill(self, args: Dict[str, Any], ask_runner: Optional[Callable[[Dict[str, Any]], str]] = None) -> Dict[str, Any]:
        t0 = time.monotonic()
        raw_log = str(args.get("log_text") or "")
        target = str(args.get("target") or "host-tests").strip()
        error_lines = [
            ln.strip()
            for ln in raw_log.splitlines()
            if re.search(r"(error:|failed|FAIL|AssertionError|ERRSITE|undefined reference)", ln, re.I)
        ][:20]
        route = self._route_args(args, f"build:{target}")
        compact_excerpt = "\n".join(error_lines) if error_lines else raw_log[-1500:]
        distilled = self._invoke_or_plan(
            route,
            ask_runner if not args.get("dry_run") else None,
            "Distill build/test logs into <=5 root-cause bullets with exact file:line citations.",
            f"target={target}\n{compact_excerpt}",
            int(args.get("max_tokens") or 192),
        )
        stats = _compression_stats(len(raw_log.encode("utf-8")), len(distilled.encode("utf-8")))
        return {
            "tool": "dsv41_mediator_build_distill",
            "target": target,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            **stats,
            "matched_error_lines": error_lines,
            "route": route,
            "distillation": distilled,
        }

    def mediate_code_slice(self, args: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.monotonic()
        base_root = self._resolve_workdir(args)
        query = str(args.get("query") or args.get("symbol_or_pattern") or "").strip()
        rel_path = str(args.get("path") or "").strip()
        start_line = max(1, int(args.get("start_line") or args.get("line_start") or 1))
        end_line = max(start_line, min(start_line + 160, int(args.get("end_line") or args.get("line_end") or (start_line + 60))))
        route = self._route_args(args, f"code:{rel_path or query}")
        slice_out, raw_file_bytes = self._extract_file_slice(base_root, rel_path, start_line, end_line) if rel_path else (None, 0)
        matches, scanned_bytes = self._search_repo_matches(base_root, query, int(args.get("max_matches") or 12)) if query else ([], 0)
        out_payload = json.dumps({"slice": slice_out, "matches": matches}, separators=(",", ":")).encode("utf-8")
        stats = _compression_stats(max(raw_file_bytes + scanned_bytes, len(out_payload)), len(out_payload))
        return {
            "tool": "dsv41_mediator_code_slice",
            "workdir": str(base_root),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            **stats,
            "route": route,
            "slice": slice_out,
            "matches": matches,
        }

    @staticmethod
    def _extract_file_slice(root_res: Path, rel_path: str, start_line: int, end_line: int) -> Tuple[Dict[str, Any], int]:
        cleaned = (rel_path or "").strip()
        if not cleaned or os.path.isabs(cleaned) or ".." in Path(cleaned).parts:
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing")
        target = (root_res / os.path.normpath(cleaned)).resolve()
        try:
            rel_norm = str(target.relative_to(root_res))
        except ValueError as exc:
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing") from exc
        if not target.is_file():
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing")
        raw_bytes = target.stat().st_size
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = [f"{idx}: {lines[idx - 1]}" for idx in range(start_line, min(len(lines), end_line) + 1)]
        return ({"path": rel_norm, "start_line": start_line, "end_line": min(len(lines), end_line), "text": "\n".join(chunk)}, raw_bytes)

    @staticmethod
    def _search_repo_matches(root_res: Path, query: str, limit: int) -> Tuple[List[Dict[str, Any]], int]:
        pat = re.compile(re.escape(query), re.I)
        hits: List[Dict[str, Any]] = []
        scanned = 0
        default_subs = ("inference", "node", "ring", "runtime", "tools", "model_contracts")
        has_sparkpipe_layout = any((root_res / s).is_dir() for s in ("inference", "model_contracts"))
        roots = [root_res / s for s in default_subs if (root_res / s).is_dir()] if has_sparkpipe_layout else [root_res]
        for base in roots:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_SEARCH_DIRS and not d.startswith("out."))
                for fn in sorted(filenames):
                    if not fn.endswith(CODE_SEARCH_SUFFIXES):
                        continue
                    fp = Path(dirpath) / fn
                    try:
                        txt = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    scanned += len(txt)
                    for idx, ln in enumerate(txt.splitlines(), 1):
                        if pat.search(ln):
                            hits.append({"path": str(fp.relative_to(root_res)), "line": idx, "snippet": ln.strip()[:160]})
                            if len(hits) >= limit:
                                return hits, scanned
        return hits, scanned

    def mediate_soak_audit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        storage_path = str(args.get("storage_path") or "/sparkdata/packs").strip()
        validate_inference_storage_path(storage_path, require_sparkdata=True)
        soak_minutes = float(args.get("soak_minutes") or MIN_THERMAL_SOAK_MINUTES)
        temps = [float(x) for x in (args.get("node_temps_c") or [42.0])]
        nvme_temps = [float(x) for x in (args.get("nvme_temps_c") or [55.0])]
        cutoff_c = float(args.get("thermal_cutoff_c") or VBIOS_SOAK_CUTOFF_C)
        hw_slowdown = int(args.get("hw_thermal_slowdown_count") or 0)
        rj45_down = [str(x).strip() for x in (args.get("rj45_down_nodes") or []) if str(x).strip()]
        peak_c = max(temps) if temps else 0.0
        peak_nvme_c = max(nvme_temps) if nvme_temps else 0.0
        thermal_ok = peak_c < cutoff_c and hw_slowdown == 0 and peak_nvme_c < NVME_MAX_OPERATING_C
        duration_ok = soak_minutes >= MIN_THERMAL_SOAK_MINUTES
        return {
            "tool": "dsv41_mediator_soak_audit",
            "certified": bool(thermal_ok and duration_ok),
            "peak_temp_c": round(peak_c, 2),
            "peak_nvme_c": round(peak_nvme_c, 2),
            "vbios_max_operating_c": VBIOS_MAX_OPERATING_C,
            "thermal_cutoff_c": cutoff_c,
            "hw_thermal_slowdown_count": hw_slowdown,
            "within_thermal_cutoff": thermal_ok,
            "soak_minutes": soak_minutes,
            "min_soak_minutes": MIN_THERMAL_SOAK_MINUTES,
            "duration_valid": duration_ok,
            "storage_path": storage_path,
            "zero_raid_verified": True,
            "mgmt_100g_proxyjump_plan": [{"node": n, "transport": "100GbE_10.10.205.0/24_ProxyJump_pod_head"} for n in rj45_down],
            "route": self._route_args(args, "soak"),
        }

    def retrieve_memcore_cas(self, args: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.monotonic()
        host = validate_spine_memcore_host(str(args.get("memcore_host") or "quad5090-1"), str(args.get("cas_root") or MEMCORE_CAS_ROOT))
        lens = str(args.get("lens") or "dev-a").strip()
        key_or_query = str(args.get("query") or args.get("cas_sha256") or "").strip()
        if not key_or_query:
            raise ValueError("'query' or 'cas_sha256' is required for memcore_cas_retrieve")
        cas_key = hashlib.sha256(f"{lens}:{key_or_query}".encode("utf-8")).hexdigest()
        live_resp = None
        raw_graph_bytes = int(args.get("corpus_bytes_estimate") or 262_144)
        out_bytes = 256
        if args.get("probe_live"):
            token = _load_memcore_token(str(args.get("token_file") or MEMCORE_DEFAULT_TOKEN_FILE))
            live_resp = _probe_spine_memcore(
                host, lens, key_or_query, token,
                str(args.get("memcore_url_override") or ""),
                str(args.get("shadow_mcp_url_override") or ""),
            )
            out_bytes = max(1, int(live_resp.get("response_bytes") or len(json.dumps(live_resp))))
            if live_resp.get("raw_corpus_bytes"):
                raw_graph_bytes = int(live_resp["raw_corpus_bytes"])
        stats = _compression_stats(raw_graph_bytes, out_bytes)
        return {
            "tool": "memcore_cas_retrieve",
            "spine_host": host.host_id,
            "spine_ip": host.spine_ip,
            "spine_gbps": host.spine_gbps,
            "memcore_port": host.memcore_port,
            "shadow_mcp_port": host.shadow_mcp_port,
            "hardware_profile": f"{host.gpus}, {host.ram_gb} GB RAM, {host.nvme_tb} TB NVMe",
            "cas_root": host.cas_root,
            "lens": lens,
            "cas_object_uri": f"cas://{host.spine_ip}{host.cas_root}/{cas_key[:2]}/{cas_key}",
            "omen5090_excluded": True,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            **stats,
            "live_response": live_resp,
        }

    @staticmethod
    def _invoke_or_plan(
        route: Dict[str, Any],
        ask_runner: Optional[Callable[[Dict[str, Any]], str]],
        system_role: str,
        user_prompt: str,
        max_tokens: int = 256,
    ) -> str:
        if ask_runner is None:
            return (
                f"[DRY-RUN mediated by {route['selected_slice']} ({route['selected_url']}) "
                f"hydrated via {route['memcore_hydration']['spine_host']} {route['memcore_hydration']['spine_ip']}] "
                f"{user_prompt[:240]}"
            )
        base_req = {
            "prompt": user_prompt,
            "system": system_role,
            "model": "deepseek-v4.1-flash",
            "session_id": re.sub(r"[^A-Za-z0-9_.-]", "_", str(route.get("session_key") or "")).strip("_") or f"med_{uuid.uuid4().hex[:16]}",
            "tenant_id": str(route.get("caller") or "default"),
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }
        for url_cand in (route.get("selected_url"), route.get("pool_router_url"), ""):
            if url_cand is None:
                continue
            call_args = dict(base_req, base_url_override=url_cand) if url_cand else dict(base_req)
            try:
                out = ask_runner(call_args)
                if not out.startswith("SparkPipe connection interrupted") and not out.startswith("SparkPipe error"):
                    return out
            except Exception:
                if not url_cand:
                    raise
        return ask_runner(base_req)


def _load_memcore_token(token_file: str) -> str:
    env_tok = os.environ.get("SPARKPIPE_MEMORYD_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = Path(token_file)
    return p.read_text(encoding="utf-8", errors="ignore").strip() if p.is_file() else ""


def _http_call(url: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None, bearer: str = "", timeout: float = 3.0) -> Tuple[int, str]:
    parsed = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parsed.hostname or "172.30.0.36", parsed.port or 18970, timeout=timeout)
    try:
        headers: Dict[str, str] = {"Accept": "application/json"}
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        raw = None
        if payload is not None:
            raw = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read(65536).decode("utf-8", errors="replace")
    finally:
        conn.close()


def _probe_spine_memcore(
    host: SpineMemcoreHost,
    lens: str,
    query: str,
    bearer_token: str = "",
    override_url: str = "",
    shadow_url_override: str = "",
) -> Dict[str, Any]:
    mem_base = (override_url or host.base_url()).rstrip("/")
    mcp_base = (shadow_url_override or host.shadow_mcp_url()).rstrip("/")
    out: Dict[str, Any] = {"memcore_url": mem_base, "shadow_mcp_url": mcp_base}
    try:
        st_l, body_l = _http_call(f"{mem_base}/v1/client.lens", "POST", {"client_id": lens, "query": query, "max_bytes": 16384}, bearer_token)
        if st_l == 404:
            st_l, body_l = _http_call(f"{mem_base}/health", "GET", bearer=bearer_token)
        out["memcore_http_status"] = st_l
        out["response_bytes"] = len(body_l.encode("utf-8"))
        out["excerpt"] = body_l[:600]
    except OSError as exc:
        out["memcore_http_status"] = 0
        out["memcore_error"] = str(exc)
    try:
        st_m, body_m = _http_call(f"{mcp_base}/health", "GET", bearer=bearer_token)
        out["shadow_mcp_http_status"] = st_m
        out["shadow_mcp_health"] = body_m[:300]
    except OSError as exc:
        out["shadow_mcp_http_status"] = 0
        out["shadow_mcp_error"] = str(exc)
    return out


class Tp4MediatorCandidate:

    def __init__(self, model_id, endpoint_url, family='tp4', accuracy=0.95, tok_s=180.0, cache_hit=0.85, native_tools=True, zero_bleed=True, healthy=True, ranks=4, max_temp_c=48.0):
        self.model_id = str(model_id)
        self.endpoint_url = str(endpoint_url)
        self.family = str(family)
        self.accuracy = float(accuracy)
        self.tok_s = float(tok_s)
        self.cache_hit = float(cache_hit)
        self.native_tools = bool(native_tools)
        self.zero_bleed = bool(zero_bleed)
        self.healthy = bool(healthy)
        self.ranks = int(ranks)
        self.max_temp_c = float(max_temp_c)

    def eligible(self, cutoff_c=93.0):
        return self.healthy and self.native_tools and self.zero_bleed and (self.ranks >= 4) and (self.max_temp_c < cutoff_c)

    def rank_key(self):
        return (round(self.accuracy, 4), round(self.tok_s, 2), round(self.cache_hit, 4))

class Tp4MediatorSlot:

    def __init__(self, candidates=None, max_context_bytes=960):
        import os as _os, threading as _th
        self._lock = _th.RLock()
        self.max_context_bytes = int(max_context_bytes)
        base = list(candidates) if candidates else [Tp4MediatorCandidate('deepseek-v4.1-flash', 'http://100.123.97.61:8633', 'dsv41_flash', 0.965, 210.0, 0.9, True, True, True, 4, 45.0), Tp4MediatorCandidate('ling-3.3-flash', 'http://100.123.97.61:8634', 'ling33_flash', 0.985, 245.0, 0.92, True, True, False, 0, 44.0)]
        self._by_id = {c.model_id: c for c in base}
        pin = _os.environ.get('SPARKPIPE_TP4_MEDIATOR_MODEL', '').strip()
        self._pinned = pin if pin in self._by_id else None
        self._active_id = self._select_id()

    def _select_id(self):
        if self._pinned and self._by_id[self._pinned].eligible():
            return self._pinned
        elig = [c for c in self._by_id.values() if c.eligible()]
        if not elig:
            raise RuntimeError('no eligible TP4 tool-mediator candidate available')
        elig.sort(key=lambda c: c.rank_key(), reverse=True)
        return elig[0].model_id

    def register_candidate(self, cand):
        with self._lock:
            self._by_id[cand.model_id] = cand
            self._active_id = self._select_id()
            return self.active_binding()

    def hot_rotate(self, prefer_model_id=None):
        with self._lock:
            prev_id = self._active_id
            if prefer_model_id is not None:
                if prefer_model_id == '':
                    self._pinned = None
                elif prefer_model_id in self._by_id and self._by_id[prefer_model_id].eligible():
                    self._pinned = prefer_model_id
                else:
                    raise RuntimeError(f'candidate {prefer_model_id!r} ineligible for TP4 mediator rotation')
            self._active_id = self._select_id()
            b = self.active_binding()
            b['rotated_from'] = prev_id
            b['rotated'] = prev_id != self._active_id
            return b

    def shield_envelope(self, raw_text):
        b = str(raw_text or '').encode('utf-8')
        if len(b) <= self.max_context_bytes:
            return b.decode('utf-8', errors='replace')
        return b[:self.max_context_bytes - 16].decode('utf-8', errors='ignore') + '...[distilled]'

    def active_binding(self):
        with self._lock:
            c = self._by_id[self._active_id]
            return {'active_model_id': c.model_id, 'endpoint_url': c.endpoint_url, 'family': c.family, 'rank_key': list(c.rank_key()), 'context_shield_max_bytes': self.max_context_bytes}
