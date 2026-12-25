#!/usr/bin/env python3
"""Pooled dsv4.1-1214 Tool-Mediator & Spine memcore CAS MCP Router.

Implements the approved SparkPipe 100 Gbps Spine architecture for all 6 devs
and the manager:
  - Spine-resident C11 `memcore` (`:18970`) + Shadow Manager MCP (`:18971`) +
    Raw NVMe CAS (`/srv/memcore-cas`) hosted on `quad5090-1` (`172.30.0.36`)
    and `quad5090-2` (`172.30.3.235`) — each with 256 GB RAM, 32 TB NVMe, and
    4x RTX 5090 on the 100 Gbps Spine.
  - Explicit exclusion of `omen5090` (cold `dcraid5` front-end without 100 Gbps)
    from Spine `memcore`, CAS hydration, and 100 Gbps KV data paths.
  - Stateless `deepseek-v4.1-flash-1214` TP4 Spark pool (`rtx5090:8633` across
    4x TP4 slices `:18919`, `:18910`, `:18911`, `:18913` = 16 Sparks + dynamic
    burst onto shared MCP fleets) with soft session-hash affinity for warm GPU
    prefix KV cache and instant stateless failover/hydration from `quad5090-1/2`
    `memcore` over the 100 Gbps Spine.
  - Five `dsv4.1`-mediated MCP tools for all 6 devs (`dev-a`..`dev-f`) and the
    manager: git/PR/rebase/token-ratchet ops, remote build/test distillation,
    codebase semantic search/slice, hardware/VBIOS soak audit, and `memcore`
    lens/CAS retrieval, with byte-level compression ratio and latency telemetry.
"""
from __future__ import annotations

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
POOL_ROUTER_8633_URL: str = "http://100.123.97.61:8633"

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
    "manager",
    "dev-a",
    "dev-b",
    "dev-c",
    "dev-d",
    "dev-e",
    "dev-f",
)


@dataclass(frozen=True)
class SpineMemcoreHost:
    """100 Gbps Spine-resident C11 memcore (:18970) + MCP (:18971) + NVMe CAS host."""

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
    """Represents one TP4 (4-Spark) stateless deepseek-v4.1-flash-1214 slice."""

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
    Dsv41SliceEndpoint(
        slice_id="dsv41_flash_b",
        base_url="http://127.0.0.1:18919",
        ranks=("spark3a", "spark65", "spark68", "spark69"),
    ),
    Dsv41SliceEndpoint(
        slice_id="dsv41_flash_c",
        base_url="http://127.0.0.1:18910",
        ranks=("spark7c", "spark7d", "spark7e", "spark7f"),
    ),
    Dsv41SliceEndpoint(
        slice_id="dsv41_flash_d",
        base_url="http://127.0.0.1:18911",
        ranks=("spark80", "spark81", "spark7a", "spark83"),
    ),
    Dsv41SliceEndpoint(
        slice_id="dsv41_flash_e",
        base_url="http://127.0.0.1:18913",
        ranks=("spark74", "spark75", "spark76", "spark77"),
        mgmt_via_100g_nodes=(
            "spark75@10.10.205.25 via spark3a/spark74",
            "spark76@10.10.205.26 via spark3a/spark74",
            "spark77@10.10.205.27 via spark3a/spark74",
        ),
    ),
)


def validate_spine_memcore_host(host_id: str, cas_path: str = MEMCORE_CAS_ROOT) -> SpineMemcoreHost:
    """Ensure memcore/CAS host is on the 100 Gbps Spine and never on omen5090 or RAID."""
    clean_host = (host_id or "quad5090-1").strip().lower()
    if clean_host in NON_100G_COLD_FRONTEND_HOSTS:
        raise FleetPolicyError(
            f"host {clean_host!r} has NO 100 Gbps Spine interface (cold dcraid5 front-end only); "
            "use quad5090-1 (172.30.0.36) or quad5090-2 (172.30.3.235)"
        )
    raw_cas = (cas_path or "").strip()
    norm_cas = os.path.normpath(raw_cas) if raw_cas else ""
    if not raw_cas or ".." in Path(raw_cas).parts or not (norm_cas == MEMCORE_CAS_ROOT or norm_cas.startswith(MEMCORE_CAS_ROOT + "/")):
        raise FleetPolicyError(
            f"memcore CAS path {cas_path!r} must reside under raw NVMe {MEMCORE_CAS_ROOT!r}"
        )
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
    """Soft session-hash router across stateless dsv4.1-1214 TP4 slices + Spine memcore."""

    def __init__(
        self,
        slices: Optional[Sequence[Dsv41SliceEndpoint]] = None,
        repo_root: Optional[Path] = None,
        pool_router_url: str = POOL_ROUTER_8633_URL,
        slice_cutoff_c: float = VBIOS_SOAK_CUTOFF_C,
    ) -> None:
        base = slices if slices is not None else DEFAULT_PINNED_DSV41_SLICES
        self._slices: List[Dsv41SliceEndpoint] = [
            Dsv41SliceEndpoint(
                slice_id=s.slice_id,
                base_url=s.base_url,
                ranks=tuple(s.ranks),
                fabric_subnet=s.fabric_subnet,
                tier=s.tier,
                healthy=s.healthy,
                max_temp_c=s.max_temp_c,
                hw_thermal_slowdown=s.hw_thermal_slowdown,
                mgmt_via_100g_nodes=tuple(s.mgmt_via_100g_nodes),
            )
            for s in base
        ]
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.pool_router_url = pool_router_url
        self.slice_cutoff_c = float(slice_cutoff_c)

    def register_burst_slice(
        self, slice_id: str, base_url: str, ranks: Sequence[str]
    ) -> Dsv41SliceEndpoint:
        ep = Dsv41SliceEndpoint(
            slice_id=slice_id,
            base_url=base_url,
            ranks=tuple(ranks),
            tier="dynamic_mcp_burst",
        )
        self._slices = [s for s in self._slices if s.slice_id != slice_id] + [ep]
        return ep

    def set_slice_health(
        self,
        slice_id: str,
        healthy: bool,
        max_temp_c: Optional[float] = None,
        hw_thermal_slowdown: int = 0,
    ) -> None:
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
        """Select warm-prefix TP4 slice via soft session-hash with instant Spine failover."""
        spine = validate_spine_memcore_host(memcore_host)
        pinned = [s for s in self._slices if s.tier == "pinned_fleet"]
        if not pinned:
            raise FleetPolicyError("no pinned dsv4.1-1214 slices configured")
        norm_key = (session_key or f"{caller}:default").strip()
        primary_idx = _hash_slot(norm_key, len(pinned))
        primary = pinned[primary_idx]
        if self._slice_usable(primary):
            return self._build_route_payload(
                chosen=primary,
                primary=primary,
                session_key=norm_key,
                caller=caller,
                spine=spine,
                failover=False,
                use_pool_router=use_pool_router,
            )
        ordered = pinned[primary_idx + 1 :] + pinned[:primary_idx]
        if allow_burst:
            ordered.extend(s for s in self._slices if s.tier == "dynamic_mcp_burst")
        for cand in ordered:
            if self._slice_usable(cand):
                return self._build_route_payload(
                    chosen=cand,
                    primary=primary,
                    session_key=norm_key,
                    caller=caller,
                    spine=spine,
                    failover=True,
                    use_pool_router=use_pool_router,
                )
        raise FleetPolicyError("all dsv4.1-1214 pinned and burst slices are unavailable")

    def _slice_usable(self, ep: Dsv41SliceEndpoint) -> bool:
        return bool(
            ep.healthy
            and ep.hw_thermal_slowdown == 0
            and ep.max_temp_c < self.slice_cutoff_c
        )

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
        target_url = self.pool_router_url if use_pool_router else chosen.base_url
        return {
            "model": "deepseek-v4.1-flash",
            "caller": (caller or "dev-a").strip().lower(),
            "session_key": session_key,
            "selected_slice": chosen.slice_id,
            "selected_url": target_url,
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

    def mediate_git_ops(
        self,
        args: Dict[str, Any],
        ask_runner: Optional[Callable[[Dict[str, Any]], str]] = None,
    ) -> Dict[str, Any]:
        """Validate refactor_freeze + sealed files and run dsv4.1-mediated git/PR/ratchet ops."""
        t0 = time.monotonic()
        worktree = str(args.get("worktree") or "/tmp/neon-wt-dev-a").strip()
        op = str(args.get("operation") or "pr_ratchet_check").strip()
        touched = [str(p).strip() for p in (args.get("touched_files") or []) if str(p).strip()]
        diff_text = str(args.get("diff_summary") or "")
        norm_wt = os.path.normpath(worktree)
        for frozen in FROZEN_CHECKOUT_PATHS:
            if norm_wt == frozen or norm_wt.startswith(frozen + "/"):
                raise FleetPolicyError(
                    f"refactor_freeze violation: worktree {worktree!r} mutates frozen checkout {frozen!r}"
                )
        root_norm = os.path.normpath(str(self.repo_root))
        wt_prefix = norm_wt + "/"
        for rel in touched:
            cand = rel.strip()
            if os.path.isabs(cand):
                n_abs = os.path.normpath(cand)
                clean_rel = n_abs[len(wt_prefix):] if n_abs.startswith(wt_prefix) else (n_abs[len(root_norm)+1:] if n_abs.startswith(root_norm + "/") else n_abs.lstrip("/"))
            else:
                clean_rel = os.path.normpath(cand)
            if clean_rel == ".." or clean_rel.startswith("../"):
                raise FleetPolicyError(f"traversal forbidden in touched_files: {rel!r}")
            if clean_rel in PROTECTED_SEALED_FILES or any(clean_rel.endswith("/" + sf) for sf in PROTECTED_SEALED_FILES):
                raise FleetPolicyError(f"sealed scorer/target violation: {clean_rel!r} is SHA-256 protected")
        route = self._route_args(args, f"git:{norm_wt}")
        prompt_text = (
            f"op={op} worktree={norm_wt} branch={args.get('branch', '')} "
            f"files={touched} diff_summary={diff_text[:2400]}"
        )
        summary = self._invoke_or_plan(
            route=route,
            ask_runner=ask_runner if not args.get("dry_run") else None,
            system_role="You are the SparkPipe dsv4.1-1214 Git/PR/Token-Ratchet Mediator. Output <=4 concise actionable bullets.",
            user_prompt=prompt_text,
            max_tokens=int(args.get("max_tokens") or 192),
        )
        raw_b = max(len(diff_text.encode("utf-8")), len(prompt_text.encode("utf-8")))
        stats = _compression_stats(raw_b, len(summary.encode("utf-8")))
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

    def mediate_build_distill(
        self,
        args: Dict[str, Any],
        ask_runner: Optional[Callable[[Dict[str, Any]], str]] = None,
    ) -> Dict[str, Any]:
        """Distill verbose build/CI/test output into ultra-lean root-cause lines via dsv4.1."""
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
            route=route,
            ask_runner=ask_runner if not args.get("dry_run") else None,
            system_role="Distill build/test logs into <=5 root-cause bullets with exact file:line citations.",
            user_prompt=f"target={target}\n{compact_excerpt}",
            max_tokens=int(args.get("max_tokens") or 192),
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
        """Perform bounded semantic/regex search and exact line-slice extraction inside repo_root."""
        t0 = time.monotonic()
        query = str(args.get("query") or "").strip()
        rel_path = str(args.get("path") or "").strip()
        start_line = max(1, int(args.get("start_line") or 1))
        end_line = max(start_line, min(start_line + 160, int(args.get("end_line") or (start_line + 60))))
        route = self._route_args(args, f"code:{rel_path or query}")
        slice_out, raw_file_bytes = (
            self._extract_file_slice(rel_path, start_line, end_line) if rel_path else (None, 0)
        )
        matches, scanned_bytes = (
            self._search_repo_matches(query, int(args.get("max_matches") or 12)) if query else ([], 0)
        )
        out_payload = json.dumps({"slice": slice_out, "matches": matches}, separators=(",", ":")).encode("utf-8")
        stats = _compression_stats(max(raw_file_bytes + scanned_bytes, len(out_payload)), len(out_payload))
        return {
            "tool": "dsv41_mediator_code_slice",
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            **stats,
            "route": route,
            "slice": slice_out,
            "matches": matches,
        }

    def _extract_file_slice(self, rel_path: str, start_line: int, end_line: int) -> Tuple[Dict[str, Any], int]:
        cleaned = (rel_path or "").strip()
        if not cleaned or os.path.isabs(cleaned) or ".." in Path(cleaned).parts:
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing")
        root_res = self.repo_root.resolve()
        target = (root_res / os.path.normpath(cleaned)).resolve()
        try:
            rel_path = str(target.relative_to(root_res))
        except ValueError as exc:
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing") from exc
        if not target.is_file():
            raise FleetPolicyError(f"path {rel_path!r} is outside repo_root or missing")
        raw_bytes = target.stat().st_size
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = [
            f"{idx}: {lines[idx - 1]}"
            for idx in range(start_line, min(len(lines), end_line) + 1)
        ]
        return (
            {
                "path": rel_path,
                "start_line": start_line,
                "end_line": min(len(lines), end_line),
                "text": "\n".join(chunk),
            },
            raw_bytes,
        )

    def _search_repo_matches(self, query: str, limit: int) -> Tuple[List[Dict[str, Any]], int]:
        pat = re.compile(re.escape(query), re.I)
        hits: List[Dict[str, Any]] = []
        scanned = 0
        for sub in ("inference", "node", "ring", "runtime", "tools", "model_contracts"):
            base = self.repo_root / sub
            if not base.is_dir():
                continue
            for fp in sorted(base.rglob("*")):
                if not fp.is_file() or fp.suffix not in (".c", ".h", ".py", ".json", ".sh"):
                    continue
                txt = fp.read_text(encoding="utf-8", errors="replace")
                scanned += len(txt)
                for idx, ln in enumerate(txt.splitlines(), 1):
                    if pat.search(ln):
                        hits.append(
                            {
                                "path": str(fp.relative_to(self.repo_root)),
                                "line": idx,
                                "snippet": ln.strip()[:160],
                            }
                        )
                        if len(hits) >= limit:
                            return hits, scanned
        return hits, scanned

    def mediate_soak_audit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Audit GB10 VBIOS thermal soak (<93 C cutoff / 95 C T.limit, 0 hw slowdown, >=60 min), Zero-RAID, and 100G mgmt."""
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
        route = self._route_args(args, "soak")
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
            "mgmt_100g_proxyjump_plan": [
                {"node": n, "transport": "100GbE_10.10.205.0/24_ProxyJump_pod_head"}
                for n in rj45_down
            ],
            "route": route,
        }

    def retrieve_memcore_cas(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Query Spine-resident C11 memcore (:18970/:18971) & Raw NVMe CAS (/srv/memcore-cas) on quad5090-1/2."""
        t0 = time.monotonic()
        host = validate_spine_memcore_host(
            str(args.get("memcore_host") or "quad5090-1"),
            str(args.get("cas_root") or MEMCORE_CAS_ROOT),
        )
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
                host=host,
                lens=lens,
                query=key_or_query,
                bearer_token=token,
                override_url=str(args.get("memcore_url_override") or ""),
                shadow_url_override=str(args.get("shadow_mcp_url_override") or ""),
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
        try:
            return ask_runner(
                {
                    "prompt": user_prompt,
                    "system": system_role,
                    "model": "deepseek-v4.1-flash",
                    "base_url_override": route["selected_url"],
                    "max_tokens": max_tokens,
                    "temperature": 0.1,
                }
            )
        except Exception:
            if route.get("pool_router_url") and route["pool_router_url"] != route["selected_url"]:
                return ask_runner(
                    {
                        "prompt": user_prompt,
                        "system": system_role,
                        "model": "deepseek-v4.1-flash",
                        "base_url_override": route["pool_router_url"],
                        "max_tokens": max_tokens,
                        "temperature": 0.1,
                    }
                )
            raise


def _load_memcore_token(token_file: str) -> str:
    env_tok = os.environ.get("SPARKPIPE_MEMORYD_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = Path(token_file)
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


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
        path = parsed.path or "/"
        if parsed.query:
            path += f"?{parsed.query}"
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        body = resp.read(65536).decode("utf-8", errors="replace")
        return resp.status, body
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
        st_l, body_l = _http_call(
            f"{mem_base}/v1/client.lens",
            method="POST",
            payload={"client_id": lens, "query": query, "max_bytes": 16384},
            bearer=bearer_token,
        )
        if st_l == 404:
            st_l, body_l = _http_call(f"{mem_base}/health", method="GET", bearer=bearer_token)
        out["memcore_http_status"] = st_l
        out["response_bytes"] = len(body_l.encode("utf-8"))
        out["excerpt"] = body_l[:600]
    except OSError as exc:
        out["memcore_http_status"] = 0
        out["memcore_error"] = str(exc)
    try:
        st_m, body_m = _http_call(f"{mcp_base}/health", method="GET", bearer=bearer_token)
        out["shadow_mcp_http_status"] = st_m
        out["shadow_mcp_health"] = body_m[:300]
    except OSError as exc:
        out["shadow_mcp_http_status"] = 0
        out["shadow_mcp_error"] = str(exc)
    return out
