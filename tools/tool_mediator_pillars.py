#!/usr/bin/env python3
"""Authoritative Six-Pillar enforcement primitives for CI, Fleet Lanes & Tool-Mediator MCP.

Implements zero-ambiguity contracts for E33 (I33), E34 (I34), F7..F11, T13, and X8.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Tuple

MAX_MCP_CONTENT_BYTES: int = 16 * 1024 * 1024
MAX_DIGEST_BYTES: int = 960
LENOVO9_MAX_PREFILL_TOKENS: int = 32_768
SHA40_HEX_LEN: int = 40
SHA256_HEX_LEN: int = 64
MIN_ELASTIC_FLEETS: int = 1
MAX_ELASTIC_FLEETS: int = 32
SPARKS_PER_FLEET: int = 16
LANES_PER_FLEET: int = 32
MAX_ENGRAM_VAULT_BYTES: int = 2 * 1024**5

FLEET5_PROTECTED_NODES: Tuple[str, ...] = (
    tuple(f"spark5{i:x}" for i in range(16)) + ("fleet5", "kllm-5.4-fleet5")
)
READONLY_OPS: Tuple[str, ...] = ("health_probe", "telemetry_read", "status_read")
METAL_WORKLOADS: Tuple[str, ...] = ("skl2_metal_qual", "roofline_bench")
PLANEC_WORKLOADS: Tuple[str, ...] = ("lean4", "rocq9", "bv_smt", "asan_ubsan_tsan", "plane_c_formal")
FROZEN_CHECKOUT_PREFIXES: Tuple[str, ...] = (
    "/opt/sparkpipe",
    "/srv/workspace/",
    "/Users/mac/",
)


def _is_lower_hex(val: str, expected_len: int) -> bool:
    if not isinstance(val, str) or len(val) != expected_len:
        return False
    return all(ch in "0123456789abcdef" for ch in val)


def normalize_repo_url(raw_url: str) -> str:
    cleaned = str(raw_url or "").strip().rstrip("/")
    return re.sub(r"/+\.git$", ".git", cleaned)


def quantile_ms(samples: Iterable[float], q: float) -> float:
    ordered = sorted(float(x) for x in samples if float(x) >= 0.0)
    if not ordered:
        return 0.0
    pos = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(ordered[pos], 2)


def spark_manifest_verify_digest(
    commit_sha: str,
    dirty_count: int,
    link_count: int,
    expected_sha256: str,
    actual_sha256: str,
) -> Dict[str, Any]:
    if not _is_lower_hex(commit_sha, SHA40_HEX_LEN):
        return {"ok": False, "reason": "bad_commit_sha", "invariant": "E33"}
    if not isinstance(dirty_count, int) or dirty_count != 0:
        return {"ok": False, "reason": "dirty_worktree", "invariant": "E33"}
    if not isinstance(link_count, int) or link_count != 0:
        return {"ok": False, "reason": "link_violation", "invariant": "E33"}
    if not _is_lower_hex(expected_sha256, SHA256_HEX_LEN) or expected_sha256 != actual_sha256:
        return {"ok": False, "reason": "manifest_digest_mismatch", "invariant": "E33"}
    return {"ok": True, "reason": "verified", "invariant": "E33", "commit_sha": commit_sha}


def spark_ci_verify_dual_gates(
    target_sha: str,
    ci_sha: str,
    ci_passed: bool,
    hw_sha: str,
    hw_passed: bool,
) -> Dict[str, Any]:
    if not _is_lower_hex(target_sha, SHA40_HEX_LEN):
        return {"rollout_allowed": False, "reason": "bad_target_sha", "invariant": "E34"}
    ci_ok = (ci_passed is True) and (ci_sha == target_sha)
    hw_ok = (hw_passed is True) and (hw_sha == target_sha)
    if not ci_ok or not hw_ok:
        reason = "dual_gate_incomplete" if (ci_ok or hw_ok) else "both_gates_failed"
        return {
            "ci_ok": ci_ok, "hw_ok": hw_ok, "invariant": "E34",
            "reason": reason, "rollout_allowed": False,
        }
    return {
        "ci_ok": True, "hw_ok": True, "invariant": "E34",
        "reason": "dual_gates_green", "rollout_allowed": True,
    }


def fleet_policy_check_protected_lanes(
    target_node: str,
    op_kind: str,
    prefill_tokens: int = 0,
) -> Dict[str, Any]:
    node = (target_node or "").strip().lower()
    op = (op_kind or "").strip().lower()
    if not node or not op or not isinstance(prefill_tokens, int) or prefill_tokens < 0:
        return {"allowed": False, "reason": "invalid_lane_request", "invariant": "F7"}
    if node in FLEET5_PROTECTED_NODES and op not in READONLY_OPS:
        return {"allowed": False, "reason": "fleet5_production_fenced", "invariant": "F7"}
    if node in ("lenovo9", "fleet_b") and prefill_tokens > LENOVO9_MAX_PREFILL_TOKENS:
        return {"allowed": False, "reason": "lenovo9_prefill_ceiling_exceeded", "invariant": "F7"}
    return {"allowed": True, "reason": "lane_policy_ok", "invariant": "F7"}


def fleet_m5u_schedule_partition(node_name: str, workload_class: str) -> Dict[str, Any]:
    node = (node_name or "").strip().lower()
    wcls = (workload_class or "").strip().lower()
    if not node.startswith("m5u") or not node[3:].isdigit():
        return {"allowed": False, "reason": "invalid_m5u_node", "invariant": "F8"}
    idx = int(node[3:])
    if idx in (0, 1):
        ok = wcls in METAL_WORKLOADS
        rsn = "metal_ok" if ok else "m5u_metal_reserved"
        return {"allowed": ok, "reason": rsn, "partition": "metal", "invariant": "F8"}
    if 2 <= idx <= 7:
        ok = wcls in PLANEC_WORKLOADS
        rsn = "planec_ok" if ok else "m5u_planec_reserved"
        return {"allowed": ok, "reason": rsn, "partition": "plane_c", "invariant": "F8"}
    return {"allowed": False, "reason": "m5u_index_out_of_range", "invariant": "F8"}


def _is_frozen_target(path_str: str) -> bool:
    norm = (path_str or "").strip().rstrip("/")
    for pref in FROZEN_CHECKOUT_PREFIXES:
        base = pref.rstrip("/")
        if norm == base or norm.startswith(base + "/"):
            return True
    return False


def mcp_mediator_dispatch_audited(
    req: Mapping[str, Any],
    replay_cache: MutableMapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    caller = str(req.get("caller_id") or "").strip()
    tool = str(req.get("tool_name") or "").strip()
    nonce = str(req.get("request_nonce") or "").strip()
    clen = req.get("content_length", 0)
    if not caller or not tool or not nonce or req.get("lease_valid") is not True:
        return {"ok": False, "reason": "unauthorized_or_missing_identity", "invariant": "F9"}
    if not isinstance(clen, int) or clen < 0 or clen > MAX_MCP_CONTENT_BYTES:
        return {"ok": False, "reason": "content_length_out_of_bounds", "invariant": "F9"}
    target_path = str(req.get("target_path") or "").strip()
    if bool(req.get("mutating", True)) and _is_frozen_target(target_path):
        return {"ok": False, "reason": "refactor_freeze_protected", "invariant": "F9"}
    key = f"{caller}:{tool}:{nonce}"
    if key in replay_cache:
        cached = dict(replay_cache[key])
        cached["replayed"] = True
        return cached
    repo_url = normalize_repo_url(str(req.get("repo_url") or ""))
    canon_obj = {"caller": caller, "clen": clen, "nonce": nonce, "repo": repo_url, "tool": tool}
    canon = json.dumps(canon_obj, sort_keys=True)
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    receipt = {
        "invariant": "F9", "ok": True, "receipt_sha256": digest,
        "replayed": False, "repo_url": repo_url,
    }
    replay_cache[key] = dict(receipt)
    return receipt


def mcp_shadow_manager_emit_digest(
    prev_totals: Mapping[str, int],
    curr_totals: Mapping[str, int],
    latencies_ms: Tuple[float, ...],
    receipt_uri: str,
) -> str:
    p_calls = max(0, int(prev_totals.get("calls", 0)))
    p_errs = max(0, int(prev_totals.get("errors", 0)))
    c_calls = max(p_calls, int(curr_totals.get("calls", 0)))
    c_errs = max(p_errs, int(curr_totals.get("errors", 0)))
    p50 = quantile_ms(latencies_ms, 0.50)
    p95 = max(p50, quantile_ms(latencies_ms, 0.95))
    uri = (receipt_uri or "").strip()[:240]
    payload = {
        "delta_calls": c_calls - p_calls,
        "delta_errors": c_errs - p_errs,
        "invariant": "F10",
        "p50_ms": p50,
        "p95_ms": p95,
        "receipt_uri": uri,
        "total_calls": c_calls,
        "total_errors": c_errs,
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if len(encoded.encode("utf-8")) > MAX_DIGEST_BYTES:
        payload["receipt_uri"] = uri[:64]
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return encoded


def sparkpipe_mcp_select_tp4_mediator(
    candidates: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    best_id = ""
    best_score = -1.0
    for item in candidates:
        mid = str(item.get("model_id") or "").strip()
        healthy = item.get("healthy") is True
        schema_ok = item.get("distilled_schema_ok") is True
        tp_deg = item.get("tp_degree", 0)
        score = float(item.get("crucible_score", -1.0))
        if not mid or not healthy or not schema_ok or tp_deg != 4 or score < 0.0:
            continue
        if score > best_score or (score == best_score and (not best_id or mid < best_id)):
            best_score = score
            best_id = mid
    if not best_id:
        return {"ok": False, "reason": "no_qualified_tp4_mediator", "invariant": "T13"}
    return {
        "crucible_score": round(best_score, 4),
        "invariant": "T13",
        "ok": True,
        "selected_model": best_id,
    }


def spark_topology_scale_fleets(fleet_count: int, engram_bytes: int) -> Dict[str, Any]:
    if not isinstance(fleet_count, int) or fleet_count < MIN_ELASTIC_FLEETS or fleet_count > MAX_ELASTIC_FLEETS:
        return {"ok": False, "reason": "fleet_count_out_of_range", "invariant": "F11"}
    if not isinstance(engram_bytes, int) or engram_bytes <= 0 or engram_bytes > MAX_ENGRAM_VAULT_BYTES:
        return {"ok": False, "reason": "engram_vault_out_of_bounds", "invariant": "F11"}
    return {
        "invariant": "F11",
        "ok": True,
        "puct_lanes": fleet_count * LANES_PER_FLEET,
        "sparks": fleet_count * SPARKS_PER_FLEET,
    }


def verify_prompt_intent_bitemporal(
    prompt_ts: int,
    tx_ts: int,
    valid_from: int,
    intent_kind: str,
    latest_directive_ts: int,
) -> Dict[str, Any]:
    kind = (intent_kind or "").strip().lower()
    if kind not in ("directive_supersede", "additive_goal", "hypothetical_query"):
        return {"ok": False, "reason": "invalid_intent_kind", "invariant": "X8"}
    if prompt_ts <= 0 or tx_ts < prompt_ts or valid_from != prompt_ts:
        return {"ok": False, "reason": "valid_from_must_equal_prompt_ts", "invariant": "X8"}
    supersedes_active = (kind == "directive_supersede") and (prompt_ts >= latest_directive_ts)
    return {
        "invariant": "X8",
        "ok": True,
        "supersedes_active": supersedes_active,
        "valid_from": valid_from,
    }
