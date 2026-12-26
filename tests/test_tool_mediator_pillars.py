#!/usr/bin/env python3
"""Earned adversarial tests (BH_V_TEST >= 80% mutant kill) & proof_* lattice for E33..E34, F7..F10."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sys
from typing import Any, Callable, List, Tuple
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import tool_mediator_pillars as tmp_mod  # noqa: E402
from tool_mediator_pillars import (  # noqa: E402
    LENOVO9_MAX_PREFILL_TOKENS,
    MAX_DIGEST_BYTES,
    MAX_MCP_CONTENT_BYTES,
    fleet_m5u_schedule_partition,
    fleet_policy_check_protected_lanes,
    mcp_mediator_dispatch_audited,
    mcp_shadow_manager_emit_digest,
    normalize_repo_url,
    spark_ci_verify_dual_gates,
    spark_manifest_verify_digest,
    spark_topology_scale_fleets,
    sparkpipe_mcp_select_tp4_mediator,
    verify_prompt_intent_bitemporal,
)

VALID_SHA40 = "17cd8299dd37358761eb07fe53dd08ceab0468e3"
ALT_SHA40 = "b1c9948f250336a70d9466ba07df8a7aec3fa210"
VALID_SHA256 = "02fc54a997326bbb739fe1bb79a5d55b8fbed9dd2f41f4a4103c2e502bd36541"
ALT_SHA256 = "64170ccb971cdfbc8afd0e6e6187f743a475d5d313c06e390b28731447483385"


def proof_e33_e34_lattice() -> None:
    """Executable BH_V_PROOF bounded lattice harness for E33 (I33) and E34 (I34)."""
    for sha_ok in (True, False):
        sha = VALID_SHA40 if sha_ok else "xyz"
        for dirty in (0, 1):
            for links in (0, 2):
                for match in (True, False):
                    res = spark_manifest_verify_digest(
                        sha, dirty, links, VALID_SHA256, VALID_SHA256 if match else ALT_SHA256
                    )
                    expected = sha_ok and (dirty == 0) and (links == 0) and match
                    assert res["ok"] is expected, f"E33 lattice mismatch: {res}"
    for cp in (True, False):
        for hp in (True, False):
            for c_eq in (True, False):
                for h_eq in (True, False):
                    res = spark_ci_verify_dual_gates(
                        VALID_SHA40,
                        VALID_SHA40 if c_eq else ALT_SHA40,
                        cp,
                        VALID_SHA40 if h_eq else ALT_SHA40,
                        hp,
                    )
                    assert res["rollout_allowed"] is (cp and hp and c_eq and h_eq)


def proof_f7_f8_f9_f10_lattice() -> None:
    """Executable BH_V_PROOF bounded lattice harness for F7, F8, F9, and F10."""
    for node in ("spark50", "spark5f", "fleet5", "lenovo9", "spark1"):
        for op in ("test_sync", "health_probe"):
            for toks in (0, LENOVO9_MAX_PREFILL_TOKENS, LENOVO9_MAX_PREFILL_TOKENS + 1):
                r = fleet_policy_check_protected_lanes(node, op, toks)
                f5_block = node in ("spark50", "spark5f", "fleet5") and op != "health_probe"
                l9_block = node == "lenovo9" and toks > LENOVO9_MAX_PREFILL_TOKENS
                assert r["allowed"] is (not f5_block and not l9_block)
    for idx in range(10):
        rm = fleet_m5u_schedule_partition(f"m5u{idx}", "skl2_metal_qual")
        rp = fleet_m5u_schedule_partition(f"m5u{idx}", "lean4")
        assert not (rm["allowed"] and rp["allowed"]), "F8 partition overlap"
        assert rm["allowed"] is (idx in (0, 1))
        assert rp["allowed"] is (2 <= idx <= 7)
    cache: dict[str, dict[str, Any]] = {}
    req = {
        "caller_id": "neon-dev-d",
        "content_length": MAX_MCP_CONTENT_BYTES,
        "lease_valid": True,
        "mutating": True,
        "repo_url": "https://github.com/experiencenow-ai/centaur.git///",
        "request_nonce": "n-001",
        "target_path": "/tmp/neon-wt-dev-d-six-pillar",
        "tool_name": "git_preflight_and_ship",
    }
    r1 = mcp_mediator_dispatch_audited(req, cache)
    r2 = mcp_mediator_dispatch_audited(req, cache)
    assert r1["ok"] is True and r1["replayed"] is False
    assert r2["ok"] is True and r2["replayed"] is True
    assert r1["receipt_sha256"] == r2["receipt_sha256"]
    assert r1["repo_url"] == "https://github.com/experiencenow-ai/centaur.git"
    dig = mcp_shadow_manager_emit_digest(
        {"calls": 4, "errors": 1}, {"calls": 9, "errors": 2}, (1.2, 9.8, 3.4), "gdrive://r" * 80
    )
    assert len(dig.encode("utf-8")) <= MAX_DIGEST_BYTES
    s_med = sparkpipe_mcp_select_tp4_mediator([
        {"model_id": "dsv4.1-1214", "healthy": True, "distilled_schema_ok": True,
         "tp_degree": 4, "crucible_score": 91.2},
        {"model_id": "next-tp4", "healthy": True, "distilled_schema_ok": True, "tp_degree": 4, "crucible_score": 94.5},
    ])
    assert s_med["ok"] is True and s_med["selected_model"] == "next-tp4"
    s_fl = spark_topology_scale_fleets(32, 1024**5)
    assert s_fl["ok"] is True and s_fl["sparks"] == 512 and s_fl["puct_lanes"] == 1024
    s_x8 = verify_prompt_intent_bitemporal(1000, 2000, 1000, "directive_supersede", 1500)
    assert s_x8["ok"] is True and s_x8["supersedes_active"] is False


def run_adversarial_oracle(mod: Any) -> None:
    # E33 exact boundary checks
    assert mod.spark_manifest_verify_digest(VALID_SHA40, 0, 0, VALID_SHA256, VALID_SHA256)["ok"] is True
    assert mod.spark_manifest_verify_digest(VALID_SHA40[:-1] + "G", 0, 0, VALID_SHA256, VALID_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40[:39], 0, 0, VALID_SHA256, VALID_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40, 1, 0, VALID_SHA256, VALID_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40, -1, 0, VALID_SHA256, VALID_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40, 0, 1, VALID_SHA256, VALID_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40, 0, 0, VALID_SHA256, ALT_SHA256)["ok"] is False
    assert mod.spark_manifest_verify_digest(VALID_SHA40, 0, 0, "bad", "bad")["ok"] is False

    # E34 dual-gate exact conjunction & reason checks
    g_ok = mod.spark_ci_verify_dual_gates(VALID_SHA40, VALID_SHA40, True, VALID_SHA40, True)
    assert g_ok["rollout_allowed"] is True and g_ok["ci_ok"] is True and g_ok["hw_ok"] is True
    assert mod.spark_ci_verify_dual_gates("bad", VALID_SHA40, True, VALID_SHA40, True)["rollout_allowed"] is False
    g_ci_fail = mod.spark_ci_verify_dual_gates(VALID_SHA40, VALID_SHA40, False, VALID_SHA40, True)
    assert g_ci_fail["rollout_allowed"] is False and g_ci_fail["reason"] == "dual_gate_incomplete"
    g_hw_fail = mod.spark_ci_verify_dual_gates(VALID_SHA40, VALID_SHA40, True, VALID_SHA40, False)
    assert g_hw_fail["rollout_allowed"] is False and g_hw_fail["reason"] == "dual_gate_incomplete"
    g_both = mod.spark_ci_verify_dual_gates(VALID_SHA40, ALT_SHA40, True, ALT_SHA40, True)
    assert g_both["rollout_allowed"] is False and g_both["reason"] == "both_gates_failed"

    # F7 Fleet 5 & lenovo9 boundary checks
    assert mod.fleet_policy_check_protected_lanes("spark50", "test_sync", 0)["allowed"] is False
    assert mod.fleet_policy_check_protected_lanes("spark5f", "health_probe", 0)["allowed"] is True
    assert mod.fleet_policy_check_protected_lanes("lenovo9", "prefill", LENOVO9_MAX_PREFILL_TOKENS)["allowed"] is True
    over_lenovo = LENOVO9_MAX_PREFILL_TOKENS + 1
    assert mod.fleet_policy_check_protected_lanes("lenovo9", "prefill", over_lenovo)["allowed"] is False
    assert mod.fleet_policy_check_protected_lanes("spark2", "prefill", -1)["allowed"] is False
    assert mod.fleet_policy_check_protected_lanes("", "prefill", 0)["allowed"] is False

    # F8 M5-Ultra disjoint scheduling boundary checks
    assert mod.fleet_m5u_schedule_partition(f"m5u{0}", "skl2_metal_qual")["allowed"] is True
    assert mod.fleet_m5u_schedule_partition(f"m5u{1}", "roofline_bench")["allowed"] is True
    assert mod.fleet_m5u_schedule_partition(f"m5u{0}", "lean4")["allowed"] is False
    assert mod.fleet_m5u_schedule_partition(f"m5u{1}", "rocq9")["allowed"] is False
    assert mod.fleet_m5u_schedule_partition("m5u2", "lean4")["allowed"] is True
    assert mod.fleet_m5u_schedule_partition("m5u7", "rocq9")["allowed"] is True
    assert mod.fleet_m5u_schedule_partition("m5u2", "skl2_metal_qual")["allowed"] is False
    assert mod.fleet_m5u_schedule_partition("m5u8", "lean4")["allowed"] is False
    assert mod.fleet_m5u_schedule_partition("spark0", "lean4")["allowed"] is False

    # F9 Tool-Mediator bounds, freeze, URL strip, and replay idempotence
    expected_ct = "https://github.com/experiencenow-ai/centaur.git"
    assert mod.normalize_repo_url("https://github.com/experiencenow-ai/centaur.git///") == expected_ct
    rcache: dict[str, dict[str, Any]] = {}
    base_req = {
        "caller_id": "dev-d",
        "content_length": MAX_MCP_CONTENT_BYTES,
        "lease_valid": True,
        "mutating": True,
        "repo_url": "https://github.com/sparkpipe/sparkpipe.git/",
        "request_nonce": "nonce-7",
        "target_path": "/tmp/neon-wt-dev-d-ok",
        "tool_name": "git_worktree_prepare",
    }
    first = mod.mcp_mediator_dispatch_audited(base_req, rcache)
    assert first["ok"] is True and first["replayed"] is False and len(first["receipt_sha256"]) == 64
    second = mod.mcp_mediator_dispatch_audited(base_req, rcache)
    assert second["ok"] is True and second["replayed"] is True and second["receipt_sha256"] == first["receipt_sha256"]
    over = dict(base_req, request_nonce="n-over", content_length=MAX_MCP_CONTENT_BYTES + 1)
    assert mod.mcp_mediator_dispatch_audited(over, rcache)["ok"] is False
    neg = dict(base_req, request_nonce="n-neg", content_length=-1)
    assert mod.mcp_mediator_dispatch_audited(neg, rcache)["ok"] is False
    unleased = dict(base_req, request_nonce="n-unleased", lease_valid=False)
    assert mod.mcp_mediator_dispatch_audited(unleased, rcache)["ok"] is False
    frozen = dict(base_req, request_nonce="n-froz", target_path="/srv/workspace/frozen_repo/src")
    assert mod.mcp_mediator_dispatch_audited(frozen, rcache)["ok"] is False
    ro_frozen = dict(base_req, request_nonce="n-ro", mutating=False, target_path="/opt/sparkpipe")
    assert mod.mcp_mediator_dispatch_audited(ro_frozen, rcache)["ok"] is True

    # F10 Digest byte budget, delta monotonicity, and percentile ordering
    d_raw = mod.mcp_shadow_manager_emit_digest(
        {"calls": 10, "errors": 2},
        {"calls": 25, "errors": 1},
        (2.0, 4.0, 100.0),
        "https://drive.google.com/file/d/" + ("a" * 950),
    )
    assert len(d_raw.encode("utf-8")) <= MAX_DIGEST_BYTES
    parsed = json.loads(d_raw)
    assert parsed["delta_calls"] == 15 and parsed["delta_errors"] == 0
    assert 0.0 <= parsed["p50_ms"] <= parsed["p95_ms"]
    assert parsed["p50_ms"] == 4.0 and parsed["p95_ms"] == 100.0

    # T13 rotatable TP4 context-shielding mediator checks
    cands = [
        {"model_id": "m-bad-tp", "healthy": True, "distilled_schema_ok": True,
         "tp_degree": 2, "crucible_score": 99.0},
        {"model_id": "m-unhealthy", "healthy": False, "distilled_schema_ok": True,
         "tp_degree": 4, "crucible_score": 99.0},
        {"model_id": "m-bad-schema", "healthy": True, "distilled_schema_ok": False,
         "tp_degree": 4, "crucible_score": 99.0},
        {"model_id": "m-neg", "healthy": True, "distilled_schema_ok": True, "tp_degree": 4, "crucible_score": -0.1},
        {"model_id": "dsv4.1-1214", "healthy": True, "distilled_schema_ok": True,
         "tp_degree": 4, "crucible_score": 88.5},
        {"model_id": "glm-5.4-tp4", "healthy": True, "distilled_schema_ok": True,
         "tp_degree": 4, "crucible_score": 92.0},
    ]
    sel = mod.sparkpipe_mcp_select_tp4_mediator(cands)
    assert sel["ok"] is True and sel["selected_model"] == "glm-5.4-tp4" and sel["crucible_score"] == 92.0
    tie = mod.sparkpipe_mcp_select_tp4_mediator([
        {"model_id": "b-tp4", "healthy": True, "distilled_schema_ok": True, "tp_degree": 4, "crucible_score": 90.0},
        {"model_id": "a-tp4", "healthy": True, "distilled_schema_ok": True, "tp_degree": 4, "crucible_score": 90.0},
    ])
    assert tie["ok"] is True and tie["selected_model"] == "a-tp4"
    assert mod.sparkpipe_mcp_select_tp4_mediator([])["ok"] is False

    # F11 elastic 1..32 Fleet & <= 2 PB Engram scaling checks
    f1 = mod.spark_topology_scale_fleets(1, 1)
    assert f1["ok"] is True and f1["sparks"] == 16 and f1["puct_lanes"] == 32
    f32 = mod.spark_topology_scale_fleets(32, 2 * 1024**5)
    assert f32["ok"] is True and f32["sparks"] == 512 and f32["puct_lanes"] == 1024
    assert mod.spark_topology_scale_fleets(0, 1024)["ok"] is False
    assert mod.spark_topology_scale_fleets(33, 1024)["ok"] is False
    assert mod.spark_topology_scale_fleets(4, 0)["ok"] is False
    assert mod.spark_topology_scale_fleets(4, 2 * 1024**5 + 1)["ok"] is False

    # X8 prompt-intent bitemporal ingestion checks
    x_old = mod.verify_prompt_intent_bitemporal(100, 500, 100, "directive_supersede", 200)
    assert x_old["ok"] is True and x_old["supersedes_active"] is False
    x_new = mod.verify_prompt_intent_bitemporal(200, 200, 200, "directive_supersede", 200)
    assert x_new["ok"] is True and x_new["supersedes_active"] is True
    x_add = mod.verify_prompt_intent_bitemporal(300, 400, 300, "additive_goal", 200)
    assert x_add["ok"] is True and x_add["supersedes_active"] is False
    assert mod.verify_prompt_intent_bitemporal(300, 400, 400, "directive_supersede", 200)["ok"] is False
    assert mod.verify_prompt_intent_bitemporal(500, 400, 500, "directive_supersede", 200)["ok"] is False
    assert mod.verify_prompt_intent_bitemporal(0, 400, 0, "directive_supersede", 200)["ok"] is False
    assert mod.verify_prompt_intent_bitemporal(100, 400, 100, "unknown_kind", 200)["ok"] is False


def _generate_ast_mutants(src: str) -> List[Tuple[str, ast.Module]]:
    base_tree = ast.parse(src)
    cmp_swaps = {
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
        ast.Lt: ast.GtE,
        ast.LtE: ast.Gt,
        ast.Gt: ast.LtE,
        ast.GtE: ast.Lt,
        ast.In: ast.NotIn,
        ast.NotIn: ast.In,
        ast.Is: ast.IsNot,
        ast.IsNot: ast.Is,
    }
    bool_swaps = {ast.And: ast.Or, ast.Or: ast.And}
    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    indexed = list(enumerate(ast.walk(base_tree)))
    mutants: List[Tuple[str, ast.Module]] = []
    for idx, node in indexed:
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in cmp_swaps:
            cloned = copy.deepcopy(base_tree)
            target = list(ast.walk(cloned))[idx]
            target.ops[0] = cmp_swaps[type(node.ops[0])]()
            mutants.append((f"cmp@{getattr(node, 'lineno', 0)}", cloned))
        elif isinstance(node, ast.BoolOp) and type(node.op) in bool_swaps:
            cloned = copy.deepcopy(base_tree)
            target = list(ast.walk(cloned))[idx]
            target.op = bool_swaps[type(node.op)]()
            mutants.append((f"bool@{getattr(node, 'lineno', 0)}", cloned))
        elif isinstance(node, ast.BinOp) and type(node.op) in bin_swaps:
            cloned = copy.deepcopy(base_tree)
            target = list(ast.walk(cloned))[idx]
            target.op = bin_swaps[type(node.op)]()
            mutants.append((f"bin@{getattr(node, 'lineno', 0)}", cloned))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            cloned = copy.deepcopy(base_tree)
            target = list(ast.walk(cloned))[idx]
            target.value = not node.value
            mutants.append((f"const_bool@{getattr(node, 'lineno', 0)}", cloned))
    return mutants


class _NamespaceView:
    def __init__(self, ns: dict[str, Any]) -> None:
        self.__dict__.update(ns)


def compute_mutant_kill_score(module_path: Path, oracle: Callable[[Any], None]) -> Tuple[int, int, float]:
    src = module_path.read_text(encoding="utf-8")
    mutants = _generate_ast_mutants(src)
    killed = 0
    for _, tree in mutants:
        ast.fix_missing_locations(tree)
        ns: dict[str, Any] = {"__name__": "mutated_pillars"}
        try:
            code = compile(tree, str(module_path), "exec")
            exec(code, ns)  # noqa: S102
            oracle(_NamespaceView(ns))
        except Exception:
            killed += 1
    total = len(mutants)
    rate = (killed / total) if total else 1.0
    return killed, total, rate


class TestToolMediatorPillars(unittest.TestCase):
    def test_e33_and_e34_zero_drift_and_dual_gates(self) -> None:
        proof_e33_e34_lattice()

    def test_f7_f8_f9_f10_lanes_m5u_mediator_and_digest(self) -> None:
        proof_f7_f8_f9_f10_lattice()
        run_adversarial_oracle(tmp_mod)

    def test_b2_earned_differential_mutant_kill_threshold_ge_80pct(self) -> None:
        mod_path = Path(tmp_mod.__file__).resolve()
        killed, total, rate = compute_mutant_kill_score(mod_path, run_adversarial_oracle)
        self.assertGreaterEqual(total, 30, f"expected >= 30 differential AST mutants, got {total}")
        self.assertGreaterEqual(
            rate,
            0.80,
            f"SP_BH_PILLAR_WEAK_REJECTED (B2): killed {killed}/{total} ({rate:.1%} < 80%)",
        )


if __name__ == "__main__":
    unittest.main()
