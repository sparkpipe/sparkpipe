#!/usr/bin/env python3
"""Unit and repository-wide CI tests for tools/invariant_link_audit.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import invariant_link_audit as ila  # noqa: E402


class TestInvariantLinkAudit(unittest.TestCase):
    def test_alias_normalization_and_reverse_mapping(self) -> None:
        self.assertEqual(ila.normalize_inv_id("I01"), "E1")
        self.assertEqual(ila.normalize_inv_id("I33"), "E33")
        self.assertEqual(ila.normalize_inv_id("I50"), "E50")
        self.assertEqual(ila.normalize_inv_id("E09"), "E9")
        self.assertEqual(ila.normalize_inv_id("F10"), "F10")
        self.assertEqual(ila.alias_for_id("E1"), "I01")
        self.assertEqual(ila.alias_for_id("E34"), "I34")
        self.assertIsNone(ila.alias_for_id("F9"))

    def test_lean_and_rocq_parsing_and_b3_soundness_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "docs").mkdir()
            (troot / "proofs").mkdir()
            (troot / "tools").mkdir()
            (troot / "tests").mkdir()
            (troot / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
            (troot / "docs/UNIFIED_CODEBASE_INVARIANTS.md").write_text(
                "- E33. Zero-drift (I33) — Clean SHA. [proved | spec | code: demo_verify_sha]\n"
                "- E34. Dual gates (I34) — Both pass. [proved | spec | code: demo_dual_gate]\n"
                "- F7. Lane fence — Fenced. [proved | spec | code: demo_lane_fence]\n"
                "- F8. M5U split — Disjoint. [proved | spec | code: demo_m5u_split]\n"
                "- F9. Audited MCP — Receipted. [proved | spec | code: demo_mcp_audit]\n"
                "- F10. Bounded digest — <= 960B. [proved | house | code: demo_emit_digest]\n"
                "- F11. Elastic fleets — 1..32 fleets. [proved | spec | code: demo_scale_fleets]\n"
                "- T13. TP4 mediator — Rotatable. [proved | spec | code: demo_select_tp4]\n"
                "- X8. Prompt bitemporal — valid_from==prompt_ts. [proved | spec | code: demo_prompt_bitemp]\n",
                encoding="utf-8",
            )
            (troot / "tools/demo_mod.py").write_text(
                "def demo_verify_sha(): return True\n"
                "def demo_dual_gate(): return True\n"
                "def demo_lane_fence(): return True\n"
                "def demo_m5u_split(): return True\n"
                "def demo_mcp_audit(): return True\n"
                "def demo_emit_digest(): return '{}'\n"
                "def demo_scale_fleets(): return True\n"
                "def demo_select_tp4(): return True\n"
                "def demo_prompt_bitemp(): return True\n",
                encoding="utf-8",
            )
            (troot / "proofs/Demo.lean").write_text(
                "/- Header cites E33, F9, F11, T13, and X8 -/\n"
                "/-- Theorem for I33, E34, F7, F11, T13, and X8 -/\n"
                "theorem demo_lean_thm : 1 + 1 = 2 := by rfl\n",
                encoding="utf-8",
            )
            (troot / "proofs/Demo.v").write_text(
                "(* Header cites F8 and F10 *)\n"
                "(* Lemma for F8, F9, and F10 *)\n"
                "Lemma demo_rocq_lem : 2 = 2. Proof. reflexivity. Qed.\n",
                encoding="utf-8",
            )
            (troot / "tests/test_demo.py").write_text(
                "def helper_all():\n"
                "    demo_verify_sha(); demo_dual_gate(); demo_lane_fence()\n"
                "    demo_m5u_split(); demo_mcp_audit(); demo_emit_digest()\n"
                "    demo_scale_fleets(); demo_select_tp4(); demo_prompt_bitemp()\n"
                "def test_all_six():\n"
                "    helper_all()\n"
                "def proof_demo_lattice():\n"
                "    helper_all()\n",
                encoding="utf-8",
            )
            report, errs = ila.build_audit_report(troot)
            self.assertEqual(errs, [])
            self.assertEqual( ila.validate_required_pillars(report, ila.REQUIRED_FIRST_PASS), [] )
            self.assertIn("proofs/Demo.lean:demo_lean_thm", report["invariants"]["E33"]["theorems"])
            self.assertIn("proofs/Demo.v:demo_rocq_lem", report["invariants"]["F9"]["theorems"])
            self.assertIn("tests/test_demo.py:test_all_six", report["invariants"]["F10"]["tests"])
            self.assertIn("tests/test_demo.py:proof_demo_lattice", report["invariants"]["E34"]["proof_harnesses"])
            self.assertTrue(report["six_pillar_matrix"]["tools"]["complete"])

            # Inject B3 soundness violations (sorry in Lean 4, Admitted in Rocq 9)
            (troot / "proofs/Bad.lean").write_text(
                "/-- Theorem for E33 -/\ntheorem bad_lean : True := by sorry\n",
                encoding="utf-8",
            )
            (troot / "proofs/Bad.v").write_text(
                "(* Lemma for F9 *)\nLemma bad_rocq : True. Proof. Admitted.\n",
                encoding="utf-8",
            )
            _, bad_errs = ila.build_audit_report(troot)
            joined = "\n".join(bad_errs)
            self.assertIn("sorry", joined)
            self.assertIn("Admitted", joined)

    def test_live_repository_six_pillar_audit(self) -> None:
        report, errs = ila.build_audit_report(ROOT)
        self.assertEqual(errs, [], f"unexpected audit errors: {errs}")
        req_errs = ila.validate_required_pillars(report, ila.REQUIRED_FIRST_PASS)
        self.assertEqual(req_errs, [], f"missing first-pass pillar obligations: {req_errs}")
        self.assertEqual(report["summary"]["total_invariants"], 119)
        for xid in ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "T13", "T14", "F11"):
            self.assertIn(xid, report["invariants"])
        for ident in ila.REQUIRED_FIRST_PASS:
            row = report["invariants"][ident]
            self.assertGreaterEqual(len(row["theorems"]), 2, f"{ident} needs Lean 4 + Rocq 9 theorems")
            self.assertTrue(any(t.endswith(".lean:" + t.split(":")[-1]) and ".lean:" in t for t in row["theorems"]))
            self.assertTrue(any(".v:" in t for t in row["theorems"]))
            self.assertGreaterEqual(len(row["tests"]), 1, f"{ident} needs test_* coverage")
            self.assertGreaterEqual(len(row["proof_harnesses"]), 1, f"{ident} needs proof_* harness")
        links_file = ROOT / "docs/invariant_links.json"
        self.assertTrue(links_file.is_file(), "docs/invariant_links.json must exist")
        loaded = json.loads(links_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema"], "sparkpipe.six_pillar_invariant_links.v2")
        self.assertEqual(loaded["summary"]["total_invariants"], 119)


if __name__ == "__main__":
    unittest.main()
