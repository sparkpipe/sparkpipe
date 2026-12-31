#!/usr/bin/env python3
"""Unit tests for the DRY RAIS v1.2 catalog, roofline derivation, and all-weights fleet scorer."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import rais_score  # noqa: E402


class TestDryRaisScore(unittest.TestCase):
    def test_single_source_catalog_integrity(self) -> None:
        cat = json.loads((ROOT / "site" / "models-catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(cat["schema_version"], 2)
        self.assertEqual(rais_score.DEFAULT_BASKET_ID, "v1.2-all-weights")

        canon_models = [m for m in rais_score.MODEL_SPECS.values() if m.fleet_weight > 0.0]
        self.assertEqual(len(canon_models), 56)
        self.assertTrue(math.isclose(sum(m.fleet_weight for m in canon_models), 1.0, rel_tol=0.0, abs_tol=1e-9))

        for m in rais_score.MODEL_SPECS.values():
            self.assertGreater(m.hidden, 0)
            self.assertGreater(m.layers, 0)
            self.assertGreater(m.kv_bytes_per_token, 0)
            self.assertGreater(m.attn_flops_per_tok_ctx, 0.0)
            self.assertGreater(m.active_params_b, 0.0)
            self.assertGreater(m.total_weight_bytes, 0.0)
            if m.canonical_model:
                self.assertEqual(m.fleet_weight, 0.0)
                self.assertIn(m.canonical_model, rais_score.MODEL_SPECS)

    def test_tier_proportional_weights_and_disproportional_bringup_roi(self) -> None:
        w = rais_score.default_fleet_weights()
        t1 = next(m for m in rais_score.MODEL_SPECS.values() if m.fleet_weight > 0 and m.tier == 1)
        t2 = next(m for m in rais_score.MODEL_SPECS.values() if m.fleet_weight > 0 and m.tier == 2)
        t3 = next(m for m in rais_score.MODEL_SPECS.values() if m.fleet_weight > 0 and m.tier == 3)
        self.assertAlmostEqual(w[t1.name] / w[t3.name], 3.0, places=6)
        self.assertAlmostEqual(w[t2.name] / w[t3.name], 1.5, places=6)

        w7b = ROOT / "qualification" / "releases" / "wave7b-73c53668c" / "rais-fleet-16x-gb10-1x100g.jsonl"
        records = rais_score.load_jsonl(w7b)

        # Historical v1.0-initial 19-model basket reproduces 51.66 VALID bit-exact
        rep_v10 = rais_score.score_fleet(records, "16x-gb10-1x100g", basket_id="v1.0-initial", expected_commit="73c53668c", require_commit=True)
        self.assertEqual(rep_v10["fleet_status"], "VALID")
        self.assertEqual(rep_v10["valid_models"], 19)
        self.assertEqual(rep_v10["total_models"], 19)
        self.assertEqual(rep_v10["fleet_rais_strict"], 56.93)

        # Default v1.2-all-weights scores all 56 models (unrun models contribute 0.0 to Strict Fleet RAIS)
        rep_v12 = rais_score.score_fleet(records, "16x-gb10-1x100g", expected_commit="73c53668c", require_commit=True)
        self.assertEqual(rep_v12["fleet_status"], "PARTIAL")
        self.assertEqual(rep_v12["valid_models"], 19)
        self.assertEqual(rep_v12["total_models"], 56)
        self.assertEqual(len(rep_v12["missing_models"]), 37)
        self.assertIsNotNone(rep_v12["fleet_rais_strict"])
        self.assertLess(rep_v12["fleet_rais_strict"], rep_v12["fleet_rais_covered"])

        # Top ROI targets must be 0->1 first-light inference bring-ups on unrun models
        top_roi = rep_v12["fleet_roi_top"][0]
        self.assertEqual(top_roi["bottleneck"], "bringup")
        self.assertEqual(top_roi["submetric"], "bringup_inference")
        self.assertGreater(top_roi["fleet_headroom_pts"], 3.0)

        # Bringing up one previously unrun Tier-1 model at ~50 RAIS lifts Strict Fleet RAIS by > +1.5 pts
        added = dict(records[0])
        added["model"] = "amazon-ergo"
        rep_plus1 = rais_score.score_fleet(records + [added], "16x-gb10-1x100g", expected_commit="73c53668c", require_commit=True)
        self.assertEqual(rep_plus1["valid_models"], 20)
        self.assertGreater(rep_plus1["fleet_rais_strict"] - rep_v12["fleet_rais_strict"], 1.5)

        w7b_v12 = ROOT / "qualification" / "releases" / "wave7b-v12-73c53668c" / "rais-fleet-16x-gb10-1x100g.jsonl"
        rep_sweep = rais_score.score_fleet(rais_score.load_jsonl(w7b_v12), "16x-gb10-1x100g", expected_commit="73c53668c", strict_provenance=True, require_commit=True)
        self.assertEqual(rep_sweep["valid_models"], 31)
        self.assertEqual(rep_sweep["total_models"], 56)
        self.assertEqual(rep_sweep["fleet_rais_strict"], 31.85)

    def test_gate_and_provenance_failures_remain_invalid(self) -> None:
        w7b = ROOT / "qualification" / "releases" / "wave7b-73c53668c" / "rais-fleet-16x-gb10-1x100g.jsonl"
        records = rais_score.load_jsonl(w7b)
        bad = json.loads(json.dumps(records[0]))
        bad["gates"]["prose_exact"] = False
        rep_bad = rais_score.score_fleet([bad] + records[1:], "16x-gb10-1x100g")
        self.assertEqual(rep_bad["fleet_status"], "INVALID")
        self.assertIsNone(rep_bad["fleet_rais_strict"])

        rep_req_full = rais_score.score_fleet(records, "16x-gb10-1x100g", require_full_basket=True)
        self.assertEqual(rep_req_full["fleet_status"], "INVALID")

    def test_rais01_02_03_methodology_and_catalog_extensions(self) -> None:
        for slug, exp_dtype, exp_bpp in (
            ("glm-5.4", "NVFP4", 4.5),
            ("glm-5.4-fp8", "FP8", 8.0),
            ("glm-5.4-l12p1", "L12p1", 12.1),
            ("glm-5.4-bf16", "BF16", 16.0),
            ("ling-3.3-flash", "FP8", 8.0),
            ("ling-3.3-flash-l12p1", "L12p1", 12.1),
            ("qwen3.8-27b-l12p1", "L12p1", 12.1),
            ("deepseek-v4.1-flash-1214", "FP8+MXFP4", 5.937),
        ):
            resolved = rais_score.resolve_model_name(slug)
            spec = rais_score.MODEL_SPECS[resolved]
            self.assertEqual(spec.dtype, exp_dtype)
            self.assertAlmostEqual(spec.active_bits_per_param, exp_bpp, places=2)

        tp4_sp = rais_score.load_jsonl(
            ROOT / "qualification" / "hardware" / "4x-gb10-1x100g" / "rais-dsv41-sparkpipe-tp4.jsonl"
        )
        sc_sp = rais_score.score_model(tp4_sp[0], "4x-gb10-1x100g")
        self.assertGreater(sc_sp["submetrics"]["p2b_verify_b1"]["v_floor"], 4.0)
        self.assertGreater(sc_sp["submetrics"]["p2b_verify_b8"]["v_floor"], 4.9)
        self.assertEqual(sc_sp["pillars"]["P2"], 100.0)
        self.assertEqual(sc_sp["p3_spec_mode"], "nospec")
        self.assertEqual(sc_sp["raw_rais"], 75.44)

        dense_rec = {
            "model": "qwen3.8-27b",
            "metrics": {
                "b1_short_tok_s": 70.0,
                "speculation": {"alpha": 2.5, "verify_b1_enabled": True, "verify_v_b1": 2.0},
            },
            "gates": {"prose_exact": True, "code_exact": True, "prefix_exact": True, "errors": 0},
        }
        sc_dense = rais_score.score_model(dense_rec, "16x-gb10-1x100g")
        self.assertAlmostEqual(sc_dense["submetrics"]["p2b_verify_b1"]["v_floor"], 1.0, places=2)
        self.assertAlmostEqual(sc_dense["submetrics"]["p2b_verify_b1"]["score"], 50.0, places=1)

        undisclosed = json.loads(json.dumps(tp4_sp[0]))
        undisclosed["metrics"]["batch"] = {
            "4": {"aggregate_tok_s": 269.36},
            "8": {"aggregate_tok_s": 298.66},
            "16": {"aggregate_tok_s": 570.46},
            "32": {"unsupported": True},
            "64": {"unsupported": True},
        }
        sc_undisc = rais_score.score_model(undisclosed, "4x-gb10-1x100g")
        self.assertEqual(sc_undisc["p3_spec_mode"], "undisclosed_spec_on")
        self.assertFalse(sc_undisc["p3_spec_disclosed"])
        self.assertEqual(sc_undisc["submetrics"]["p3b_high_concurrency"]["score"], 0.0)

        cmp = rais_score.compare_reports(
            rais_score.score_fleet([undisclosed], "4x-gb10-1x100g"),
            rais_score.score_fleet(tp4_sp, "4x-gb10-1x100g"),
            "undisclosed",
            "nospec",
        )
        self.assertFalse(cmp["apples_to_apples"])
        self.assertTrue(any("p3_spec_regime_mismatch" in w for w in cmp["warnings"]))

        cmp_topo = rais_score.compare_reports(
            rais_score.score_fleet(tp4_sp, "16x-gb10-1x100g"),
            rais_score.score_fleet(tp4_sp, "4x-gb10-1x100g"),
            "tp16",
            "tp4",
        )
        self.assertFalse(cmp_topo["apples_to_apples"])
        self.assertTrue(any("topology_mismatch" in w for w in cmp_topo["warnings"]))

        no_alpha_ext = json.loads(json.dumps(undisclosed))
        no_alpha_ext["engine"] = "vllm-external"
        no_alpha_ext["metrics"].pop("speculation", None)
        sc_no_alpha = rais_score.score_model(no_alpha_ext, "4x-gb10-1x100g")
        self.assertEqual(sc_no_alpha["p3_spec_mode"], "undisclosed_spec_on")
        self.assertFalse(sc_no_alpha["p3_spec_disclosed"])

        sub_rf_ext = json.loads(json.dumps(tp4_sp[0]))
        sub_rf_ext["engine"] = "vllm-external"
        sub_rf_ext["metrics"].pop("speculation", None)
        sc_sub_ext = rais_score.score_model(sub_rf_ext, "4x-gb10-1x100g")
        self.assertEqual(sc_sub_ext["p3_spec_mode"], "undisclosed")
        self.assertFalse(sc_sub_ext["p3_spec_disclosed"])
        cmp_ext = rais_score.compare_reports(
            rais_score.score_fleet([sub_rf_ext], "4x-gb10-1x100g"),
            rais_score.score_fleet(tp4_sp, "4x-gb10-1x100g"),
            "ext",
            "sp",
        )
        self.assertFalse(cmp_ext["apples_to_apples"])
        self.assertTrue(any("missing_p3_spec_mode" in w for w in cmp_ext["warnings"]))

if __name__ == "__main__":
    unittest.main()
