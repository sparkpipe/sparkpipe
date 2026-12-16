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
        self.assertEqual(rep_v10["fleet_rais_strict"], 51.66)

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
        self.assertEqual(rep_sweep["fleet_rais_strict"], 28.78)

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


if __name__ == "__main__":
    unittest.main()
