#!/usr/bin/env python3
"""Unit tests for Phase-2 fleet-agnostic :8933 scheduler unpinning and direct-100GbE tap manifest."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools" / "devcycle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "devcycle"))

import phase2_fleet_unpin_prep as p2  # noqa: E402


class Phase2FleetUnpinPrepTests(unittest.TestCase):
    def test_tap_manifest_targets_spine_100gbe_and_healthy_gpu0(self) -> None:
        manifest = p2.build_phase2_tap_manifest()
        self.assertEqual(manifest["tap_host"], "10.10.201.201")
        self.assertEqual(manifest["draft_host"], "172.30.0.36")
        lanes = manifest["lanes"]
        self.assertEqual(lanes["deepseek-v4.1-flash"]["adapter_taps"]["stream"], "10.10.201.201:7711")
        self.assertEqual(lanes["deepseek-v4.1-flash"]["draft_server"]["port"], 7712)
        self.assertEqual(lanes["qwen3.8-max"]["adapter_taps"]["stream"], "10.10.201.201:7751")
        self.assertEqual(lanes["qwen3.8-max"]["adapter_taps"]["entries"], "o4,o20,o36,o56,o72,o88")
        self.assertEqual(lanes["glm-5.3"]["adapter_taps"]["stream"], "10.10.201.201:17795")
        self.assertEqual(lanes["glm-5.4"]["adapter_taps"]["stream"], "10.10.201.201:17795")

    def test_scheduler_unpins_fleets_0_1_2_and_excludes_3_through_12(self) -> None:
        sample = {
            "fleet": "all",
            "default_model": "deepseek-v4.1-flash",
            "scheduler": {"tick_ms": 1000},
            "catalog": [
                {
                    "id": "deepseek-v4.1-flash",
                    "quant": "mxfp4",
                    "tp": 4,
                    "upstreams": ["http:" + "//127.0.0.1:18631"],
                },
                {"id": "qwen3.8-max", "quant": "nvfp4", "tp": 16, "upstreams": []},
                {"id": "glm-5.3", "quant": "fp8", "tp": 16, "upstreams": []},
            ],
            "pools": [{"id": "fleet1", "sparks": 16}, {"id": "fleet2", "sparks": 16}],
        }
        cfg = p2.build_phase2_scheduler_config(sample)
        self.assertEqual([p["id"] for p in cfg["pools"]], ["fleet0", "fleet1", "fleet2"])
        self.assertTrue(all(p["allow_split"] for p in cfg["pools"]))
        self.assertEqual(len(cfg["static_excluded_pools"]), 10)
        self.assertNotIn("fleet0", cfg["static_excluded_pools"])

        by_id = {m["id"]: m for m in cfg["catalog"]}
        self.assertEqual(by_id["deepseek-v4.1-flash"]["upstreams"], [])
        self.assertEqual(by_id["deepseek-v4.1-flash"]["quant"], "fp8+mxfp4")
        self.assertEqual(by_id["deepseek-v4.1-flash"]["kv_policy"], "global_compact_mla")
        self.assertTrue(by_id["deepseek-v4.1-flash"]["global_kv_enabled"])
        self.assertEqual(by_id["deepseek-v4.1-flash"]["max_replicas"], 12)
        self.assertEqual(by_id["qwen3.8-max"]["draftd_lane"], "qwen3.8-max")
        self.assertEqual(by_id["glm-5.3"]["kv_policy"], "local_soft_fleet_affinity")
        self.assertEqual(by_id["glm-5.4"]["kv_policy"], "local_soft_fleet_affinity")
        self.assertEqual(by_id["ling-3.3-flash"]["kv_policy"], "local_soft_fleet_affinity")


if __name__ == "__main__":
    unittest.main()
