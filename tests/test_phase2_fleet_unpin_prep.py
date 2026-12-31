#!/usr/bin/env python3
"""Unit tests for Phase-2 fleet-agnostic :8933 scheduler unpinning and direct-100GbE tap manifest."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools" / "devcycle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "devcycle"))

import phase2_fleet_unpin_prep as p2


class Phase2FleetUnpinPrepTests(unittest.TestCase):
    def test_tap_manifest_targets_spine_100gbe_and_reconciles_glm_lanes(self) -> None:
        manifest = p2.build_phase2_tap_manifest()
        self.assertEqual(manifest["tap_host"], "10.10.201.201")
        self.assertEqual(manifest["draft_host"], "172.30.0.36")
        lanes = manifest["lanes"]
        self.assertEqual(lanes["deepseek-v4.1-flash"]["adapter_taps"]["stream"], "10.10.201.201:7711")
        self.assertEqual(lanes["deepseek-v4.1-flash"]["draft_server"]["port"], 7712)
        self.assertEqual(lanes["qwen3.8-max"]["adapter_taps"]["stream"], "10.10.201.201:7751")
        self.assertEqual(lanes["qwen3.8-max"]["adapter_taps"]["entries"], "o4,o20,o36,o56,o72,o88")
        self.assertEqual(lanes["glm-5.3"]["adapter_taps"]["stream"], "10.10.201.201:17795")
        self.assertEqual(lanes["glm-5.3"]["draft_server"]["port"], 7792)
        self.assertEqual(lanes["glm-5.3"]["adapter_taps"]["entries"], "o2,o20,o39,o58,o75")
        self.assertEqual(lanes["glm-5.4"]["adapter_taps"]["stream"], "10.10.201.201:7821")
        self.assertEqual(lanes["glm-5.4"]["draft_server"]["port"], 7822)
        self.assertEqual(lanes["glm-5.4"]["adapter_taps"]["entries"], "o3,o27,o53,o79,o102")

        hub = json.loads((ROOT / "deployment" / "hub" / "draftd_engine.json").read_text(encoding="utf-8"))
        hub_by_name = {m["name"]: m for m in hub["lanes"]}
        self.assertEqual(hub_by_name["glm-5.3-fp8"]["draft_port"], 7792)
        self.assertEqual(hub_by_name["glm-5.3-fp8"]["taps"]["port"], 17795)
        self.assertEqual(hub_by_name["glm-5.4"]["draft_port"], 7822)
        self.assertEqual(hub_by_name["glm-5.4"]["taps"]["port"], 7821)
        self.assertEqual(hub_by_name["glm-5.4"]["taps"]["entries"], "o3,o27,o53,o79,o102")

    def test_scheduler_unpins_datacenter_fleets_1_2_and_excludes_dev_lab_fleet0_and_3_through_12(self) -> None:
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
        self.assertEqual([p["id"] for p in cfg["pools"]], ["fleet1", "fleet2"])
        self.assertTrue(all(p["allow_split"] for p in cfg["pools"]))
        self.assertEqual(len(cfg["static_excluded_pools"]), 11)
        self.assertIn("fleet0", cfg["static_excluded_pools"])

        by_id = {m["id"]: m for m in cfg["catalog"]}
        self.assertEqual(by_id["deepseek-v4.1-flash"]["upstreams"], [])
        self.assertEqual(by_id["deepseek-v4.1-flash"]["quant"], "fp8+mxfp4")
        self.assertEqual(by_id["deepseek-v4.1-flash"]["kv_policy"], "global_compact_mla")
        self.assertTrue(by_id["deepseek-v4.1-flash"]["global_kv_enabled"])
        self.assertEqual(by_id["deepseek-v4.1-flash"]["max_replicas"], 8)
        self.assertEqual(by_id["qwen3.8-max"]["draftd_lane"], "qwen3.8-max")
        self.assertEqual(by_id["glm-5.3"]["kv_policy"], "local_soft_fleet_affinity")
        self.assertEqual(by_id["glm-5.4"]["kv_policy"], "local_soft_fleet_affinity")
        self.assertEqual(by_id["glm-5.4"]["tap_stream"], "10.10.201.201:7821")
        self.assertEqual(by_id["glm-5.4"]["tap_entries"], "o3,o27,o53,o79,o102")
        self.assertEqual(by_id["ling-3.3-flash"]["kv_policy"], "local_soft_fleet_affinity")


if __name__ == "__main__":
    unittest.main()
