#!/usr/bin/env python3
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.serving.phase2_quant_sota_harness import (
    COMMUNITY_SOTA_BASELINES,
    FRONTIER_CUDA_BASELINES,
    FRONTIER_MODELS,
    METAL_SOTA_BASELINES,
    build_endpoint,
    evaluate_sota_gate,
    resolve_live_model_id,
    verify_pack_directory,
)


class Phase2QuantSotaHarnessTests(unittest.TestCase):
    def test_quant_matrix_and_default_model_aliases(self) -> None:
        all_tiers = {"NVFP4", "FP8", "L12p1", "BF16"}
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["glm-5.4"]), all_tiers)
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["ling-3.3-flash"]), all_tiers)
        expected_frontier = {
            "deepseek-v4.1-flash",
            "glm-5.4",
            "ling-3.3-flash",
            "river-decider-v0",
            "river-1-base",
            "kimi-3.2-flash",
        }
        self.assertTrue(expected_frontier.issubset(set(FRONTIER_MODELS)))
        for model in expected_frontier:
            self.assertEqual(set(FRONTIER_CUDA_BASELINES[model]), all_tiers)
            self.assertEqual(set(METAL_SOTA_BASELINES[model]), all_tiers)
        self.assertTrue(FRONTIER_MODELS["river-1-base"]["no_distill_centaur"])
        self.assertFalse(FRONTIER_MODELS["river-decider-v0"]["no_distill_centaur"])
        self.assertFalse(FRONTIER_MODELS["kimi-3.2-flash"]["open_weights_available"])
        ep = build_endpoint("127.0.0.1", 8933, "/v1/models")
        self.assertTrue(ep.endswith(":8933/v1/models"))
        self.assertEqual(resolve_live_model_id("glm-5.4", "NVFP4"), "glm-5.4")
        self.assertEqual(resolve_live_model_id("glm-5.4", "FP8"), "glm-5.4-fp8")
        self.assertEqual(resolve_live_model_id("glm-5.4", "L12p1"), "glm-5.4-l12p1")
        self.assertEqual(resolve_live_model_id("glm-5.4", "BF16"), "glm-5.4-bf16")
        self.assertEqual(resolve_live_model_id("ling-3.3-flash", "FP8"), "ling-3.3-flash")
        self.assertEqual(resolve_live_model_id("ling-3.3-flash", "L12p1"), "ling-3.3-flash-l12p1")
        self.assertEqual(resolve_live_model_id("river-decider-v0", "FP8"), "river-decider-v0")

    def test_sota_plus10_gate_evaluation_cuda_and_metal(self) -> None:
        pass_rec = evaluate_sota_gate("glm-5.4", "NVFP4", "local:8933", 86.5, True)
        self.assertTrue(pass_rec.passes_plus10_gate)
        self.assertGreaterEqual(pass_rec.delta_pct, 10.0)
        fail_rec = evaluate_sota_gate("ling-3.3-flash", "FP8", "local:8933", 99.0, True)
        self.assertFalse(fail_rec.passes_plus10_gate)
        metal_rec = evaluate_sota_gate("river-decider-v0", "NVFP4", "m5u0:8933", 55.5, True, backend="metal")
        self.assertTrue(metal_rec.passes_plus10_gate)
        self.assertGreaterEqual(metal_rec.delta_pct, 10.0)

    def test_verify_pack_directory_sha256_and_part_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shard = tmp_path / "ling33_flash.fp8.tp16.rank0.sp"
            partial = tmp_path / "ling33_flash.fp8.tp16.rank1.sp.part.123"
            payload = b"sparkpipe-phase2-shard"
            shard.write_bytes(payload)
            partial.write_bytes(b"incomplete")
            digest = hashlib.sha256(payload).hexdigest()
            (tmp_path / "ling33_flash.fp8.tp16.rank0.sp.sha256").write_text(f"{digest}  {shard.name}\n")
            res = verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True)
            self.assertTrue(res.ready)
            self.assertEqual(res.shards_found, 1)
            self.assertEqual(res.sha256_verified, 1)


if __name__ == "__main__":
    unittest.main()
