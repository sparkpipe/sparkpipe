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
    build_endpoint,
    evaluate_sota_gate,
    resolve_live_model_id,
    verify_pack_directory,
)


class Phase2QuantSotaHarnessTests(unittest.TestCase):
    def test_quant_matrix_and_default_model_aliases(self) -> None:
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["glm-5.4"]), {"NVFP4", "FP8", "L12p1", "BF16"})
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["ling-3.3-flash"]), {"FP8", "L12p1"})
        ep = build_endpoint("127.0.0.1", 8933, "/v1/models")
        self.assertTrue(ep.endswith(":8933/v1/models"))
        self.assertEqual(resolve_live_model_id("glm-5.4", "NVFP4"), "glm-5.4")
        self.assertEqual(resolve_live_model_id("glm-5.4", "FP8"), "glm-5.4-fp8")
        self.assertEqual(resolve_live_model_id("glm-5.4", "L12p1"), "glm-5.4-l12p1")
        self.assertEqual(resolve_live_model_id("glm-5.4", "BF16"), "glm-5.4-bf16")
        self.assertEqual(resolve_live_model_id("ling-3.3-flash", "FP8"), "ling-3.3-flash")
        self.assertEqual(resolve_live_model_id("ling-3.3-flash", "L12p1"), "ling-3.3-flash-l12p1")

    def test_sota_plus10_gate_evaluation(self) -> None:
        pass_rec = evaluate_sota_gate("glm-5.4", "NVFP4", "local:8933", 86.5, True)
        self.assertTrue(pass_rec.passes_plus10_gate)
        self.assertGreaterEqual(pass_rec.delta_pct, 10.0)
        fail_rec = evaluate_sota_gate("ling-3.3-flash", "FP8", "local:8933", 99.0, True)
        self.assertFalse(fail_rec.passes_plus10_gate)

    def test_verify_pack_directory_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shard = tmp_path / "ling33_flash.fp8.tp16.rank0.sp"
            payload = b"sparkpipe-phase2-shard"
            shard.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            (tmp_path / "ling33_flash.fp8.tp16.rank0.sp.sha256").write_text(f"{digest}  {shard.name}\n")
            res = verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True)
            self.assertTrue(res.ready)
            self.assertEqual(res.shards_found, 1)
            self.assertEqual(res.sha256_verified, 1)


if __name__ == "__main__":
    unittest.main()
