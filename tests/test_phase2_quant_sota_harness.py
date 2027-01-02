#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import subprocess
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
    PENDING_OPEN_WEIGHTS,
    build_endpoint,
    evaluate_sota_gate,
    main as harness_main,
    probe_live_b1,
    resolve_live_model_id,
    verify_pack_directory,
)


class Phase2QuantSotaHarnessTests(unittest.TestCase):
    def test_quant_matrix_and_default_model_aliases(self) -> None:
        all_tiers = {"NVFP4", "FP8", "L12p1", "BF16"}
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["glm-5.4"]), all_tiers)
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["ling-3.3-flash"]), all_tiers)
        self.assertEqual(set(COMMUNITY_SOTA_BASELINES["river-decider-v0"]), all_tiers)
        expected_frontier = {
            "deepseek-v4.1-flash",
            "glm-5.4",
            "ling-3.3-flash",
            "river-decider-v0",
            "river-1-base",
        }
        self.assertEqual(set(FRONTIER_MODELS), expected_frontier)
        for model in expected_frontier:
            self.assertEqual(set(FRONTIER_CUDA_BASELINES[model]), all_tiers)
            self.assertEqual(set(METAL_SOTA_BASELINES[model]), all_tiers)
            self.assertTrue(FRONTIER_MODELS[model]["open_weights_available"])
        self.assertTrue(FRONTIER_MODELS["river-1-base"]["no_distill_centaur"])
        self.assertFalse(FRONTIER_MODELS["river-decider-v0"]["no_distill_centaur"])
        self.assertIn("kimi-3.2-flash", PENDING_OPEN_WEIGHTS)
        self.assertNotIn("kimi-3.2-flash", FRONTIER_MODELS)
        self.assertFalse(PENDING_OPEN_WEIGHTS["kimi-3.2-flash"]["open_weights_available"])
        self.assertIsNone(PENDING_OPEN_WEIGHTS["kimi-3.2-flash"]["cuda"])
        self.assertIsNone(PENDING_OPEN_WEIGHTS["kimi-3.2-flash"]["metal"])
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
        metal_fp8_rec = evaluate_sota_gate("river-decider-v0", "FP8", "m5u0:8933", 30.87, True, backend="metal")
        self.assertTrue(metal_fp8_rec.passes_plus10_gate)

    def test_unknown_model_backend_and_mode_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_sota_gate("kimi-3.2-flash", "NVFP4", "local:8933", 150.0, True)
        with self.assertRaises(ValueError):
            evaluate_sota_gate("nonexistent-model", "FP8", "local:8933", 100.0, True)
        with self.assertRaises(ValueError):
            evaluate_sota_gate("glm-5.4", "INT2", "local:8933", 100.0, True)
        with self.assertRaises(ValueError):
            evaluate_sota_gate("glm-5.4", "NVFP4", "local:8933", 100.0, True, backend="rocm")
        old_argv = sys.argv
        try:
            for bad_args in (["--models"], ["--models", "nonexistent-model"], ["--mode", "liv"], ["--backend", "rocm"]):
                sys.argv = ["phase2_quant_sota_harness.py", *bad_args]
                with self.assertRaises(SystemExit) as cm:
                    harness_main()
                self.assertNotEqual(cm.exception.code, 0)
        finally:
            sys.argv = old_argv

    def test_river_decider_v0_tp_contract_matches_c11_expansion(self) -> None:
        contract = json.loads((ROOT / "model_contracts/river_decider_v0_authoritative.json").read_text())
        binding = contract["driver_binding"]
        self.assertEqual(binding["c11_symbol"], "SparkRiver27bDeviceStageModelAt")
        self.assertEqual(binding["supported_tp_degrees"], [1, 2, 4, 8])
        inc = [f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'model-families/qwen38/device'}"]
        inc += [f"-I{p}" for p in sorted(ROOT.glob("*/include")) if p.is_dir()]
        inc += [f"-I{p}" for p in sorted(ROOT.glob("*/*/include")) if p.is_dir()]
        proc = subprocess.run(["gcc", "-E", *inc, str(ROOT / "model-families/qwen38/device/qwen38_device_stage.c")], capture_output=True, text=True, check=True)
        for tp in (1, 2, 4, 8):
            self.assertIn(f"Qd_river27b_tp{tp}_Interface", proc.stdout)
        self.assertIn("SparkRiver27bDeviceStageModelAt", proc.stdout)
        self.assertIn("SparkRiver27bDeviceStageModel", proc.stdout)

    def test_verify_pack_directory_sha256_and_missing_sidecar_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shard = tmp_path / "ling33_flash.fp8.tp16.rank0.sp"
            partial = tmp_path / "ling33_flash.fp8.tp16.rank1.sp.part.123"
            sidecar = tmp_path / "ling33_flash.fp8.tp16.rank0.sp.sha256"
            payload = b"sparkpipe-phase2-shard"
            shard.write_bytes(payload)
            partial.write_bytes(b"incomplete")
            self.assertFalse(verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True).ready)
            digest = hashlib.sha256(payload).hexdigest()
            sidecar.write_text(f"{digest}  {shard.name}\n")
            self.assertFalse(verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=False).ready)
            self.assertFalse(verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True).ready)
            partial.unlink()
            sidecar.write_text("   \n")
            self.assertFalse(verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=False).ready)
            self.assertFalse(verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True).ready)
            sidecar.write_text(f"{digest}  {shard.name}\n")
            res = verify_pack_directory("ling-3.3-flash", "FP8", str(tmp_path), verify_hashes=True)
            self.assertTrue(res.ready)
            self.assertEqual(res.shards_found, 1)
            self.assertEqual(res.sha256_verified, 1)


    def test_probe_live_b1_accepts_valid_empty_content_and_rejects_missing_usage(self) -> None:
        from unittest import mock

        class _Resp:
            def __init__(self, body: dict) -> None:
                self._raw = json.dumps(body).encode()

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        ok_empty = {"usage": {"completion_tokens": 16}, "choices": [{"message": {"content": ""}}]}
        with mock.patch("urllib.request.urlopen", side_effect=[_Resp(ok_empty), _Resp(ok_empty), _Resp(ok_empty)]):
            tok_s, inv = probe_live_b1("127.0.0.1", 8933, "glm-5.4", max_tokens=16)
            self.assertGreater(tok_s, 0.0)
            self.assertTrue(inv)
        bad_usage = {"usage": {}, "choices": [{"message": {"content": "ok"}}]}
        with mock.patch("urllib.request.urlopen", return_value=_Resp(bad_usage)):
            with self.assertRaises(ValueError):
                probe_live_b1("127.0.0.1", 8933, "glm-5.4", max_tokens=16)


    def test_pack_extension_and_river_decider_makefile(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "river_decider_v0.tp1.rank00.pack"
            p.write_bytes(b"SPNP_TEST_PACK")
            digest = hashlib.sha256(b"SPNP_TEST_PACK").hexdigest()
            Path(f"{p}.sha256").write_text(f"{digest}  {p.name}\n")
            Path(f"{p}.experts").write_bytes(b"\x00" * 16)
            res = verify_pack_directory("river-decider-v0", "FP8", td, verify_hashes=True)
            self.assertTrue(res.ready)
            self.assertEqual(res.shards_found, 1)
            self.assertEqual(res.sha256_verified, 1)
        for target in (
            "build/libriver_decider_v0_fp8_tp1_serving_adapter.so",
            "build/libriver_decider_v0_bf16_tp2_serving_adapter.so",
        ):
            out = subprocess.check_output(
                ["make", "-C", str(ROOT), "-n", "SHARED_LIBRARY_EXT=so", target],
                text=True,
            )
            self.assertIn("-DRIVER_DECIDER_V0=1", out)


if __name__ == "__main__":
    unittest.main()
