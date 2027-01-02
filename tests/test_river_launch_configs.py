from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import FrozenInstanceError
import unittest

from tools.serving.river_launch_configs import (
    RIVER_PROFILES,
    get_river_profile,
    render_launch_env,
)

ALLOWED_CUDA_FLEETS = frozenset({"fleet0", "pod_1_2", "quad5090"})


class TestRiverLaunchConfigs(unittest.TestCase):
    def test_all_profiles_valid_immutable_and_sota_plus_10pct(self) -> None:
        self.assertEqual(len(RIVER_PROFILES), 5)
        self.assertEqual(len({s.profile_id for s in RIVER_PROFILES}), 5)
        for spec in RIVER_PROFILES:
            self.assertIn(spec.target_fleet, ALLOWED_CUDA_FLEETS)
            self.assertTrue(spec.stage_dir.startswith("/srv/models/"))
            self.assertGreater(spec.tp, 0)
            self.assertGreater(spec.layers, 0)
            self.assertGreater(spec.hidden_size, 0)
            self.assertGreater(spec.memory_pool_tib, 0.0)
            self.assertIsInstance(spec.engram_layers, tuple)
            self.assertGreaterEqual(spec.target_b1_tok_s, round(spec.sota_b1_tok_s * 1.1, 2))
            if spec.architecture == "River1ForCausalLM":
                self.assertEqual(spec.mandatory_prefix_bos, 128000)
                self.assertEqual(spec.engram_layers, (1, 30))
        with self.assertRaises(FrozenInstanceError):
            RIVER_PROFILES[0].tp = 99

    def test_unknown_profile_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            get_river_profile("river-nonexistent-profile")
        with self.assertRaises(KeyError):
            render_launch_env("river-nonexistent-profile")

    def test_river_decider_v0_matches_pr3277_geometry_and_env(self) -> None:
        bf16 = get_river_profile("river-decider-v0-bf16-tp2")
        fp8 = get_river_profile("river-decider-v0-fp8-tp1")
        self.assertEqual(bf16.layers, 64)
        self.assertEqual(bf16.output_vocab_size, 248077)
        self.assertEqual(fp8.vocab_size, 248320)
        self.assertEqual(fp8.driver_ref, "pr3277:SparkRiver27bDeviceStageModelAt")
        env_fp8 = render_launch_env("river-decider-v0-fp8-tp1")
        self.assertEqual(env_fp8["SPARKPIPE_MODEL_ID"], "river-decider-v0")
        self.assertEqual(env_fp8["SPARKPIPE_QUANT"], "FP8")
        self.assertEqual(env_fp8["SPARKPIPE_TP"], "1")
        self.assertEqual(env_fp8["SPARKPIPE_OUTPUT_VOCAB"], "248077")
        self.assertEqual(env_fp8["SPARKPIPE_NO_DIRECT_DOWNLOAD"], "1")
        self.assertNotIn("SPARKPIPE_MANDATORY_PREFIX_BOS", env_fp8)
        self.assertNotIn("SPARKPIPE_ENGRAM_LAYERS", env_fp8)

    def test_river1_launch_envs_derived_without_drift(self) -> None:
        for spec in RIVER_PROFILES:
            env = render_launch_env(spec.profile_id)
            self.assertEqual(env["SPARKPIPE_MODEL_ID"], spec.model_id)
            self.assertEqual(env["SPARKPIPE_ARCH"], spec.architecture)
            self.assertEqual(env["SPARKPIPE_QUANT"], spec.quant)
            self.assertEqual(env["SPARKPIPE_TP"], str(spec.tp))
            self.assertEqual(env["SPARKPIPE_STAGE_DIR"], spec.stage_dir)
            self.assertEqual(env["SPARKPIPE_OUTPUT_VOCAB"], str(spec.output_vocab_size))
            self.assertEqual(env["SPARKPIPE_NO_DIRECT_DOWNLOAD"], "1")
        env_2tb = render_launch_env("river-1-base-nvfp4-2tb-tp16")
        env_5tb = render_launch_env("river-1-base-fp8-5tb-tp32")
        self.assertEqual(env_2tb["SPARKPIPE_MANDATORY_PREFIX_BOS"], "128000")
        self.assertEqual(env_2tb["SPARKPIPE_ENGRAM_LAYERS"], "1,30")
        self.assertEqual(env_5tb["SPARKPIPE_TP"], "32")
        self.assertEqual(env_5tb["SPARKPIPE_QUANT"], "FP8")


if __name__ == "__main__":
    unittest.main()
