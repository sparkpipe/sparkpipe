import json
import unittest

from tools.serving.river_launch_configs import (
    RIVER_PROFILES,
    get_river_profile,
    render_launch_env,
)

ALLOWED_CUDA_FLEETS = frozenset({"fleet0", "pod_1_2", "quad5090"})


class TestRiverLaunchConfigs(unittest.TestCase):
    def test_all_profiles_valid_and_meet_sota_plus_10pct(self) -> None:
        self.assertEqual(len(RIVER_PROFILES), 5)
        for spec in RIVER_PROFILES:
            self.assertIn(spec.target_fleet, ALLOWED_CUDA_FLEETS)
            self.assertTrue(spec.stage_dir.startswith("/srv/models/"))
            self.assertGreaterEqual(spec.target_b1_tok_s, round(spec.sota_b1_tok_s * 1.1, 2))
            if spec.architecture == "River1ForCausalLM":
                self.assertEqual(spec.mandatory_prefix_bos, 128000)
                self.assertEqual(spec.engram_layers, [1, 30])

    def test_river_decider_v0_matches_pr3277_geometry(self) -> None:
        bf16 = get_river_profile("river-decider-v0-bf16-tp2")
        fp8 = get_river_profile("river-decider-v0-fp8-tp1")
        self.assertEqual(bf16.layers, 64)
        self.assertEqual(bf16.output_vocab_size, 248077)
        self.assertEqual(fp8.vocab_size, 248320)
        self.assertEqual(fp8.driver_ref, "pr3277:SparkRiver27bDeviceStageModelAt")

    def test_river1_2tb_and_5tb_launch_envs(self) -> None:
        env_2tb = render_launch_env("river-1-base-nvfp4-2tb-tp16")
        env_5tb = render_launch_env("river-1-base-fp8-5tb-tp32")
        self.assertEqual(env_2tb["SPARKPIPE_TP"], "16")
        self.assertEqual(env_2tb["SPARKPIPE_MANDATORY_PREFIX_BOS"], "128000")
        self.assertEqual(env_2tb["SPARKPIPE_ENGRAM_LAYERS"], "1,30")
        self.assertEqual(env_2tb["SPARKPIPE_NO_DIRECT_DOWNLOAD"], "1")
        self.assertEqual(env_5tb["SPARKPIPE_TP"], "32")
        self.assertEqual(env_5tb["SPARKPIPE_QUANT"], "FP8")
        self.assertTrue(json.dumps(env_2tb))


if __name__ == "__main__":
    unittest.main()
