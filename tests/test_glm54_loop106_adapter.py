import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT / "examples" / "model_descriptions" / "glm54_loop106_resident_decode_stage_nvfp4_firmware.json"
MAKEFILE_PATH = ROOT / "Makefile"


class Glm54Loop106AdapterTest(unittest.TestCase):
    def test_contract_geometry_and_precision(self):
        doc = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 1)
        meta = doc["metadata"]
        geom = meta["module_geometry"]
        self.assertEqual(geom["layer_count"], 78)
        self.assertEqual(geom["prelude_layers"] + geom["loop_layers"] * geom["loop_cycles"] + geom["coda_layers"], 106)
        self.assertEqual(geom["effective_steps"], 106)
        self.assertEqual(geom["loop_swa_window"], 128)
        self.assertEqual(geom["hidden_dimension"], 6144)
        self.assertEqual(geom["output_vocab_count"], 154880)
        self.assertEqual(geom["moe_expert_count"], 256)
        self.assertEqual(geom["moe_top_k"], 8)
        self.assertEqual(geom["tp_degree"], 16)
        prec = meta["precision_contract"]
        self.assertEqual(prec["linear_weight_codec"], "bf16")
        self.assertEqual(prec["expert_weight_codec"], "nvfp4")
        self.assertEqual(prec["expert_weight_codec_id"], 6)
        self.assertEqual(prec["expert_scale_group_size"], 16)
        self.assertEqual(prec["kv_cache_codec"], "bf16")
        self.assertFalse(prec["fallback_allowed"])
        self.assertEqual(meta["source_model"]["id"], "zai-org/GLM-5.4")
        self.assertEqual(len(meta["source_model"]["revision"]), 64)

    def test_makefile_wiring_and_dry_run(self):
        mk = MAKEFILE_PATH.read_text(encoding="utf-8")
        self.assertIn("GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER :=", mk)
        self.assertIn("glm54_loop106: $(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER)", mk)
        self.assertIn("$(GLM54_LOOP106_NVFP4_TP16_SERVING_ADAPTER)", mk)
        proc = subprocess.run(
            ["make", "-C", str(ROOT), "-n", "glm54_loop106"],
            check=True,
            capture_output=True,
            text=True,
        )
        out = proc.stdout
        self.assertIn("libglm54_loop106_nvfp4_tp16_serving_adapter.", out)
        self.assertIn("SPARK_WEIGHT_CODEC_BF16", out)
        self.assertIn("SPARK_WEIGHT_CODEC_NVFP4_E2M1", out)
        self.assertIn("glm54_loop106-nvfp4-tp16", out)
        self.assertIn("zai-org/GLM-5.4", out)
        self.assertIn("glm54_loop106_nvfp4_tp16_stage", out)


if __name__ == "__main__":
    unittest.main()
