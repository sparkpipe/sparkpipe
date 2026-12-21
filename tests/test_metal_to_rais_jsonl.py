#!/usr/bin/env python3
"""Unit test for tools/devcycle/metal_to_rais_jsonl.py against real M5 Ultra qualification JSON fixtures."""
import json
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.devcycle.metal_to_rais_jsonl import build_rais_record, collect_and_score  # noqa: E402
import tools.rais_score as rais_score  # noqa: E402


def main() -> int:
    qwen_dir = ROOT / "qualification" / "metal" / "qwen38_27b" / "3b09cd778"
    gemma_dir = ROOT / "qualification" / "metal" / "gemma4_26b" / "662c49da2"
    assert qwen_dir.is_dir() and gemma_dir.is_dir(), "expected checked-in M5 Ultra fixtures"

    rec_qwen = build_rais_record(qwen_dir, model_slug="qwen3.8-27b", hardware="7x-m5-ultra", commit="3b09cd778")
    assert rec_qwen is not None
    scored_qwen = rais_score.score_model(rec_qwen, "7x-m5-ultra")
    assert scored_qwen["status"] == "VALID", f"expected VALID, got {scored_qwen}"
    assert scored_qwen["certified_rais"] is not None and scored_qwen["certified_rais"] > 0.0
    assert scored_qwen["pillars"]["P1"] > 0.0
    assert scored_qwen["pillars"]["P2"] > 0.0
    assert scored_qwen["pillars"]["P3"] > 0.0
    assert scored_qwen["pillars"]["P4"] > 0.0
    assert scored_qwen["pillars"]["P5"] == 100.0 or scored_qwen["submetrics"]["p5c_batch_invariance"]["score"] == 100.0

    with tempfile.TemporaryDirectory(prefix="sp_rais_conv_") as tmp:
        troot = pathlib.Path(tmp)
        for slug, src in (("qwen3.8-27b", qwen_dir), ("gemma-4-26b-a4b", gemma_dir)):
            dst = troot / slug
            dst.mkdir(parents=True)
            shutil.copytree(src / "metal", dst / "metal")
            if (src / "exact").is_dir():
                shutil.copytree(src / "exact", dst / "exact")
            bench_log = ROOT / "qualification" / "metal" / "qwen38_27b" / "a2bd02d0a" / "metal_bench.log"
            if bench_log.is_file():
                shutil.copy2(bench_log, dst / "rank00.log")
            (dst / "status.json").write_text(
                json.dumps({"slug": slug, "commit": "18257cf9d", "exit_code": 0, "finished_at": "2026-12-20T03:00:00Z"}),
                encoding="utf-8",
            )

        records, report = collect_and_score(troot, hardware="7x-m5-ultra", commit="18257cf9d")
        assert len(records) == 2
        assert report is not None
        assert report["fleet_status"] == "PARTIAL", f"expected PARTIAL for 2/56 valid models, got {report['fleet_status']}"
        assert report["valid_models"] == 2
        assert report["fleet_rais_covered"] is not None and report["fleet_rais_covered"] > 0.0
        assert (troot / "score_7xm5u.md").is_file()
        assert (troot / "score_7xm5u.json").is_file()
        print(
            f"PASS metal_to_rais_jsonl verified: 2 real M5U models -> status={report['fleet_status']} "
            f"covered_rais={report['fleet_rais_covered']:.2f} strict_rais={report['fleet_rais_strict']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
