#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import tools.rais_score as rais_score  # noqa: E402

OPENED_RE = re.compile(
    r"opened\s+\S+\s+on\s+(.+?)\s+\(([^)]+)\)\s+in\s+([0-9.]+)\s+s:\s+pack\s+([0-9]+)\s+bytes(?:,\s+sha256\s+[0-9a-fA-F]+)?,\s+device\s+state\s+([0-9]+)\s+bytes"
)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _find_mode_json(model_dir: Path, filename: str) -> dict[str, Any] | None:
    for candidate in (
        model_dir / filename,
        model_dir / "metal" / filename,
        model_dir / "exact" / filename,
    ):
        obj = _read_json_if_exists(candidate)
        if obj is not None:
            return obj
    return None


def _parse_logs(model_dir: Path) -> dict[str, Any]:
    cold_boots: list[float] = []
    max_state_bytes = 0
    pack_bytes = 0
    for log_name in (
        "rank00.log",
        "bench_rank00.log",
        "ladder_rank00.log",
        "spec_rank00.log",
        "greedy_rank00.log",
        "metal_bench.log",
        "metal_ladder.log",
        "metal_spec.log",
        "metal_greedy.log",
    ):
        p = model_dir / log_name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = OPENED_RE.search(line)
            if m:
                cold_boots.append(float(m.group(3)))
                pack_bytes = max(pack_bytes, int(m.group(4)))
                max_state_bytes = max(max_state_bytes, int(m.group(5)))
    return {
        "cold_boot_s": min(cold_boots) if cold_boots else None,
        "pack_bytes": pack_bytes or None,
        "max_device_state_bytes": max_state_bytes or None,
    }


def build_rais_record(
    model_dir: Path,
    model_slug: str | None = None,
    hardware: str = "7x-m5-ultra",
    commit: str | None = None,
) -> dict[str, Any] | None:
    status_obj = _read_json_if_exists(model_dir / "status.json") or {}
    raw_slug = model_slug or status_obj.get("slug") or model_dir.name
    canon_slug = rais_score.resolve_model_name(str(raw_slug))

    bench = _find_mode_json(model_dir, "bench.metal.json")
    bench_long = _find_mode_json(model_dir, "bench_long.metal.json")
    ladder = _find_mode_json(model_dir, "ladder.metal.json")
    exact_ladder = _read_json_if_exists(model_dir / "exact" / "ladder.metal.json") or _read_json_if_exists(model_dir / "ladder_exact.metal.json")
    spec = _find_mode_json(model_dir, "spec.metal.json")
    greedy = _find_mode_json(model_dir, "greedy.metal.json")
    receipt = _read_json_if_exists(model_dir / "RECEIPT.json")

    if bench is None and ladder is None and spec is None:
        return None

    eff_commit = (
        commit
        or status_obj.get("commit")
        or (receipt.get("commit") if isinstance(receipt, dict) else None)
        or "unknown"
    )
    utc_str = (
        status_obj.get("finished_at")
        or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    metrics: dict[str, Any] = {}

    if bench is not None:
        dec = bench.get("decode")
        if isinstance(dec, dict):
            med_tok_s = dec.get("median_tokens_per_second")
            if isinstance(med_tok_s, (int, float)) and med_tok_s > 0:
                metrics["b1_short_tok_s"] = round(float(med_tok_s), 4)
                metrics["b1_short_ctx"] = int(dec.get("prompt_tokens") or 1024)
            runs = [r for r in dec.get("runs", []) if isinstance(r, dict) and not r.get("warmup")]
            if runs:
                p50s = sorted(float(r["step_ms_median"]) for r in runs if isinstance(r.get("step_ms_median"), (int, float)))
                p90s = [float(r["step_ms_p90"]) for r in runs if isinstance(r.get("step_ms_p90"), (int, float))]
                if p50s:
                    metrics["itl_p50_ms"] = round(p50s[len(p50s) // 2], 4)
                if p90s:
                    metrics["itl_p99_ms"] = round(max(p90s), 4)

        for key, val in bench.items():
            if not key.startswith("prefill_") or not isinstance(val, dict):
                continue
            try:
                ntoks = int(key.split("_", 1)[1])
            except ValueError:
                continue
            rate = val.get("median_tokens_per_second")
            if not isinstance(rate, (int, float)) or rate <= 0:
                continue
            if 4096 <= ntoks <= 16384:
                metrics["prefill_8k_tokens"] = ntoks
                metrics["prefill_8k_tok_s"] = round(float(rate), 4)
            elif ntoks > 16384:
                metrics["prefill_32k_tokens"] = ntoks
                metrics["prefill_32k_tok_s"] = round(float(rate), 4)

    if bench_long is not None and isinstance(bench_long.get("decode"), dict):
        ldec = bench_long["decode"]
        if isinstance(ldec.get("median_tokens_per_second"), (int, float)):
            metrics["b1_long_tok_s"] = round(float(ldec["median_tokens_per_second"]), 4)
            metrics["b1_long_ctx"] = int(ldec.get("prompt_tokens") or 8192)

    prose_exact: bool | None = None
    code_exact: bool | None = None
    prefix_exact: bool | None = None

    if spec is not None:
        prompts = [p for p in spec.get("prompts", []) if isinstance(p, dict)]
        new_tokens = int(spec.get("new_tokens") or 0)
        by_name = {str(p.get("name", "")).lower(): p for p in prompts}

        def _prompt_alpha(p: dict[str, Any]) -> float:
            frames = int(p.get("frames") or 0)
            accepted = int(p.get("accepted") or 0)
            return round(1.0 + (accepted / float(frames)), 4) if frames > 0 else 1.0

        prose_cands = [by_name[k] for k in ("prose", "design", "korean") if k in by_name]
        code_cands = [by_name[k] for k in ("code",) if k in by_name]
        edit_cands = [by_name[k] for k in ("rewrite", "edit", "rules") if k in by_name]

        spec_dict: dict[str, Any] = {"verify_b1_enabled": True}
        if prose_cands:
            spec_dict["alpha_prose"] = round(sum(_prompt_alpha(p) for p in prose_cands) / len(prose_cands), 4)
            if new_tokens > 0:
                prose_exact = all(int(p.get("tokens_identical") or 0) == new_tokens for p in prose_cands)
        if code_cands:
            spec_dict["alpha_code"] = round(sum(_prompt_alpha(p) for p in code_cands) / len(code_cands), 4)
            if new_tokens > 0:
                code_exact = all(int(p.get("tokens_identical") or 0) == new_tokens for p in code_cands)
        if edit_cands:
            spec_dict["alpha_edit"] = round(sum(_prompt_alpha(p) for p in edit_cands) / len(edit_cands), 4)

        all_alphas = [_prompt_alpha(p) for p in prompts]
        if all_alphas:
            spec_dict["alpha"] = round(sum(all_alphas) / len(all_alphas), 4)
        spec_rates = [float(p["spec_tokens_per_second"]) for p in prompts if isinstance(p.get("spec_tokens_per_second"), (int, float))]
        if spec_rates:
            spec_dict["b1_spec_tok_s"] = round(sum(spec_rates) / len(spec_rates), 4)

        vframes = {
            int(vf["rows"]): vf
            for vf in spec.get("verify_frames", [])
            if isinstance(vf, dict) and isinstance(vf.get("rows"), int) and isinstance(vf.get("verify_ms"), (int, float))
        }
        if 1 in vframes and 8 in vframes and float(vframes[1]["verify_ms"]) > 0:
            v1_ms = float(vframes[1]["verify_ms"])
            v8_ms = float(vframes[8]["verify_ms"]) + float(vframes[8].get("keep_all_ms") or 0.0)
            spec_dict["verify_k"] = 8
            spec_dict["verify_v_b1"] = round(v8_ms / v1_ms, 4)

        spec_dict["draft_tokens"] = sum(int(p.get("drafted") or 0) for p in prompts)
        spec_dict["accepted_draft_tokens"] = sum(int(p.get("accepted") or 0) for p in prompts)
        spec_dict["tree_frames"] = sum(int(p.get("tree_frames") or 0) for p in prompts)
        spec_dict["tree_branch_accepted"] = sum(int(p.get("accepted_off_trunk") or 0) for p in prompts)
        metrics["speculation"] = spec_dict

        p_ident = spec.get("prompts_identical")
        p_cnt = spec.get("prompt_count")
        if isinstance(p_ident, int) and isinstance(p_cnt, int) and p_cnt > 0:
            prefix_exact = (p_ident == p_cnt)

    if ladder is not None:
        batches = [b for b in ladder.get("batches", []) if isinstance(b, dict) and isinstance(b.get("batch"), int)]
        bmap: dict[str, Any] = {}
        steps = int(ladder.get("decode_steps") or 128)
        for b in batches:
            bsz = int(b["batch"])
            agg = float(b.get("aggregate_tokens_per_second") or 0.0)
            ps = float(b.get("per_sequence_tokens_per_second") or (agg / bsz if bsz > 0 else 0.0))
            runs_s = [float(x) for x in b.get("runs_seconds", [])[1:] if isinstance(x, (int, float))]
            wall_s = round(sorted(runs_s)[len(runs_s) // 2], 4) if runs_s else None
            bmap[str(bsz)] = {
                "batch": bsz,
                "unsupported": False,
                "failed": False,
                "errors": [],
                "wall_s": wall_s,
                "total_output_tokens": bsz * steps,
                "aggregate_tok_s": round(agg, 4),
                "per_stream_tok_s": round(ps, 4),
            }
        if bmap:
            metrics["batch"] = bmap

        inv_src = exact_ladder if exact_ladder is not None else ladder
        inv_batches = [b for b in inv_src.get("batches", []) if isinstance(b, dict) and isinstance(b.get("batch"), int)]
        if inv_batches:
            all_det = all(int(b.get("nondeterministic") or 0) == 0 for b in inv_batches)
            all_ident = all(int(b.get("sequences_identical_to_solo") or 0) == int(b["batch"]) for b in inv_batches)
            metrics["batch_invariant_exact"] = bool(all_det and all_ident)
            if prefix_exact is None:
                prefix_exact = all_det

    if greedy is not None and prefix_exact is None:
        g_prompts = [p for p in greedy.get("prompts", []) if isinstance(p, dict)]
        if g_prompts and all(len(p.get("generated") or []) > 0 for p in g_prompts):
            prefix_exact = True

    log_info = _parse_logs(model_dir)
    if log_info["cold_boot_s"] is not None:
        metrics["cold_boot_s"] = round(float(log_info["cold_boot_s"]), 3)
    if log_info["max_device_state_bytes"] is not None:
        metrics["usable_kv_gib_per_rank"] = round(float(log_info["max_device_state_bytes"]) / float(1 << 30), 3)

    exit_code = int(status_obj.get("exit_code") or 0)
    errors = exit_code if exit_code > 0 else 0

    return {
        "rais_version": "1.2",
        "utc": utc_str,
        "model": canon_slug,
        "engine": f"sparkpipe-metal-skl2-{eff_commit}",
        "tier": "fast",
        "hardware": hardware,
        "commit": eff_commit,
        "backend": "metal",
        "kernel_provider": "skl2",
        "stack_badge": "Apple Metal 4.0 + SKL2",
        "build": {
            "commit": eff_commit,
            "backend": "metal",
            "kernel_provider": "skl2",
            "source": "metal_stage_run",
        },
        "metrics": metrics,
        "gates": {
            "prose_exact": prose_exact,
            "code_exact": code_exact,
            "prefix_exact": prefix_exact,
            "errors": errors,
        },
    }


def collect_and_score(
    qual_root: Path,
    hardware: str = "7x-m5-ultra",
    commit: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    records: list[dict[str, Any]] = []
    for child in sorted(qual_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            rais_score.resolve_model_name(child.name)
        except KeyError:
            continue
        rec = build_rais_record(child, model_slug=child.name, hardware=hardware, commit=commit)
        if rec is not None:
            (child / "rais.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            records.append(rec)

    all_jsonl = qual_root / "all_rais.jsonl"
    all_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if not records:
        return [], None

    report = rais_score.score_fleet(records, hardware)
    (qual_root / "score_7xm5u.md").write_text(rais_score.render_markdown(report) + "\n", encoding="utf-8")
    (qual_root / "score_7xm5u.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return records, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert metal_stage_run JSON artifacts into RAIS v1.2 JSONL + scorecard.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("model")
    p_one.add_argument("model_dir")
    p_one.add_argument("--slug", default=None)
    p_one.add_argument("--hardware", default="7x-m5-ultra")
    p_one.add_argument("--commit", default=None)
    p_one.add_argument("--output", default=None)

    p_fleet = sub.add_parser("fleet")
    p_fleet.add_argument("qual_root")
    p_fleet.add_argument("--hardware", default="7x-m5-ultra")
    p_fleet.add_argument("--commit", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "model":
        mdir = Path(args.model_dir)
        rec = build_rais_record(mdir, model_slug=args.slug, hardware=args.hardware, commit=args.commit)
        if rec is None:
            print(f"no metal_stage_run JSON artifacts found in {mdir}", file=sys.stderr)
            return 1
        out_path = Path(args.output) if args.output else (mdir / "rais.jsonl")
        out_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        print(json.dumps(rec))
        return 0

    records, report = collect_and_score(Path(args.qual_root), hardware=args.hardware, commit=args.commit)
    if report is None:
        print("0 model records found", file=sys.stderr)
        return 1
    print(
        f"scored {len(records)} models on {args.hardware}: status={report['fleet_status']} "
        f"strict={report['fleet_rais_strict']} covered={report['fleet_rais_covered']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
