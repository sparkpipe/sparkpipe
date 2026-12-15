#!/usr/bin/env python3
"""Single-source-of-truth website model & RAIS generator (3 views, zero drift).

Reads site/models-catalog.json (via tools/rais_score.py), PERFORMANCE_STATUS.md,
qualification/rais_history.jsonl, and qualification receipts; updates site/pricing.js,
site/fleets.html, site/fleets-ko.html, and site/rais-data.json.
"""

import html
import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import rais_score  # noqa: E402

ROOT = TOOLS_DIR.parents[0]
SITE = ROOT / "site"
CATALOG_PATH = SITE / "models-catalog.json"
PRICING_PATH = SITE / "pricing.js"
RAIS_DATA_PATH = SITE / "rais-data.json"
PERF_STATUS_PATH = ROOT / "PERFORMANCE_STATUS.md"
RAIS_HISTORY_PATH = ROOT / "qualification" / "rais_history.jsonl"
WAVE6_JSONL_PATH = ROOT / "qualification" / "releases" / "wave6-ededce093" / "rais-fleet-16x-gb10-1x100g.jsonl"

TRACK_EN = {"core": "Core", "qualified": "Qualified", "verifying": "Verifying"}
TRACK_KO = {"core": "핵심", "qualified": "검증", "verifying": "검증 중"}
LISTING_EN = {"listed": "Listed", "listed_text_only": "Listed, text only", "not_listed": "Not listed"}
LISTING_KO = {"listed": "게시", "listed_text_only": "게시, 텍스트만", "not_listed": "게시하지 않음"}
MODELS_START, MODELS_END = "<!-- DRY:MODELS:START -->", "<!-- DRY:MODELS:END -->"
NEXT_START, NEXT_END = "<!-- DRY:NEXT_MODELS:START -->", "<!-- DRY:NEXT_MODELS:END -->"
RAW_KEYS = (
    "b1_short_tok_s", "b1_long_tok_s", "b1_spec_tok_s", "alpha", "verify_v_b1", "verify_v_b8",
    "b4_tok_s", "b8_tok_s", "b16_tok_s", "b32_tok_s", "b64_tok_s", "b8_long_tok_s",
    "prefill_8k_tok_s", "prefill_32k_tok_s", "warm_8k_ttft_ms", "cold_boot_s",
    "usable_kv_gib_per_rank", "batch_invariant_exact",
)


def parse_perf_status():
    text = PERF_STATUS_PATH.read_text(encoding="utf-8")
    rest = text[text.index("## All served models"):]
    next_sec = rest.find("\n## ", 1)
    section = rest[:next_sec] if next_sec > 0 else rest
    out, in_table = {}, False
    for line in section.splitlines():
        m = re.match(r"^\|\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|", line)
        if m:
            in_table = True
            out[m.group(1).strip()] = {
                "swap_s": float(m.group(2).replace("s", "").strip()),
                "decode": float(m.group(3).replace("tok/s", "").replace(",", "").strip()),
                "prefill": int(round(float(m.group(5).replace("tok/s", "").replace(",", "").strip()))),
                "perf_rais": float(m.group(6).strip()),
            }
        elif in_table and not line.startswith("|"):
            break
    return out


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []


def wave6_raw_metrics(rec):
    m = rec.get("metrics") or {}
    sp, batch = m.get("speculation") or {}, m.get("batch") or {}

    def b_agg(k):
        ent = batch.get(str(k))
        return ent.get("aggregate_tok_s") if isinstance(ent, dict) and not ent.get("unsupported") and not ent.get("failed") else None

    return {
        "b1_short_tok_s": m.get("b1_short_tok_s"), "b1_long_tok_s": m.get("b1_long_tok_s"),
        "itl_p50_ms": m.get("itl_p50_ms"), "itl_p99_ms": m.get("itl_p99_ms"),
        "b1_spec_tok_s": sp.get("b1_spec_tok_s"), "alpha": sp.get("alpha"),
        "verify_v_b1": sp.get("verify_v_b1"), "verify_v_b8": sp.get("verify_v_b8"),
        "b8_spec_tok_s": sp.get("b8_spec_tok_s"),
        "b4_tok_s": b_agg(4), "b8_tok_s": b_agg(8), "b16_tok_s": b_agg(16), "b32_tok_s": b_agg(32), "b64_tok_s": b_agg(64),
        "b8_long_tok_s": m.get("b8_long_tok_s"),
        "prefill_8k_tok_s": m.get("prefill_8k_tok_s"), "prefill_32k_tok_s": m.get("prefill_32k_tok_s"),
        "warm_ttft_ms": m.get("warm_8k_ttft_ms"), "cold_boot_s": m.get("cold_boot_s"),
        "usable_kv_gib_per_rank": m.get("usable_kv_gib_per_rank"), "batch_invariant_exact": m.get("batch_invariant_exact"),
    }


def model_rooflines(mid, hw_name="16x-gb10-1x100g"):
    spec = rais_score.MODEL_SPECS.get(mid)
    if spec is None:
        return None
    hw = rais_score.HARDWARE_PROFILES[hw_name]
    rf1 = rais_score.compute_roofline(spec, hw, batch=1, ctx=256)
    rfp = rais_score.compute_roofline(spec, hw, batch=1, ctx=8192, rows_per_seq=8192, is_prefill=True)
    return {
        "b1_floor_tok_s": rf1.floor_tok_s, "b1_bottleneck": rf1.binding_bottleneck,
        "b1_t_c_ms": round(rf1.t_compute_ms, 2), "b1_t_m_ms": round(rf1.t_memory_ms, 2), "b1_t_n_ms": round(rf1.t_network_ms, 2),
        "pf8k_floor_tok_s": rfp.floor_tok_s, "pf8k_bottleneck": rfp.binding_bottleneck, "pf8k_overlap_max": round(rfp.overlap_gain_max, 2),
    }


def build_model_history(mid, snaps):
    pts = []
    for snap in snaps:
        m = (snap.get("models") or {}).get(mid)
        if not m:
            continue
        raw, pil = m.get("raw") or {}, m.get("pillars") or {}
        pts.append({
            "label": snap.get("label"), "release": snap.get("release"), "utc": snap.get("utc"),
            "stack": "Zero-NVIDIA NVRM + skl2" if "skl2" in (snap.get("label") or "").lower() else "CUDA 13.0",
            "status": m.get("status"),
            "rais": m.get("raw_rais") if m.get("raw_rais") is not None else m.get("rais"),
            "base_r": m.get("base_r"),
            "pillars": [pil.get("P1"), pil.get("P2"), pil.get("P3"), pil.get("P4"), pil.get("P5")],
            "b1_short_tok_s": raw.get("b1_short_tok_s"), "b1_spec_tok_s": raw.get("b1_spec_tok_s"),
            "prefill_8k_tok_s": raw.get("prefill_8k_tok_s"), "b8_tok_s": raw.get("b8_tok_s"), "b64_tok_s": raw.get("b64_tok_s"),
        })
    return pts


def derive_checkpoint(fm):
    if fm.get("checkpoint"):
        return fm["checkpoint"]
    url = fm.get("license_url") or ""
    if "huggingface.co/" in url:
        return url.split("huggingface.co/", 1)[1].strip("/")
    return None


def build_unified_catalog(catalog_src, perf_map, rais_data, history_snaps, wave6_map):
    basket_by_id = {m["model"]: m for m in rais_data.get("models", [])}
    latest_hist = (history_snaps[-1].get("models") if history_snaps else {}) or {}
    entries = []
    for group, is_staging in (("fleet_models", False), ("staging_models", True)):
        for fm in catalog_src.get(group, []):
            mid = fm["id"]
            spec = rais_score.MODEL_SPECS.get(mid)
            perf, basket, hist = perf_map.get(mid), basket_by_id.get(mid), build_model_history(mid, history_snaps)
            rf = model_rooflines(mid)
            in_b = bool(spec and spec.fleet_weight > 0.0)
            ckpt = derive_checkpoint(fm)
            aliases = list((fm.get("rais") or {}).get("aliases") or [])
            entry = {
                "id": mid, "name": fm["name"], "publisher": fm.get("publisher", ""),
                "publisher_ko": fm.get("publisher_ko", fm.get("publisher", "")),
                "license": fm.get("license", "Open weights (qualifying)"),
                "license_url": fm.get("license_url"),
                "checkpoint": ckpt,
                "checkpoint_date": fm.get("checkpoint_date"),
                "supported_checkpoints": fm.get("supported_checkpoints") or ([fm["checkpoint_date"]] if fm.get("checkpoint_date") else []),
                "checkpoint_note": fm.get("checkpoint_note"),
                "checkpoint_note_ko": fm.get("checkpoint_note_ko"),
                "aliases": aliases,
                "context": fm.get("context", "256K"),
                "track": "staging" if is_staging else fm["track"],
                "listing": "staging" if is_staging else fm["listing"],
                "in_basket": in_b, "precision": fm.get("precision", ""), "drafter": fm.get("drafter", ""),
                "perf_decode": perf["decode"] if perf else None, "perf_prefill": perf["prefill"] if perf else None,
                "perf_rais": perf["perf_rais"] if perf else None, "swap_s": perf["swap_s"] if perf else None,
                "history": hist, "status": "STAGING" if is_staging else "PENDING",
                "rais": None, "raw_rais": None, "base_r": None, "delta_vs_base": None, "peak_rais": None,
                "pillars": None, "submetric_scores": None, "submetric_bottlenecks": None,
                "measured_submetrics": [], "measured_count": 0, "rooflines": rf,
                "raw_metrics": {}, "gates": None, "failed_gates": [],
                "tier": spec.tier if spec else None,
                "fleet_weight_pct": round(spec.fleet_weight * 100.0, 2) if spec and spec.fleet_weight > 0 else None,
                "active_params_b": round(spec.active_params_b, 2) if spec else None,
                "dtype": spec.dtype if spec else fm.get("precision", ""),
                "stack_badge": "Zero-NVIDIA NVRM + skl2", "receipt": None,
            }
            if is_staging:
                entry["status_note"] = fm.get("status", "")
                entry["status_note_ko"] = fm.get("status_ko", fm.get("status", ""))
            if basket:
                raw = dict(basket.get("raw_metrics") or {})
                lh_raw = (latest_hist.get(mid) or {}).get("raw") or {}
                for k in RAW_KEYS:
                    if k not in raw and lh_raw.get(k) is not None:
                        raw[k] = lh_raw[k]
                if "warm_ttft_ms" not in raw and raw.get("warm_8k_ttft_ms") is not None:
                    raw["warm_ttft_ms"] = raw["warm_8k_ttft_ms"]
                cur = basket.get("rais") if basket.get("rais") is not None else basket.get("raw_rais")
                base = hist[0]["rais"] if hist and hist[0].get("rais") is not None else None
                fg = basket.get("failed_gates") or []
                entry.update({
                    "status": basket.get("status", entry["status"]), "rais": cur, "raw_rais": basket.get("raw_rais"),
                    "base_r": basket.get("base_r"),
                    "delta_vs_base": round(cur - base, 2) if (cur is not None and base is not None) else None,
                    "peak_rais": max((p["rais"] for p in hist if p.get("rais") is not None), default=cur),
                    "pillars": basket.get("pillars"), "submetric_scores": basket.get("submetric_scores"),
                    "submetric_bottlenecks": basket.get("submetric_bottlenecks"),
                    "measured_submetrics": basket.get("measured_submetrics", []),
                    "measured_count": basket.get("measured_count", 0), "rooflines": basket.get("rooflines") or rf,
                    "raw_metrics": raw, "failed_gates": fg,
                    "gates": {
                        "prose_exact": "prose_exact" not in fg and "spec_exact_prose" not in fg,
                        "code_exact": "code_exact" not in fg and "spec_exact_code" not in fg,
                        "prefix_exact": "prefix_exact" not in fg and "prefix_exact_gx" not in fg,
                        "errors": 0 if not any(g.startswith("errors") for g in fg) else 1,
                    },
                    "stack_badge": basket.get("stack_badge") or (rais_data.get("fleet") or {}).get("stack_badge"),
                    "receipt": basket.get("receipt"),
                })
            elif mid in wave6_map:
                w6 = wave6_map[mid]
                raw, gates = wave6_raw_metrics(w6), w6.get("gates") or {}
                ok = all(gates.get(g) for g in ("prose_exact", "code_exact", "prefix_exact")) and gates.get("errors", 0) == 0
                score = perf["perf_rais"] if perf else None
                entry.update({
                    "status": "VALID" if ok else "INVALID", "rais": score, "raw_rais": score, "peak_rais": score,
                    "measured_count": 15, "raw_metrics": raw, "gates": gates,
                    "stack_badge": w6.get("stack_badge") or "CUDA 13.0", "receipt": "wave6-ededce093",
                })
                if not entry["history"] and score is not None:
                    entry["history"] = [{
                        "label": "Wave-6", "release": "wave6-ededce093", "utc": w6.get("utc"),
                        "stack": entry["stack_badge"], "status": entry["status"], "rais": score,
                        "base_r": None, "pillars": None, "b1_short_tok_s": raw.get("b1_short_tok_s"),
                        "b1_spec_tok_s": raw.get("b1_spec_tok_s"), "prefill_8k_tok_s": raw.get("prefill_8k_tok_s"),
                        "b8_tok_s": raw.get("b8_tok_s"), "b64_tok_s": raw.get("b64_tok_s"),
                    }]
            entries.append(entry)
    return entries


def render_pricing_js(existing_text, catalog_entries):
    listed = [e for e in catalog_entries if e["listing"].startswith("listed")]
    lines = []
    for i, e in enumerate(listed):
        comma = "," if i < len(listed) - 1 else ""
        dec = "null" if e["perf_decode"] is None else f"{e['perf_decode']:.1f}"
        pf = "null" if e["perf_prefill"] is None else str(e["perf_prefill"])
        rais = "null" if e["rais"] is None else f"{e['rais']:.2f}"
        lines.append(f'    {{ "id": "{e["id"]}", "name": "{e["name"]}", "decode": {dec}, "prefill": {pf}, "rais": {rais} }}{comma}')
    updated, count = re.subn(r'  "models": \[.*?  \]', '  "models": [\n' + "\n".join(lines) + "\n  ]", existing_text, count=1, flags=re.S)
    if count != 1:
        raise RuntimeError("Could not locate models array in site/pricing.js")
    return updated


def render_fleet_models_table(catalog_src, catalog_by_id, lang):
    ko = lang == "ko"
    rais_page = "rais-ko.html" if ko else "rais.html"
    header = (
        '      <tr><th>모델</th><th>체크포인트</th><th>배포자</th><th>라이선스</th><th class="num">컨텍스트 창</th>'
        '<th class="num">디코드, 단일 요청</th><th class="num">프리필, 7K 프롬프트</th>'
        '<th class="num">RAIS</th><th>분류</th><th>게시 여부</th></tr>'
    ) if ko else (
        '      <tr><th>Model</th><th>Checkpoint</th><th>Publisher</th><th>License</th><th class="num">Context window</th>'
        '<th class="num">Decode, one request</th><th class="num">Prefill, 7K prompt</th>'
        '<th class="num">RAIS</th><th>Track</th><th>Listing</th></tr>'
    )
    rows = [header]
    for fm in catalog_src["fleet_models"]:
        e = catalog_by_id[fm["id"]]
        mid, name = html.escape(fm["id"]), html.escape(fm["name"])
        pub = html.escape(fm["publisher_ko"] if ko else fm["publisher"])
        lic, url = html.escape(fm["license"]), html.escape(fm["license_url"], quote=True)
        ckpt = e.get("checkpoint") or ""
        short_ckpt = ckpt.split("/", 1)[1] if "/" in ckpt else ckpt
        ckpt_date = fm.get("checkpoint_date")
        sup = fm.get("supported_checkpoints") or []
        other_revs = [r for r in sup if r != ckpt_date]
        ckpt_parts = []
        if ckpt_date:
            ckpt_parts.append(f'<span class="ckpt-badge">{html.escape(ckpt_date)}</span> ')
        if short_ckpt:
            ckpt_parts.append(f'<span class="mono ckpt-repo">{html.escape(short_ckpt)}</span>')
        if other_revs:
            compat_txt = (f"호환: {', '.join(other_revs)}" if ko else f"also supports {', '.join(other_revs)}")
            ckpt_parts.append(f'<br><span class="ckpt-compat">{html.escape(compat_txt)}</span>')
        ckpt_cell = "".join(ckpt_parts) or "–"
        dec = "–" if e["perf_decode"] is None else f"{e['perf_decode']:.1f} tok/s{' ¹' if fm.get('decode_footnote') else ''}"
        pf = "–" if e["perf_prefill"] is None else f"{e['perf_prefill']:,} tok/s"
        rais = f'<a href="{rais_page}?model={mid}#scorecard">{e["rais"]:.2f}</a>' if e["rais"] is not None else "–"
        rows.append(
            f'      <tr><td><b>{name}</b><br><span class="mono">{mid}</span></td>'
            f'<td class="ckpt-cell">{ckpt_cell}</td><td>{pub}</td>'
            f'<td><a href="{url}">{lic}</a></td><td class="num">{html.escape(fm["context"])}</td>'
            f'<td class="num">{dec}</td><td class="num">{pf}</td><td class="num">{rais}</td>'
            f'<td>{(TRACK_KO if ko else TRACK_EN)[fm["track"]]}</td><td>{(LISTING_KO if ko else LISTING_EN)[fm["listing"]]}</td></tr>'
        )
    return "    <table>\n" + "\n".join(rows) + "\n    </table>"


def render_staging_table(catalog_src, lang):
    ko = lang == "ko"
    header = "      <tr><th>모델 계열</th><th>정밀도 / 아키텍처</th><th>추측 / 드래프터</th><th>현재 상태</th></tr>" if ko else "      <tr><th>Model family</th><th>Precision / Architecture</th><th>Speculation / Drafter</th><th>Status</th></tr>"
    rows = [header]
    for sm in catalog_src.get("staging_models", []):
        cdate = sm.get("checkpoint_date")
        cbadge = f' <span class="ckpt-badge">{html.escape(cdate)}</span>' if cdate else ""
        rows.append(
            f'      <tr><td><b>{html.escape(sm["name"])}</b>{cbadge}</td>'
            f'<td>{sm["precision_html_ko"] if ko else sm["precision_html"]}</td>'
            f'<td>{sm["drafter_html_ko"] if ko else sm["drafter_html"]}</td>'
            f'<td>{html.escape(sm["status_ko"] if ko else sm["status"])}</td></tr>'
        )
    return "    <table>\n" + "\n".join(rows) + "\n    </table>"


def replace_marker_block(text, start_marker, end_marker, replacement):
    pattern = re.compile(rf"({re.escape(start_marker)}\n).*?(\n\s*{re.escape(end_marker)})", flags=re.S)
    updated, count = pattern.subn(lambda m: m.group(1) + replacement + m.group(2), text, count=1)
    if count != 1:
        raise RuntimeError(f"Missing DRY markers {start_marker} .. {end_marker}")
    return updated


def refresh_rais_scorecard(rais_data, history_snaps):
    out_obj = dict(rais_data)
    if not history_snaps:
        return out_obj
    latest = history_snaps[-1]
    rec_rel = latest.get("receipt")
    rec_path = ROOT / rec_rel if rec_rel else None
    if rec_path and rec_path.is_file():
        rep = rais_score.score_fleet(
            rais_score.load_jsonl(rec_path), "16x-gb10-1x100g",
            stack_badge_override=(rais_data.get("fleet") or {}).get("stack_badge") or "Pure C11 + SKL2",
            expected_commit=latest.get("release"), require_commit=bool(latest.get("release")),
        )
        scored_html = json.loads(rais_score.render_html_data(rep, receipt_label=rec_rel))
        for k in ("rais_version", "basket_id", "index_divisor", "hardware", "fleet", "models", "roi_top", "submetrics_meta"):
            out_obj[k] = scored_html[k]
    return out_obj


def expected_outputs():
    catalog_src = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    perf_map = parse_perf_status()
    history_snaps = load_jsonl(RAIS_HISTORY_PATH)
    rais_data = refresh_rais_scorecard(json.loads(RAIS_DATA_PATH.read_text(encoding="utf-8")), history_snaps)
    wave6_map = {r["model"]: r for r in load_jsonl(WAVE6_JSONL_PATH) if r.get("model")}
    catalog_entries = build_unified_catalog(catalog_src, perf_map, rais_data, history_snaps, wave6_map)
    catalog_by_id = {e["id"]: e for e in catalog_entries}

    out = {PRICING_PATH: render_pricing_js(PRICING_PATH.read_text(encoding="utf-8"), catalog_entries)}
    for lang, fname in (("en", "fleets.html"), ("ko", "fleets-ko.html")):
        path = SITE / fname
        txt = replace_marker_block(path.read_text(encoding="utf-8"), MODELS_START, MODELS_END, render_fleet_models_table(catalog_src, catalog_by_id, lang))
        txt = replace_marker_block(txt, NEXT_START, NEXT_END, render_staging_table(catalog_src, lang))
        out[path] = txt
    rais_out_obj = dict(rais_data)
    rais_out_obj["catalog"] = catalog_entries
    out[RAIS_DATA_PATH] = json.dumps(rais_out_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    return out


def main():
    check_only = "--check" in sys.argv[1:]
    stale = []
    for path, content in expected_outputs().items():
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != content:
            if check_only:
                stale.append(str(path.relative_to(ROOT)))
            else:
                path.write_text(content, encoding="utf-8")
                print(f"updated {path.relative_to(ROOT)}")
    if check_only and stale:
        print("DRY site model outputs out of date (run `python3 tools/site_models.py`):", ", ".join(stale))
        return 1
    if check_only:
        print("site_models: pricing.js, fleets.html, fleets-ko.html, and rais-data.json match models-catalog.json + receipts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
