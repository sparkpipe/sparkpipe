#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ALPHA_REF = 4.0
SLA_MIN_RATIO = 0.25
GIB_BYTES = float(1 << 30)
PILLAR_ORDER = ("P1", "P2", "P3", "P4", "P5")

SUBMETRIC_SPECS = (
    ("p1a_short_b1", "P1", "1a Short-ctx B1 (C=256)", 0.108),
    ("p1b_long_b1", "P1", "1b Long-ctx B1 (C=64K-128K)", 0.081),
    ("p1c_tail_jitter", "P1", "1c Tail Jitter (p50/p99 ITL)", 0.036),
    ("p2a_spec_acceptance", "P2", "2a Spec Acceptance (alpha vs 4.0)", 0.108),
    ("p2b_verify_b1", "P2", "2b-i B1 Verify & Draft Eff (1/V)", 0.072),
    ("p2b_verify_b8", "P2", "2b-ii B8 Batched Verify Eff (1/V)", 0.045),
    ("p3a_interactive_batch", "P3", "3a Interactive Batch (B=4,8,16 + SLA)", 0.090),
    ("p3b_high_concurrency", "P3", "3b High-Concurrency (B=32,64)", 0.081),
    ("p3c_long_ctx_batch", "P3", "3c Long-Ctx Batch (B=8 @ 32K-64K)", 0.054),
    ("p4a_cold_prefill_8k", "P4", "4a Cold Prefill (8K)", 0.072),
    ("p4b_long_cold_prefill", "P4", "4b Long Cold Prefill (32K/128K+)", 0.081),
    ("p4c_multiturn_prefix_ttft", "P4", "4c Multi-Turn Prefix Reuse TTFT", 0.072),
    ("p5a_cold_boot", "P5", "5a Cold Boot / Model Swap Eff", 0.050),
    ("p5b_memory_efficiency", "P5", "5b Usable KV Memory Eff", 0.030),
    ("p5c_batch_invariance", "P5", "5c Batch-Size Bit-Invariance", 0.020),
)
SUBMETRIC_WEIGHTS = {k: w for k, _, _, w in SUBMETRIC_SPECS}
SUBMETRIC_PILLAR = {k: p for k, p, _, _ in SUBMETRIC_SPECS}
SUBMETRIC_LABELS = {k: lbl for k, _, lbl, _ in SUBMETRIC_SPECS}
PILLAR_NAMES = {
    "P1": "Single-Stream Decode",
    "P2": "Speculation",
    "P3": "Batch & Concurrency Scaling",
    "P4": "Prefill & Multi-Turn Agent Loops",
    "P5": "Operational & Systems Physics",
}


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    description: str
    ranks: int
    mem_bw_gb_s_per_rank: float
    bf16_tflops_per_rank: float
    fp8_tflops_per_rank: float
    fp4_tflops_per_rank: float
    net_bw_gb_s_per_rank: float
    net_hop_us: float
    vram_gb_per_rank: float
    nvme_bw_gb_s_per_rank: float
    ram_gib_per_rank: float
    os_reserve_gib_per_rank: float


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    tier: int
    fleet_weight: float
    hidden: int
    layers: int
    kv_layers: int
    kv_bytes_per_token: int
    state_bytes_per_seq: int
    non_expert_params_b: float
    active_expert_params_b: float
    non_expert_bytes_per_param: float
    expert_bytes_per_param: float
    expert_count: int
    experts_per_token: int
    dtype: str
    compute_precision_non_expert: str
    compute_precision_expert: str
    attn_flops_per_tok_ctx: float
    sparse_ctx_cap: int
    context_tokens: int
    max_sequences: int
    index_bytes_per_token: int = 0
    swa_window: int = 0
    swa_kv_bytes_per_token: int = 0
    canonical_model: str = ""
    has_weights: bool = True

    @property
    def active_params_b(self):
        return self.non_expert_params_b + self.active_expert_params_b

    @property
    def active_weight_bytes_b1(self):
        return (self.non_expert_params_b * 1e9 * self.non_expert_bytes_per_param
                + self.active_expert_params_b * 1e9 * self.expert_bytes_per_param)

    @property
    def active_bits_per_param(self):
        return (8.0 * self.active_weight_bytes_b1 / (self.active_params_b * 1e9)) if self.active_params_b > 0.0 else 16.0

    @property
    def bf16_bw_compression_x(self):
        return ((2.0 * self.active_params_b * 1e9) / self.active_weight_bytes_b1) if self.active_weight_bytes_b1 > 0.0 else 1.0

    @property
    def total_weight_bytes(self):
        spine = self.non_expert_params_b * 1e9 * self.non_expert_bytes_per_param
        if self.expert_count > 0 and self.experts_per_token > 0 and self.active_expert_params_b > 0.0:
            pool = self.active_expert_params_b * 1e9 * (self.expert_count / float(self.experts_per_token)) * self.expert_bytes_per_param
        else:
            pool = 0.0
        return spine + pool

    @property
    def allreduce_ops_per_step(self):
        return 2 * self.layers


@dataclass(frozen=True)
class RooflineBreakdown:
    t_compute_ms: float
    t_memory_ms: float
    t_network_ms: float
    t_floor_ms: float
    t_serial_ms: float
    overlap_gain_max: float
    binding_bottleneck: str
    floor_tok_s: float
    mem_bytes_total: float
    mem_bytes_per_rank: float
    flops_total: float
    net_bytes_per_rank: float


def _find_catalog_path():
    here = Path(__file__).resolve().parent
    for candidate in (here.parent / "site" / "models-catalog.json", here / "models-catalog.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("models-catalog.json not found in ../site/ or alongside rais_score.py")


def _load_catalog(path=None):
    raw = json.loads((path or _find_catalog_path()).read_text(encoding="utf-8"))
    rais_ver = str(raw.get("rais_version") or "1.2")
    default_basket = str(raw.get("default_basket") or "v1.2-all-weights")
    dtype_defs = raw["dtype_defaults"]
    tier_units = {int(k): float(v) for k, v in raw["tier_weight_units"].items()}
    hw_profiles = {name: HardwareProfile(name=name, **cfg) for name, cfg in raw["hardware_profiles"].items()}

    raw_entries, has_weights_map, in_basket_map = {}, {}, {}
    for group in ("fleet_models", "staging_models", "variants"):
        for item in raw.get(group, []):
            mid = item["id"]
            raw_entries[mid] = dict(item["rais"])
            has_weights_map[mid] = bool(item.get("has_weights", group != "variants"))
            in_basket_map[mid] = bool(item.get("in_basket", group != "variants"))

    resolved_cfg = {}

    def resolve_entry(mid):
        if mid in resolved_cfg:
            return resolved_cfg[mid]
        cur = dict(raw_entries[mid])
        parent_id = cur.pop("base", None)
        if parent_id:
            merged = dict(resolve_entry(parent_id))
            merged.pop("aliases", None)
            merged.pop("canonical_model", None)
            if "dtype" in cur and "bpp" not in cur:
                merged.pop("bpp", None)
            merged.update(cur)
            cur = merged
        resolved_cfg[mid] = cur
        return cur

    for mid in raw_entries:
        resolve_entry(mid)

    canon_units = {
        mid: tier_units[int(cfg["tier"])]
        for mid, cfg in resolved_cfg.items()
        if not cfg.get("canonical_model") and has_weights_map.get(mid) and in_basket_map.get(mid)
    }
    total_units = sum(canon_units.values())
    auto_weights = {mid: u / total_units for mid, u in canon_units.items()} if total_units > 0 else {}

    baskets = {}
    for bname, bcfg in raw.get("baskets", {}).items():
        w = auto_weights if bcfg.get("mode") == "tier_auto" else {k: float(v) for k, v in bcfg["weights"].items()}
        baskets[bname] = {"divisor": float(bcfg.get("divisor", 1.0)), "weights": w}

    active_weights = baskets[default_basket]["weights"]
    default_div = baskets[default_basket]["divisor"]
    specs, aliases = {}, {}
    for mid, cfg in resolved_cfg.items():
        dt = cfg["dtype"]
        ddef = dtype_defs[dt]
        prec = cfg.get("prec", ddef["prec"])
        bpp = cfg.get("bpp", ddef["bpp"])
        layers = int(cfg["layers"])
        kv_layers = int(cfg.get("kv_layers", layers))
        kv_b = int(cfg["kv_bytes_per_token"]) if "kv_bytes_per_token" in cfg else kv_layers * int(cfg["kv_row_bytes"])
        state_b = math.prod(int(x) for x in cfg["state_shape"]) if "state_shape" in cfg else int(cfg.get("state_bytes_per_seq", 0))
        attn_f = float(cfg["attn_flops_per_tok_ctx"]) if "attn_flops_per_tok_ctx" in cfg else 2.0 * kv_layers * int(cfg["q_heads"]) * int(cfg["qk_v_dim"])
        canon = str(cfg.get("canonical_model") or "")
        for al in cfg.get("aliases", []):
            aliases[al.strip().lower()] = mid
        specs[mid] = ModelSpec(
            name=mid, family=cfg["family"], tier=int(cfg["tier"]),
            fleet_weight=0.0 if canon else float(active_weights.get(mid, 0.0)),
            hidden=int(cfg["hidden"]), layers=layers, kv_layers=kv_layers,
            kv_bytes_per_token=kv_b, state_bytes_per_seq=state_b,
            non_expert_params_b=float(cfg["non_expert_params_b"]),
            active_expert_params_b=float(cfg.get("active_expert_params_b", 0.0)),
            non_expert_bytes_per_param=float(bpp[0]), expert_bytes_per_param=float(bpp[1]),
            expert_count=int(cfg.get("expert_count", 0)), experts_per_token=int(cfg.get("experts_per_token", 0)),
            dtype=dt, compute_precision_non_expert=str(prec[0]), compute_precision_expert=str(prec[1]),
            attn_flops_per_tok_ctx=attn_f, sparse_ctx_cap=int(cfg.get("sparse_ctx_cap", 0)),
            context_tokens=int(cfg["context_tokens"]), max_sequences=int(cfg.get("max_sequences", 16)),
            index_bytes_per_token=int(cfg.get("index_bytes_per_token", 0)),
            swa_window=int(cfg.get("swa_window", 0)), swa_kv_bytes_per_token=int(cfg.get("swa_kv_bytes_per_token", 0)),
            canonical_model=canon, has_weights=has_weights_map.get(mid, True),
        )
    return rais_ver, default_basket, default_div, hw_profiles, specs, aliases, baskets


RAIS_VERSION, DEFAULT_BASKET_ID, DEFAULT_DIVISOR, HARDWARE_PROFILES, MODEL_SPECS, MODEL_ALIASES, BASKETS = _load_catalog()


def resolve_model_name(name):
    key = name.strip().lower()
    if key in MODEL_SPECS:
        return key
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise KeyError(f"unknown model {name!r}; known: {sorted(MODEL_SPECS)}")


def resolve_hardware(name):
    key = name.strip().lower()
    if key in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[key]
    raise KeyError(f"unknown hardware profile {name!r}; known: {sorted(HARDWARE_PROFILES)}")


def basket_weights(basket_id=None):
    bid = basket_id or DEFAULT_BASKET_ID
    if bid not in BASKETS:
        raise KeyError(f"unknown basket_id {bid!r}; known: {sorted(BASKETS)}")
    return dict(BASKETS[bid]["weights"]), bid, float(BASKETS[bid]["divisor"])


def default_fleet_weights():
    return {name: spec.fleet_weight for name, spec in MODEL_SPECS.items() if spec.fleet_weight > 0.0}


def _tflops_for_precision(hw, precision):
    return hw.fp4_tflops_per_rank if precision == "fp4" else (hw.fp8_tflops_per_rank if precision == "fp8" else hw.bf16_tflops_per_rank)


def touched_expert_fraction(rows, expert_count, experts_per_token):
    if expert_count <= 0 or experts_per_token <= 0 or rows <= 0:
        return 0.0
    return 1.0 - (1.0 - min(1.0, experts_per_token / float(expert_count))) ** rows


def compute_roofline(model, hw, batch, ctx, rows_per_seq=1, is_prefill=False, prefix_ctx=0):
    total_rows = max(1, batch * rows_per_seq)
    ranks = max(1, hw.ranks)
    non_expert_flops = 2.0 * model.non_expert_params_b * 1e9 * total_rows
    expert_flops = 2.0 * model.active_expert_params_b * 1e9 * total_rows
    mean_ctx = (prefix_ctx + 0.5 * rows_per_seq) if is_prefill else float(ctx)
    eff_ctx = min(mean_ctx, float(model.sparse_ctx_cap)) if model.sparse_ctx_cap > 0 else mean_ctx
    attn_flops = total_rows * eff_ctx * model.attn_flops_per_tok_ctx
    flops_total = non_expert_flops + expert_flops + attn_flops

    t_compute_s = (
        non_expert_flops / (ranks * _tflops_for_precision(hw, model.compute_precision_non_expert) * 1e12)
        + expert_flops / (ranks * _tflops_for_precision(hw, model.compute_precision_expert) * 1e12)
        + attn_flops / (ranks * hw.bf16_tflops_per_rank * 1e12)
    )

    spine_bytes = model.non_expert_params_b * 1e9 * model.non_expert_bytes_per_param
    if model.expert_count > 0 and model.experts_per_token > 0 and model.active_expert_params_b > 0.0:
        pool_bytes = model.active_expert_params_b * 1e9 * (model.expert_count / float(model.experts_per_token)) * model.expert_bytes_per_param
        expert_bytes = pool_bytes * touched_expert_fraction(total_rows, model.expert_count, model.experts_per_token)
    else:
        expert_bytes = 0.0

    if is_prefill:
        kv_read_ctx = min(prefix_ctx, model.sparse_ctx_cap) if (model.sparse_ctx_cap > 0 and prefix_ctx > 0) else prefix_ctx
        span = prefix_ctx + rows_per_seq
        kv_bytes = (
            batch * kv_read_ctx * model.kv_bytes_per_token + 2.0 * total_rows * model.kv_bytes_per_token
            + batch * span * model.index_bytes_per_token + batch * min(span, model.swa_window) * model.swa_kv_bytes_per_token
            + batch * model.state_bytes_per_seq
        )
    else:
        kv_eff_ctx = min(ctx, model.sparse_ctx_cap) if model.sparse_ctx_cap > 0 else ctx
        kv_bytes = (
            batch * kv_eff_ctx * model.kv_bytes_per_token + batch * ctx * model.index_bytes_per_token
            + batch * min(ctx, model.swa_window) * model.swa_kv_bytes_per_token + batch * model.state_bytes_per_seq
        )

    mem_bytes_total = spine_bytes + expert_bytes + kv_bytes
    mem_bytes_per_rank = mem_bytes_total / ranks
    t_memory_s = mem_bytes_total / (ranks * hw.mem_bw_gb_s_per_rank * 1e9)

    if ranks == 1 or hw.net_bw_gb_s_per_rank <= 0.0:
        net_bytes_per_rank = t_network_s = 0.0
    else:
        ops = model.allreduce_ops_per_step
        net_bytes_per_rank = ops * (2.0 * (ranks - 1) / float(ranks)) * (total_rows * model.hidden * 2.0)
        t_network_s = ops * (hw.net_hop_us * 1e-6) + net_bytes_per_rank / (hw.net_bw_gb_s_per_rank * 1e9)

    t_c, t_m, t_n = t_compute_s * 1000.0, t_memory_s * 1000.0, t_network_s * 1000.0
    binding_bottleneck, t_floor_ms = max((("compute", t_c), ("memory", t_m), ("network", t_n)), key=lambda it: it[1])
    t_serial_ms = t_c + t_m + t_n
    return RooflineBreakdown(
        t_compute_ms=round(t_c, 4), t_memory_ms=round(t_m, 4), t_network_ms=round(t_n, 4),
        t_floor_ms=round(t_floor_ms, 4), t_serial_ms=round(t_serial_ms, 4),
        overlap_gain_max=round(t_serial_ms / t_floor_ms if t_floor_ms > 0.0 else 1.0, 4),
        binding_bottleneck=binding_bottleneck,
        floor_tok_s=round((total_rows * 1000.0 / t_floor_ms) if t_floor_ms > 0.0 else 0.0, 3),
        mem_bytes_total=round(mem_bytes_total, 1), mem_bytes_per_rank=round(mem_bytes_per_rank, 1),
        flops_total=round(flops_total, 1), net_bytes_per_rank=round(net_bytes_per_rank, 1),
    )


def _clamp(v):
    return 0.0 if (not math.isfinite(v) or v <= 0.0) else min(100.0, v)


def _eff_tok(actual, floor):
    if actual is None or actual <= 0.0 or floor <= 0.0:
        return 0.0, 0.0
    raw = 100.0 * actual / floor
    return _clamp(raw), round(raw, 2)


def _eff_ms(actual_ms, floor_ms):
    if actual_ms is None or actual_ms <= 0.0 or floor_ms <= 0.0:
        return 0.0, 0.0
    raw = 100.0 * floor_ms / actual_ms
    return _clamp(raw), round(raw, 2)


def extract_record_commit(record):
    raw = record.get("commit")
    if not (isinstance(raw, str) and raw.strip()) and isinstance(record.get("build"), dict):
        raw = record["build"].get("commit")
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else None


def infer_expected_commit(path):
    if path is None:
        return None
    parts = list(Path(str(path)).parts)
    for idx, part in enumerate(parts[:-1]):
        if part == "releases" and idx + 1 < len(parts):
            m = re.search(r"(?:^|-)([0-9a-fA-F]{7,40})$", parts[idx + 1])
            return m.group(1).lower() if m else None
    if len(parts) >= 2:
        m = re.search(r"(?:^|-)([0-9a-fA-F]{7,40})$", parts[-2])
        if m and not re.fullmatch(r"[0-9]+", m.group(1)):
            return m.group(1).lower()
    return None


def _commits_match(a, b):
    al, bl = a.lower(), b.lower()
    return al == bl or (min(len(al), len(bl)) >= 7 and (al.startswith(bl) or bl.startswith(al)))


def evaluate_provenance(records, expected_commit=None, strict_provenance=False, require_commit=False):
    commits = list(dict.fromkeys(c for r in records if (c := extract_record_commit(r))))
    missing_rows = sum(1 for r in records if not extract_record_commit(r))
    exp = expected_commit.strip().lower() if isinstance(expected_commit, str) and expected_commit.strip() else None
    errors = []
    if len(commits) > 1:
        errors.append("mixed_commits=" + ",".join(commits))
    if exp:
        bad = [c for c in commits if not _commits_match(c, exp)]
        if bad:
            errors.append(f"commit_mismatch={','.join(bad)}!={exp}")
        if (strict_provenance or require_commit) and missing_rows > 0:
            errors.append(f"missing_commit_rows={missing_rows}")
    elif strict_provenance and missing_rows > 0:
        errors.append(f"missing_commit_rows={missing_rows}")
    return {"valid": not errors, "commits": commits, "expected_commit": exp, "missing_commit_rows": missing_rows, "errors": errors}


def evaluate_gates(record):
    gates = record.get("gates")
    gdict = gates if isinstance(gates, dict) else {}
    timeout = bool(record.get("timeout") or gdict.get("timeout"))
    row_status = str(record.get("status") or "").strip().upper()
    failed = []
    if timeout:
        failed.append("timeout")
    if row_status in ("INVALID", "FAILED", "TIMEOUT", "ERROR") and (not timeout or row_status != "TIMEOUT"):
        failed.append(f"status={row_status.lower()}")
    if not gdict:
        return {"status": "INVALID" if failed else "UNVERIFIED", "valid": False, "failed_gates": failed, "prose_exact": None, "code_exact": None, "prefix_exact": None, "errors": None}
    prose_exact = gdict.get("prose_exact", gdict.get("spec_exact_prose"))
    code_exact = gdict.get("code_exact", gdict.get("spec_exact_code"))
    prefix_exact = gdict.get("prefix_exact", gdict.get("gate_gx_exact"))
    errors, ooms, xids = gdict.get("errors", 0), gdict.get("ooms", 0), gdict.get("xids", 0)
    for ok, name in ((prose_exact, "spec_exact_prose"), (code_exact, "spec_exact_code"), (prefix_exact, "prefix_exact_gx")):
        if ok is False:
            failed.append(name)
    for tag, val in (("errors", errors), ("ooms", ooms), ("xids", xids)):
        if isinstance(val, (int, float)) and val > 0:
            failed.append(f"{tag}={int(val)}")
    if failed:
        status, valid = "INVALID", False
    elif prose_exact is True and code_exact is True and prefix_exact is True and errors == 0:
        status, valid = "VALID", True
    else:
        status, valid = "UNVERIFIED", False
    return {"status": status, "valid": valid, "failed_gates": failed, "prose_exact": prose_exact, "code_exact": code_exact, "prefix_exact": prefix_exact, "errors": errors}


def _extract_batch_map(metrics):
    raw, out = metrics.get("batch"), {}
    if isinstance(raw, dict):
        for key, entry in raw.items():
            try:
                b = int(str(key).lstrip("bB"))
            except ValueError:
                continue
            if isinstance(entry, dict):
                out[b] = entry
            elif isinstance(entry, (int, float)):
                out[b] = {"aggregate_tok_s": float(entry)}
    for b in (1, 2, 4, 8, 16, 32, 64):
        if b not in out and isinstance(metrics.get(f"b{b}_tok_s"), (int, float)):
            out[b] = {"aggregate_tok_s": float(metrics[f"b{b}_tok_s"])}
    return out


def _best_working_aggregate(batch_map, b1_tok_s, target_b):
    entry = batch_map.get(target_b)
    if entry and not entry.get("unsupported") and not entry.get("failed"):
        agg = entry.get("aggregate_tok_s")
        if isinstance(agg, (int, float)) and agg > 0.0:
            return float(agg), target_b, False
    best_agg, best_b = (float(b1_tok_s), 1) if (b1_tok_s and b1_tok_s > 0.0) else (0.0, None)
    for b in sorted(batch_map):
        if b >= target_b or batch_map[b].get("unsupported") or batch_map[b].get("failed"):
            continue
        agg = batch_map[b].get("aggregate_tok_s")
        if isinstance(agg, (int, float)) and agg > best_agg:
            best_agg, best_b = float(agg), b
    return best_agg, best_b, True


def score_model(record, hardware_name, weights_map=None):
    model_name = resolve_model_name(record["model"])
    model = MODEL_SPECS[model_name]
    hw = resolve_hardware(hardware_name)
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else record
    sub = {}

    b1_short = metrics.get("b1_short_tok_s") if metrics.get("b1_short_tok_s") is not None else metrics.get("b1_nospec_tok_s")
    short_ctx = int(metrics.get("b1_short_ctx") or 256)
    rf_1a = compute_roofline(model, hw, batch=1, ctx=short_ctx)
    s_1a, raw_1a = _eff_tok(b1_short, rf_1a.floor_tok_s)
    sub["p1a_short_b1"] = {"score": round(s_1a, 2), "raw_efficiency_pct": raw_1a, "weight": SUBMETRIC_WEIGHTS["p1a_short_b1"], "measured_tok_s": b1_short, "ctx": short_ctx, "roofline": asdict(rf_1a), "bottleneck": rf_1a.binding_bottleneck}

    def_lctx = min(model.context_tokens - 512, 65536) if model.context_tokens >= 65536 else max(1024, model.context_tokens - 512)
    long_ctx = int(metrics.get("b1_long_ctx") or def_lctx)
    b1_long = metrics.get("b1_long_tok_s")
    rf_1b = compute_roofline(model, hw, batch=1, ctx=long_ctx)
    s_1b, raw_1b = _eff_tok(b1_long, rf_1b.floor_tok_s)
    sub["p1b_long_b1"] = {"score": round(s_1b, 2), "raw_efficiency_pct": raw_1b, "weight": SUBMETRIC_WEIGHTS["p1b_long_b1"], "measured_tok_s": b1_long, "ctx": long_ctx, "roofline": asdict(rf_1b), "bottleneck": rf_1b.binding_bottleneck}

    p50, p99 = metrics.get("itl_p50_ms"), metrics.get("itl_p99_ms")
    s_1c = _clamp(100.0 * (p50 / p99)) if (isinstance(p50, (int, float)) and isinstance(p99, (int, float)) and p50 > 0.0 and p99 > 0.0) else 0.0
    sub["p1c_tail_jitter"] = {"score": round(s_1c, 2), "weight": SUBMETRIC_WEIGHTS["p1c_tail_jitter"], "itl_p50_ms": p50, "itl_p99_ms": p99, "bottleneck": "jitter"}

    spec = metrics.get("speculation") if isinstance(metrics.get("speculation"), dict) else {}
    adoms = [float(spec[f"alpha_{d}"]) for d in ("prose", "code", "edit") if isinstance(spec.get(f"alpha_{d}"), (int, float)) and spec[f"alpha_{d}"] >= 1.0]
    if adoms:
        alpha_mean = sum(adoms) / len(adoms)
    elif isinstance(spec.get("alpha"), (int, float)) and spec["alpha"] >= 1.0:
        alpha_mean = float(spec["alpha"])
    elif isinstance(metrics.get("spec_alpha"), (int, float)) and metrics["spec_alpha"] >= 1.0:
        alpha_mean = float(metrics["spec_alpha"])
    else:
        alpha_mean = 1.0
    s_2a = _clamp(100.0 * max(0.0, alpha_mean - 1.0) / (ALPHA_REF - 1.0))
    sub["p2a_spec_acceptance"] = {"score": round(s_2a, 2), "weight": SUBMETRIC_WEIGHTS["p2a_spec_acceptance"], "alpha_mean": round(alpha_mean, 3), "alpha_ref": ALPHA_REF, "alpha_prose": spec.get("alpha_prose"), "alpha_code": spec.get("alpha_code"), "alpha_edit": spec.get("alpha_edit"), "bottleneck": "speculation"}

    vv1 = spec.get("verify_v_b1", spec.get("verify_v"))
    if vv1 is None:
        b1_sp = spec.get("b1_spec_tok_s", metrics.get("b1_spec_tok_s"))
        if isinstance(b1_sp, (int, float)) and isinstance(b1_short, (int, float)) and b1_sp > 0.0 and b1_short > 0.0 and alpha_mean > 1.0:
            vv1 = alpha_mean / (b1_sp / b1_short)
    vk = int(spec.get("verify_k") or 8)
    rf_2b1 = compute_roofline(model, hw, batch=1, ctx=short_ctx, rows_per_seq=vk + 1)
    vf1 = max(1.0, rf_2b1.t_floor_ms / rf_1a.t_floor_ms) if rf_1a.t_floor_ms > 0.0 else 1.0
    inv_v1 = (1.0 / float(vv1)) if ((alpha_mean > 1.001 or bool(spec.get("verify_b1_enabled"))) and isinstance(vv1, (int, float)) and vv1 > 0.0) else 0.0
    n_iv1 = inv_v1 * vf1
    s_2b1 = _clamp(100.0 * n_iv1)
    sub["p2b_verify_b1"] = {"score": round(s_2b1, 2), "weight": SUBMETRIC_WEIGHTS["p2b_verify_b1"], "verify_v": round(float(vv1), 4) if isinstance(vv1, (int, float)) else None, "inv_v": round(inv_v1, 4), "v_floor": round(vf1, 4), "norm_inv_v": round(n_iv1, 4), "verify_k": vk, "roofline": asdict(rf_2b1), "bottleneck": "speculation" if s_2b1 == 0.0 else rf_2b1.binding_bottleneck}

    vv8 = spec.get("verify_v_b8")
    ab8 = spec.get("alpha_b8", alpha_mean if spec.get("verify_b8_enabled") else 1.0)
    rf_b8_1 = compute_roofline(model, hw, batch=8, ctx=short_ctx, rows_per_seq=1)
    rf_2b8 = compute_roofline(model, hw, batch=8, ctx=short_ctx, rows_per_seq=vk + 1)
    vf8 = max(1.0, rf_2b8.t_floor_ms / rf_b8_1.t_floor_ms) if rf_b8_1.t_floor_ms > 0.0 else 1.0
    inv_v8 = (1.0 / float(vv8)) if ((bool(spec.get("verify_b8_enabled")) or (isinstance(vv8, (int, float)) and vv8 > 0.0)) and isinstance(vv8, (int, float)) and vv8 > 0.0) else 0.0
    n_iv8 = inv_v8 * vf8
    s_2b8 = _clamp(100.0 * n_iv8)
    sub["p2b_verify_b8"] = {"score": round(s_2b8, 2), "weight": SUBMETRIC_WEIGHTS["p2b_verify_b8"], "verify_v": round(float(vv8), 4) if isinstance(vv8, (int, float)) else None, "inv_v": round(inv_v8, 4), "v_floor": round(vf8, 4), "norm_inv_v": round(n_iv8, 4), "alpha_b8": round(float(ab8), 3) if isinstance(ab8, (int, float)) else None, "roofline": asdict(rf_2b8), "bottleneck": "speculation" if s_2b8 == 0.0 else rf_2b8.binding_bottleneck}

    bmap = _extract_batch_map(metrics)
    rmode = str(metrics.get("p3_spec_mode") or record.get("p3_spec_mode") or "").strip().lower()
    bspec = metrics.get("batch_speculation", record.get("batch_speculation"))
    eng = str(record.get("engine") or "").strip().lower()
    is_ext = bool(eng) and not eng.startswith("sparkpipe")
    if rmode in ("spec_on", "spec") or bspec is True:
        p3_mode, p3_disc = "spec_on", True
    elif rmode in ("nospec", "spec_off", "off") or bspec is False:
        p3_mode, p3_disc = "nospec", True
    elif any(
        not e.get("unsupported") and not e.get("failed") and isinstance(e.get("aggregate_tok_s"), (int, float))
        and float(e["aggregate_tok_s"]) > (1.25 if model.expert_count > 0 else 1.05) * compute_roofline(model, hw, batch=kb, ctx=short_ctx).floor_tok_s
        for kb, e in bmap.items() if kb >= 1
    ):
        p3_mode, p3_disc = "undisclosed_spec_on", False
    elif is_ext and bmap:
        p3_mode, p3_disc = "undisclosed", False
    else:
        p3_mode, p3_disc = "nospec", bool(rmode or bspec is not None)

    def _p3_rf(b, c_len):
        ent = bmap.get(b) or {}
        rf_no = compute_roofline(model, hw, batch=b, ctx=c_len)
        on = ent.get("speculation_enabled") is True or (p3_mode in ("spec_on", "undisclosed_spec_on") and ent.get("speculation_enabled") is not False)
        if not on:
            return rf_no, rf_no.floor_tok_s
        rf_sp = compute_roofline(model, hw, batch=b, ctx=c_len, rows_per_seq=vk + 1)
        if p3_mode == "undisclosed_spec_on" and ent.get("speculation_enabled") is not True:
            return rf_sp, max(rf_no.floor_tok_s, rf_sp.floor_tok_s)
        ab = float(ent.get("alpha") or (ab8 if (b >= 8 and isinstance(ab8, (int, float)) and ab8 > 1.0) else alpha_mean) or 1.0)
        return rf_sp, round(max(rf_no.floor_tok_s, rf_sp.floor_tok_s * min(1.0, max(1.0, ab) / float(vk + 1))), 3)

    p3a_pts, p3a_sc, p3a_bn = {}, [], "memory"
    for b in (4, 8, 16):
        rf_b, fl_b = _p3_rf(b, short_ctx)
        agg, src_b, capped = _best_working_aggregate(bmap, b1_short, b)
        if capped and p3_mode == "undisclosed_spec_on":
            agg = 0.0
        esc, reff = _eff_tok(agg if agg > 0.0 else None, fl_b)
        ps = agg / float(b) if agg > 0.0 else 0.0
        sla_t = (SLA_MIN_RATIO * float(b1_short)) if (b1_short and b1_short > 0.0) else 0.0
        sla_ok = (ps >= sla_t) if sla_t > 0.0 else True
        bsc = esc * (min(1.0, ps / sla_t) if (sla_t > 0.0 and not sla_ok) else 1.0)
        p3a_sc.append(bsc)
        p3a_pts[f"B{b}"] = {"score": round(bsc, 2), "raw_efficiency_pct": reff, "effective_floor_tok_s": fl_b, "aggregate_tok_s": round(agg, 2), "per_stream_tok_s": round(ps, 2), "sla_target_tok_s": round(sla_t, 2), "sla_met": sla_ok, "flat_capped_from_b": src_b if capped else None, "roofline": asdict(rf_b)}
        if capped:
            p3a_bn = "capacity_cap"
        elif b == 8:
            p3a_bn = rf_b.binding_bottleneck
    sub["p3a_interactive_batch"] = {"score": round(sum(p3a_sc) / len(p3a_sc), 2), "weight": SUBMETRIC_WEIGHTS["p3a_interactive_batch"], "p3_spec_mode": p3_mode, "points": p3a_pts, "bottleneck": p3a_bn}

    p3b_pts, p3b_sc, p3b_cap, p3b_bn = {}, [], False, "memory"
    for b in (32, 64):
        rf_b, fl_b = _p3_rf(b, short_ctx)
        agg, src_b, capped = _best_working_aggregate(bmap, b1_short, b)
        if capped and p3_mode == "undisclosed_spec_on":
            agg = 0.0
        bsc, reff = _eff_tok(agg if agg > 0.0 else None, fl_b)
        p3b_sc.append(bsc)
        p3b_cap = p3b_cap or capped
        p3b_bn = rf_b.binding_bottleneck
        p3b_pts[f"B{b}"] = {"score": round(bsc, 2), "raw_efficiency_pct": reff, "effective_floor_tok_s": fl_b, "aggregate_tok_s": round(agg, 2), "flat_capped_from_b": src_b if capped else None, "roofline": asdict(rf_b)}
    sub["p3b_high_concurrency"] = {"score": round(sum(p3b_sc) / len(p3b_sc), 2), "weight": SUBMETRIC_WEIGHTS["p3b_high_concurrency"], "p3_spec_mode": p3_mode, "points": p3b_pts, "bottleneck": "capacity_cap" if p3b_cap else p3b_bn}

    def_blctx = min(model.context_tokens - 512, 32768) if model.context_tokens >= 32768 else max(1024, model.context_tokens - 512)
    b8_ctx = int(metrics.get("b8_long_ctx") or def_blctx)
    b8_tok = metrics.get("b8_long_tok_s")
    rf_3c, fl_3c = _p3_rf(8, b8_ctx) if metrics.get("b8_long_speculation") or p3_mode == "spec_on" else (compute_roofline(model, hw, batch=8, ctx=b8_ctx), compute_roofline(model, hw, batch=8, ctx=b8_ctx).floor_tok_s)
    s_3c, raw_3c = _eff_tok(b8_tok, fl_3c)
    sub["p3c_long_ctx_batch"] = {"score": round(s_3c, 2), "raw_efficiency_pct": raw_3c, "effective_floor_tok_s": fl_3c, "weight": SUBMETRIC_WEIGHTS["p3c_long_ctx_batch"], "measured_tok_s": b8_tok, "ctx": b8_ctx, "roofline": asdict(rf_3c), "bottleneck": rf_3c.binding_bottleneck}

    pf8_toks = int(metrics.get("prefill_8k_tokens") or 8192)
    pf8_rate = metrics.get("prefill_8k_tok_s")
    if pf8_rate is None and isinstance(metrics.get("prefill_8k_ms"), (int, float)) and metrics["prefill_8k_ms"] > 0.0:
        pf8_rate = pf8_toks * 1000.0 / float(metrics["prefill_8k_ms"])
    rf_4a = compute_roofline(model, hw, batch=1, ctx=pf8_toks, rows_per_seq=pf8_toks, is_prefill=True)
    s_4a, raw_4a = _eff_tok(pf8_rate, rf_4a.floor_tok_s)
    sub["p4a_cold_prefill_8k"] = {"score": round(s_4a, 2), "raw_efficiency_pct": raw_4a, "weight": SUBMETRIC_WEIGHTS["p4a_cold_prefill_8k"], "measured_tok_s": pf8_rate, "tokens": pf8_toks, "roofline": asdict(rf_4a), "bottleneck": rf_4a.binding_bottleneck}

    p4b_parts = []
    for lbl, wt, tk_k, rt_k, ms_k, cap_t in (("32K", 0.4, "prefill_32k_tokens", "prefill_32k_tok_s", "prefill_32k_ms", 32768), ("128K", 0.6, "prefill_128k_tokens", "prefill_128k_tok_s", "prefill_128k_ms", 131072)):
        ptoks = int(metrics.get(tk_k) or min(cap_t, model.context_tokens - 256))
        prate = metrics.get(rt_k)
        if prate is None and isinstance(metrics.get(ms_k), (int, float)) and metrics[ms_k] > 0.0:
            prate = ptoks * 1000.0 / float(metrics[ms_k])
        rf_p = compute_roofline(model, hw, batch=1, ctx=ptoks, rows_per_seq=ptoks, is_prefill=True)
        if lbl == "32K":
            rf_4b_32 = rf_p
        else:
            rf_4b_128, has_128 = rf_p, bool(prate)
        if isinstance(prate, (int, float)) and prate > 0.0:
            sc_p, r_p = _eff_tok(prate, rf_p.floor_tok_s)
            p4b_parts.append((lbl, wt, sc_p, {"tokens": ptoks, "measured_tok_s": prate, "score": round(sc_p, 2), "raw_efficiency_pct": r_p, "roofline": asdict(rf_p)}))
    s_4b = (sum(w * sc for _, w, sc, _ in p4b_parts) / sum(w for _, w, _, _ in p4b_parts)) if p4b_parts else 0.0
    rf_4b_m = (rf_4b_128 if has_128 else rf_4b_32) if p4b_parts else rf_4b_32
    sub["p4b_long_cold_prefill"] = {"score": round(s_4b, 2), "weight": SUBMETRIC_WEIGHTS["p4b_long_cold_prefill"], "points": {l: d for l, _, _, d in p4b_parts}, "roofline": asdict(rf_4b_m), "bottleneck": rf_4b_m.binding_bottleneck}

    p4c_parts = []
    for lbl, wt, pk_k, nk_k, ms_k, def_p in (("8K+128", 0.4, "warm_8k_prefix_tokens", "warm_8k_new_tokens", "warm_8k_ttft_ms", 8192), ("100K+128", 0.6, "warm_100k_prefix_tokens", "warm_100k_new_tokens", "warm_100k_ttft_ms", min(100000, model.context_tokens - 512))):
        wp = int(metrics.get(pk_k) or def_p)
        wn = int(metrics.get(nk_k) or 128)
        wms = metrics.get(ms_k)
        rf_w = compute_roofline(model, hw, batch=1, ctx=wp + wn, rows_per_seq=wn, is_prefill=True, prefix_ctx=wp)
        if lbl == "8K+128":
            rf_w8 = rf_w
        else:
            rf_w100, has_w100 = rf_w, bool(wms)
        if isinstance(wms, (int, float)) and wms > 0.0:
            sc_w, r_w = _eff_ms(wms, rf_w.t_floor_ms)
            p4c_parts.append((lbl, wt, sc_w, {"prefix_tokens": wp, "new_tokens": wn, "ttft_ms": wms, "score": round(sc_w, 2), "raw_efficiency_pct": r_w, "roofline": asdict(rf_w)}))
    s_4c = (sum(w * sc for _, w, sc, _ in p4c_parts) / sum(w for _, w, _, _ in p4c_parts)) if p4c_parts else 0.0
    rf_4c_m = (rf_w100 if has_w100 else rf_w8) if p4c_parts else rf_w8
    sub["p4c_multiturn_prefix_ttft"] = {"score": round(s_4c, 2), "weight": SUBMETRIC_WEIGHTS["p4c_multiturn_prefix_ttft"], "points": {l: d for l, _, _, d in p4c_parts}, "roofline": asdict(rf_4c_m), "bottleneck": rf_4c_m.binding_bottleneck}

    wb_rank = model.total_weight_bytes / float(max(1, hw.ranks))
    t_boot_floor = max(1.0, wb_rank / (hw.nvme_bw_gb_s_per_rank * 1e9)) if hw.nvme_bw_gb_s_per_rank > 0.0 else 1.0
    cboot = metrics.get("cold_boot_s") if metrics.get("cold_boot_s") is not None else metrics.get("swap_s", record.get("cold_boot_s", record.get("swap_s")))
    raw_5a = (100.0 * t_boot_floor / float(cboot)) if (isinstance(cboot, (int, float)) and cboot > 0.0) else 0.0
    sub["p5a_cold_boot"] = {"score": round(_clamp(raw_5a), 2), "raw_efficiency_pct": round(raw_5a, 2), "weight": SUBMETRIC_WEIGHTS["p5a_cold_boot"], "cold_boot_s": round(float(cboot), 3) if isinstance(cboot, (int, float)) else None, "t_boot_floor_s": round(t_boot_floor, 3), "weight_gb_per_rank": round(wb_rank / 1e9, 2), "nvme_bw_gb_s_per_rank": hw.nvme_bw_gb_s_per_rank, "bottleneck": "storage"}

    wgib = wb_rank / GIB_BYTES
    m_free = max(1.0, hw.ram_gib_per_rank - wgib - hw.os_reserve_gib_per_rank)
    ukv = metrics.get("usable_kv_gib_per_rank", metrics.get("usable_kv_gib"))
    if ukv is None and isinstance(metrics.get("kv_cache_bytes_per_rank"), (int, float)):
        ukv = float(metrics["kv_cache_bytes_per_rank"]) / GIB_BYTES
    if ukv is None:
        ukv = record.get("usable_kv_gib_per_rank")
    raw_5b = (100.0 * float(ukv) / m_free) if (isinstance(ukv, (int, float)) and ukv > 0.0) else 0.0
    sub["p5b_memory_efficiency"] = {"score": round(_clamp(raw_5b), 2), "raw_efficiency_pct": round(raw_5b, 2), "weight": SUBMETRIC_WEIGHTS["p5b_memory_efficiency"], "usable_kv_gib_per_rank": round(float(ukv), 3) if isinstance(ukv, (int, float)) else None, "m_free_floor_gib": round(m_free, 3), "weights_gib_per_rank": round(wgib, 3), "ram_gib_per_rank": hw.ram_gib_per_rank, "os_reserve_gib_per_rank": hw.os_reserve_gib_per_rank, "bottleneck": "memory_footprint"}

    binv = metrics.get("batch_invariant_exact")
    if binv is None and isinstance(record.get("gates"), dict):
        binv = record["gates"].get("batch_invariant_exact")
    if binv is None:
        binv = record.get("batch_invariant_exact")
    sub["p5c_batch_invariance"] = {"score": 100.0 if binv is True else 0.0, "weight": SUBMETRIC_WEIGHTS["p5c_batch_invariance"], "batch_invariant_exact": binv if isinstance(binv, bool) else None, "bottleneck": "determinism"}

    pillars = {p: round(sum(SUBMETRIC_WEIGHTS[k] * sub[k]["score"] for k, pl, _, _ in SUBMETRIC_SPECS if pl == p) / sum(SUBMETRIC_WEIGHTS[k] for k, pl, _, _ in SUBMETRIC_SPECS if pl == p), 2) for p in PILLAR_ORDER}
    raw_rais = round(sum(SUBMETRIC_WEIGHTS[k] * sub[k]["score"] for k in SUBMETRIC_WEIGHTS), 2)
    base_r = round((pillars["P1"] + pillars["P3"] + pillars["P4"]) / 3.0, 2)
    gates = evaluate_gates(record)
    cert_rais = None if gates["status"] == "INVALID" else raw_rais
    raw_badge = record.get("stack_badge")
    stack_badge = raw_badge.strip() if isinstance(raw_badge, str) and raw_badge.strip() else None
    canon_name = model.canonical_model or model.name
    eff_wt = float(weights_map.get(canon_name, 0.0)) if weights_map is not None else model.fleet_weight

    roi = sorted(
        [{"model": model_name, "submetric": k, "pillar": p, "label": lbl, "weight_pct": round(w * 100.0, 1), "current_score": sub[k]["score"], "headroom_rais_pts": round(w * (100.0 - sub[k]["score"]), 3), "bottleneck": sub[k].get("bottleneck", "unknown")} for k, p, lbl, w in SUBMETRIC_SPECS],
        key=lambda it: it["headroom_rais_pts"], reverse=True,
    )
    return {
        "rais_version": RAIS_VERSION, "model": model_name, "engine": record.get("engine", "unknown"),
        "stack_badge": stack_badge, "tier_run": record.get("tier", "custom"), "hardware": hw.name,
        "model_tier": model.tier, "fleet_weight": eff_wt, "canonical_model": canon_name, "dtype": model.dtype,
        "active_params_b": round(model.active_params_b, 2), "active_bits_per_param": round(model.active_bits_per_param, 3),
        "bf16_bw_compression_x": round(model.bf16_bw_compression_x, 3), "p3_spec_mode": p3_mode, "p3_spec_disclosed": p3_disc,
        "commit": extract_record_commit(record),
        "backend": record.get("backend") or ((record.get("build") or {}).get("backend") if isinstance(record.get("build"), dict) else None),
        "kernel_provider": record.get("kernel_provider") or ((record.get("build") or {}).get("kernel_provider") if isinstance(record.get("build"), dict) else None),
        "gates": gates, "status": gates["status"], "certified_rais": cert_rais, "raw_rais": raw_rais, "base_roofline_r": base_r,
        "speculation_summary": {"alpha": round(alpha_mean, 3), "inv_v_b1": round(inv_v1, 4), "inv_v_b8": round(inv_v8, 4), "norm_inv_v_b1": round(n_iv1, 4), "norm_inv_v_b8": round(n_iv8, 4), "p2_score": pillars["P2"]},
        "pillars": pillars, "submetrics": sub, "roi_table": roi,
    }


def load_weights_file(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "weights" in raw:
        wraw, bid, div = raw["weights"], str(raw.get("basket_id") or path.stem), (float(raw["divisor"]) if raw.get("divisor") is not None else None)
    elif isinstance(raw, dict):
        wraw, bid, div = raw, path.stem, None
    else:
        raise ValueError(f"invalid weights file: {path}")
    weights = {resolve_model_name(str(k)): float(v) for k, v in wraw.items() if float(v) > 0.0}
    if any(float(v) < 0.0 for v in wraw.values()) or not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-4):
        raise ValueError("basket weights must be non-negative and sum to 1.0")
    return weights, bid, div


def score_fleet(records, hardware_name, weights_override=None, divisor=None, basket_id=None, stack_badge_override=None, expected_commit=None, strict_provenance=False, require_commit=False, require_full_basket=False):
    hw = resolve_hardware(hardware_name)
    if weights_override is not None:
        weights, bid, def_div = weights_override, (basket_id or "custom"), DEFAULT_DIVISOR
    else:
        weights, bid, def_div = basket_weights(basket_id)
    div = def_div if divisor is None else float(divisor)
    if div <= 0.0:
        raise ValueError(f"index divisor must be positive (got {div})")

    badge_ov = stack_badge_override.strip() if isinstance(stack_badge_override, str) and stack_badge_override.strip() else None
    per_model = []
    for rec in records:
        sc = score_model(rec, hw.name, weights_map=weights)
        if badge_ov is not None:
            sc["stack_badge"] = badge_ov
        per_model.append(sc)
    by_canonical = {}
    for item in per_model:
        canon = item["canonical_model"]
        if canon not in by_canonical or item["model"] == canon:
            by_canonical[canon] = item

    expected_models = sorted(k for k, v in weights.items() if float(v) > 0.0)
    missing_models = [k for k in expected_models if k not in by_canonical]
    failed_models = {}
    covered_weight = weighted_sum = strict_sum = 0.0
    any_invalid = any(m["status"] == "INVALID" for m in per_model)
    fleet_roi = []

    for canon, item in sorted(by_canonical.items()):
        if item["status"] != "VALID":
            failed_models[canon] = list(item["gates"]["failed_gates"]) or [item["status"].lower()]
        w = float(weights.get(canon, 0.0))
        if w <= 0.0:
            continue
        covered_weight += w
        score_val = 0.0 if item["certified_rais"] is None else item["certified_rais"]
        weighted_sum += w * score_val
        strict_sum += w * score_val
        for roi in item["roi_table"]:
            fleet_roi.append({
                "model": item["model"], "submetric": roi["submetric"], "pillar": roi["pillar"], "label": roi["label"],
                "model_weight_pct": round(w * 100.0, 2), "current_score": roi["current_score"],
                "model_headroom_pts": roi["headroom_rais_pts"], "fleet_headroom_pts": round(w * roi["headroom_rais_pts"], 4),
                "bottleneck": roi["bottleneck"],
            })

    if hw.ranks >= 7 or weights_override is not None or len(by_canonical) > 1:
        for missing_m in missing_models:
            w = float(weights[missing_m])
            fleet_roi.append({
                "model": missing_m, "submetric": "bringup_inference", "pillar": "ALL",
                "label": "0->1 First-Light Inference Bring-Up (All 5 Pillars)",
                "model_weight_pct": round(w * 100.0, 2), "current_score": 0.0,
                "model_headroom_pts": 100.0, "fleet_headroom_pts": round(w * 100.0, 4),
                "bottleneck": "bringup",
            })

    fleet_roi.sort(key=lambda entry: entry["fleet_headroom_pts"], reverse=True)
    raw_covered = (weighted_sum / covered_weight) if covered_weight > 0.0 else 0.0
    cov_score, strict_score = round(raw_covered, 2), round(strict_sum, 2)
    idx_score = round((strict_sum if missing_models else raw_covered) / div, 2)
    unique_badges = list(dict.fromkeys(m["stack_badge"] for m in per_model if m.get("stack_badge")))
    provenance = evaluate_provenance(records, expected_commit=expected_commit, strict_provenance=strict_provenance, require_commit=require_commit)
    full_req = hw.ranks >= 7 or weights_override is not None
    hard_invalid = bool(any_invalid or not provenance["valid"] or (require_full_basket and full_req and missing_models))
    valid_basket = sum(1 for k in expected_models if k in by_canonical and by_canonical[k]["status"] == "VALID")
    valid_models = valid_basket if any(k in by_canonical for k in expected_models) else sum(1 for m in per_model if m["status"] == "VALID")
    total_models = len(expected_models) if full_req else len(per_model)
    if hard_invalid:
        fleet_status = "INVALID"
    elif full_req and missing_models and valid_models > 0:
        fleet_status = "PARTIAL"
    elif per_model and all(m["status"] == "VALID" for m in per_model):
        fleet_status = "VALID"
    else:
        fleet_status = "UNVERIFIED"

    return {
        "rais_version": RAIS_VERSION, "basket_id": bid, "index_divisor": round(div, 8), "hardware": asdict(hw),
        "stack_badge": unique_badges[0] if len(unique_badges) == 1 else (", ".join(unique_badges) if unique_badges else None),
        "model_count": len(per_model), "valid_models": valid_models, "total_models": total_models,
        "fleet_coverage_pct": round(covered_weight * 100.0, 2), "fleet_status": fleet_status,
        "fleet_rais_covered": None if hard_invalid else cov_score,
        "fleet_rais_strict": None if hard_invalid else strict_score,
        "fleet_rais_index": None if hard_invalid else idx_score,
        "fleet_rais_raw_covered": cov_score, "fleet_rais_raw_index": round(raw_covered / div, 2),
        "failed_models": failed_models, "missing_models": missing_models if full_req else [],
        "provenance": provenance, "models": per_model, "fleet_roi_top": fleet_roi[:25],
    }


def reconstitute_basket(overlap_records, hardware_name, new_weights, prev_weights=None, prev_divisor=1.0, prev_basket_id="v1.0-initial", new_basket_id="reconstituted", allow_unverified=False):
    old_w = prev_weights if prev_weights is not None else BASKETS[prev_basket_id]["weights"]
    for lbl, wmap in (("prev_weights", old_w), ("new_weights", new_weights)):
        if not math.isclose(sum(wmap.values()), 1.0, rel_tol=0.0, abs_tol=1e-4):
            raise ValueError(f"{lbl} must sum to 1.0")
    hw = resolve_hardware(hardware_name)
    by_canon = {}
    for item in (score_model(r, hw.name) for r in overlap_records):
        c = item["canonical_model"]
        if c not in by_canon or item["model"] == c:
            by_canon[c] = item
    req = sorted({k for k, v in old_w.items() if v > 0.0} | {k for k, v in new_weights.items() if v > 0.0})
    miss = [m for m in req if m not in by_canon]
    if miss:
        raise ValueError(f"overlap receipt missing required basket models: {', '.join(miss)}")
    if any(by_canon[m]["status"] == "INVALID" for m in req) or (not allow_unverified and any(by_canon[m]["status"] != "VALID" for m in req)):
        raise ValueError("cannot reconstitute across INVALID or unverified models")
    old_mean = sum(old_w[m] * by_canon[m]["raw_rais"] for m in old_w if old_w[m] > 0.0)
    new_mean = sum(new_weights[m] * by_canon[m]["raw_rais"] for m in new_weights if new_weights[m] > 0.0)
    new_div = prev_divisor * (new_mean / old_mean)
    old_s, new_s = {k for k, v in old_w.items() if v > 0.0}, {k for k, v in new_weights.items() if v > 0.0}
    return {
        "rais_version": RAIS_VERSION, "hardware": hw.name, "prev_basket_id": prev_basket_id, "new_basket_id": new_basket_id,
        "prev_divisor": round(prev_divisor, 8), "new_divisor": round(new_div, 8),
        "raw_mean_before": round(old_mean, 4), "raw_mean_after": round(new_mean, 4),
        "index_before": round(old_mean / prev_divisor, 4), "index_after": round(new_mean / new_div, 4),
        "continuity_gap": round(abs((new_mean / new_div) - (old_mean / prev_divisor)), 8),
        "retired_models": sorted(old_s - new_s), "added_models": sorted(new_s - old_s),
        "reweighted_models": {m: {"old": round(old_w[m], 6), "new": round(new_weights[m], 6)} for m in sorted(old_s & new_s) if not math.isclose(old_w[m], new_weights[m], abs_tol=1e-9)},
        "weights": {k: round(v, 6) for k, v in sorted(new_weights.items()) if v > 0.0},
    }


def compare_reports(report_a, report_b, label_a, label_b, weights_override=None):
    map_a, map_b = {m["model"]: m for m in report_a["models"]}, {m["model"]: m for m in report_b["models"]}
    common = sorted(set(map_a) & set(map_b))
    weights = weights_override if weights_override is not None else default_fleet_weights()
    hwa, hwb = report_a["hardware"], report_b["hardware"]
    warnings = []
    if hwa.get("name") != hwb.get("name") or hwa.get("ranks") != hwb.get("ranks"):
        warnings.append(f"topology_mismatch:{hwa.get('name')}!={hwb.get('name')}")
    rows, by_canon = [], {}
    for mn in common:
        ma, mb = map_a[mn], map_b[mn]
        c = ma["canonical_model"]
        if c not in by_canon or mn == c:
            by_canon[c] = (ma, mb)
        rflags = []
        if ma.get("p3_spec_mode") != mb.get("p3_spec_mode"):
            rflags.append(f"p3_spec_regime_mismatch:{ma.get('p3_spec_mode')}!={mb.get('p3_spec_mode')}")
        if "undisclosed_spec_on" in (ma.get("p3_spec_mode"), mb.get("p3_spec_mode")):
            rflags.append("undisclosed_p3_speculation")
        if "undisclosed" in (ma.get("p3_spec_mode"), mb.get("p3_spec_mode")):
            rflags.append("missing_p3_spec_mode")
        if ma.get("dtype") != mb.get("dtype"):
            rflags.append(f"quant_mismatch:{ma.get('dtype')}!={mb.get('dtype')}")
        for rf in rflags:
            warnings.append(f"{mn}:{rf}")
        rows.append({
            "model": mn, "status_a": ma["status"], "status_b": mb["status"],
            "p3_spec_mode_a": ma.get("p3_spec_mode"), "p3_spec_mode_b": mb.get("p3_spec_mode"),
            "regime_flags": rflags,
            "rais_a": ma["raw_rais"], "rais_b": mb["raw_rais"], "delta_rais": round(mb["raw_rais"] - ma["raw_rais"], 2),
            "r_a": ma["base_roofline_r"], "r_b": mb["base_roofline_r"], "delta_r": round(mb["base_roofline_r"] - ma["base_roofline_r"], 2),
            "pillars_delta": {p: round(mb["pillars"][p] - ma["pillars"][p], 2) for p in PILLAR_ORDER},
            "submetrics_delta": {k: round(mb["submetrics"][k]["score"] - ma["submetrics"][k]["score"], 2) for k in SUBMETRIC_WEIGHTS},
        })
    w_items = [(float(weights.get(c, 0.0)), pair) for c, pair in by_canon.items() if float(weights.get(c, 0.0)) > 0.0] or [(1.0, (map_a[m], map_b[m])) for m in common]
    w_tot = sum(w for w, _ in w_items)
    sa = round(sum(w * p[0]["raw_rais"] for w, p in w_items) / w_tot, 2) if w_tot > 0.0 else 0.0
    sb = round(sum(w * p[1]["raw_rais"] for w, p in w_items) / w_tot, 2) if w_tot > 0.0 else 0.0
    return {
        "rais_version": RAIS_VERSION, "hardware": hwa["name"], "hardware_b": hwb["name"],
        "apples_to_apples": not warnings, "warnings": warnings, "label_a": label_a, "label_b": label_b,
        "shared_lanes": len(common), "only_in_a": sorted(set(map_a) - set(map_b)), "only_in_b": sorted(set(map_b) - set(map_a)),
        "fleet_rais_a": sa, "fleet_rais_b": sb, "delta_fleet_rais": round(sb - sa, 2),
        "strict_rais_a": report_a.get("fleet_rais_strict"), "strict_rais_b": report_b.get("fleet_rais_strict"),
        "models": rows,
    }


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sanitize_receipt_label(raw, hardware=None, release=None):
    hw_s = f" ({hardware})" if hardware else ""
    if release:
        return f"release {release}{hw_s}"
    text = str(raw or "").strip()
    if not text:
        return f"live run{hw_s}".strip()
    m = re.search(r"(?:^|[\\/])releases[\\/](?:wave[0-9a-zA-Z._-]*-)?([0-9a-fA-F]{7,40})(?:[\\/]|$)", text)
    if m:
        return f"release {m.group(1)}{hw_s}"
    if "/" in text or "\\" in text:
        stem = re.sub(r"^rais-fleet-", "", Path(text).stem)
        return f"{stem}{hw_s}" if (hardware and hardware not in stem) else (stem or f"live run{hw_s}".strip())
    return text


def render_markdown(report):
    hw = report["hardware"]
    stack_line = f" | **Stack:** `{report['stack_badge']}`" if report.get("stack_badge") else ""
    lines = [
        f"# RAIS v{report['rais_version']} Scorecard — `{hw['name']}`", "",
        f"- **Hardware:** {hw['description']} (`{hw['ranks']}x`, {hw['mem_bw_gb_s_per_rank']:.0f} GB/s/rank, {hw['fp8_tflops_per_rank']:.0f} FP8 / {hw['bf16_tflops_per_rank']:.0f} BF16 TFLOPS/rank){stack_line}",
        f"- **Fleet Status:** `{report['fleet_status']}` | **Basket:** `{report['basket_id']}` | **Coverage:** {report['fleet_coverage_pct']:.1f}% ({report['valid_models']}/{report['total_models']} valid)",
        f"- **Strict Fleet RAIS (missing = 0):** `{report['fleet_rais_strict'] if report['fleet_rais_strict'] is not None else 'INVALID'}` | **Covered Mean:** `{report['fleet_rais_covered'] if report['fleet_rais_covered'] is not None else 'INVALID'}`",
        *([f"- **Unrun Weight-Backed Models ({len(report['missing_models'])}):** {', '.join(report['missing_models'])}"] if report.get("missing_models") else []),
        *([f"- **Failed Lanes:** {', '.join(k + ' (' + ','.join(v) + ')' for k, v in report['failed_models'].items())}"] if report.get("failed_models") else []),
        "", "## Model Summary", "",
        "| Model | Wt | Dtype | Status | RAIS | Base R | P1 Dec | P2 Spec | P3 Batch | P4 Prefill | P5 Sys |",
        "| --- | ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["models"]:
        rs = f"**{m['certified_rais']:.1f}**" if m["certified_rais"] is not None else f"INVALID ({m['raw_rais']:.1f})"
        lines.append(f"| `{m['model']}` | {m['fleet_weight']*100:.2f}% | {m['dtype']} | `{m['status']}` | {rs} | {m['base_roofline_r']:.1f} | {m['pillars']['P1']:.1f} | {m['pillars']['P2']:.1f} | {m['pillars']['P3']:.1f} | {m['pillars']['P4']:.1f} | {m['pillars']['P5']:.1f} |")
    lines.extend(["", "## ROI Priority Table (Highest dRAIS Headroom — Bring-Up + Optimization)", "", "| Rank | Model | Wt | Action / Sub-Metric | Current | Fleet dRAIS Max | Bottleneck |", "| ---: | --- | ---: | --- | ---: | ---: | --- |"])
    for idx, it in enumerate(report["fleet_roi_top"][:20], 1):
        lines.append(f"| {idx} | `{it['model']}` | {it['model_weight_pct']:.2f}% | {it['label']} | {it['current_score']:.1f} | +{it['fleet_headroom_pts']:.3f} | `{it['bottleneck']}` |")
    return "\n".join(lines)


def render_html_data(report, receipt_label=None):
    clean_rec = sanitize_receipt_label(receipt_label, hardware=report["hardware"]["name"]) if receipt_label is not None else None
    fleet_obj: dict[str, Any] = {
        "status": report["fleet_status"], "coverage_pct": report["fleet_coverage_pct"],
        "valid_models": report["valid_models"], "total_models": report["total_models"],
        "rais_covered": report["fleet_rais_covered"], "rais_strict": report["fleet_rais_strict"],
        "rais_index": report["fleet_rais_index"], "rais_raw_covered": report["fleet_rais_raw_covered"],
        "rais_raw_index": report["fleet_rais_raw_index"], "failed_models": report["failed_models"],
        "missing_models": report["missing_models"], "provenance": report["provenance"],
    }
    if report.get("stack_badge"):
        fleet_obj["stack_badge"] = report["stack_badge"]
    if clean_rec:
        fleet_obj["receipt"] = clean_rec
    return json.dumps({
        "rais_version": report["rais_version"], "basket_id": report["basket_id"], "index_divisor": report["index_divisor"],
        "hardware": report["hardware"], "fleet": fleet_obj,
        "models": [{
            "model": m["model"], "engine": m["engine"], "stack_badge": m.get("stack_badge"), "dtype": m["dtype"],
            "tier": m["model_tier"], "fleet_weight_pct": round(m["fleet_weight"] * 100.0, 2), "active_params_b": m["active_params_b"],
            "status": m["status"], "rais": m["certified_rais"], "raw_rais": m["raw_rais"], "base_r": m["base_roofline_r"],
            "spec": m["speculation_summary"], "pillars": [m["pillars"][p] for p in PILLAR_ORDER],
            "submetric_scores": {k: m["submetrics"][k]["score"] for k in SUBMETRIC_WEIGHTS},
            "submetric_bottlenecks": {k: m["submetrics"][k].get("bottleneck", "unknown") for k in SUBMETRIC_WEIGHTS},
            "measured_submetrics": list(SUBMETRIC_WEIGHTS), "measured_count": len(SUBMETRIC_WEIGHTS),
            "failed_gates": m["gates"]["failed_gates"], **({"receipt": clean_rec} if clean_rec else {}),
        } for m in report["models"]],
        "roi_top": report["fleet_roi_top"][:20],
        "submetrics_meta": [{"key": k, "pillar": p, "label": lbl, "weight_pct": round(w * 100.0, 1)} for k, p, lbl, w in SUBMETRIC_SPECS],
    }, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rais_score", description="DRY RAIS v1.2 3-roofline + Pillar 5 scorer.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_sc = sub.add_parser("score")
    p_sc.add_argument("results")
    p_sc.add_argument("--hardware", default="16x-gb10-1x100g", choices=sorted(HARDWARE_PROFILES))
    p_sc.add_argument("--weights")
    p_sc.add_argument("--divisor", type=float, default=None)
    p_sc.add_argument("--basket-id", default=None)
    p_sc.add_argument("--stack-badge", default=None)
    p_sc.add_argument("--expected-commit", default=None)
    p_sc.add_argument("--strict-provenance", action="store_true")
    p_sc.add_argument("--require-full-basket", action="store_true")
    p_sc.add_argument("--format", default="markdown", choices=("markdown", "json", "html-data"))
    p_sc.add_argument("--output")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("engine_a")
    p_cmp.add_argument("engine_b")
    p_cmp.add_argument("--hardware", default="16x-gb10-1x100g", choices=sorted(HARDWARE_PROFILES))
    p_cmp.add_argument("--basket-id", default=None)
    p_cmp.add_argument("--label-a", default="EngineA")
    p_cmp.add_argument("--label-b", default="EngineB")
    p_cmp.add_argument("--format", default="markdown", choices=("markdown", "json"))
    p_cmp.add_argument("--output")

    p_cat = sub.add_parser("catalog")
    p_cat.add_argument("--format", default="markdown", choices=("json", "markdown"))

    args = parser.parse_args(argv)
    if args.command == "catalog":
        if args.format == "json":
            print(json.dumps({"baskets": BASKETS, "hardware": {k: asdict(v) for k, v in HARDWARE_PROFILES.items()}, "models": {k: asdict(v) for k, v in MODEL_SPECS.items()}}, indent=2))
        else:
            canon = [m for m in MODEL_SPECS.values() if m.fleet_weight > 0.0]
            print(f"# RAIS v{RAIS_VERSION} DRY Catalog ({len(canon)} Basket Models / {len(MODEL_SPECS)} Total Specs)\n")
            print("| Model | Family | Tier | Wt | Active Params | Dtype | Hidden | Layers | KV B/tok | Context |")
            print("| --- | --- | :---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
            for m in MODEL_SPECS.values():
                wt = f"{m.fleet_weight*100:.2f}%" if m.fleet_weight > 0 else f"variant ({m.canonical_model})"
                print(f"| `{m.name}` | `{m.family}` | T{m.tier} | {wt} | {m.active_params_b:.1f}B | {m.dtype} | {m.hidden} | {m.layers} | {m.kv_bytes_per_token} | {m.context_tokens} |")
        return 0

    if args.command == "score":
        w_ov, bid, div = None, args.basket_id, args.divisor
        if args.weights:
            w_ov, fb, fd = load_weights_file(Path(args.weights))
            bid = bid or fb
            div = fd if (div is None and fd is not None) else div
        rep = score_fleet(
            load_jsonl(Path(args.results)), args.hardware, weights_override=w_ov, divisor=div, basket_id=bid,
            stack_badge_override=args.stack_badge, expected_commit=args.expected_commit or infer_expected_commit(args.results),
            strict_provenance=args.strict_provenance, require_commit=bool(args.expected_commit),
            require_full_basket=args.require_full_basket,
        )
        txt = json.dumps(rep, indent=2) if args.format == "json" else (render_html_data(rep, args.results) if args.format == "html-data" else render_markdown(rep))
        if args.output:
            Path(args.output).write_text(txt + "\n", encoding="utf-8")
        else:
            print(txt)
        return 0

    rep_a = score_fleet(load_jsonl(Path(args.engine_a)), args.hardware, basket_id=args.basket_id)
    rep_b = score_fleet(load_jsonl(Path(args.engine_b)), args.hardware, basket_id=args.basket_id)
    cmp = compare_reports(rep_a, rep_b, args.label_a, args.label_b)
    txt = json.dumps(cmp, indent=2) if args.format == "json" else f"Strict RAIS: {args.label_a}={cmp['strict_rais_a']} -> {args.label_b}={cmp['strict_rais_b']} | Shared ({cmp['shared_lanes']}): {cmp['fleet_rais_a']:.2f} -> {cmp['fleet_rais_b']:.2f} ({cmp['delta_fleet_rais']:+.2f})"
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
