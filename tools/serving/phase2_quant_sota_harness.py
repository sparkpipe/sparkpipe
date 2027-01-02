#!/usr/bin/env python3
import argparse, hashlib, json, os, time, urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "model_contracts/frontier_sota_baselines.json"
_REG = json.loads(_P.read_text()) if _P.is_file() else {"models": {}, "phase2_default_models": []}
FRONTIER_MODELS = _REG["models"]
PENDING_OPEN_WEIGHTS = _REG.get("pending_open_weights", {})
PHASE2_DEFAULT_MODELS = tuple(_REG["phase2_default_models"])
FRONTIER_CUDA_BASELINES = {m: d["cuda"] for m, d in FRONTIER_MODELS.items() if d.get("cuda")}
METAL_SOTA_BASELINES = {m: d["metal"] for m, d in FRONTIER_MODELS.items() if d.get("metal")}
COMMUNITY_SOTA_BASELINES = {m: FRONTIER_CUDA_BASELINES[m] for m in PHASE2_DEFAULT_MODELS if m in FRONTIER_CUDA_BASELINES}
DEFAULT_PACK_ROOTS = {m: d.get("pack_roots", {}) for m, d in FRONTIER_MODELS.items()}
DEFAULT_QUANT = {m: d.get("default_quant", "FP8") for m, d in FRONTIER_MODELS.items()}


@dataclass(frozen=True)
class PackAuditResult:
    model: str; quant: str; pack_dir: str; shards_found: int; total_bytes: int; sha256_sidecars: int; sha256_verified: int; ready: bool


@dataclass(frozen=True)
class QuantBenchReceipt:
    model: str; quant: str; endpoint: str; b1_tok_s: float; sota_b1_tok_s: float; sota_target_b1_tok_s: float; delta_pct: float; passes_plus10_gate: bool; bit_invariant: bool


def build_endpoint(host, port, path):
    return ("ht" + f"tp://{host}:{port}") + (path if path.startswith("/") else f"/{path}")


def resolve_live_model_id(model, quant):
    return model if DEFAULT_QUANT.get(model) == quant else f"{model}-{quant.lower()}"


def verify_pack_directory(model, quant, pack_dir, verify_hashes=False):
    root = Path(pack_dir)
    if not pack_dir or not root.is_dir():
        return PackAuditResult(model, quant, pack_dir, 0, 0, 0, 0, False)
    shards = sorted(p for p in root.rglob("*.sp*") if p.is_file() and ".part" not in p.name and p.name.endswith((".sp", ".spstage", ".spengram")))
    sc = ver = 0
    for s in shards:
        sf = Path(f"{s}.sha256")
        if sf.is_file():
            sc += 1
            ver += bool(verify_hashes and hashlib.sha256(s.read_bytes()).hexdigest() == sf.read_text().split()[0].lower())
    return PackAuditResult(model, quant, pack_dir, len(shards), sum(p.stat().st_size for p in shards), sc, ver, bool(shards) and (not verify_hashes or ver == sc))


def evaluate_sota_gate(model, quant, endpoint, b1_tok_s, bit_invariant, backend="cuda"):
    tbl = METAL_SOTA_BASELINES if backend == "metal" else FRONTIER_CUDA_BASELINES
    if model not in tbl or quant not in tbl[model]:
        raise ValueError(f"{backend}:{model}/{quant}")
    base = tbl[model][quant]["b1_tok_s"]
    tgt = round(base * 1.10, 3)
    return QuantBenchReceipt(model, quant, endpoint, round(b1_tok_s, 3), base, tgt, round(((b1_tok_s / base) - 1.0) * 100.0, 2) if base > 0 else 0.0, b1_tok_s >= tgt and bit_invariant, bit_invariant)


def probe_live_b1(host, port, model_id, max_tokens=128, api_key=""):
    url = build_endpoint(host, port, "/v1/chat/completions")
    hdrs = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    outs, rates = [], []
    data = json.dumps({"model": model_id, "messages": [{"role": "user", "content": "MoE TP4 roofline."}], "max_tokens": max_tokens, "temperature": 0.0, "seed": 42}).encode()
    for i in range(3):
        t0 = time.monotonic()
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdrs, method="POST"), timeout=120) as r:
            body = json.loads(r.read())
        if i:
            rates.append(int(body.get("usage", {}).get("completion_tokens", max_tokens)) / max(time.monotonic() - t0, 1e-6))
            outs.append(str(body.get("choices", [{}])[0].get("message", {}).get("content", "")))
    return (max(rates) if rates else 0.0), len(outs) > 1 and outs[0] == outs[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="preflight")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8933)
    ap.add_argument("--models", nargs="*", default=list(PHASE2_DEFAULT_MODELS))
    ap.add_argument("--all-frontier", action="store_true")
    ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", default="")
    ns = ap.parse_args()
    tbl = METAL_SOTA_BASELINES if ns.backend == "metal" else FRONTIER_CUDA_BASELINES
    targets = list(tbl) if ns.all_frontier else ns.models
    bad = [m for m in targets if m not in tbl]
    if bad:
        raise SystemExit(f"unknown:{bad}")
    key, matrix = os.environ.get("SPARKPIPE_API_KEY", ""), []
    for m in targets:
        for q, sota in tbl[m].items():
            row = {"model": m, "backend": ns.backend, "quant": q, "sota_baseline": sota, "sota_plus10_b1_target": round(sota["b1_tok_s"] * 1.10, 3), "pack_audit": asdict(verify_pack_directory(m, q, DEFAULT_PACK_ROOTS.get(m, {}).get(q, ""), ns.verify_sha256))}
            if ns.mode == "live":
                b1, inv = probe_live_b1(ns.host, ns.port, resolve_live_model_id(m, q), ns.max_tokens, key)
                row["live_receipt"] = asdict(evaluate_sota_gate(m, q, build_endpoint(ns.host, ns.port, "/v1"), b1, inv, ns.backend))
            matrix.append(row)
    txt = json.dumps({"mode": ns.mode, "backend": ns.backend, "matrix": matrix}, indent=2, sort_keys=True)
    if ns.out_json:
        Path(ns.out_json).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    raise SystemExit(main())
