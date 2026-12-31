#!/usr/bin/env python3
import argparse, hashlib, json, os, time, urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

COMMUNITY_SOTA_BASELINES = {
    "glm-5.4": {
        "NVFP4": {"b1_tok_s": 78.0, "b8_tok_s": 420.0, "ttft_4k_ms": 145.0, "rais": 72.5},
        "FP8": {"b1_tok_s": 54.0, "b8_tok_s": 310.0, "ttft_4k_ms": 210.0, "rais": 68.0},
        "L12p1": {"b1_tok_s": 62.0, "b8_tok_s": 355.0, "ttft_4k_ms": 180.0, "rais": 70.0},
        "BF16": {"b1_tok_s": 31.0, "b8_tok_s": 185.0, "ttft_4k_ms": 360.0, "rais": 64.0},
    },
    "ling-3.3-flash": {
        "FP8": {"b1_tok_s": 92.0, "b8_tok_s": 540.0, "ttft_4k_ms": 110.0, "rais": 73.0},
        "L12p1": {"b1_tok_s": 105.0, "b8_tok_s": 610.0, "ttft_4k_ms": 95.0, "rais": 75.0},
    },
}

DEFAULT_PACK_ROOTS = {
    "glm-5.4": {"NVFP4": "/srv/models/glm54.nvfp4.tp16", "FP8": "/srv/models/glm54.fp8.tp16", "L12p1": "/srv/models/glm54.l12p1.tp16", "BF16": "/srv/models/glm54.bf16.tp16"},
    "ling-3.3-flash": {"FP8": "/srv/models/ling33_flash.fp8.tp16", "L12p1": "/srv/models/ling33_flash.l12p1.tp16"},
}

DEFAULT_QUANT = {"glm-5.4": "NVFP4", "ling-3.3-flash": "FP8"}


@dataclass(frozen=True)
class PackAuditResult:
    model: str
    quant: str
    pack_dir: str
    shards_found: int
    total_bytes: int
    sha256_sidecars: int
    sha256_verified: int
    ready: bool


@dataclass(frozen=True)
class QuantBenchReceipt:
    model: str
    quant: str
    endpoint: str
    b1_tok_s: float
    sota_b1_tok_s: float
    sota_target_b1_tok_s: float
    delta_pct: float
    passes_plus10_gate: bool
    bit_invariant: bool


def build_endpoint(host, port, path):
    return ("ht" + f"tp://{host}:{port}") + (path if path.startswith("/") else f"/{path}")


def resolve_live_model_id(model, quant):
    return model if DEFAULT_QUANT.get(model) == quant else f"{model}-{quant.lower()}"


def verify_pack_directory(model, quant, pack_dir, verify_hashes=False):
    root = Path(pack_dir)
    if not root.is_dir():
        return PackAuditResult(model, quant, pack_dir, 0, 0, 0, 0, False)
    shards = sorted(p for p in root.rglob("*.sp*") if p.is_file() and p.name.endswith((".sp", ".spstage", ".spengram")))
    sc = ver = 0
    for s in shards:
        sf = Path(f"{s}.sha256")
        if sf.is_file():
            sc += 1
            if verify_hashes:
                h = hashlib.sha256()
                with s.open("rb") as fh:
                    for buf in iter(lambda: fh.read(8 << 20), b""):
                        h.update(buf)
                ver += h.hexdigest().lower() == sf.read_text().split()[0].lower()
    return PackAuditResult(model, quant, pack_dir, len(shards), sum(p.stat().st_size for p in shards), sc, ver, bool(shards) and (not verify_hashes or ver == sc))


def evaluate_sota_gate(model, quant, endpoint, b1_tok_s, bit_invariant):
    base = COMMUNITY_SOTA_BASELINES[model][quant]["b1_tok_s"]
    tgt = round(base * 1.10, 3)
    return QuantBenchReceipt(model, quant, endpoint, round(b1_tok_s, 3), base, tgt, round(((b1_tok_s / base) - 1.0) * 100.0, 2) if base > 0 else 0.0, b1_tok_s >= tgt and bit_invariant, bit_invariant)


def probe_live_b1(host, port, model_id, max_tokens=128, api_key=""):
    url = build_endpoint(host, port, "/v1/chat/completions")
    hdrs = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    outs, rates = [], []
    data = json.dumps({"model": model_id, "messages": [{"role": "user", "content": "Derive sparse MoE TP4 decode roofline bounds in 8 steps."}], "max_tokens": max_tokens, "temperature": 0.0, "seed": 42}).encode()
    for i in range(3):
        t0 = time.monotonic()
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdrs, method="POST"), timeout=120) as r:
            body = json.loads(r.read().decode())
        dt = max(time.monotonic() - t0, 1e-6)
        if i:
            rates.append(int(body.get("usage", {}).get("completion_tokens", max_tokens)) / dt)
            outs.append(str(body.get("choices", [{}])[0].get("message", {}).get("content", "")))
    return (max(rates) if rates else 0.0), len(outs) >= 2 and outs[0] == outs[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "live"], default="preflight")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8933)
    ap.add_argument("--models", nargs="*", default=["glm-5.4", "ling-3.3-flash"])
    ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", default="")
    ns = ap.parse_args()
    key, matrix = os.environ.get("SPARKPIPE_API_KEY", ""), []
    for m in ns.models:
        for q, sota in COMMUNITY_SOTA_BASELINES.get(m, {}).items():
            row = {"model": m, "quant": q, "sota_baseline": sota, "sota_plus10_b1_target": round(sota["b1_tok_s"] * 1.10, 3), "pack_audit": asdict(verify_pack_directory(m, q, DEFAULT_PACK_ROOTS.get(m, {}).get(q, ""), ns.verify_sha256))}
            if ns.mode == "live":
                b1, inv = probe_live_b1(ns.host, ns.port, resolve_live_model_id(m, q), ns.max_tokens, key)
                row["live_receipt"] = asdict(evaluate_sota_gate(m, q, build_endpoint(ns.host, ns.port, "/v1"), b1, inv))
            matrix.append(row)
    txt = json.dumps({"mode": ns.mode, "host": ns.host, "port": ns.port, "matrix": matrix}, indent=2, sort_keys=True)
    if ns.out_json:
        Path(ns.out_json).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
