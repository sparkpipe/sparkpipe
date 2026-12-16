#!/usr/bin/env python3
"""Incremental SM121 cmetric diff and fleet-weighted headroom X-ray tool.

Usage from repo or worktree root (after `make -j build/skl2c`):
  python3 tests/cmetric_xray.py --save-base   # Snapshot baseline to build/cmetric_base.json
  python3 tests/cmetric_xray.py --diff        # Score incremental edits & print per-kernel deltas (~2s)
  python3 tests/cmetric_xray.py --xray        # Rank top occupancy, UDP, MOV_R, and cycle/mem/sync gaps
"""
import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import cmetric_lib

TARGET_WARPS = {
    "mma_gemm_moe": 12.0,
    "attention_indexer": 20.0,
    "skinny_gemv": 24.0,
    "recurrent_hybrid": 16.0,
    "norm_hc_route_epilogue": 24.0,
}


def print_summary(root: pathlib.Path) -> None:
    rep = cmetric_lib.compute_cmetric_report(root)
    raw = sum(v["cmetric"] * v["weight"] for v in rep["categories"].values())
    print(f"FLEET CMETRIC: {rep['cmetric']:.2f} (sum_round={raw:.5f})")
    for k, v in rep["categories"].items():
        print(f"  cat {k:24s}: {v['cmetric']:.2f}")
    for k, v in rep["aspects_cmetric"].items():
        print(f"  asp {k:24s}: {v:.2f}")


def save_base(root: pathlib.Path, base_path: pathlib.Path) -> None:
    all_kernels, _ = cmetric_lib.compile_and_load_all(root / "build" / "skl2c", root / "build" / "cmetric_cache")
    out = {}
    for kname, (stem, meta, insns) in all_kernels.items():
        cat = cmetric_lib.classify_kernel(kname, stem)
        rec = cmetric_lib.score_kernel_sass(kname, cat, meta, insns)
        out[kname] = {
            "cm": rec["cmetric"],
            "regs": rec["regs"],
            "w": rec["active_warps"],
            "mov": rec["mov_r_wt"],
            "insns": rec["insns"],
        }
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_text(json.dumps(out))
    print(f"Saved baseline for {len(out)} kernels to {base_path}")


def run_diff(root: pathlib.Path, base_path: pathlib.Path) -> None:
    if not base_path.exists():
        raise SystemExit(f"Baseline {base_path} not found; run with --save-base first.")
    base = json.loads(base_path.read_text())
    all_kernels, _ = cmetric_lib.compile_and_load_all(root / "build" / "skl2c", root / "build" / "cmetric_cache")
    diffs = []
    for kname, (stem, meta, insns) in all_kernels.items():
        cat = cmetric_lib.classify_kernel(kname, stem)
        rec = cmetric_lib.score_kernel_sass(kname, cat, meta, insns)
        bk = base.get(kname)
        if not bk:
            continue
        d = rec["cmetric"] - bk["cm"]
        if abs(d) > 1e-4 or rec["regs"] != bk["regs"] or rec["active_warps"] != bk["w"]:
            diffs.append((d, kname, stem, bk, rec))
    diffs.sort(reverse=True)
    print(f"\nChanged kernels: {len(diffs)}")
    for d, name, stem, bk, ck in diffs:
        print(
            f"  {d:+6.2f}  {name:38s} ({stem}.skl2)  "
            f"cm {bk['cm']:6.2f}->{ck['cmetric']:6.2f}  "
            f"regs {bk['regs']:3d}->{ck['regs']:3d}  warps {bk['w']:2d}->{ck['active_warps']:2d}  "
            f"mov {bk['mov']:5.1f}->{ck['mov_r_wt']:5.1f}  ins {bk['insns']:4d}->{ck['insns']:4d}"
        )


def run_xray(root: pathlib.Path, top_n: int) -> None:
    all_k, _ = cmetric_lib.compile_and_load_all(root / "build" / "skl2c", root / "build" / "cmetric_cache")
    model_pats, _ = cmetric_lib._parse_bundle_selects(root)
    all_knames = list(all_k.keys())
    kw = {k: 0.002 for k in all_knames}
    for mn, mw in cmetric_lib.FLEET_MODEL_WEIGHTS.items():
        sel = [kn for kn in all_knames if cmetric_lib._match_patterns(kn, model_pats.get(mn, []))]
        if sel:
            for kn in sel:
                kw[kn] += mw / len(sel)

    cat_b = {c: [] for c in cmetric_lib.CATEGORY_WEIGHTS}
    recs = {}
    for kn, (stem, meta, insns) in all_k.items():
        cat = cmetric_lib.classify_kernel(kn, stem)
        rec = cmetric_lib.score_kernel_sass(kn, cat, meta, insns)
        rec["stem"] = stem
        ew = kw[kn] * (1.0 + 0.12 * math.sqrt(max(0, rec["loop_insns"])))
        cat_b[cat].append((ew, rec))
        recs[kn] = rec

    shares = {}
    for cat, cw in cmetric_lib.CATEGORY_WEIGHTS.items():
        ws = sum(w for w, _ in cat_b[cat]) or 1.0
        for w, r in cat_b[cat]:
            shares[r["kernel"]] = cw * (w / ws)

    occ_cands = []
    for kn, r in recs.items():
        cat = r["category"]
        tw = TARGET_WARPS[cat]
        w0 = r["active_warps"]
        if w0 >= 1.15 * tw:
            continue
        regs, th, sm = r["regs"], r["threads"], r["smem"]
        best_r_lim, best_w = None, w0
        for try_r in range(regs - 2, max(14, regs - 66), -2):
            _, wn = cmetric_lib.sm121_active_warps(th, try_r, sm)
            if wn > w0:
                best_r_lim, best_w = try_r, wn
                break
        if best_r_lim is not None:
            occ_gain = (min(1.15, best_w / tw) - min(1.15, w0 / tw)) * 0.80
            aw_occ = cmetric_lib.CATEGORY_ASPECT_WEIGHTS[cat][2]
            pt = 100.0 * (aw_occ * occ_gain / cmetric_lib.CUDA_RAW_ANCHOR[cat]) * shares[kn]
            occ_cands.append((pt, kn, r, best_r_lim, best_w))
    occ_cands.sort(reverse=True)
    print("\n=== 1. TOP UNSATURATED OCCUPANCY CLIFFS ===")
    for pt, kn, r, rlim, bw in occ_cands[:top_n]:
        print(
            f"  +{pt:.4f}pt wt={shares[kn]:.5f} {kn:40s} ({r['stem']+'.skl2':16s}) "
            f"cm={r['cmetric']:5.1f} regs={r['regs']:3d}->lim={rlim:3d} smem={r['smem']:5d} w={r['active_warps']:2d}->{bw:2d}"
        )

    mov_cands = []
    for kn, r in recs.items():
        cat = r["category"]
        aw_cyc = cmetric_lib.CATEGORY_ASPECT_WEIGHTS[cat][0]
        w_ins = r["insns"] + 3 * r["loop_insns"]
        mr = r["mov_r_wt"] / max(1.0, w_ins)
        if mr > 0.03:
            cyc_gain = min(0.98 - r["aspects"][0], 0.8 * mr * (0.55 + 0.65))
            pt = 100.0 * (aw_cyc * cyc_gain / cmetric_lib.CUDA_RAW_ANCHOR[cat]) * shares[kn]
            mov_cands.append((pt, kn, r, mr))
    mov_cands.sort(reverse=True)
    print(f"\n=== 2. TOP MOV_R PENALTY HEADROOM (sum top 30 = +{sum(x[0] for x in mov_cands[:30]):.4f}pt) ===")
    for pt, kn, r, mr in mov_cands[:top_n]:
        print(
            f"  +{pt:.4f}pt wt={shares[kn]:.5f} {kn:40s} ({r['stem']+'.skl2':16s}) "
            f"cm={r['cmetric']:5.1f} mov_wt={r['mov_r_wt']:6.1f} mr={mr*100:4.1f}% aspA={r['aspects'][0]:.3f}"
        )

    gap_cands = []
    for kn, r in recs.items():
        cat = r["category"]
        aw = cmetric_lib.CATEGORY_ASPECT_WEIGHTS[cat]
        cyc_gap = 100.0 * (aw[0] * max(0.0, 0.94 - r["aspects"][0]) / cmetric_lib.CUDA_RAW_ANCHOR[cat]) * shares[kn]
        mem_gap = 100.0 * (aw[1] * max(0.0, 0.94 - r["aspects"][1]) / cmetric_lib.CUDA_RAW_ANCHOR[cat]) * shares[kn]
        syn_gap = 100.0 * (aw[4] * max(0.0, 0.94 - r["aspects"][4]) / cmetric_lib.CUDA_RAW_ANCHOR[cat]) * shares[kn]
        gap_cands.append((cyc_gap + mem_gap + syn_gap, cyc_gap, mem_gap, syn_gap, kn, r))
    gap_cands.sort(reverse=True)
    print("\n=== 3. TOP WEIGHTED OVERALL CYCLE + MEM + SYNC GAP KERNELS ===")
    for tot, cg, mg, sg, kn, r in gap_cands[:top_n]:
        a = r["aspects"]
        print(
            f"  +{tot:.4f}pt (cyc={cg:.3f} mem={mg:.3f} syn={sg:.3f}) {kn:38s} ({r['stem']+'.skl2':15s}) "
            f"cm={r['cmetric']:5.1f} A={a[0]:.2f} B={a[1]:.2f} E={a[4]:.2f} bars={r['loop_bars']} dist={r['avg_mem_dist']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-base", action="store_true")
    ap.add_argument("--diff", action="store_true")
    ap.add_argument("--xray", action="store_true")
    ap.add_argument("--base-file", default=None)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    root = pathlib.Path.cwd()
    base_path = pathlib.Path(args.base_file) if args.base_file else (root / "build" / "cmetric_base.json")
    print_summary(root)
    if args.save_base:
        save_base(root, base_path)
    if args.diff:
        run_diff(root, base_path)
    if args.xray or (not args.save_base and not args.diff):
        run_xray(root, args.top)


if __name__ == "__main__":
    main()
