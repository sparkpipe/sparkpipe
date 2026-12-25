#!/usr/bin/env python3
"""Enforce C cognitive simplicity and anti-golfing limits with a strictly decreasing ratchet.

Hard per-function targets (aligned with ct-c-style):
  - max_nesting       <= 3   (flat guard clauses, no pyramid nesting)
  - max_cognitive     <= 15  (Sonar-style: +1 branch/loop + nesting depth)
  - max_params        <= 5   (group larger arg lists into a typed struct)
  - max_bool_ops      <= 3   (per if/while condition; extract named predicate helpers)
  - max_ternary_depth <= 1   (no nested a ? b : c ? d : e chains)
  - assign_in_cond    == 0   (no assignment inside if/while conditions)
  - goto_count        == 0   (encapsulate resource cleanup instead of goto)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct  # noqa: E402

MAX_NESTING = 3
MAX_COGNITIVE = 15
MAX_PARAMS = 5
MAX_BOOL_OPS = 3
MAX_TERNARY_DEPTH = 1
MAX_ASSIGN_IN_COND = 0
MAX_GOTOS = 0

RATCHET_KEYS = (
    "max_nesting",
    "max_cognitive",
    "max_params",
    "max_bool_ops",
    "max_ternary_depth",
    "assign_in_cond",
    "goto_count",
)

CTRL_KEYWORDS = {"if", "for", "while", "switch"}
ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}


def strip_pp(cleaned: str) -> str:
    out = []
    cont = False
    for line in cleaned.splitlines(keepends=True):
        s = line.lstrip()
        if cont or s.startswith("#"):
            cont = line.rstrip("\r\n").endswith("\\")
            out.append("\n" if line.endswith("\n") else "")
        else:
            out.append(line)
    return "".join(out)


def count_params(tokens: list[str], lparen: int, rparen: int) -> int:
    inner = tokens[lparen + 1 : rparen]
    if not inner or inner == ["void"]:
        return 0
    depth = 0
    commas = 0
    for t in inner:
        if t in ("(", "[", "{"):
            depth += 1
        elif t in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif t == "," and depth == 0:
            commas += 1
    return commas + 1


def analyze_function_body(tokens: list[str], bstart: int, bend: int, n_params: int) -> dict[str, int]:
    max_nest = 0
    cognitive = 0
    max_bool = 0
    max_tern = 0
    assign_cond = 0
    gotos = 0

    brace_depth = 0
    i = bstart + 1
    while i < bend:
        t = tokens[i]
        if t == "{":
            brace_depth += 1
            if brace_depth > max_nest:
                max_nest = brace_depth
        elif t == "}":
            brace_depth = max(0, brace_depth - 1)
        elif t == "goto":
            gotos += 1
            cognitive += 1
        elif t in CTRL_KEYWORDS:
            # Determine nesting penalty (else-if doesn't double-penalize)
            is_else_if = t == "if" and i > bstart + 1 and tokens[i - 1] == "else"
            cognitive += 1 + (0 if is_else_if else brace_depth)
            if i + 1 < bend and tokens[i + 1] == "(":
                p = 1
                j = i + 2
                bool_ops = 0
                prev_bool = ""
                while j < bend and p > 0:
                    tj = tokens[j]
                    if tj == "(":
                        p += 1
                    elif tj == ")":
                        p -= 1
                    elif p == 1 or t in ("if", "while"):
                        if tj in ("&&", "||"):
                            bool_ops += 1
                            if tj != prev_bool:
                                cognitive += 1
                                prev_bool = tj
                        elif t in ("if", "while") and tj in ASSIGN_OPS:
                            assign_cond += 1
                    j += 1
                if t in ("if", "while") and bool_ops > max_bool:
                    max_bool = bool_ops
        elif t == "?":
            # Measure ternary nesting within current statement up to ';' or ')'
            cognitive += 1 + brace_depth
            qdepth = 1
            max_q = 1
            j = i + 1
            p = 0
            while j < bend and qdepth > 0:
                tj = tokens[j]
                if tj == "(":
                    p += 1
                elif tj == ")":
                    if p == 0:
                        break
                    p -= 1
                elif tj == ";" and p == 0:
                    break
                elif tj == "?":
                    qdepth += 1
                    if qdepth > max_q:
                        max_q = qdepth
                elif tj == ":":
                    qdepth -= 1
                j += 1
            if max_q > max_tern:
                max_tern = max_q
        i += 1

    return {
        "max_nesting": max_nest,
        "max_cognitive": cognitive,
        "max_params": n_params,
        "max_bool_ops": max_bool,
        "max_ternary_depth": max_tern,
        "assign_in_cond": assign_cond,
        "goto_count": gotos,
    }


def analyze_file(path: Path) -> dict[str, int | str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_pp(ct.strip_comments_and_strings(raw))
    tokens = ct.TOKEN_RE.findall(cleaned)
    n = len(tokens)

    agg: dict[str, int | str] = {k: 0 for k in RATCHET_KEYS}
    agg["worst_func"] = ""

    depth = 0
    i = 0
    while i < n:
        if tokens[i] == "{":
            if depth == 0 and i >= 2 and tokens[i - 1] == ")":
                pdepth = 1
                j = i - 2
                while j >= 0 and pdepth > 0:
                    if tokens[j] == ")":
                        pdepth += 1
                    elif tokens[j] == "(":
                        pdepth -= 1
                    j -= 1
                lparen = j + 1
                name_idx = j
                if name_idx >= 0 and ct.IDENT_RE.fullmatch(tokens[name_idx]):
                    fname = tokens[name_idx]
                    prev_tok = tokens[name_idx - 1] if name_idx > 0 else ""
                    if fname not in ct.NON_FUNC_KEYWORDS and prev_tok not in ("=", "struct", "union", "enum"):
                        f_depth = 1
                        k = i + 1
                        while k < n and f_depth > 0:
                            if tokens[k] == "{":
                                f_depth += 1
                            elif tokens[k] == "}":
                                f_depth -= 1
                            k += 1
                        n_params = count_params(tokens, lparen, i - 1)
                        fm = analyze_function_body(tokens, i, k - 1, n_params)
                        if fm["max_cognitive"] > int(agg["max_cognitive"]):
                            agg["worst_func"] = fname
                        for key in ("max_nesting", "max_cognitive", "max_params", "max_bool_ops", "max_ternary_depth"):
                            if fm[key] > int(agg[key]):
                                agg[key] = fm[key]
                        agg["assign_in_cond"] = int(agg["assign_in_cond"]) + fm["assign_in_cond"]
                        agg["goto_count"] = int(agg["goto_count"]) + fm["goto_count"]
                        i = k
                        continue
            depth += 1
        elif tokens[i] == "}":
            depth = max(0, depth - 1)
        i += 1
    return agg


def file_violations(m: dict[str, int | str]) -> list[str]:
    limits = (
        ("max_nesting", MAX_NESTING),
        ("max_cognitive", MAX_COGNITIVE),
        ("max_params", MAX_PARAMS),
        ("max_bool_ops", MAX_BOOL_OPS),
        ("max_ternary_depth", MAX_TERNARY_DEPTH),
        ("assign_in_cond", MAX_ASSIGN_IN_COND),
        ("goto_count", MAX_GOTOS),
    )
    out = []
    for k, lim in limits:
        if int(m[k]) > lim:
            out.append(f"{k}={m[k]} > {lim}")
    return out


def write_ratchet(path: Path, entries: dict[str, dict[str, int]]) -> None:
    payload = {
        "limits": {
            "max_nesting": MAX_NESTING,
            "max_cognitive": MAX_COGNITIVE,
            "max_params": MAX_PARAMS,
            "max_bool_ops": MAX_BOOL_OPS,
            "max_ternary_depth": MAX_TERNARY_DEPTH,
            "assign_in_cond": MAX_ASSIGN_IN_COND,
            "goto_count": MAX_GOTOS,
        },
        "files": {k: entries[k] for k in sorted(entries)},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_self_test() -> int:
    clean = (
        "static int32_t check(int32_t a, int32_t b) {\n"
        "    if ( a == 0 )\n"
        "        return(-1);\n"
        "    if ( b < 0 )\n"
        "        return(-2);\n"
        "    return(a + b);\n"
        "}\n"
    )
    toks = ct.TOKEN_RE.findall(strip_pp(ct.strip_comments_and_strings(clean)))
    bstart = toks.index("{")
    fm = analyze_function_body(toks, bstart, len(toks) - 1, 2)
    assert fm["max_nesting"] == 0 and fm["max_cognitive"] == 2 and fm["goto_count"] == 0, fm

    golf = (
        "int bad(int a,int b,int c,int d,int e,int f) {\n"
        "    if ((a = b) && c && d && e && f) {\n"
        "        int x = a ? (b ? 1 : 2) : 3;\n"
        "        goto fail;\n"
        "    }\n"
        "fail: return 0;\n"
        "}\n"
    )
    toks2 = ct.TOKEN_RE.findall(strip_pp(ct.strip_comments_and_strings(golf)))
    bstart2 = toks2.index("{")
    fm2 = analyze_function_body(toks2, bstart2, len(toks2) - 1, 6)
    assert fm2["max_params"] == 6 and fm2["assign_in_cond"] == 1 and fm2["max_ternary_depth"] == 2 and fm2["goto_count"] == 1, fm2
    print("test_simplicity self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cognitive simplicity & anti-golfing gate.")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--ratchet", type=Path, default=None)
    ap.add_argument("--generate-baseline", action="store_true")
    ap.add_argument("--ratchet-down", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root.resolve()
    ratchet_path = args.ratchet or (repo_root / "tests" / "simplicity_ratchet.json")
    metrics = {
        str(p.relative_to(repo_root)).replace("\\", "/"): analyze_file(p)
        for p in ct.iter_source_files(repo_root)
    }

    if args.generate_baseline:
        entries = {r: {k: int(m[k]) for k in RATCHET_KEYS} for r, m in metrics.items() if file_violations(m)}
        write_ratchet(ratchet_path, entries)
        print(f"Wrote {len(entries)} ratcheted files (out of {len(metrics)}) to {ratchet_path}")
        return 0

    if not ratchet_path.exists():
        print(f"FAIL: missing {ratchet_path}", file=sys.stderr)
        return 1

    rfiles: dict[str, dict[str, int]] = json.loads(ratchet_path.read_text(encoding="utf-8")).get("files", {})

    if args.ratchet_down:
        updated, tightened, removed = {}, 0, 0
        for rel, ceil in rfiles.items():
            if rel not in metrics or not file_violations(metrics[rel]):
                removed += 1
                continue
            m = metrics[rel]
            nc = {k: min(int(ceil[k]), int(m[k])) for k in RATCHET_KEYS}
            if any(nc[k] < int(ceil[k]) for k in RATCHET_KEYS):
                tightened += 1
            updated[rel] = nc
        write_ratchet(ratchet_path, updated)
        print(f"Simplicity ratchet tightened: {tightened} lowered, {removed} removed, {len(updated)} remaining.")
        return 0

    failures, can_tighten = [], 0
    for rel, m in sorted(metrics.items()):
        viols = file_violations(m)
        if not viols:
            if rel in rfiles:
                can_tighten += 1
            continue
        if rel not in rfiles:
            failures.append(f"NEW VIOLATION {rel} ({m['worst_func']}): " + "; ".join(viols))
            continue
        hard_limits = {
            "max_nesting": MAX_NESTING,
            "max_cognitive": MAX_COGNITIVE,
            "max_params": MAX_PARAMS,
            "max_bool_ops": MAX_BOOL_OPS,
            "max_ternary_depth": MAX_TERNARY_DEPTH,
            "assign_in_cond": 0,
            "goto_count": 0,
        }
        ceil = rfiles[rel]
        reg = [f"{k}={m[k]} > {max(hard_limits[k], int(ceil[k]))}" for k in RATCHET_KEYS if int(m[k]) > max(hard_limits[k], int(ceil[k]))]
        if reg:
            failures.append(f"REGRESSION {rel} ({m['worst_func']}): " + "; ".join(reg))
        elif any(int(m[k]) < int(ceil[k]) and int(ceil[k]) > hard_limits[k] for k in RATCHET_KEYS):
            can_tighten += 1

    if args.summary or failures:
        offenders = sorted(
            ((int(m["max_cognitive"]), rel, m) for rel, m in metrics.items() if file_violations(m)),
            reverse=True,
        )
        print(f"Simplicity Gate Summary: {len(metrics)} files scanned, {len(offenders)} in ratchet debt")
        for cog, rel, m in offenders[:10]:
            print(
                f"  cog={cog:4d} nest={int(m['max_nesting']):2d} params={int(m['max_params']):2d} "
                f"goto={int(m['goto_count']):2d} assignCond={int(m['assign_in_cond']):2d}  {rel} ({m['worst_func']})"
            )

    if failures:
        print(f"\nFAIL: {len(failures)} simplicity violation(s):", file=sys.stderr)
        for f in failures[:30]:
            print(f"  {f}", file=sys.stderr)
        return 1

    note = f" ({can_tighten} improved; run --ratchet-down)" if can_tighten else ""
    print(f"PASS: simplicity gate ({len(metrics)} files checked, {len(rfiles)} ratcheted, 0 regressions).{note}")
    return 0



def _axiom001_enforce_zero_grandfathering(repo_root, ratchet_rel):
    import json as _j, os as _o, subprocess as _sp, sys as _s
    force = ("--enforce-touched-zero-debt" in _s.argv) or (_o.environ.get("GITHUB_EVENT_NAME") == "pull_request")
    while "--enforce-touched-zero-debt" in _s.argv:
        _s.argv.remove("--enforce-touched-zero-debt")
    if not force or any(f in _s.argv for f in ("--ratchet-down", "--generate-baseline", "--summary", "--self-test")):
        return 0
    p_d = _sp.run(["git", "diff", "--name-only", "origin/main...HEAD"], cwd=str(repo_root), capture_output=True, text=True)
    if p_d.returncode != 0:
        return 0
    touched = {ln.strip() for ln in p_d.stdout.splitlines() if ln.strip()}
    if not touched:
        return 0
    errs = []
    rp = repo_root / ratchet_rel
    cm = {}
    if rp.is_file():
        c_obj = _j.loads(rp.read_text(encoding="utf-8"))
        cm = c_obj.get("files", c_obj) if isinstance(c_obj, dict) else {}
    if ratchet_rel in touched and rp.is_file():
        p_b = _sp.run(["git", "show", f"origin/main:{ratchet_rel}"], cwd=str(repo_root), capture_output=True, text=True)
        if p_b.returncode == 0 and p_b.stdout.strip():
            b_obj = _j.loads(p_b.stdout)
            bm = b_obj.get("files", b_obj) if isinstance(b_obj, dict) else {}
            for fk, cv in cm.items():
                if fk not in bm:
                    errs.append(f"AXIOM-001 banned new ratchet entry in {ratchet_rel}: {fk}")
                elif isinstance(cv, (int, float)) and isinstance(bm[fk], (int, float)) and cv > bm[fk]:
                    errs.append(f"AXIOM-001 banned ratchet growth in {ratchet_rel}: {fk} ({cv} > {bm[fk]})")
                elif isinstance(cv, dict) and isinstance(bm[fk], dict):
                    for mk, mv in cv.items():
                        if isinstance(mv, (int, float)) and isinstance(bm[fk].get(mk), (int, float)) and mv > bm[fk][mk]:
                            errs.append(f"AXIOM-001 banned ratchet growth in {ratchet_rel}: {fk}.{mk} ({mv} > {bm[fk][mk]})")
    for tf in sorted(touched):
        if tf.startswith("tests/") or not tf.endswith((".c", ".h", ".skl2")):
            continue
        if tf in cm:
            errs.append(f"AXIOM-001 touched file retains grandfathered debt in {ratchet_rel}: {tf} (refactor to 0 violations & run --ratchet-down)")
    if errs:
        for e in errs[:10]:
            print(f"FAIL: {e}", file=_s.stderr)
        return 1
    return 0

def _run_axiom001_tail():
    return _axiom001_enforce_zero_grandfathering(Path(__file__).resolve().parent.parent, 'tests/simplicity_ratchet.json')

if __name__ == "__main__":
    if _run_axiom001_tail() != 0:
        raise SystemExit(1)
    raise SystemExit(main())
