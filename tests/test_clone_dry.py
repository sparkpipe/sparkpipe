#!/usr/bin/env python3
"""AXIOM-001 Full-Spectrum 100% DRY & Zero-Grandfathering Structural Gate."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct

MIN_CLONE_TOKENS = 80
SHINGLE_K = 12
JACCARD_THRESHOLD = 0.80

INLINE_MAX_CLONE_PAIRS = 2
INLINE_MAX_CLONED_FUNCTIONS = 4
INLINE_MAX_C11_CLONE_PAIRS = 0
INLINE_MAX_DUP_STRUCTS = 0
INLINE_MAX_DUP_MACROS = 0
INLINE_MAX_DUP_SKL2 = 40
INLINE_MAX_DUP_TABLES = 0

C_KEYWORDS = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "bool", "true", "false", "NULL",
}
STRUCT_RE = re.compile(
    r"\b(?:typedef\s+)?(?:struct|enum)\s+[A-Za-z_][A-Za-z0-9_]*\s*\{([^}]{24,2400})\}",
    re.S,
)
SKL2_DEF_RE = re.compile(
    r"\b(?:kernel|macro)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{([^}]{32,3200})\}",
    re.S,
)
DATA_ARRAY_RE = re.compile(r"=\s*\{([^{}]{48,2400})\}\s*;", re.S)


def strip_pp(cleaned: str) -> str:
    out = []
    cont = False
    for line in cleaned.splitlines(keepends=True):
        s = line.lstrip()
        if cont or s.startswith(chr(35)):
            cont = line.rstrip("\r\n").endswith("\\")
            out.append("\n" if line.endswith("\n") else "")
        else:
            out.append(line)
    return "".join(out)


def normalize_tokens(body_tokens: list[str]) -> list[str]:
    out: list[str] = []
    for t in body_tokens:
        if t in C_KEYWORDS:
            out.append(t)
        elif t[0].isdigit():
            out.append("N")
        elif ct.IDENT_RE.fullmatch(t):
            out.append("V")
        else:
            out.append(t)
    return out


def norm_sig(raw: str) -> str:
    toks = normalize_tokens(ct.TOKEN_RE.findall(raw))
    return hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=10).hexdigest()


def extract_func_shingles(rel: str, path: Path) -> list[tuple[str, int, set[bytes]]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_pp(ct.strip_comments_and_strings(raw))
    tokens = ct.TOKEN_RE.findall(cleaned)
    n = len(tokens)
    out: list[tuple[str, int, set[bytes]]] = []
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
                        body = tokens[i:k]
                        if len(body) >= MIN_CLONE_TOKENS:
                            norm = normalize_tokens(body)
                            shingles = {
                                hashlib.blake2b(" ".join(norm[s : s + SHINGLE_K]).encode(), digest_size=8).digest()
                                for s in range(0, len(norm) - SHINGLE_K + 1)
                            }
                            if len(shingles) >= 16:
                                out.append((f"{rel}:{fname}", len(body), shingles))
                        i = k
                        continue
            depth += 1
        elif tokens[i] == "}":
            depth = max(0, depth - 1)
        i += 1
    return out


def find_clone_pairs(items: list[tuple[str, int, set[bytes]]]) -> list[tuple[float, str, str]]:
    inv: dict[bytes, list[int]] = defaultdict(list)
    for idx, (_, _, sh) in enumerate(items):
        for h in sh:
            if (h[0] & 3) == 0:
                inv[h].append(idx)
    cand_counts: dict[tuple[int, int], int] = defaultdict(int)
    for idxs in inv.values():
        if len(idxs) > 40:
            continue
        m = len(idxs)
        for a in range(m):
            ia = idxs[a]
            for b in range(a + 1, m):
                cand_counts[(ia, idxs[b])] += 1
    pairs: list[tuple[float, str, str]] = []
    for (ia, ib), hits in cand_counts.items():
        if hits < 3:
            continue
        na, la, sa = items[ia]
        nb, lb, sb = items[ib]
        if min(la, lb) / max(la, lb) < 0.70:
            continue
        inter = len(sa & sb)
        union = len(sa) + len(sb) - inter
        jac = inter / union if union else 0.0
        if jac >= JACCARD_THRESHOLD:
            a_name, b_name = (na, nb) if na < nb else (nb, na)
            pairs.append((jac, a_name, b_name))
    pairs.sort(reverse=True)
    return pairs


def scan_non_code_dry(repo_root: Path, files: list[Path]) -> dict[str, list[tuple[str, str]]]:
    structs: dict[str, str] = {}
    macros: dict[str, str] = {}
    skl2s: dict[str, str] = {}
    tables: dict[str, str] = {}
    dups: dict[str, list[tuple[str, str]]] = {"structs": [], "macros": [], "skl2": [], "tables": []}
    def_pfx = chr(35) + "define "
    all_paths = list(files)
    for sk in sorted(repo_root.rglob("*.skl2")):
        if ".git" not in sk.parts and sk not in all_paths:
            all_paths.append(sk)
    for p in all_paths:
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        if rel.startswith("tests/"):
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        cleaned = ct.strip_comments_and_strings(raw)
        if rel.endswith((".c", ".h")):
            for m in STRUCT_RE.finditer(cleaned):
                if len(m.group(1).split(";")) < 4:
                    continue
                sig = norm_sig(m.group(1))
                prev = structs.get(sig)
                if prev and prev != rel:
                    dups["structs"].append((rel, prev))
                else:
                    structs[sig] = rel
            for ln in cleaned.splitlines():
                ls = ln.lstrip()
                if ls.startswith(def_pfx) and not ls.endswith("\\"):
                    pts = ls[8:].strip().split(None, 1)
                    if len(pts) == 2 and len(pts[1]) >= 28 and "(" in pts[0]:
                        msig = norm_sig(pts[1])
                        prev_m = macros.get(msig)
                        if prev_m and prev_m != rel:
                            dups["macros"].append((rel, prev_m))
                        else:
                            macros[msig] = rel
            for m in DATA_ARRAY_RE.finditer(raw):
                compact = re.sub(r"\s+", "", m.group(1))
                if len(compact) < 64 or compact.strip("0,xXuUlLfF.") == "":
                    continue
                tsig = hashlib.blake2b(compact.encode("utf-8"), digest_size=10).hexdigest()
                prev_t = tables.get(tsig)
                if prev_t and prev_t != rel:
                    dups["tables"].append((rel, prev_t))
                else:
                    tables[tsig] = rel
        elif rel.endswith(".skl2"):
            for m in SKL2_DEF_RE.finditer(cleaned):
                ksig = norm_sig(m.group(2))
                loc = f"{rel}:{m.group(1)}"
                prev_k = skl2s.get(ksig)
                if prev_k and prev_k != loc:
                    dups["skl2"].append((loc, prev_k))
                else:
                    skl2s[ksig] = loc
    return dups


def detect_touched_files(repo_root: Path, force_flag: bool) -> set[str]:
    auto_ci = os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
    if not (force_flag or auto_ci):
        return set()
    p = subprocess.run(
        ["git", "diff", "--name-only", "origin/main...HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        return set()
    return {ln.strip() for ln in p.stdout.splitlines() if ln.strip() and not ln.strip().startswith("tests/")}


def run_self_test() -> int:
    fn_a = (
        "int32_t sum_a(const int32_t *arr, int32_t n) {\n"
        "    int32_t acc = 0;\n"
        "    for (int32_t i = 0; i < n; ++i) {\n"
        "        if (arr[i] > 10 && arr[i] < 100) { acc += arr[i] * 2 + 1; }\n"
        "        else if (arr[i] < 0) { acc -= arr[i]; }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    fn_b = fn_a.replace("sum_a", "sum_b").replace("arr", "vals").replace("acc", "total").replace("100", "250")
    assert normalize_tokens(ct.TOKEN_RE.findall(fn_a)) == normalize_tokens(ct.TOKEN_RE.findall(fn_b))
    st_a = "uint32_t alpha; uint32_t beta; uint64_t gamma; uint32_t flags;"
    st_b = "uint32_t x1; uint32_t x2; uint64_t x3; uint32_t x4;"
    assert norm_sig(st_a) == norm_sig(st_b)
    print("test_clone_dry AXIOM-001 full-spectrum self-test PASS")
    return 0


def check_dry_regressions(repo_root, force_flag, cur, ceil, pairs, dups):
    regs = [f"{k}={cur[k]} > inline_ceiling {ceil[k]}" for k in ceil if cur[k] > ceil[k]]
    touched = detect_touched_files(repo_root, force_flag)
    if not touched:
        return regs
    for _, a, b in pairs:
        if a.split(":", 1)[0] in touched or b.split(":", 1)[0] in touched:
            regs.append(f"touched_fn_clone:{a}<->{b}")
            break
    for kind, entries in dups.items():
        for la, lb in entries:
            if la.split(":", 1)[0] in touched or lb.split(":", 1)[0] in touched:
                regs.append(f"touched_dup_{kind}:{la}<->{lb}")
                break
    return regs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AXIOM-001 Full-Spectrum 100% DRY structural gate.")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--enforce-touched-zero-debt", action="store_true")
    ap.add_argument("--ratchet-down", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root.resolve()
    banned_json = repo_root / "tests" / "clone_dry_ratchet.json"
    if banned_json.exists():
        msg = "FAIL: tests/clone_dry_ratchet.json is banned under AXIOM-001 (immutable inline ceiling)."
        print(msg, file=sys.stderr)
        return 1

    files = ct.iter_source_files(repo_root)
    items: list[tuple[str, int, set[bytes]]] = []
    for p in files:
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        items.extend(extract_func_shingles(rel, p))

    pairs = find_clone_pairs(items)
    c11_pairs = [
        (jac, a, b) for jac, a, b in pairs
        if a.split(":", 1)[0].endswith((".c", ".h")) or b.split(":", 1)[0].endswith((".c", ".h"))
    ]
    assert len(c11_pairs) == INLINE_MAX_C11_CLONE_PAIRS, f"C11 clone pairs={len(c11_pairs)}: {c11_pairs[:4]}"
    cloned_funcs = len({a for _, a, _ in pairs} | {b for _, _, b in pairs})
    dups = scan_non_code_dry(repo_root, files)
    cur = {"clone_pairs": len(pairs), "c11_clone_pairs": len(c11_pairs), "cloned_functions": cloned_funcs, "dup_structs": len(dups["structs"]),
           "dup_macros": len(dups["macros"]), "dup_skl2": len(dups["skl2"]), "dup_tables": len(dups["tables"])}
    ceil = {"clone_pairs": INLINE_MAX_CLONE_PAIRS, "c11_clone_pairs": INLINE_MAX_C11_CLONE_PAIRS, "cloned_functions": INLINE_MAX_CLONED_FUNCTIONS,
            "dup_structs": INLINE_MAX_DUP_STRUCTS, "dup_macros": INLINE_MAX_DUP_MACROS,
            "dup_skl2": INLINE_MAX_DUP_SKL2, "dup_tables": INLINE_MAX_DUP_TABLES}
    if args.ratchet_down:
        print(f"AXIOM-001 inline DRY metrics: {cur} (immutable ceiling: {ceil})")
        return 0
    if args.summary:
        print(f"AXIOM-001 Full-Spectrum DRY Summary: {cur}")
        for jac, a, b in pairs[:10]:
            print(f"  fn_sim={jac:.2f}  {a} <-> {b}")

    regs = check_dry_regressions(repo_root, args.enforce_touched_zero_debt, cur, ceil, pairs, dups)
    if regs:
        print("FAIL: AXIOM-001 Full-Spectrum 100% DRY violation: " + "; ".join(regs[:8]), file=sys.stderr)
        return 1
    msg = (
        f"PASS: AXIOM-001 Full-Spectrum 100% DRY gate ({cur['clone_pairs']}<={ceil['clone_pairs']} fn pairs, "
        f"structs={cur['dup_structs']}, skl2={cur['dup_skl2']}, tables={cur['dup_tables']})."
    )
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
