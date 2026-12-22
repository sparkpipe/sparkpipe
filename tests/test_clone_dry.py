#!/usr/bin/env python3
"""Detect structural DRY violations (near-duplicate C/SKL2 functions) with a strictly decreasing ratchet.

Method:
  - Extracts every function >= MIN_CLONE_TOKENS (80 C tokens, ~9 idiomatic lines).
  - Normalizes identifiers (except C keywords) to 'V' and numeric/string literals to 'N'
    so copy-pasted functions that only change variable names or constants produce identical shingles.
  - Flags function pairs whose 12-token shingle Jaccard similarity >= 0.80.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct  # noqa: E402

MIN_CLONE_TOKENS = 80
SHINGLE_K = 12
JACCARD_THRESHOLD = 0.80

C_KEYWORDS = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "bool", "true", "false", "NULL",
}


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
    # Inverted index on rare shingles (sample 1/4 of shingles by prefix byte for fast candidate filtering)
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


def run_self_test() -> int:
    fn_a = (
        "int sum_a(const int *arr, int n) {\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        if (arr[i] > 10 && arr[i] < 100) {\n"
        "            acc += arr[i] * 2 + 1;\n"
        "        } else if (arr[i] < 0) {\n"
        "            acc -= arr[i];\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    fn_b = fn_a.replace("sum_a", "sum_b").replace("arr", "vals").replace("acc", "total").replace("100", "250")
    t1 = normalize_tokens(ct.TOKEN_RE.findall(fn_a))
    t2 = normalize_tokens(ct.TOKEN_RE.findall(fn_b))
    assert t1 == t2, "parameterized clones must normalize identically"
    print("test_clone_dry self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Structural DRY clone detection gate.")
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
    ratchet_path = args.ratchet or (repo_root / "tests" / "clone_dry_ratchet.json")
    items: list[tuple[str, int, set[bytes]]] = []
    files = ct.iter_source_files(repo_root)
    for p in files:
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        items.extend(extract_func_shingles(rel, p))

    pairs = find_clone_pairs(items)
    cloned_funcs = len({a for _, a, _ in pairs} | {b for _, _, b in pairs})
    cur = {"clone_pairs": len(pairs), "cloned_functions": cloned_funcs}

    def save(data: dict[str, int]) -> None:
        payload = {
            "limits": {
                "min_clone_tokens": MIN_CLONE_TOKENS,
                "shingle_k": SHINGLE_K,
                "jaccard_threshold": JACCARD_THRESHOLD,
            },
            "ceiling": data,
        }
        ratchet_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.generate_baseline:
        save(cur)
        print(f"Wrote DRY clone baseline ({len(pairs)} pairs, {cloned_funcs} funcs across {len(items)} >=80T funcs) to {ratchet_path}")
        return 0

    if not ratchet_path.exists():
        print(f"FAIL: missing {ratchet_path}", file=sys.stderr)
        return 1

    ceil = json.loads(ratchet_path.read_text(encoding="utf-8")).get("ceiling", {})

    if args.ratchet_down:
        nc = {k: min(int(ceil[k]), cur[k]) for k in ("clone_pairs", "cloned_functions")}
        save(nc)
        print(f"DRY clone ratchet tightened to pairs={nc['clone_pairs']}, cloned_functions={nc['cloned_functions']}.")
        return 0

    if args.summary or cur["clone_pairs"] > int(ceil["clone_pairs"]) or cur["cloned_functions"] > int(ceil["cloned_functions"]):
        print(f"DRY Clone Summary: {len(pairs)} near-duplicate pairs ({cloned_funcs} functions) across {len(items)} >=80T funcs")
        for jac, a, b in pairs[:15]:
            print(f"  sim={jac:.2f}  {a}  <->  {b}")

    regs = [f"{k}={cur[k]} > ratchet {ceil[k]}" for k in ("clone_pairs", "cloned_functions") if cur[k] > int(ceil[k])]
    if regs:
        print("FAIL: DRY clone regression: " + "; ".join(regs), file=sys.stderr)
        return 1

    improved = any(cur[k] < int(ceil[k]) for k in ("clone_pairs", "cloned_functions"))
    note = " (improved; run --ratchet-down)" if improved else ""
    print(f"PASS: DRY clone gate ({len(pairs)} pairs <= {ceil['clone_pairs']}, {cloned_funcs} funcs <= {ceil['cloned_functions']}).{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
