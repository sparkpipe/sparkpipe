#!/usr/bin/env python3
"""Enforce C-token code quality limits with a strictly decreasing ratchet.

Calibration (1 idiomatic line of C = 9 C lexical tokens):
  - Per-function cap: <= 450 C tokens (50 idiomatic lines) and <= 60 physical lines
  - Per-file cap:     <= 9000 C tokens (1000 idiomatic lines) and <= 1000 physical lines
  - Anti-packing cap: <= 120 chars/line and <= 1 statement (';' outside for-headers) per line

Legacy files exceeding these limits are recorded in tests/ctoken_ratchet.json.
No new file may violate any limit, and no ratcheted file may regress on any metric.
Run with --ratchet-down after refactoring to tighten ceilings (strictly monotone downward).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

TOKENS_PER_LINE = 9
MAX_FILE_LINES = 1000
MAX_FILE_TOKENS = MAX_FILE_LINES * TOKENS_PER_LINE  # 9000
MAX_FUNC_LINES = 60
MAX_FUNC_TOKENS = 50 * TOKENS_PER_LINE  # 450
MAX_LINE_CHARS = 120
MAX_STMTS_PER_LINE = 1

EXTENSIONS = (".c", ".h", ".skl2")
SKIP_DIR_NAMES = {
    ".git",
    ".worktrees",
    ".agents",
    ".claude",
    ".venv",
    ".ruff_cache",
    "build",
    "tests",
    "fuzz",
    "vendor",
    "third_party",
    "agent-clones",
    "node_modules",
    "__pycache__",
}
SKIP_PREFIXES = (
    "tests/",
    "vendor/",
    "third_party/",
    "build/",
    "out.",
    "fixtures/",
    "examples/",
    "runtime/device/nvrm/vendor/",
)

RATCHET_KEYS = (
    "tokens",
    "lines",
    "max_func_tokens",
    "max_func_lines",
    "long_lines",
    "max_line_chars",
    "packed_lines",
)

NON_FUNC_KEYWORDS = {
    "if",
    "else",
    "for",
    "while",
    "switch",
    "do",
    "return",
    "sizeof",
    "typeof",
    "struct",
    "union",
    "enum",
    "typedef",
    "extern",
    "case",
    "default",
    "__attribute__",
    "alignas",
    "static_assert",
    "_Static_assert",
}

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"|0[xX][0-9a-fA-F]+[uUlL]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?[fFuUlL]*"
    r"|<<=|>>=|<=|>=|==|!=|&&|\|\||->|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>"
    r"|[+\-*/%&|^~!=<>?:;,.()\[\]{}]"
)

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def strip_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literal bodies with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch == '"' or ch == "'":
            quote = ch
            out.append("0")  # count literal as 1 token placeholder
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    out.append(" ")
                    i += 2
                    continue
                if c == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def count_packed_lines(cleaned_lines: list[str]) -> int:
    """Count lines having > MAX_STMTS_PER_LINE semicolons outside for(...) headers."""
    packed = 0
    for line in cleaned_lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        semis = 0
        i = 0
        n = len(line)
        for_paren_depth = 0
        in_for_header = False
        while i < n:
            if not in_for_header and line[i : i + 3] == "for":
                prev_ok = i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")
                j = i + 3
                while j < n and line[j].isspace():
                    j += 1
                if prev_ok and j < n and line[j] == "(":
                    in_for_header = True
                    for_paren_depth = 1
                    i = j + 1
                    continue
            ch = line[i]
            if in_for_header:
                if ch == "(":
                    for_paren_depth += 1
                elif ch == ")":
                    for_paren_depth -= 1
                    if for_paren_depth == 0:
                        in_for_header = False
            elif ch == ";":
                semis += 1
            i += 1
        if semis > MAX_STMTS_PER_LINE:
            packed += 1
    return packed


def extract_functions(cleaned: str) -> list[tuple[str, int, int]]:
    """Extract top-level C/SKL2 functions as (name, token_count, physical_lines)."""
    funcs: list[tuple[str, int, int]] = []
    # Ignore preprocessor lines by blanking them out for brace/function matching
    no_pp_lines = []
    in_pp_cont = False
    for line in cleaned.splitlines(keepends=True):
        s = line.lstrip()
        if in_pp_cont or s.startswith("#"):
            in_pp_cont = line.rstrip("\r\n").endswith("\\")
            no_pp_lines.append("\n" if line.endswith("\n") else "")
        else:
            no_pp_lines.append(line)
    no_pp = "".join(no_pp_lines)

    # Tokenize with offsets and line numbers (built on no_pp to match token offsets)
    line_starts = [0]
    for idx, ch in enumerate(no_pp):
        if ch == "\n":
            line_starts.append(idx + 1)

    def offset_to_line(pos: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    tokens = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(no_pp)]
    n = len(tokens)
    depth = 0
    i = 0
    while i < n:
        tok, start, _ = tokens[i]
        if tok == "{":
            if depth == 0 and i >= 2 and tokens[i - 1][0] == ")":
                # Walk backward to find matching '('
                pdepth = 1
                j = i - 2
                while j >= 0 and pdepth > 0:
                    if tokens[j][0] == ")":
                        pdepth += 1
                    elif tokens[j][0] == "(":
                        pdepth -= 1
                    j -= 1
                name_idx = j
                if name_idx >= 0 and IDENT_RE.fullmatch(tokens[name_idx][0]):
                    fname = tokens[name_idx][0]
                    # Check not preceded by '=' or typedef/struct/enum/union
                    prev_tok = tokens[name_idx - 1][0] if name_idx > 0 else ""
                    if fname not in NON_FUNC_KEYWORDS and prev_tok not in ("=", "struct", "union", "enum"):
                        # Scan to matching '}'
                        f_depth = 1
                        k = i + 1
                        while k < n and f_depth > 0:
                            if tokens[k][0] == "{":
                                f_depth += 1
                            elif tokens[k][0] == "}":
                                f_depth -= 1
                            k += 1
                        end_tok_idx = k - 1
                        body_tokens = end_tok_idx - i + 1
                        start_line = offset_to_line(tokens[name_idx][1])
                        end_line = offset_to_line(tokens[end_tok_idx][1])
                        funcs.append((fname, body_tokens, max(1, end_line - start_line + 1)))
                        i = k
                        continue
            depth += 1
        elif tok == "}":
            depth = max(0, depth - 1)
        i += 1
    return funcs


def analyze_file(path: Path) -> dict[str, int | str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw_lines = raw.splitlines()
    n_lines = len(raw_lines)
    max_line_chars = max((len(l) for l in raw_lines), default=0)
    long_lines = sum(1 for l in raw_lines if len(l) > MAX_LINE_CHARS)

    cleaned = strip_comments_and_strings(raw)
    cleaned_lines = cleaned.splitlines()
    total_tokens = len(TOKEN_RE.findall(cleaned))
    packed_lines = count_packed_lines(cleaned_lines)

    funcs = extract_functions(cleaned)
    max_func_tokens = 0
    max_func_lines = 0
    max_func_name = ""
    for fname, ftoks, flines in funcs:
        if ftoks > max_func_tokens or (ftoks == max_func_tokens and flines > max_func_lines):
            max_func_tokens = ftoks
            max_func_lines = flines
            max_func_name = fname

    return {
        "tokens": total_tokens,
        "lines": n_lines,
        "max_func_tokens": max_func_tokens,
        "max_func_lines": max_func_lines,
        "max_func_name": max_func_name,
        "long_lines": long_lines,
        "max_line_chars": max_line_chars,
        "packed_lines": packed_lines,
    }


def file_violations(m: dict[str, int | str]) -> list[str]:
    v: list[str] = []
    if int(m["tokens"]) > MAX_FILE_TOKENS:
        v.append(f"tokens={m['tokens']} > {MAX_FILE_TOKENS}")
    if int(m["lines"]) > MAX_FILE_LINES:
        v.append(f"lines={m['lines']} > {MAX_FILE_LINES}")
    if int(m["max_func_tokens"]) > MAX_FUNC_TOKENS:
        v.append(f"max_func_tokens={m['max_func_tokens']} ({m['max_func_name']}) > {MAX_FUNC_TOKENS}")
    if int(m["max_func_lines"]) > MAX_FUNC_LINES:
        v.append(f"max_func_lines={m['max_func_lines']} ({m['max_func_name']}) > {MAX_FUNC_LINES}")
    if int(m["long_lines"]) > 0:
        v.append(f"long_lines={m['long_lines']} (maxCh={m['max_line_chars']} > {MAX_LINE_CHARS})")
    if int(m["packed_lines"]) > 0:
        v.append(f"packed_lines={m['packed_lines']} (> {MAX_STMTS_PER_LINE} stmt/line)")
    return v


def iter_source_files(repo_root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        rel_dir = Path(dirpath).relative_to(repo_root)
        rel_str = "" if str(rel_dir) == "." else str(rel_dir).replace("\\", "/") + "/"
        if any(rel_str.startswith(p) for p in SKIP_PREFIXES):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIR_NAMES and not d.startswith("out.")
        )
        for fn in sorted(filenames):
            if fn.endswith(EXTENSIONS):
                rel_file = rel_str + fn
                if any(rel_file.startswith(p) for p in SKIP_PREFIXES):
                    continue
                found.append(Path(dirpath) / fn)
    return found


def make_ratchet_entry(m: dict[str, int | str]) -> dict[str, int]:
    return {k: int(m[k]) for k in RATCHET_KEYS}


def write_ratchet(ratchet_path: Path, entries: dict[str, dict[str, int]]) -> None:
    payload = {
        "limits": {
            "tokens_per_line": TOKENS_PER_LINE,
            "max_file_tokens": MAX_FILE_TOKENS,
            "max_file_lines": MAX_FILE_LINES,
            "max_func_tokens": MAX_FUNC_TOKENS,
            "max_func_lines": MAX_FUNC_LINES,
            "max_line_chars": MAX_LINE_CHARS,
            "max_stmts_per_line": MAX_STMTS_PER_LINE,
        },
        "files": {k: entries[k] for k in sorted(entries)},
    }
    ratchet_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_self_test() -> int:
    sample_clean = (
        "static int add_one(int x) {\n"
        "    int y = 0;\n"
        "    for (int i = 0; i < x; ++i) {\n"
        "        y += 1;\n"
        "    }\n"
        "    return y;\n"
        "}\n"
    )
    cleaned = strip_comments_and_strings(sample_clean)
    assert count_packed_lines(cleaned.splitlines()) == 0, "for(;;) must not count as packed"
    funcs = extract_functions(cleaned)
    assert len(funcs) == 1 and funcs[0][0] == "add_one", f"unexpected funcs: {funcs}"

    sample_packed = "int f(int a) { int x = a; x += 1; return x; }\n"
    cleaned_p = strip_comments_and_strings(sample_packed)
    assert count_packed_lines(cleaned_p.splitlines()) == 1, "packed statements must be caught"

    sample_str = 'const char *s = "a; b; c; /* not comment */";\n'
    cleaned_s = strip_comments_and_strings(sample_str)
    assert count_packed_lines(cleaned_s.splitlines()) == 0, "semicolons in strings must be ignored"
    print("test_ctoken_limits self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C-token code quality gate with strictly decreasing ratchet.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--ratchet", type=Path, default=None)
    parser.add_argument("--generate-baseline", action="store_true", help="Create initial ratchet baseline JSON.")
    parser.add_argument("--ratchet-down", action="store_true", help="Lower ratchet ceilings for improved files.")
    parser.add_argument("--summary", action="store_true", help="Print top offenders and debt summary.")
    parser.add_argument("--self-test", action="store_true", help="Run internal unit tests.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root.resolve()
    ratchet_path = args.ratchet or (repo_root / "tests" / "ctoken_ratchet.json")

    files = iter_source_files(repo_root)
    metrics: dict[str, dict[str, int | str]] = {}
    for p in files:
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        metrics[rel] = analyze_file(p)

    if args.generate_baseline:
        entries = {rel: make_ratchet_entry(m) for rel, m in metrics.items() if file_violations(m)}
        write_ratchet(ratchet_path, entries)
        print(f"Wrote {len(entries)} ratcheted legacy files (out of {len(metrics)} scanned) to {ratchet_path}")
        return 0

    if not ratchet_path.exists():
        print(
            f"FAIL: missing ratchet file {ratchet_path}. "
            "Run with --generate-baseline once on a clean baseline.",
            file=sys.stderr,
        )
        return 1

    ratchet_data = json.loads(ratchet_path.read_text(encoding="utf-8"))
    ratchet_files: dict[str, dict[str, int]] = ratchet_data.get("files", {})

    if args.ratchet_down:
        updated: dict[str, dict[str, int]] = {}
        tightened = 0
        removed = 0
        for rel, ceil in ratchet_files.items():
            if rel not in metrics:
                removed += 1
                continue
            m = metrics[rel]
            if not file_violations(m):
                removed += 1
                continue
            new_ceil = {}
            changed = False
            for k in RATCHET_KEYS:
                cur = int(m[k])
                old = int(ceil[k])
                nv = min(old, cur)
                if nv < old:
                    changed = True
                new_ceil[k] = nv
            if changed:
                tightened += 1
            updated[rel] = new_ceil
        write_ratchet(ratchet_path, updated)
        print(f"Ratchet tightened: {tightened} files lowered, {removed} files removed; {len(updated)} remaining.")
        return 0

    failures: list[str] = []
    can_tighten = 0
    for rel, m in sorted(metrics.items()):
        viols = file_violations(m)
        if not viols:
            if rel in ratchet_files:
                can_tighten += 1
            continue
        if rel not in ratchet_files:
            failures.append(f"NEW VIOLATION {rel}: " + "; ".join(viols))
            continue
        hard_limits = {
            "tokens": MAX_FILE_TOKENS,
            "lines": MAX_FILE_LINES,
            "max_func_tokens": MAX_FUNC_TOKENS,
            "max_func_lines": MAX_FUNC_LINES,
            "long_lines": 0,
            "max_line_chars": MAX_LINE_CHARS,
            "packed_lines": 0,
        }
        ceil = ratchet_files[rel]
        file_reg = []
        file_imp = False
        for k in RATCHET_KEYS:
            cur = int(m[k])
            lim = max(hard_limits[k], int(ceil[k]))
            if cur > lim:
                extra = f" ({m['max_func_name']})" if k in ("max_func_tokens", "max_func_lines") else ""
                file_reg.append(f"{k}={cur}{extra} > ratchet {lim}")
            elif cur < int(ceil[k]) and int(ceil[k]) > hard_limits[k]:
                file_imp = True
        if file_reg:
            failures.append(f"REGRESSION {rel}: " + "; ".join(file_reg))
        elif file_imp:
            can_tighten += 1

    if args.summary or failures:
        offenders = sorted(
            ((int(m["tokens"]), rel, m) for rel, m in metrics.items() if file_violations(m)),
            reverse=True,
        )
        print(
            f"C-Token Gate Summary: {len(metrics)} files scanned, "
            f"{len(offenders)} files in ratchet debt "
            f"(limits: <={MAX_FILE_TOKENS}T/{MAX_FILE_LINES}L file, "
            f"<={MAX_FUNC_TOKENS}T/{MAX_FUNC_LINES}L fn, <={MAX_LINE_CHARS}ch/line, <=1 stmt/line)"
        )
        for toks, rel, m in offenders[:12]:
            print(
                f"  {toks:7d}T {int(m['lines']):5d}L "
                f"maxFn={int(m['max_func_tokens']):5d}T "
                f">120ch={int(m['long_lines']):4d} "
                f"packed={int(m['packed_lines']):4d}  {rel}"
            )

    if failures:
        print(f"\nFAIL: {len(failures)} C-token gate violation(s):", file=sys.stderr)
        for f in failures[:40]:
            print(f"  {f}", file=sys.stderr)
        if len(failures) > 40:
            print(f"  ... and {len(failures) - 40} more", file=sys.stderr)
        return 1

    msg = f"PASS: C-token gate ({len(metrics)} files checked, {len(ratchet_files)} ratcheted legacy files, 0 regressions)."
    if can_tighten:
        msg += f" Note: {can_tighten} file(s) improved — run `python3 tests/test_ctoken_limits.py --ratchet-down`."
    print(msg)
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
    return _axiom001_enforce_zero_grandfathering(Path(__file__).resolve().parent.parent, 'tests/ctoken_ratchet.json')

if __name__ == "__main__":
    if _run_axiom001_tail() != 0:
        raise SystemExit(1)
    raise SystemExit(main())
