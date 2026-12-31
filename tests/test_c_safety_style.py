#!/usr/bin/env python3
"""Enforce fixed-width <stdint.h> integer types and zero hot-path heap allocation.

Ratcheted strictly downward across authored .c/.h files:
  1. bare_int_types == 0:
       Bans platform-dependent bare integer types (short, int, long, unsigned, signed)
       outside standard `int main(int argc, char **argv)` entry points.
       Use <stdint.h> fixed-width types (int32_t, uint32_t, uint64_t, uint8_t, etc.).
  2. hot_heap_allocs == 0:
       Bans malloc/calloc/realloc/free/strdup/aligned_alloc/posix_memalign in hot-path
       functions (functions not matching init/create/open/setup/destroy/close/teardown/main)
       unless explicitly exempted in tests/c_safety_exemptions.json with a justification.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct  # noqa: E402

RATCHET_KEYS = (
    "bare_int_types",
    "hot_heap_allocs",
)

BARE_INT_RE = re.compile(
    r"\b(?:unsigned|signed)\s+(?:long\s+long|long|short|int)\b"
    r"|\b(?:long\s+long|long|short|int|unsigned)\b"
)

MAIN_SIG_RE = re.compile(r"\bint\s+main\s*\([^)]*\)")
HEAP_CALL_RE = re.compile(
    r"\b(?:malloc|calloc|realloc|free|strdup|strndup|aligned_alloc|posix_memalign)\s*\("
)
INIT_FN_RE = re.compile(
    r"(?i:(?:^|_)(?:main|init|initialize|create|open|setup|startup|alloc|allocate|arena|pool|destroy|close|teardown|shutdown|free|release|fini)(?:$|_))"
    r"|(?:^|(?<=[a-z0-9]))(?:Init|Initialize|Create|Open|Setup|Startup|Alloc|Allocate|Arena|Pool|Destroy|Close|Teardown|Shutdown|Free|Release|Fini)(?:$|(?=[A-Z0-9_]))"
)


def iter_c_h_files(repo_root: Path) -> list[Path]:
    return [p for p in ct.iter_source_files(repo_root) if p.suffix in {".c", ".h"}]


def count_bare_int_types(cleaned: str) -> int:
    lines = [ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(lines)
    body = MAIN_SIG_RE.sub("MAIN_ENTRY()", body)
    return len(BARE_INT_RE.findall(body))


def extract_function_bodies(cleaned: str) -> list[tuple[str, str]]:
    lines = []
    in_cont = False
    for line in cleaned.splitlines(keepends=True):
        s = line.lstrip()
        if in_cont or s.startswith("#"):
            in_cont = line.rstrip("\r\n").endswith("\\")
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(line)
    text = "".join(lines)
    toks = [(m.group(0), m.start(), m.end()) for m in ct.TOKEN_RE.finditer(text)]
    out: list[tuple[str, str]] = []
    i = 0
    n = len(toks)
    depth = 0
    while i < n:
        t = toks[i][0]
        if t == "{":
            depth += 1
            i += 1
            continue
        if t == "}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (t[0:1].isalpha() or t.startswith("_")):
            if i + 1 < n and toks[i + 1][0] == "(":
                p = i + 1
                pd = 0
                while p < n:
                    if toks[p][0] == "(":
                        pd += 1
                    elif toks[p][0] == ")":
                        pd -= 1
                        if pd == 0:
                            break
                    p += 1
                if p + 1 < n and toks[p + 1][0] == "{" and t not in ct.NON_FUNC_KEYWORDS:
                    bstart = p + 1
                    bd = 0
                    q = bstart
                    while q < n:
                        if toks[q][0] == "{":
                            bd += 1
                        elif toks[q][0] == "}":
                            bd -= 1
                            if bd == 0:
                                break
                        q += 1
                    if q < n:
                        out.append((t, text[toks[bstart][1]:toks[q][2]]))
                        i = q + 1
                        continue
        i += 1
    return out


def load_exemptions(repo_root: Path) -> dict[str, set[str]]:
    ex_path = repo_root / "tests" / "c_safety_exemptions.json"
    if not ex_path.exists():
        return {}
    data = json.loads(ex_path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for rel, info in data.get("exemptions", {}).items():
        if isinstance(info, dict) and info.get("reason"):
            fns = info.get("functions", ["*"])
            out[rel] = set(fns) if isinstance(fns, list) else {"*"}
    return out


def analyze_file(path: Path, rel: str, exemptions: dict[str, set[str]]) -> dict[str, int | str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = ct.strip_comments_and_strings(raw)
    bare_ints = count_bare_int_types(cleaned)

    exempt_fns = exemptions.get(rel, set())
    hot_allocs = 0
    worst_fn = ""
    if "*" not in exempt_fns:
        for fn_name, body in extract_function_bodies(cleaned):
            if fn_name in exempt_fns or INIT_FN_RE.search(fn_name):
                continue
            hits = len(HEAP_CALL_RE.findall(body))
            if hits > 0:
                hot_allocs += hits
                if not worst_fn:
                    worst_fn = fn_name

    return {
        "bare_int_types": bare_ints,
        "hot_heap_allocs": hot_allocs,
        "sample": worst_fn,
    }


def file_violations(m: dict[str, int | str]) -> list[str]:
    v = []
    if int(m["bare_int_types"]) > 0:
        v.append(f"bare_int_types={m['bare_int_types']}")
    if int(m["hot_heap_allocs"]) > 0:
        v.append(f"hot_heap_allocs={m['hot_heap_allocs']} ({m['sample']})")
    return v


def write_ratchet(path: Path, entries: dict[str, dict[str, int]]) -> None:
    payload = {
        "limits": {
            "bare_int_types": 0,
            "hot_heap_allocs": 0,
        },
        "files": {k: entries[k] for k in sorted(entries)},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_self_test() -> int:
    clean_c = """
#include <stdint.h>
int32_t add_u32(uint32_t a, uint32_t b)
{
    uint32_t s = a + b;
    return((int32_t)s);
}
int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    return(0);
}
"""
    assert count_bare_int_types(ct.strip_comments_and_strings(clean_c)) == 0
    bad_c = """
int foo(unsigned long x)
{
    short y = 1;
    void *p = malloc(64);
    free(p);
    return y;
}
"""
    cleaned_bad = ct.strip_comments_and_strings(bad_c)
    assert count_bare_int_types(cleaned_bad) == 3, f"got {count_bare_int_types(cleaned_bad)}"
    fns = extract_function_bodies(cleaned_bad)
    assert len(fns) == 1 and len(HEAP_CALL_RE.findall(fns[0][1])) == 2
    assert INIT_FN_RE.search("ring_arena_init") is not None
    assert INIT_FN_RE.search("decode_step") is None
    print("test_c_safety_style self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stdint & zero hot-path heap allocation gate.")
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
    ratchet_path = args.ratchet or (repo_root / "tests" / "c_safety_ratchet.json")
    exemptions = load_exemptions(repo_root)

    metrics: dict[str, dict[str, int | str]] = {}
    for p in iter_c_h_files(repo_root):
        rel = str(p.relative_to(repo_root)).replace("\\", "/")
        metrics[rel] = analyze_file(p, rel, exemptions)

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
        print(f"C-safety ratchet tightened: {tightened} lowered, {removed} removed, {len(updated)} remaining.")
        return 0

    failures, can_tighten = [], 0
    for rel, m in sorted(metrics.items()):
        viols = file_violations(m)
        if not viols:
            if rel in rfiles:
                can_tighten += 1
            continue
        if rel not in rfiles:
            failures.append(f"NEW VIOLATION {rel}: " + "; ".join(viols))
            continue
        ceil = rfiles[rel]
        reg = [f"{k}={m[k]} > {ceil[k]}" for k in RATCHET_KEYS if int(m[k]) > int(ceil[k])]
        if reg:
            failures.append(f"REGRESSION {rel}: " + "; ".join(reg))
        elif any(int(m[k]) < int(ceil[k]) for k in RATCHET_KEYS):
            can_tighten += 1

    if args.summary or failures:
        offenders = sorted(
            ((int(m["hot_heap_allocs"]) * 20 + int(m["bare_int_types"]), rel, m)
             for rel, m in metrics.items() if file_violations(m)),
            reverse=True,
        )
        total_bare = sum(int(m["bare_int_types"]) for m in metrics.values())
        total_hot = sum(int(m["hot_heap_allocs"]) for m in metrics.values())
        print(
            f"C-Safety Gate Summary: {len(metrics)} .c/.h files scanned, {len(offenders)} in ratchet debt "
            f"(bare_int_types={total_bare}, hot_heap_allocs={total_hot})"
        )
        for _score, rel, m in offenders[:10]:
            print(
                f"  bareInt={int(m['bare_int_types']):4d} hotHeap={int(m['hot_heap_allocs']):3d}  "
                f"{rel} ({m['sample']})"
            )

    if failures:
        print(f"\nFAIL: {len(failures)} C-safety violation(s):", file=sys.stderr)
        for f in failures[:30]:
            print(f"  {f}", file=sys.stderr)
        return 1

    note = f" ({can_tighten} improved; run --ratchet-down)" if can_tighten else ""
    print(f"PASS: C-safety gate ({len(metrics)} files checked, {len(rfiles)} ratcheted, 0 regressions).{note}")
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
    return _axiom001_enforce_zero_grandfathering(Path(__file__).resolve().parent.parent, 'tests/c_safety_ratchet.json')

if __name__ == "__main__":
    if _run_axiom001_tail() != 0:
        raise SystemExit(1)
    raise SystemExit(main())
