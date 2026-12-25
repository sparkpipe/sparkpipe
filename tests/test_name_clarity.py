#!/usr/bin/env python3
"""Enforce function name clarity and disambiguation distance with a strictly decreasing ratchet.

Aligned with ct-c-style:
  - Short unambiguous local variables (vH, np, numtx, i, j, U, H, A) are allowed.
  - Function names must be concise and disambiguating:
      * max_func_name_chars <= 40  (bans 55-char Java-style names)
      * max_func_name_words <= 5   (minimum disambiguating words)
      * sibling_collisions  == 0   (bans sibling functions in the same file differing
                                    only by a trailing digit or single letter: foo1/foo2, scan_a/scan_b)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct  # noqa: E402

MAX_FUNC_NAME_CHARS = 40
MAX_FUNC_NAME_WORDS = 5
MAX_SIBLING_COLLISIONS = 0

RATCHET_KEYS = (
    "long_func_names",
    "max_func_name_chars",
    "wordy_func_names",
    "max_func_name_words",
    "sibling_collisions",
)

WORD_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")
TRAILING_NUM_RE = re.compile(r"^(.*?)[_]?([0-9]+|[a-z])$")


def split_ident_words(name: str) -> list[str]:
    words: list[str] = []
    for part in name.split("_"):
        if not part:
            continue
        words.extend(WORD_SPLIT_RE.findall(part))
    return words


def count_sibling_collisions(func_names: list[str]) -> tuple[int, list[str]]:
    unique = sorted(set(func_names))
    groups: dict[str, list[str]] = {}
    for name in unique:
        m = TRAILING_NUM_RE.match(name)
        if not m:
            continue
        stem = m.group(1)
        if len(stem) >= 4:
            groups.setdefault(stem, []).append(name)
    collisions = 0
    examples: list[str] = []
    for stem, members in sorted(groups.items()):
        if len(members) >= 2:
            # Count pairs that differ only in a 1-char suffix or digit (e.g. foo_1/foo_2, scan_a/scan_b)
            collisions += len(members) - 1
            examples.append("/".join(members[:3]))
    return collisions, examples


def analyze_file(path: Path) -> dict[str, int | str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = ct.strip_comments_and_strings(raw)
    funcs = ct.extract_functions(cleaned)
    names = [f[0] for f in funcs]

    long_names = 0
    max_chars = 0
    wordy_names = 0
    max_words = 0
    worst_name = ""

    for nm in names:
        clen = len(nm)
        wlen = len(split_ident_words(nm))
        if clen > max_chars:
            max_chars = clen
            worst_name = nm
        if clen > MAX_FUNC_NAME_CHARS:
            long_names += 1
        if wlen > max_words:
            max_words = wlen
        if wlen > MAX_FUNC_NAME_WORDS:
            wordy_names += 1

    collisions, ex = count_sibling_collisions(names)
    return {
        "long_func_names": long_names,
        "max_func_name_chars": max_chars,
        "wordy_func_names": wordy_names,
        "max_func_name_words": max_words,
        "sibling_collisions": collisions,
        "sample": worst_name if long_names or wordy_names else (ex[0] if ex else ""),
    }


def file_violations(m: dict[str, int | str]) -> list[str]:
    v = []
    if int(m["long_func_names"]) > 0:
        v.append(f"long_func_names={m['long_func_names']} (max={m['max_func_name_chars']} > {MAX_FUNC_NAME_CHARS})")
    if int(m["wordy_func_names"]) > 0:
        v.append(f"wordy_func_names={m['wordy_func_names']} (max={m['max_func_name_words']} > {MAX_FUNC_NAME_WORDS})")
    if int(m["sibling_collisions"]) > MAX_SIBLING_COLLISIONS:
        v.append(f"sibling_collisions={m['sibling_collisions']} ({m['sample']})")
    return v


def write_ratchet(path: Path, entries: dict[str, dict[str, int]]) -> None:
    payload = {
        "limits": {
            "max_func_name_chars": MAX_FUNC_NAME_CHARS,
            "max_func_name_words": MAX_FUNC_NAME_WORDS,
            "max_sibling_collisions": MAX_SIBLING_COLLISIONS,
        },
        "files": {k: entries[k] for k in sorted(entries)},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_self_test() -> int:
    assert len(split_ident_words("verify_van")) == 2
    assert len(split_ident_words("kv_page_evict_cold")) == 4
    c, _ = count_sibling_collisions(["scan_pass_1", "scan_pass_2", "verify_van"])
    assert c == 1, f"expected 1 collision, got {c}"
    c2, _ = count_sibling_collisions(["parse_header", "parse_footer"])
    assert c2 == 0, f"expected 0 collisions, got {c2}"
    print("test_name_clarity self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Function name clarity & disambiguation gate.")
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
    ratchet_path = args.ratchet or (repo_root / "tests" / "name_clarity_ratchet.json")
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
        print(f"Name clarity ratchet tightened: {tightened} lowered, {removed} removed, {len(updated)} remaining.")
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
        hard_limits = {
            "long_func_names": 0,
            "max_func_name_chars": MAX_FUNC_NAME_CHARS,
            "wordy_func_names": 0,
            "max_func_name_words": MAX_FUNC_NAME_WORDS,
            "sibling_collisions": MAX_SIBLING_COLLISIONS,
        }
        ceil = rfiles[rel]
        reg = [f"{k}={m[k]} > {max(hard_limits[k], int(ceil[k]))}" for k in RATCHET_KEYS if int(m[k]) > max(hard_limits[k], int(ceil[k]))]
        if reg:
            failures.append(f"REGRESSION {rel}: " + "; ".join(reg))
        elif any(int(m[k]) < int(ceil[k]) and int(ceil[k]) > hard_limits[k] for k in RATCHET_KEYS):
            can_tighten += 1

    if args.summary or failures:
        offenders = sorted(
            ((int(m["long_func_names"]) + int(m["wordy_func_names"]) + int(m["sibling_collisions"]), rel, m)
             for rel, m in metrics.items() if file_violations(m)),
            reverse=True,
        )
        print(f"Name Clarity Summary: {len(metrics)} files scanned, {len(offenders)} in ratchet debt")
        for score, rel, m in offenders[:10]:
            print(
                f"  long={int(m['long_func_names']):3d} (max={int(m['max_func_name_chars']):2d}ch) "
                f"wordy={int(m['wordy_func_names']):3d} sibCol={int(m['sibling_collisions']):2d}  {rel} ({m['sample']})"
            )

    if failures:
        print(f"\nFAIL: {len(failures)} name clarity violation(s):", file=sys.stderr)
        for f in failures[:30]:
            print(f"  {f}", file=sys.stderr)
        return 1

    note = f" ({can_tighten} improved; run --ratchet-down)" if can_tighten else ""
    print(f"PASS: name clarity gate ({len(metrics)} files checked, {len(rfiles)} ratcheted, 0 regressions).{note}")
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
    return _axiom001_enforce_zero_grandfathering(Path(__file__).resolve().parent.parent, 'tests/name_clarity_ratchet.json')

if __name__ == "__main__":
    if _run_axiom001_tail() != 0:
        raise SystemExit(1)
    raise SystemExit(main())
