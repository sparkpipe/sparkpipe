#!/usr/bin/env python3
"""Enforce sane project layering: zero #include cycles (strict DAG) and anti-fragmentation stub guard."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ctoken_limits as ct  # noqa: E402

MIN_C_FILE_LINES = 25
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def find_include_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    color: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in graph.get(u, ()):
            c = color.get(v, 0)
            if c == 1:
                idx = stack.index(v)
                cycles.append(stack[idx:] + [v])
            elif c == 0 and v in graph:
                dfs(v)
        stack.pop()
        color[u] = 2

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            dfs(node)
    return cycles


def build_layering_metrics(repo_root: Path) -> tuple[list[list[str]], list[str], int]:
    files = ct.iter_source_files(repo_root)
    rel_map: dict[str, Path] = {str(p.relative_to(repo_root)).replace("\\", "/"): p for p in files}
    by_basename: dict[str, list[str]] = defaultdict(list)
    for rel in rel_map:
        by_basename[Path(rel).name].append(rel)

    graph: dict[str, list[str]] = {}
    tiny_c_files: list[str] = []
    for rel, p in sorted(rel_map.items()):
        txt = p.read_text(encoding="utf-8", errors="replace")
        if rel.endswith(".c") and len(txt.splitlines()) < MIN_C_FILE_LINES:
            tiny_c_files.append(rel)
        deps: list[str] = []
        parent = str(Path(rel).parent).replace("\\", "/")
        for inc in INCLUDE_RE.findall(txt):
            cand = f"{parent}/{inc}" if parent != "." else inc
            cand = str(Path(cand)).replace("\\", "/")
            if cand in rel_map:
                deps.append(cand)
            elif inc in rel_map:
                deps.append(inc)
            else:
                matches = by_basename.get(Path(inc).name, [])
                if len(matches) == 1:
                    deps.append(matches[0])
        graph[rel] = sorted(set(deps))

    cycles = find_include_cycles(graph)
    return cycles, sorted(tiny_c_files), len(rel_map)


def run_self_test() -> int:
    g_ok = {"a.h": ["b.h"], "b.h": ["c.h"], "c.h": []}
    assert find_include_cycles(g_ok) == []
    g_bad = {"a.h": ["b.h"], "b.h": ["a.h"]}
    assert len(find_include_cycles(g_bad)) >= 1
    print("test_layering self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project layering DAG and stub-fragmentation gate.")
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
    ratchet_path = args.ratchet or (repo_root / "tests" / "layering_ratchet.json")
    cycles, tiny_c, total = build_layering_metrics(repo_root)

    def save(tiny_list: list[str]) -> None:
        payload = {
            "limits": {"include_cycles": 0, "min_c_file_lines": MIN_C_FILE_LINES},
            "tiny_c_files": sorted(tiny_list),
        }
        ratchet_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.generate_baseline:
        save(tiny_c)
        print(f"Wrote layering baseline (cycles={len(cycles)}, tiny_c={len(tiny_c)} / {total} files) to {ratchet_path}")
        return 0

    if not ratchet_path.exists():
        print(f"FAIL: missing {ratchet_path}", file=sys.stderr)
        return 1

    allowed_tiny = set(json.loads(ratchet_path.read_text(encoding="utf-8")).get("tiny_c_files", []))

    if args.ratchet_down:
        updated = sorted(allowed_tiny & set(tiny_c))
        save(updated)
        print(f"Layering ratchet tightened: {len(allowed_tiny) - len(updated)} tiny stubs removed, {len(updated)} remaining.")
        return 0

    failures: list[str] = []
    if cycles:
        for cyc in cycles[:10]:
            failures.append("INCLUDE CYCLE: " + " -> ".join(cyc))
    for f in tiny_c:
        if f not in allowed_tiny:
            failures.append(f"NEW TINY STUB C FILE (<{MIN_C_FILE_LINES}L): {f}")

    if args.summary or failures:
        print(f"Layering Gate Summary: {total} files, {len(cycles)} include cycles, {len(tiny_c)} tiny <.c stubs")
        for f in tiny_c[:10]:
            print(f"  tiny: {f}")

    if failures:
        print(f"\nFAIL: {len(failures)} layering violation(s):", file=sys.stderr)
        for f in failures[:20]:
            print(f"  {f}", file=sys.stderr)
        return 1

    improved = len(allowed_tiny - set(tiny_c))
    note = f" ({improved} stubs cleaned; run --ratchet-down)" if improved else ""
    print(f"PASS: layering gate ({total} files checked, 0 include cycles, {len(tiny_c)} ratcheted stubs).{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
