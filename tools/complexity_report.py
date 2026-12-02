#!/usr/bin/env python3
"""Cyclomatic-complexity scan over the production trees."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("modules", "runtime", "node", "cache", "ring", "include/sparkpipe/family")
EXTENSIONS = {".c", ".h"}
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NON_FUNCTION_NAMES = {
    "if", "for", "while", "switch", "return", "sizeof", "typedef",
    "struct", "enum", "union", "using", "namespace", "operator", "defined",
}
DECISION_RE = re.compile(r"\b(?:if|case|for|while|catch)\b|&&|\|\||\?")
HOTSPOT_THRESHOLD = 25
BASELINE_MEAN = 7.33


def strip_code(text: str) -> list[str]:
    out: list[str] = []
    in_block = False
    for raw in text.splitlines():
        line, i = [], 0
        while i < len(raw):
            if in_block:
                end = raw.find("*/", i)
                in_block, i = (False, end + 2) if end >= 0 else (True, len(raw))
            elif raw[i:i + 2] == "/*":
                in_block, i = True, i + 2
            elif raw[i:i + 2] == "//":
                break
            elif raw[i] in "\"'":
                q, j = raw[i], i + 1
                while j < len(raw) and raw[j] != q:
                    j += 2 if raw[j] == "\\" else 1
                line.append(f"{q}S{q}")
                i = j + 1
            else:
                line.append(raw[i])
                i += 1
        out.append("".join(line))
    return out


def signature_name(line: str) -> str | None:
    family = re.search(r"\b(SPARK_FAMILY(?:_CAT)?\([^()]*\))\s*\(", line)
    if family:
        return family.group(1)
    words = WORD_RE.findall(line.split("(")[0])
    return words[-1] if words else None


def extract_functions(path: Path, lines: list[str] | None = None) -> list[tuple[str, int, int]]:
    if lines is None:
        lines = strip_code(path.read_text(encoding="utf-8", errors="surrogateescape"))
    functions, depth, pending, paren, in_sig, start_line = [], 0, [], 0, False, -1
    for index, line in enumerate(lines):
        stripped = line.strip()
        if depth == 0 and not in_sig:
            if stripped.startswith(("#", 'extern "C"')) or "(" not in stripped or stripped.startswith(("}", "{", ")")):
                continue
            words = WORD_RE.findall(stripped.split("(")[0])
            if not words or words[-1] in NON_FUNCTION_NAMES:
                continue
            in_sig, pending = True, [line]
            paren = stripped.count("(") - stripped.count(")")
            if paren <= 0:
                if "{" in stripped:
                    start_line, depth = index, stripped.count("{") - stripped.count("}")
                elif ";" in stripped:
                    in_sig = False
        elif depth > 0:
            pending.append(line)
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                name = signature_name(pending[0]) if pending else None
                if name and name not in NON_FUNCTION_NAMES:
                    functions.append((name, start_line, index))
                pending, in_sig, depth = [], False, 0
        else:
            pending.append(line)
            paren += stripped.count("(") - stripped.count(")")
            if paren > 0:
                continue
            if "{" in stripped:
                start_line, depth = index, stripped.count("{") - stripped.count("}")
                if depth <= 0:
                    name = signature_name(pending[0]) if pending else None
                    if name and name not in NON_FUNCTION_NAMES:
                        functions.append((name, start_line, index))
                    pending, in_sig = [], False
            elif ";" in stripped or "}" in stripped:
                pending, in_sig = [], False
    return functions


def is_validation(path_relative: str) -> bool:
    return "validation" in Path(path_relative).parts


def function_ccn(path: Path) -> list[dict]:
    rows = []
    stripped = strip_code(path.read_text(encoding="utf-8", errors="surrogateescape"))
    relative = str(path.relative_to(ROOT))
    scope = "validation" if is_validation(relative) else "production"
    for name, start, end in extract_functions(path, stripped):
        decisions = len(DECISION_RE.findall("\n".join(stripped[start:end + 1])))
        rows.append({
            "file": relative, "scope": scope, "function": name,
            "start": start + 1, "end": end + 1, "lines": end - start + 1, "ccn": decisions + 1,
        })
    return rows


def scan() -> list[dict]:
    rows: list[dict] = []
    for root in SCAN_ROOTS:
        base = ROOT / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix in EXTENSIONS and path.is_file():
                rows.extend(function_ccn(path))
    rows.sort(key=lambda row: -row["ccn"])
    return rows


def scope_rows(rows: list[dict], scope: str) -> list[dict]:
    return [row for row in rows if row["scope"] == scope]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=HOTSPOT_THRESHOLD)
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    rows = scan()
    production = scope_rows(rows, "production")
    validation = scope_rows(rows, "validation")

    production_mean = sum(row["ccn"] for row in production) / max(len(production), 1)
    production_max = max((row["ccn"] for row in production), default=0)
    validation_mean = sum(row["ccn"] for row in validation) / max(len(validation), 1)
    validation_max = max((row["ccn"] for row in validation), default=0)

    hotspots = [row for row in production if row["ccn"] > arguments.threshold]
    validation_hotspots = [row for row in validation if row["ccn"] > arguments.threshold]

    print("# Cyclomatic scan (tools/complexity_report.py)")
    print()
    print("## Production scope (the merge-gate metric)")
    print()
    print(f"- functions: {len(production)}; mean CCN {production_mean:.2f} "
          f"(external-audit baseline {BASELINE_MEAN:.2f}); max CCN {production_max} "
          f"(committed ceiling: tests/test_complexity_ceiling.py)")
    print(f"- hotspots > {arguments.threshold}: {len(hotspots)}")
    print()
    print("| CCN | lines | function |")
    print("|-----|-------|----------|")
    for row in hotspots:
        print(f"| {row['ccn']} | {row['lines']} | `{row['file']}:{row['function']}:{row['start']}` |")
    if validation:
        print()
        print("## Validation scope (own budget — never in the production metric)")
        print()
        print(f"- functions: {len(validation)}; mean CCN {validation_mean:.2f}; "
              f"max CCN {validation_max}")
        print(f"- hotspots > {arguments.threshold}: {len(validation_hotspots)} "
              "(reported for visibility only; the validation harnesses are "
              "control-vs-candidate units by doctrine and are not merged into "
              "production, so they are budgeted separately)")
        print()
        print("| CCN | lines | function |")
        print("|-----|-------|----------|")
        for row in validation_hotspots:
            print(f"| {row['ccn']} | {row['lines']} | `{row['file']}:{row['function']}:{row['start']}` |")
    if arguments.json:
        arguments.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
