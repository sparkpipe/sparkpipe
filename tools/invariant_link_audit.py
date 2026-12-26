#!/usr/bin/env python3
"""Cross-repo Six-Pillar invariant linker, formal proof auditor & directory matrix generator.

Parses docs/UNIFIED_CODEBASE_INVARIANTS.md (aliasing E1..E50 <-> I01..I50 in
sparkpipe_invariants.md), links Rocq 9 (.v) and Lean 4 (.lean) theorems plus
executable proof_* and test_* harnesses via [code: fn_a, fn_b] anchors, enforces
B3 zero-sorry / zero-Admitted proof soundness, and emits docs/invariant_links.json
with a per-directory Six-Pillar completeness matrix (BH_V_EXT..BH_V_CODE).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVARIANTS = "docs/UNIFIED_CODEBASE_INVARIANTS.md"
LEGACY_SPARKPIPE_INV = "sparkpipe_invariants.md"
DEFAULT_LINKS = "docs/invariant_links.json"

BARE_FAMILIES = set("CETVMNKXBF")
MARKED_ONLY_DIRS = ("coq/UFC/",)
ACTIVE_CODEBASE_FAMILIES = frozenset("EKMBTFX")
REQUIRED_FIRST_PASS = ("E33", "E34", "F7", "F8", "F9", "F10", "F11", "T13", "X8")
SKIP_DIRS = {".git", ".audit", "build", "__pycache__", ".pytest_cache", "vendor", "node_modules"}

ID_BARE_RE = re.compile(r"(?<![\w.-])([CETVMNKXBF][0-9]{1,2}|I(?:0[1-9]|[1-4][0-9]|50))(?![\w-])")
ID_MARKED_RE = re.compile(r"\binvariants?\s+((?:[A-Z][0-9]{1,2}(?:\s*(?:,|and|or|/)\s*)?)+)", re.I)
ID_ANY_RE = re.compile(r"\b([A-Z][0-9]{1,2})\b")
BULLET_RE = re.compile(
    r"^[*-]\s+(?:\*\*)?([A-Z][0-9]{1,2})(?:[–-]([A-Z][0-9]{1,2}))?\.(?:\*\*)?\s+",
    re.M,
)
TAG_BLOCK_RE = re.compile(r"\[([^\]]+)\]")
CODE_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")

ROCQ_COMMENT_RE = re.compile(r"\(\*.*?\*\)", re.S)
ROCQ_DECL_RE = re.compile(
    r"^\s*(Theorem|Lemma|Corollary|Record|Fact|Proposition)\s+([A-Za-z_][\w']*)",
    re.M,
)
ROCQ_FORBIDDEN_RE = re.compile(r"\b(Admitted|admit|Axiom)\b")

LEAN_COMMENT_RE = re.compile(r"/-.*?- /|/-.*?\-/|(?:^[ \t]*--[^\n]*(?:\n|$))+", re.M | re.S)
LEAN_DECL_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+)?(theorem|lemma|def|structure|abbrev)\s+([A-Za-z_][\w']*)",
    re.M,
)
LEAN_FORBIDDEN_RE = re.compile(r"\b(sorry|axiom)\b")

C_FN_DEF_RE = re.compile(
    r"^(?:SP_BH_EXPORT\s+)?(?:static\s+)?(?:inline\s+)?(?:const\s+)?"
    r"[A-Za-z_]\w*(?:[\s\*]+|\s+)+([A-Za-z_]\w*)\s*\([^;{}]*?\)\s*\{",
    re.M,
)
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def normalize_inv_id(raw: str) -> str:
    tok = raw.strip().upper()
    if len(tok) >= 2 and tok[0] == "I" and tok[1:].isdigit():
        num = int(tok[1:])
        if 1 <= num <= 50:
            return f"E{num}"
    if len(tok) >= 2 and tok[0] in BARE_FAMILIES and tok[1:].isdigit():
        return f"{tok[0]}{int(tok[1:])}"
    return tok


def alias_for_id(ident: str) -> Optional[str]:
    if ident.startswith("E") and ident[1:].isdigit():
        num = int(ident[1:])
        if 1 <= num <= 50:
            return f"I{num:02d}"
    return None


def _expand_bullet_ids(start_id: str, end_id: Optional[str]) -> List[str]:
    s_norm = normalize_inv_id(start_id)
    if not end_id:
        return [s_norm]
    e_norm = normalize_inv_id(end_id)
    if s_norm[0] == e_norm[0] and s_norm[1:].isdigit() and e_norm[1:].isdigit():
        lo, hi = int(s_norm[1:]), int(e_norm[1:])
        if lo <= hi:
            return [f"{s_norm[0]}{k}" for k in range(lo, hi + 1)]
    return [s_norm]


def _parse_tags(body: str) -> Tuple[List[str], List[str]]:
    prov: Set[str] = set()
    code: Set[str] = set()
    for block in TAG_BLOCK_RE.findall(body):
        if not any(k in block for k in ("spec", "proved", "house", "code:")):
            continue
        for seg in block.split("|"):
            part = seg.strip()
            if part.startswith("code:"):
                raw_names = CODE_IDENT_RE.findall(part[len("code:"):])
                for nm in raw_names:
                    if "_" in nm or any(c.isupper() for c in nm[1:]):
                        code.add(nm)
            elif part in ("spec", "proved", "house"):
                prov.add(part)
    return sorted(prov), sorted(code)


def parse_invariants(root: Path, inv_rel: str = DEFAULT_INVARIANTS) -> Dict[str, Dict[str, Any]]:
    inv_path = root / inv_rel
    if not inv_path.is_file():
        raise FileNotFoundError(f"missing invariant registry: {inv_rel}")
    text = inv_path.read_text(encoding="utf-8")
    matches = list(BULLET_RE.finditer(text))
    out: Dict[str, Dict[str, Any]] = {}
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[match.start():end]
        prov, code = _parse_tags(body)
        for ident in _expand_bullet_ids(match.group(1), match.group(2)):
            out[ident] = {
                "alias": alias_for_id(ident),
                "code": code,
                "family": ident[0],
                "provenance": prov,
            }
    return out


def check_legacy_sparkpipe_aliases(root: Path, inv_map: Dict[str, Dict[str, Any]]) -> List[str]:
    leg = root / LEGACY_SPARKPIPE_INV
    if not leg.is_file():
        return []
    txt = leg.read_text(encoding="utf-8", errors="replace")
    found = {int(m) for m in re.findall(r"^- \*\*I([0-9]{2})\s+[—-]", txt, re.M)}
    errors: List[str] = []
    for num in sorted(found):
        eid = f"E{num}"
        if eid not in inv_map or inv_map[eid].get("alias") != f"I{num:02d}":
            errors.append(f"{LEGACY_SPARKPIPE_INV}: I{num:02d} missing 1-to-1 alias {eid}")
    return errors


def cited_ids_split(comment: str, marked_only: bool = False) -> Tuple[Set[str], Set[str]]:
    bare = set() if marked_only else {normalize_inv_id(t) for t in ID_BARE_RE.findall(comment)}
    marked: Set[str] = set()
    for grp in ID_MARKED_RE.findall(comment):
        marked |= {normalize_inv_id(t) for t in ID_ANY_RE.findall(grp.upper())}
    return bare, marked


def cited_ids(comment: str, marked_only: bool = False) -> Set[str]:
    bare, marked = cited_ids_split(comment, marked_only)
    return bare | marked


def _iter_repo_files(root: Path, suffixes: Tuple[str, ...]) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield path


def _audit_one_proof_file(
    rel: str,
    text: str,
    is_lean: bool,
    known: Set[str],
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], List[str]]:
    c_re = LEAN_COMMENT_RE if is_lean else ROCQ_COMMENT_RE
    d_re = LEAN_DECL_RE if is_lean else ROCQ_DECL_RE
    f_re = LEAN_FORBIDDEN_RE if is_lean else ROCQ_FORBIDDEN_RE
    comments = [(m.start(), m.end(), m.group(0)) for m in c_re.finditer(text)]
    stripped = c_re.sub(" ", text)
    stripped = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)
    errors = [f"{rel}: forbidden proof token '{m.group(1)}' (B3)" for m in f_re.finditer(stripped)]
    marked_only = rel.startswith(MARKED_ONLY_DIRS)
    first_decl = d_re.search(text)
    header = comments[0][2] if comments and (not first_decl or comments[0][0] < first_decl.start()) else ""
    thm_links: Dict[str, Set[str]] = {}
    file_links: Dict[str, Set[str]] = {}
    strict_bare = rel.startswith(("proofs/", "coq/")) and not marked_only
    h_bare, h_marked = cited_ids_split(header, marked_only)
    for ident in sorted(h_bare | h_marked):
        if ident in known:
            file_links.setdefault(ident, set()).add(rel)
        elif ident in h_marked or (strict_bare and (ident[0] in ACTIVE_CODEBASE_FAMILIES or ident[0] == "I")):
            errors.append(f"{rel}: header cites unknown invariant {ident}")
    for decl in d_re.finditer(text):
        name = decl.group(2)
        prior = [c for c in comments if c[1] <= decl.start()]
        if not prior:
            continue
        _, c_end, c_body = prior[-1]
        gap = text[c_end:decl.start()]
        if d_re.search(gap) or ("Qed." in gap and not is_lean) or gap.count("\n") > 3:
            continue
        d_bare, d_marked = cited_ids_split(c_body, marked_only)
        for ident in sorted(d_bare | d_marked):
            if ident in known:
                thm_links.setdefault(ident, set()).add(f"{rel}:{name}")
            elif ident in d_marked or (strict_bare and (ident[0] in ACTIVE_CODEBASE_FAMILIES or ident[0] == "I")):
                errors.append(f"{rel}:{name} cites unknown invariant {ident}")
    return thm_links, file_links, errors


def collect_proof_links(root: Path, known: Set[str]) -> Tuple[Dict[str, Dict[str, List[str]]], List[str]]:
    merged: Dict[str, Dict[str, Set[str]]] = {}
    errors: List[str] = []
    for path in _iter_repo_files(root, (".v", ".lean")):
        rel = path.relative_to(root).as_posix()
        if "proof" not in rel and not rel.startswith(("coq/", "proofs/")):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        thms, files, errs = _audit_one_proof_file(rel, text, path.suffix == ".lean", known)
        errors.extend(errs)
        for ident, vals in thms.items():
            merged.setdefault(ident, {}).setdefault("theorem", set()).update(vals)
        for ident, vals in files.items():
            merged.setdefault(ident, {}).setdefault("file", set()).update(vals)
    formatted = {k: {kind: sorted(v) for kind, v in d.items()} for k, d in merged.items()}
    return formatted, sorted(set(errors))


def _extract_c_functions(text: str) -> Dict[str, Tuple[str, Set[str]]]:
    funcs: Dict[str, Tuple[str, Set[str]]] = {}
    for match in C_FN_DEF_RE.finditer(text):
        name = match.group(1)
        depth, idx = 1, match.end()
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        body = text[match.end():idx]
        funcs[name] = (body, set(CALL_RE.findall(body)))
    return funcs


def _extract_py_functions(text: str) -> Dict[str, Tuple[str, Set[str]]]:
    funcs: Dict[str, Tuple[str, Set[str]]] = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return funcs
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        calls.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        calls.add(sub.func.attr)
            end_ln = getattr(node, "end_lineno", node.lineno)
            snippet = "\n".join(lines[max(0, node.lineno - 1):end_ln])
            funcs[node.name] = (snippet, calls)
    return funcs


def _is_test_or_proof_path(rel: str) -> bool:
    parts = rel.split("/")
    base = parts[-1]
    return (
        "tests" in parts
        or "unit" in parts
        or "proofs" in parts
        or base.startswith(("test_", "proof_"))
    )


def _transitive_calls(entry: str, local_fns: Dict[str, Tuple[str, Set[str]]]) -> Set[str]:
    seen: Set[str] = set()
    stack = [entry]
    reached: Set[str] = set()
    while stack:
        fn = stack.pop()
        if fn in seen:
            continue
        seen.add(fn)
        _, calls = local_fns.get(fn, ("", set()))
        reached |= calls
        for callee in calls:
            if callee in local_fns and not callee.startswith(("test_", "proof_")):
                stack.append(callee)
    return reached


HarnessRec = Tuple[str, Set[str], Set[str]]


def scan_code_tests_and_harnesses(
    root: Path,
    target_anchors: Set[str],
    known_ids: Set[str],
) -> Tuple[Dict[str, List[str]], List[HarnessRec], List[HarnessRec]]:
    code_defs: Dict[str, Set[str]] = {}
    tests_out: List[Tuple[str, Set[str], Set[str]]] = []
    proofs_out: List[Tuple[str, Set[str], Set[str]]] = []
    for path in _iter_repo_files(root, (".c", ".h", ".py", ".skl2")):
        rel = path.relative_to(root).as_posix()
        is_tp = _is_test_or_proof_path(rel)
        text = path.read_text(encoding="utf-8", errors="replace")
        if not is_tp:
            if not any(sym in text for sym in target_anchors):
                continue
            fns = _extract_py_functions(text) if path.suffix == ".py" else _extract_c_functions(text)
            for sym in target_anchors:
                if sym in fns or re.search(rf"\b(?:kernel|macro|def)\s+{re.escape(sym)}\b", text):
                    code_defs.setdefault(sym, set()).add(f"{rel}:{sym}")
            continue
        if "test_" not in text and "proof_" not in text:
            continue
        fns = _extract_py_functions(text) if path.suffix == ".py" else _extract_c_functions(text)
        for fn_name, (snippet, _) in fns.items():
            if not fn_name.startswith(("test_", "proof_")):
                continue
            reached = _transitive_calls(fn_name, fns)
            explicit = cited_ids(snippet, marked_only=False) & known_ids
            rec = (f"{rel}:{fn_name}", reached, explicit)
            if fn_name.startswith("proof_") or "/proofs/" in f"/{rel}":
                proofs_out.append(rec)
            else:
                tests_out.append(rec)
    return ({k: sorted(v) for k, v in code_defs.items()}, tests_out, proofs_out)


def build_six_pillar_matrix(
    root: Path,
    invariants_out: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    candidate_dirs = (
        "bughunt", "cache", "config", "deployment", "include", "inference",
        "kllm", "memcore", "model-families", "node", "ring", "runtime",
        "scheduler", "skl2", "src", "text", "tools", "validation",
    )
    has_global_ext = (root / "Makefile").is_file() or (root / ".github/workflows").is_dir()
    has_global_spec = (root / "SPEC.md").is_file() or (root / "docs/UNIFIED_CODEBASE_INVARIANTS.md").is_file()
    dir_invs: Dict[str, Set[str]] = {}
    for ident, row in invariants_out.items():
        for cdef in row["code_defs"]:
            top = cdef.split("/", 1)[0]
            dir_invs.setdefault(top, set()).add(ident)
    if any(ident.startswith("F") or ident in ("E33", "E34") for ident in invariants_out):
        dir_invs.setdefault("tools", set()).update(("E33", "E34", "F7", "F8", "F9", "F10", "F11", "T13", "X8"))
    matrix: Dict[str, Dict[str, Any]] = {}
    for dname in candidate_dirs:
        if not (root / dname).is_dir():
            continue
        bound = sorted(dir_invs.get(dname, set()))
        thms = sorted({t for i in bound for t in invariants_out[i]["theorems"] + invariants_out[i]["proof_harnesses"]})
        tsts = sorted({t for i in bound for t in invariants_out[i]["tests"]})
        cdefs = sorted({c for i in bound for c in invariants_out[i]["code_defs"] if c.startswith(f"{dname}/")})
        v_map = {
            "BH_V_EXT": has_global_ext,
            "BH_V_SPEC": has_global_spec,
            "BH_V_INV": bool(bound),
            "BH_V_PROOF": bool(thms),
            "BH_V_TEST": bool(tsts),
            "BH_V_CODE": bool(cdefs),
        }
        pop = sum(1 for ok in v_map.values() if ok)
        matrix[dname] = {
            "complete": pop == 6,
            "invariants": bound,
            "populated_vertices": pop,
            "proof_count": len(thms),
            "test_count": len(tsts),
            "vertices": v_map,
        }
    return matrix


def build_audit_report(root: Path = ROOT, inv_rel: str = DEFAULT_INVARIANTS) -> Tuple[Dict[str, Any], List[str]]:
    inv_map = parse_invariants(root, inv_rel)
    errors = check_legacy_sparkpipe_aliases(root, inv_map)
    known = set(inv_map)
    proofs, proof_errs = collect_proof_links(root, known)
    errors.extend(proof_errs)
    all_anchors = {fn for row in inv_map.values() for fn in row["code"]}
    code_defs, test_recs, proof_recs = scan_code_tests_and_harnesses(root, all_anchors, known)
    inv_out: Dict[str, Dict[str, Any]] = {}
    for ident in sorted(inv_map, key=lambda s: (s[0], int(s[1:]))):
        meta = inv_map[ident]
        cset = set(meta["code"])
        t_links = sorted({loc for loc, calls, cites in test_recs if (calls & cset) or (ident in cites)})
        p_links = sorted({loc for loc, calls, cites in proof_recs if (calls & cset) or (ident in cites)})
        c_locs = sorted({loc for fn in cset for loc in code_defs.get(fn, [])})
        inv_out[ident] = {
            "alias": meta["alias"],
            "code": meta["code"],
            "code_defs": c_locs,
            "family": meta["family"],
            "files": proofs.get(ident, {}).get("file", []),
            "proof_harnesses": p_links,
            "provenance": meta["provenance"],
            "tests": t_links,
            "theorems": proofs.get(ident, {}).get("theorem", []),
        }
    matrix = build_six_pillar_matrix(root, inv_out)
    aliases = {row["alias"]: ident for ident, row in inv_out.items() if row["alias"]}
    summary = {
        "complete_six_pillar_dirs": sum(1 for r in matrix.values() if r["complete"]),
        "directories_audited": len(matrix),
        "total_invariants": len(inv_out),
        "with_code_anchors": sum(1 for r in inv_out.values() if r["code"]),
        "with_code_defs": sum(1 for r in inv_out.values() if r["code_defs"]),
        "with_formal_theorems": sum(1 for r in inv_out.values() if r["theorems"]),
        "with_proof_harnesses": sum(1 for r in inv_out.values() if r["proof_harnesses"]),
        "with_tests": sum(1 for r in inv_out.values() if r["tests"]),
    }
    report = {
        "aliases": aliases,
        "generated_by": "tools/invariant_link_audit.py",
        "invariants": inv_out,
        "schema": "sparkpipe.six_pillar_invariant_links.v2",
        "six_pillar_matrix": matrix,
        "summary": summary,
    }
    return report, errors


def validate_required_pillars(report: Dict[str, Any], required_ids: Iterable[str]) -> List[str]:
    errors: List[str] = []
    inv = report["invariants"]
    for ident in required_ids:
        row = inv.get(ident)
        if row is None:
            errors.append(f"required invariant {ident} missing from registry")
            continue
        if not row["theorems"]:
            errors.append(f"{ident}: missing formal Lean 4 / Rocq 9 theorem citation (BH_V_PROOF)")
        if row["code"] and not row["tests"]:
            errors.append(f"{ident}: missing test_* exercising [code: ...] anchor (BH_V_TEST)")
    tools_row = report["six_pillar_matrix"].get("tools")
    if tools_row and not tools_row["complete"]:
        errors.append(f"tools directory Six-Pillar matrix incomplete: {tools_row['vertices']}")
    return errors


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--invariants", default=DEFAULT_INVARIANTS)
    ap.add_argument("--links-out", default=DEFAULT_LINKS)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--strict-snapshot", action="store_true")
    ap.add_argument("--print-matrix", action="store_true")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    report, errors = build_audit_report(root, args.invariants)
    errors.extend(validate_required_pillars(report, REQUIRED_FIRST_PASS))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    links_path = root / args.links_out
    if args.write:
        links_path.parent.mkdir(parents=True, exist_ok=True)
        links_path.write_text(rendered, encoding="utf-8")
    elif args.strict_snapshot:
        if not links_path.is_file() or links_path.read_text(encoding="utf-8") != rendered:
            errors.append(f"{args.links_out} is stale; run tools/invariant_link_audit.py --write")
    if args.print_matrix:
        for dname, mrow in sorted(report["six_pillar_matrix"].items()):
            pv, pc, tc = mrow["populated_vertices"], mrow["proof_count"], mrow["test_count"]
            print(f"  {dname:16s} {pv}/6 proofs={pc} tests={tc}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    s = report["summary"]
    print(
        f"invariant link audit OK: {s['total_invariants']} invariants, "
        f"{s['with_formal_theorems']} formally proved (.lean/.v), "
        f"{s['with_tests']} tested, "
        f"{s['complete_six_pillar_dirs']}/{s['directories_audited']} 6/6 directories"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
