#!/usr/bin/env python3
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIRS = ("model-families", "inference", "modules", "src", "runtime", "node", "ring", "include")


def eval_skl2_int(expr, env):
    py_expr = re.sub(r"\(([^?]+)\?\s*([^:]+):\s*([^)]+)\)", r"(\2 if \1 else \3)", expr.strip())
    py_expr = py_expr.replace("/", "//")
    return int(eval(py_expr, {"__builtins__": {}}, env))


def parse_consts(text, env):
    for _ in range(6):
        for match in re.finditer(r"\bconst\s+(?:u32\s+|i32\s+)?([A-Z][A-Z0-9_]*)\s*=\s*([^;]+);", text):
            try:
                env[match.group(1)] = eval_skl2_int(match.group(2), env)
            except Exception:
                pass


def load_skl2_threads():
    global_consts = {}
    global_templates = {}
    tpl_re = r"template\s+kernel\s*\[\s*([^,\]]+)\s*(?:,[^\]]*)?\]\s*(\w+)\s*<([^>]+)>"
    for path in sorted(glob.glob(os.path.join(ROOT, "skl2", "stdlib", "*.skl2"))):
        with open(path, encoding="utf-8") as handle:
            stext = handle.read()
        parse_consts(stext, global_consts)
        for match in re.finditer(tpl_re, stext):
            global_templates[match.group(2).strip()] = (
                match.group(1).strip(),
                [p.strip() for p in match.group(3).split(",")],
            )

    kernels = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "skl2", "kernels", "*.skl2"))):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        consts = dict(global_consts)
        parse_consts(text, consts)
        templates = dict(global_templates)
        for match in re.finditer(r"template\s+kernel\s*\[\s*([^,\]]+)\s*(?:,[^\]]*)?\]\s*(\w+)\s*<([^>]+)>", text):
            templates[match.group(2).strip()] = (match.group(1).strip(), [p.strip() for p in match.group(3).split(",")])
        for match in re.finditer(r"(?<!template\s)kernel\s*\[\s*([^,\]]+)\s*(?:,[^\]]*)?\]\s*(\w+)\s*\(", text):
            try:
                kernels[match.group(2).strip()] = (eval_skl2_int(match.group(1), consts), os.path.basename(path))
            except Exception:
                pass
        for match in re.finditer(r"instantiate\s+(\w+)\s*<([^>]+)>\s*as\s+(\w+)\s*;", text):
            tname, args_s, kname = match.group(1).strip(), match.group(2), match.group(3).strip()
            if tname not in templates:
                continue
            th_expr, params = templates[tname]
            env = dict(consts)
            for param, arg in zip(params, [a.strip() for a in args_s.split(",")]):
                try:
                    env[param] = eval_skl2_int(arg, env)
                except Exception:
                    pass
            try:
                kernels[kname] = (eval_skl2_int(th_expr, env), os.path.basename(path))
            except Exception:
                pass
    return kernels


def split_top_level_args(inner):
    args, cur, depth = [], [], 0
    for ch in inner:
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def resolve_int_expr(expr, file_macros):
    cleaned = expr.strip()
    if cleaned.rstrip("uU").isdigit():
        return int(cleaned.rstrip("uU"))
    if cleaned in file_macros:
        return file_macros[cleaned]
    return None


def main():
    kernels = load_skl2_threads()
    if len(kernels) < 1000:
        print(f"FAIL: expected >=1000 parsed skl2 kernels, got {len(kernels)}", file=sys.stderr)
        return 1

    failures = []
    checked = 0
    for root_dir in SCAN_DIRS:
        base = os.path.join(ROOT, root_dir)
        if not os.path.isdir(base):
            continue
        for dirpath, _, filenames in os.walk(base):
            for fn in sorted(filenames):
                if not fn.endswith((".c", ".h")):
                    continue
                fp = os.path.join(dirpath, fn)
                rel = os.path.relpath(fp, ROOT)
                with open(fp, encoding="utf-8") as handle:
                    text = handle.read()
                file_macros = {
                    m.group(1): int(m.group(2))
                    for m in re.finditer(r"^\s*#define\s+([A-Z][A-Z0-9_]*)\s+(\d+)u?\b", text, re.M)
                }
                for match in re.finditer(r"(\w+Skl2LaunchArgs)\s*\(", text):
                    pos = match.start()
                    line_no = text[:pos].count("\n") + 1
                    idx = match.end()
                    depth = 1
                    while idx < len(text) and depth > 0:
                        if text[idx] == "(":
                            depth += 1
                        elif text[idx] == ")":
                            depth -= 1
                        idx += 1
                    call = " ".join(text[pos:idx].split())
                    args = split_top_level_args(call[call.index("(") + 1 : -1])
                    if len(args) < 6:
                        continue
                    id_expr, bx, by = args[0], args[4], args[5]
                    enums = re.findall(r"\b[A-Z0-9]+SKL2_([a-zA-Z0-9_]+)\b", id_expr)
                    if not enums:
                        var_match = re.match(r"^([a-zA-Z_]\w*)", id_expr)
                        if var_match:
                            vname = var_match.group(1)
                            brace, k = 0, pos - 1
                            while k >= 0:
                                if text[k] == "}":
                                    brace += 1
                                elif text[k] == "{":
                                    if brace == 0:
                                        break
                                    brace -= 1
                                k -= 1
                            snippet = text[max(0, k) : pos]
                            for stmt in re.finditer(rf"\b{re.escape(vname)}\b[^;]*?;", snippet, re.S):
                                enums.extend(re.findall(r"\b[A-Z0-9]+SKL2_([a-zA-Z0-9_]+)\b", stmt.group(0)))
                    if not enums:
                        continue
                    checked += 1
                    bx_num = resolve_int_expr(bx, file_macros)
                    by_num = resolve_int_expr(by, file_macros)
                    if bx_num is None or by_num is None:
                        continue
                    launched = bx_num * by_num
                    for kname in sorted(set(enums)):
                        if kname in kernels and kernels[kname][0] != launched:
                            failures.append(
                                f"{rel}:{line_no}: {kname} ({kernels[kname][1]}) compiled with {kernels[kname][0]} threads, launched with {launched}"
                            )

    if failures:
        for item in failures:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1
    print(f"PASS: skl2 launch shapes ({checked} dynamic launch sites verified across {len(kernels)} kernels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
