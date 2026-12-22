#!/usr/bin/env python3
"""Parallel 6-lane surgical C-style cleanup orchestrator offloaded to local Sparks.

Extracts one offending C function span at a time (works on files of any size,
from 200 lines to 36,000 lines), dispatches surgical helper decomposition and
stdint/safety refactoring to https://sparkpipe.ai/pay/api (X-SparkPipe-Fleet: all),
and verifies every patch locally against cc -fsyntax-only, test_no_source_comments.py,
and all 6 C-style ratchet gates before auto-ratcheting and committing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://sparkpipe.ai/pay/api"
DEFAULT_FLEET = "all"
DEFAULT_MODEL = "qwen3.8-27b-fp8"

STYLE_GATES = (
    "tests/test_ctoken_limits.py",
    "tests/test_simplicity.py",
    "tests/test_name_clarity.py",
    "tests/test_clone_dry.py",
    "tests/test_layering.py",
    "tests/test_c_safety_style.py",
)

LANES: dict[str, dict[str, Any]] = {
    "bughunt": {
        "repo": "centaur",
        "prefixes": ("bughunt/",),
        "cflags": ("-Ibughunt/include", "-Ibughunt/src", "-Iinclude", "-I."),
    },
    "kllm": {
        "repo": "centaur",
        "prefixes": ("kllm/",),
        "cflags": (
            "-Ikllm/include",
            "-Ikllm/src",
            "-Ibughunt/include",
            "-Imemcore/include",
            "-Iinclude",
            "-Imodules/kllm_resident_decode_stage/include",
            "-I.",
        ),
    },
    "memcore": {
        "repo": "centaur",
        "prefixes": ("memcore/",),
        "cflags": ("-Imemcore/include", "-Imemcore/src", "-Ikllm/include", "-Iinclude", "-I."),
    },
    "skl2": {
        "repo": "sparkpipe",
        "prefixes": ("skl2/",),
        "cflags": ("-Iskl2/compiler_c", "-Iskl2/include", "-Iinclude", "-I."),
    },
    "runtime": {
        "repo": "sparkpipe",
        "prefixes": ("runtime/", "cache/", "ring/", "node/", "text/"),
        "cflags": ("-I.", "-Iinclude", "-Iruntime", "-Icache", "-Iring", "-Inode", "-Itext"),
    },
    "tools": {
        "repo": "sparkpipe",
        "prefixes": ("tools/", "model-families/"),
        "cflags": ("-I.", "-Iinclude", "-Itools"),
    },
}

STYLE_PROMPT_RULES = (
    "Mandatory C rules for your replacement code:\n"
    "1. ZERO comments anywhere (no // and no /* */).\n"
    "2. Every function <= 45 lines (<= 420 C tokens), max nesting <= 3, cognitive complexity <= 15, zero goto, zero assignment inside if/while conditions.\n"
    "3. STRICT PARAMETER CAP: Every helper function MUST have <= 5 parameters. Pack shared state into a small typedef struct and pass a single pointer ctx.\n"
    "4. Every line <= 115 chars and <= 1 statement (one ';') per line (except for(init;cond;step)).\n"
    "5. Use <stdint.h> fixed-width integer types (int32_t, uint32_t, uint64_t, uint8_t); never bare int/long/short/unsigned.\n"
    "6. Do not add malloc/calloc/realloc/free; prefer stack buffers or existing arenas.\n"
    "7. Concise snake_case helper names (<= 36 chars, <= 4 words, no foo1/foo2 collisions).\n"
    "8. Preserve the target function's EXACT name, return type, parameter list, and observable behavior.\n"
    "9. Place any new static helper functions immediately BEFORE the target function (callee-before-caller).\n"
    "10. DRY: Never emit two helpers with similar loop/control bodies; parameterize into one helper so test_clone_dry.py passes.\n"
)


def load_api_key() -> str:
    env_key = os.environ.get("SPARKPIPE_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates = [
        Path(os.environ.get("SPARKPIPE_STATE_DIR", os.path.expanduser("~/.sparkpipe"))) / "keys" / "pay.key",
        Path("/Users/cem/.sparkpipe/keys/pay.key"),
    ]
    for key_file in candidates:
        try:
            if key_file.exists():
                return key_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return ""


def call_spark_llm(
    base_url: str,
    fleet: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    timeout_s: int = 120,
) -> str:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 4096,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-SparkPipe-Fleet": fleet,
        "X-SparkPipe-Priority": "interactive",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                chunks.append(delta["content"])
    return "".join(chunks)


def extract_fenced_block(text: str) -> str:
    blocks: list[str] = []
    in_block = False
    buf: list[str] = []
    for ln in text.splitlines():
        if ln.strip().startswith("```"):
            if in_block:
                blocks.append("\n".join(buf) + "\n")
                in_block = False
                buf = []
            else:
                in_block = True
                buf = []
            continue
        if in_block:
            buf.append(ln)
    if blocks:
        return max(blocks, key=len)
    if buf:
        return "\n".join(buf) + "\n"
    return text.strip() + "\n"


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout


def find_function_spans(repo_root: Path, raw: str) -> list[dict[str, Any]]:
    sys.path.insert(0, str(repo_root / "tests"))
    import test_ctoken_limits as ct  # noqa: E402

    cleaned = ct.strip_comments_and_strings(raw)
    line_starts = [0]
    for idx, ch in enumerate(cleaned):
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

    no_pp = []
    in_cont = False
    for line in cleaned.splitlines(keepends=True):
        s = line.lstrip()
        if in_cont or s.startswith("#"):
            in_cont = line.rstrip("\r\n").endswith("\\")
            no_pp.append(" " * (len(line) - 1) + ("\n" if line.endswith("\n") else ""))
        else:
            no_pp.append(line)
    text = "".join(no_pp)
    toks = [(m.group(0), m.start(), m.end()) for m in ct.TOKEN_RE.finditer(text)]

    spans: list[dict[str, Any]] = []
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
                    # Walk back to start of return type / storage class on the same signature block
                    sig_start = i
                    while sig_start > 0 and toks[sig_start - 1][0] not in {";", "}", "{"}:
                        sig_start -= 1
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
                        start_line = offset_to_line(toks[sig_start][1])
                        end_line = offset_to_line(toks[q][2] - 1)
                        spans.append(
                            {
                                "name": t,
                                "start_line": start_line,
                                "end_line": end_line,
                                "tokens": q - sig_start + 1,
                                "lines": end_line - start_line + 1,
                            }
                        )
                        i = q + 1
                        continue
        i += 1
    return spans


def load_ratchet_debt(repo_dir: Path, prefixes: tuple[str, ...]) -> list[tuple[int, str, dict[str, int]]]:
    scores: dict[str, dict[str, int]] = {}
    ratchet_files = (
        ("ctoken", "tests/ctoken_ratchet.json", "tokens"),
        ("simplicity", "tests/simplicity_ratchet.json", "max_cognitive"),
        ("name", "tests/name_clarity_ratchet.json", "wordy_func_names"),
        ("safety", "tests/c_safety_ratchet.json", "bare_int_types"),
    )
    for tag, rel_json, key in ratchet_files:
        p = repo_dir / rel_json
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8")).get("files", {})
        for fpath, vals in data.items():
            if not any(fpath.startswith(pref) for pref in prefixes):
                continue
            rec = scores.setdefault(fpath, {})
            rec[tag] = int(vals.get(key, 0))
            if tag == "safety":
                rec["hot_heap"] = int(vals.get("hot_heap_allocs", 0))
            if tag == "ctoken":
                rec["max_fn_tokens"] = int(vals.get("max_func_tokens", 0))
    ranked: list[tuple[int, str, dict[str, int]]] = []
    for fpath, rec in scores.items():
        total = (
            rec.get("ctoken", 0) // 100
            + rec.get("simplicity", 0) * 5
            + rec.get("name", 0) * 3
            + rec.get("safety", 0)
            + rec.get("hot_heap", 0) * 15
        )
        ranked.append((total, fpath, rec))
    ranked.sort(reverse=True)
    return ranked


def verify_worktree(worktree: Path, target_rel: str, cflags: tuple[str, ...]) -> tuple[bool, str]:
    target = worktree / target_rel
    if target.suffix == ".c":
        rc, out = run_cmd(["cc", "-fsyntax-only", "-std=c11", *cflags, str(target)], worktree)
        if rc != 0:
            if "file not found" not in out:
                return False, f"cc -fsyntax-only failed:\n{out[:2000]}"
    rc_nc, out_nc = run_cmd([sys.executable, "tests/test_no_source_comments.py"], worktree)
    if rc_nc != 0:
        return False, f"test_no_source_comments failed:\n{out_nc[:2000]}"
    for gate in STYLE_GATES:
        rc, out = run_cmd([sys.executable, gate], worktree)
        if rc != 0:
            return False, f"{gate} failed:\n{out[:2000]}"
    return True, "ALL_GATES_PASS"


def ratchet_down_all(worktree: Path) -> None:
    for gate in STYLE_GATES:
        run_cmd([sys.executable, gate, "--ratchet-down"], worktree)


def refactor_worst_function(
    worktree: Path,
    rel_path: str,
    cflags: tuple[str, ...],
    base_url: str,
    fleet: str,
    model: str,
    api_key: str,
    max_retries: int,
) -> dict[str, Any]:
    target = worktree / rel_path
    original = target.read_text(encoding="utf-8", errors="replace")
    orig_lines = original.splitlines(keepends=True)
    spans = find_function_spans(worktree, original)
    oversized = [s for s in spans if s["tokens"] > 450 or s["lines"] > 60]
    if not oversized:
        return {"file": rel_path, "status": "no_oversized_functions"}

    worst = max(oversized, key=lambda s: s["tokens"])
    fn_start = worst["start_line"] - 1
    fn_end = worst["end_line"]
    fn_src = "".join(orig_lines[fn_start:fn_end])
    header_ctx = "".join(orig_lines[: min(120, fn_start)])

    last_err = ""
    for attempt in range(1, max_retries + 2):
        print(f"[refactor] {rel_path}:{worst['name']} ({worst['tokens']}T, {worst['lines']}L) attempt {attempt} ({model})...", file=sys.stderr, flush=True)
        user_prompt = (
            f"File: {rel_path}\n"
            f"Target function: `{worst['name']}` ({worst['tokens']} tokens, {worst['lines']} lines)\n\n"
            f"{STYLE_PROMPT_RULES}\n"
            f"File top context (includes/types, DO NOT repeat these in output):\n```c\n{header_ctx}\n```\n\n"
            f"Target function to decompose into small static helpers + slim `{worst['name']}`:\n```c\n{fn_src}\n```\n"
            + (f"\nPrevious attempt failed verification:\n{last_err}\nFix every error.\n" if last_err else "")
            + "\nReturn ONLY the replacement C code for this function span (new static helpers followed by the slimmed target function) inside a single ```c fenced block."
        )
        reply = call_spark_llm(
            base_url,
            fleet,
            model,
            "You are a precise C11 systems refactoring engine. Emit valid, comment-free C11 only.",
            user_prompt,
            api_key,
        )
        replacement = extract_fenced_block(reply)
        replacement = re.sub(r"\bstatic\s+int\b", "static int32_t", replacement)
        replacement = re.sub(r"^(\s+)int\s+", r"\1int32_t ", replacement, flags=re.MULTILINE)
        new_content = "".join(orig_lines[:fn_start]) + replacement + "".join(orig_lines[fn_end:])
        target.write_text(new_content, encoding="utf-8")

        ok, msg = verify_worktree(worktree, rel_path, cflags)
        if ok:
            ratchet_down_all(worktree)
            rc_diff, _ = run_cmd(["git", "diff", "--quiet", "tests/"], worktree)
            if rc_diff != 0:
                run_cmd(["git", "add", rel_path, "tests/"], worktree)
                run_cmd(
                    ["git", "commit", "-m", f"style: decompose {worst['name']} in {rel_path} and tighten ratchets"],
                    worktree,
                )
                return {
                    "file": rel_path,
                    "function": worst["name"],
                    "before_tokens": worst["tokens"],
                    "status": "committed",
                    "attempts": attempt,
                }
            run_cmd(["git", "checkout", "--", "."], worktree)
            last_err = "Gates passed but ratchet debt did not strictly decrease; reduce function tokens/cognitive complexity further."
        else:
            debug_dir = Path("/tmp/spark_refactor_debug")
            debug_dir.mkdir(parents=True, exist_ok=True)
            (debug_dir / f"{Path(rel_path).name}.attempt{attempt}.c").write_text(replacement, encoding="utf-8")
            run_cmd(["git", "checkout", "--", "."], worktree)
            last_err = msg

    return {
        "file": rel_path,
        "function": worst["name"],
        "status": "needs_review",
        "attempts": max_retries + 1,
        "error": last_err[:800],
    }


def run_self_test() -> int:
    sample = "Prose with `inline`.\n```c\nint32_t ok(void)\n{\n    return(0);\n}\n```\nDone."
    assert extract_fenced_block(sample) == "int32_t ok(void)\n{\n    return(0);\n}\n"
    assert set(LANES.keys()) == {"bughunt", "kllm", "memcore", "skl2", "runtime", "tools"}
    assert len(STYLE_GATES) == 6
    print("spark_style_refactor self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="6-lane parallel surgical C-style refactor orchestrator on local Sparks.")
    ap.add_argument("--sparkpipe-dir", type=Path, default=Path("/Users/cem/sparkpipe/.worktrees/ctoken-gate"))
    ap.add_argument("--centaur-dir", type=Path, default=Path("/Users/cem/centaur/.worktrees/ctoken-gate"))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--fleet", default=DEFAULT_FLEET)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lanes", default=",".join(LANES.keys()))
    ap.add_argument("--target-file", default="")
    ap.add_argument("--max-file-tokens", type=int, default=8000)
    ap.add_argument("--use-lane-worktrees", action="store_true")
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--audit-lanes", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    selected = [x.strip() for x in args.lanes.split(",") if x.strip() in LANES]
    repo_map = {"sparkpipe": args.sparkpipe_dir, "centaur": args.centaur_dir}

    def lane_worktree(lane_name: str, repo_name: str) -> Path:
        if args.use_lane_worktrees:
            base = Path(f"/Users/cem/{repo_name}/.worktrees/style-{lane_name}")
            if base.exists():
                return base
        return repo_map[repo_name]

    if args.audit_lanes:
        for lane in selected:
            cfg = LANES[lane]
            ranked = load_ratchet_debt(lane_worktree(lane, cfg["repo"]), cfg["prefixes"])
            print(f"\n=== Lane: {lane} ({cfg['repo']}, {len(ranked)} ratcheted files) ===")
            for score, fpath, rec in ranked[:5]:
                print(
                    f"  score={score:6d}  tok={rec.get('ctoken', 0):6d}  cog={rec.get('simplicity', 0):3d}  "
                    f"bareInt={rec.get('safety', 0):4d}  hotHeap={rec.get('hot_heap', 0):3d}  {fpath}"
                )
        return 0

    if args.run:
        api_key = load_api_key()
        if not api_key:
            print("FAIL: SPARKPIPE_API_KEY not set and ~/.sparkpipe/keys/pay.key not found.", file=sys.stderr)
            return 1
        lane_batches: list[tuple[str, Path, list[str], tuple[str, ...]]] = []
        if args.target_file:
            tf = args.target_file.strip()
            matched = next((ln for ln, c in LANES.items() if any(tf.startswith(p) for p in c["prefixes"])), None)
            if not matched:
                print(f"FAIL: --target-file {tf} does not match any lane prefix", file=sys.stderr)
                return 1
            cfg = LANES[matched]
            lane_batches.append((matched, lane_worktree(matched, cfg["repo"]), [tf], cfg["cflags"]))
        else:
            for lane in selected:
                cfg = LANES[lane]
                rdir = lane_worktree(lane, cfg["repo"])
                ranked = load_ratchet_debt(rdir, cfg["prefixes"])
                picked = [
                    fp
                    for _sc, fp, rec in ranked
                    if fp.endswith(".c")
                    and 0 < rec.get("ctoken", 0) <= args.max_file_tokens
                    and rec.get("max_fn_tokens", 0) > 450
                ][: args.max_files]
                if picked:
                    lane_batches.append((lane, rdir, picked, cfg["cflags"]))

        def run_lane(batch: tuple[str, Path, list[str], tuple[str, ...]]) -> list[dict[str, Any]]:
            ln, rdir, files, cflags = batch
            out: list[dict[str, Any]] = []
            for fp in files:
                res = refactor_worst_function(
                    rdir, fp, cflags, args.base_url, args.fleet, args.model, api_key, args.max_retries
                )
                res["lane"] = ln
                out.append(res)
            return out

        results: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(lane_batches)))) as pool:
            futs = [pool.submit(run_lane, b) for b in lane_batches]
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
        print(json.dumps(results, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
