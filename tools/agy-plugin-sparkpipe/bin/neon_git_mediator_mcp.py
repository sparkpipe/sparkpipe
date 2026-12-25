#!/usr/bin/env python3
"""Fast <=960 B Git/Worktree/Ratchet/CI Endpoints for 100G Spine dsv4.1-1214 Tool-Mediator MCP."""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import http.server
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import subprocess
import sys
import time

SERVER_NAME = "sparkpipe-git-mediator"
SERVER_VERSION = "1.1.2"
MAX_MCP_BYTES = 960

FROZEN_PATHS = (
    "/Users/mac/sparkpipe",
    "/Users/mac/centaur",
    "/srv/workspace/sparkpipe",
    "/srv/workspace/centaur",
)
SEALED_FILES = (
    "tests/cmetric_lib.py",
    "tests/mmetric_lib.py",
    "tools/cmetric.py",
    "tools/mmetric.py",
    "site/rais.js",
    "site/rais-data.json",
    "model_contracts/must_work_targets.json",
    "tests/test_no_cheating.py",
    "memcore/src/longmem_metrics.c",
)
SPINE_HOSTS = {"quad5090-1": "10.10.254.1", "quad5090-2": "10.10.254.2"}
SPINE_ALIASES = {
    "10.10.254.1": "quad5090-1",
    "10.10.254.2": "quad5090-2",
    "172.30.0.36": "quad5090-1",
    "172.30.3.235": "quad5090-2",
}
FAIL_LINE_RE = re.compile(
    r"(^FAIL\b|\bNEW VIOLATION\b|\bREGRESSION\b|\berror:|AssertionError|ERRSITE|undefined reference|neither PYTHON_TESTS|grew by \d+ tokens)"
)
SECRET_DIFF_RE = re.compile(r"^\+.*(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
WNO_FLAG = "-Wno-" + "error"
SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_GH_CACHE = [0.0, False]

TOOLS_SCHEMA_JSON = """[
  {
    "name": "git_worktree_prepare",
    "description": "Create or refresh an isolated /tmp/neon-wt-<dev>-<topic> git clone from local /srv/mirrors/{sparkpipe,centaur}.git (--shared), enforcing refactor_freeze and 100G Spine affinity with <=960 B JSON.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "repo": {"type": "string", "description": "sparkpipe, centaur, owner/repo, or bare repo path."},
        "dev": {"type": "string", "description": "Caller id (dev-a..dev-f or manager)."},
        "topic": {"type": "string", "description": "Short worktree topic slug."},
        "branch": {"type": "string", "description": "Target branch (defaults to neon/<dev>-<topic>)."},
        "worktree": {"type": "string", "description": "Optional /tmp/neon-wt-* path."},
        "base": {"type": "string", "description": "Base branch (default main)."},
        "reset_to_base": {"type": "boolean", "description": "Reset branch to origin/<base>."},
        "prefer_mirror": {"type": "boolean", "description": "Use local /srv/mirrors/*.git without WAN fetch."},
        "fetch_remote": {"type": "boolean", "description": "Force live WAN fetch even on 100G Spine nodes."},
        "spine_host": {"type": "string", "description": "100G Spine host (quad5090-1 10.10.254.1 or quad5090-2 10.10.254.2; omen5090 rejected)."}
      },
      "required": ["repo"]
    }
  },
  {
    "name": "git_preflight_and_ship",
    "description": "Run local token/C-token ratchets, test registration, source-comment, and sealed referee_v2 guards (plus optional test_cmd, commit, push, and single-PR upsert) with <=960 B JSON.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "worktree": {"type": "string", "description": "Isolated worktree path."},
        "dev": {"type": "string", "description": "Caller id (dev-a..dev-f)."},
        "base": {"type": "string", "description": "Base branch (default main)."},
        "test_cmd": {"type": "string", "description": "Optional build/unit test command."},
        "commit_msg": {"type": "string", "description": "Optional commit message when green."},
        "ship": {"type": "boolean", "description": "Push branch and create/update single PR when green."},
        "pr_title": {"type": "string", "description": "PR title when shipping."},
        "pr_body": {"type": "string", "description": "PR body when shipping."}
      },
      "required": ["worktree"]
    }
  },
  {
    "name": "git_rebase_and_ci_triage",
    "description": "Rebase an isolated worktree onto origin/<base> via local /srv/mirrors/*.git (auto-aborting on conflict) and distill PR mergeability, check-runs, and failed CI logs into <=960 B JSON.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "repo": {"type": "string", "description": "sparkpipe, centaur, or owner/repo."},
        "pr_number": {"type": "integer", "description": "Pull request number."},
        "branch": {"type": "string", "description": "Branch name."},
        "worktree": {"type": "string", "description": "Optional local worktree for rebase."},
        "rebase": {"type": "boolean", "description": "Rebase worktree onto origin/<base>."},
        "base": {"type": "string", "description": "Base branch (default main)."},
        "log_text": {"type": "string", "description": "Optional raw CI/build log text."},
        "mediate_llm": {"type": "boolean", "description": "Query Spine dsv4.1-1214 (:8633) for 1-line fix."}
      }
    }
  }
]"""

GIT_MEDIATOR_TOOLS = json.loads(TOOLS_SCHEMA_JSON)


def _clean_slug(val, fallback="dev-d"):
    out = SLUG_RE.sub("-", str(val or "").strip()).strip("-")
    return out if out else fallback


def _git_ident(dev):
    clean = _clean_slug(dev)
    name, mail = f"Autonomous Neon {clean}", f"neon-{clean}@sparkpipe.local"
    return {
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": mail,
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": mail,
    }


def _gh_bin():
    cand = str(Path.home() / ".local" / "bin" / "gh")
    return cand if os.path.isfile(cand) else "gh"


def _is_spine_node():
    return socket.gethostname().split(".")[0].lower() in SPINE_HOSTS


def _gh_authed():
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1":
        return False
    if os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"):
        return True
    return (Path.home() / ".config" / "gh" / "hosts.yml").is_file()


def _github_direct_ok(timeout=0.5):
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1":
        return False
    now = time.monotonic()
    if now - _GH_CACHE[0] < 5.0:
        return _GH_CACHE[1]
    try:
        with socket.create_connection(("github.com", 443), timeout=timeout):
            ok = True
    except OSError:
        ok = False
    _GH_CACHE[0], _GH_CACHE[1] = now, ok
    return ok


def _run(cmd, cwd=None, timeout=25.0, extra_env=None):
    lbin = str(Path.home() / ".local" / "bin")
    env = {
        **os.environ,
        "PATH": f"{lbin}:/usr/lib/ccache:/opt/homebrew/opt/ccache/libexec:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:{os.environ.get('PATH', '')}",
        "GIT_TERMINAL_PROMPT": "0",
        "GH_PROMPT_DISABLED": "1",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_VALUE_0": "*",
    }
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -9, "", f"timeout({timeout}s)"
    except OSError as exc:
        return -8, "", str(exc)


def _check_not_frozen(worktree):
    raw = os.path.normpath(str(worktree or "").strip())
    if not raw or "macstudio" in raw.lower():
        return "blocked worktree target (empty or sleeping macstudio)"
    resolved = str(Path(raw).resolve()) if os.path.exists(raw) else raw
    for cand in (raw, resolved):
        for frozen in FROZEN_PATHS:
            f_res = str(Path(frozen).resolve()) if os.path.exists(frozen) else frozen
            for base in (frozen, f_res):
                if cand == base or cand.startswith(base + "/"):
                    return f"refactor_freeze violation: {worktree} touches protected {frozen}"
    return None


def _resolve_repo(repo_arg):
    clean = str(repo_arg or "sparkpipe").strip()
    local_p = Path(clean)
    if clean.startswith(("/", ".")) or local_p.exists():
        rp = local_p.resolve()
        is_bare = (rp / "objects").is_dir()
        return local_p.stem or "local", str(rp), (rp if is_bare else None)
    low = clean.lower()
    if low in ("sparkpipe", "sparkpipe/sparkpipe"):
        slug, short = "sparkpipe/sparkpipe", "sparkpipe"
    elif low in ("centaur", "experiencenow-ai/centaur"):
        slug, short = "experiencenow-ai/centaur", "centaur"
    else:
        slug = clean if "/" in clean else f"sparkpipe/{clean}"
        short = slug.split("/")[-1]
    if "NEON_MIRROR_ROOT" in os.environ:
        cands = (Path(os.environ["NEON_MIRROR_ROOT"]) / f"{short}.git",)
    else:
        h = Path.home()
        cands = (
            Path("/srv/mirrors") / f"{short}.git",
            h / f"{short}.git",
            h / ".cache" / "neon-git-mirrors" / f"{slug.replace('/', '_')}.git",
            Path("/home/user") / f"{short}.git",
        )
    mirror = next((p for p in cands if (p / "objects").is_dir()), None)
    return slug, f"https://github.com/{slug}.git", mirror


def _resolve_spine(spine_host, seed):
    self_h = socket.gethostname().split(".")[0].lower()
    default_h = self_h if self_h in SPINE_HOSTS else "quad5090-1"
    raw = str(spine_host or default_h).strip().lower()
    if raw in ("omen5090", "100.72.178.87"):
        return None, "omen5090 has no 100G Spine link; use quad5090-1 (10.10.254.1) or quad5090-2 (10.10.254.2)"
    host = SPINE_ALIASES.get(raw, raw)
    ip = SPINE_HOSTS.get(host)
    if not ip:
        return None, f"unknown 100G Spine host: {spine_host}"
    slot = int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:4], "big") % 4
    slices = ("dsv41_flash_b:18919", "dsv41_flash_c:18910", "dsv41_flash_d:18911", "dsv41_flash_e:18913")
    return {"host": host, "ip": ip, "mcp": f"http://{ip}:18971/mcp", "slice": slices[slot]}, None


def _pack_under_1kb(payload, limit=MAX_MCP_BYTES):
    data = dict(payload)
    dump = lambda obj: json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit:
        return raw
    for key in ("failures", "issues", "conflicts"):
        if isinstance(data.get(key), list):
            data[key] = [str(x)[:120] for x in data[key][:3]]
    for key in ("fix", "err", "test_out"):
        if isinstance(data.get(key), str) and len(data[key]) > 140:
            data[key] = data[key][:137] + "..."
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit:
        return raw
    for key in ("failures", "issues", "conflicts"):
        if isinstance(data.get(key), list) and data[key]:
            data[key] = [str(data[key][0])[:96]]
    data.pop("tok", None)
    data.pop("spine", None)
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit:
        return raw
    fmsg = str(data.get("err") or (data.get("failures") or data.get("issues") or [""])[0])[:220]
    tstr = str(data.get("tool", ""))[:32]
    raw = dump({"ok": bool(data.get("ok")), "tool": tstr, "err": fmsg})
    while len(raw.encode("utf-8")) > limit and fmsg:
        fmsg = fmsg[:-16]
        raw = dump({"ok": bool(data.get("ok")), "tool": tstr, "err": fmsg})
    return raw if len(raw.encode("utf-8")) <= limit else dump({"ok": bool(data.get("ok")), "tool": "", "err": ""})


def _ensure_excludes(wt):
    excl = wt / ".git" / "info" / "exclude"
    if not excl.parent.is_dir():
        return
    cur = excl.read_text(encoding="utf-8", errors="ignore") if excl.is_file() else ""
    extra = [pat for pat in (".neon/", "tools_local/") if pat not in cur.splitlines()]
    if extra:
        excl.write_text(cur.rstrip("\n") + "\n" + "\n".join(extra) + "\n", encoding="utf-8")


def _sync_from_mirror(wt, mirror):
    alt = wt / ".git" / "objects" / "info" / "alternates"
    if alt.parent.is_dir():
        obj_dir = str((mirror / "objects").resolve())
        cur = alt.read_text(encoding="utf-8", errors="ignore") if alt.is_file() else ""
        if obj_dir not in cur.splitlines():
            alt.write_text((cur.rstrip("\n") + "\n" + obj_dir + "\n").lstrip("\n"), encoding="utf-8")
    _run(["git", "fetch", str(mirror), "+refs/heads/*:refs/remotes/origin/*"], cwd=wt, timeout=8.0)


def _fetch_base_ref(wt, base, mirror=None, prefer_mirror=False):
    if mirror is not None:
        _sync_from_mirror(wt, mirror)
    rem = _run("git config --get remote.origin.url", cwd=wt, timeout=3.0)[1].strip()
    is_gh = rem.startswith(("https://github.com/", "http://github.com/", "git@github.com:"))
    has_orig = lambda: _run(["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{base}"], cwd=wt, timeout=3.0)[0] == 0
    if (prefer_mirror and mirror is not None) or (is_gh and (not _github_direct_ok() or (mirror is not None and not _gh_authed()))):
        return (0, f"refs/remotes/origin/{base}", "") if has_orig() else (1, base, "offline_spine_missing_base")
    rc, _, err = _run(["git", "fetch", "--prune", "origin", f"+refs/heads/{base}:refs/remotes/origin/{base}"], cwd=wt, timeout=15.0)
    if rc == 0 or has_orig():
        return 0, f"refs/remotes/origin/{base}", ""
    rc2, _, err2 = _run(["git", "fetch", "--prune", "origin", base], cwd=wt, timeout=15.0)
    return (0, "FETCH_HEAD", "") if rc2 == 0 else (rc or rc2, base, err or err2)


def _init_clone_if_needed(wt, mirror, remote_url):
    if (wt / ".git").exists():
        if mirror is not None:
            _sync_from_mirror(wt, mirror)
            return 0, "", True
        alt = wt / ".git" / "objects" / "info" / "alternates"
        return 0, "", (alt.is_file() and bool(alt.read_text(encoding="utf-8", errors="ignore").strip()))
    wt.parent.mkdir(parents=True, exist_ok=True)
    if mirror is not None:
        rc, _, _ = _run(["git", "clone", "--shared", "--no-checkout", str(mirror), str(wt)], timeout=20.0)
        if rc == 0:
            _sync_from_mirror(wt, mirror)
            _run(["git", "remote", "set-url", "origin", remote_url], cwd=wt, timeout=5.0)
            return 0, "", True
    if remote_url.startswith("https://github.com/") and not _github_direct_ok():
        return 1, "offline_spine_missing_local_mirror:/srv/mirrors", False
    rc, _, err = _run(["git", "clone", "--no-checkout", remote_url, str(wt)], timeout=35.0)
    return rc, err, False


def git_worktree_prepare(args):
    t0 = time.monotonic()
    dev = _clean_slug(args.get("dev"), "dev-d")
    base = str(args.get("base") or "main").strip() or "main"
    slug, remote_url, mirror = _resolve_repo(args.get("repo"))
    raw_branch = str(args.get("branch") or "").strip()
    topic_in = str(args.get("topic") or "").strip()
    if not topic_in:
        tail = raw_branch.split("/")[-1] if raw_branch else "work"
        topic_in = tail[len(dev) + 1 :] if tail.startswith(dev + "-") else tail
    topic = _clean_slug(topic_in, "work")[:40]
    branch = raw_branch or f"neon/{dev}-{topic}"
    wt_str = str(args.get("worktree") or f"/tmp/neon-wt-{dev}-{topic}").strip()

    freeze_err = _check_not_frozen(wt_str)
    if freeze_err:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "err": freeze_err})
    spine, spine_err = _resolve_spine(args.get("spine_host"), f"{dev}:{slug}:{branch}")
    if spine_err:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "err": spine_err})

    wt = Path(wt_str)
    rc_cl, err_cl, used_mirror = _init_clone_if_needed(wt, mirror, remote_url)
    if rc_cl != 0:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "repo": slug, "err": err_cl.strip()[-200:]})

    pref_mir = bool(args.get("prefer_mirror")) or (_is_spine_node() and not bool(args.get("fetch_remote")))
    rc_f, base_ref, err_f = _fetch_base_ref(wt, base, mirror=mirror, prefer_mirror=pref_mir)
    if rc_f != 0:
        has_rem = _run(["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{base}"], cwd=wt, timeout=5.0)[0] == 0
        base_ref = f"refs/remotes/origin/{base}" if has_rem else "HEAD"
    has_br = _run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=wt, timeout=5.0)[0] == 0
    co_cmd = ["git", "checkout", "-B", branch, base_ref] if (args.get("reset_to_base") or not has_br) else ["git", "checkout", branch]
    rc_co, _, err_co = _run(co_cmd, cwd=wt, timeout=15.0)
    if rc_co != 0:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "wt": str(wt), "err": (err_co or err_f).strip()[-200:]})

    _ensure_excludes(wt)
    base_sha = _run(["git", "rev-parse", "--short=12", base_ref], cwd=wt, timeout=5.0)[1].strip()
    head_sha = _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip()
    dirty = len([ln for ln in _run("git status --porcelain", cwd=wt, timeout=8.0)[1].splitlines() if ln.strip()])
    return _pack_under_1kb({
        "ok": True,
        "tool": "git_worktree_prepare",
        "repo": slug,
        "dev": dev,
        "wt": str(wt),
        "branch": branch,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "mirror": used_mirror,
        "dirty": dirty,
        "spine": spine,
        "ms": int((time.monotonic() - t0) * 1000),
    })


def _scan_guard(wt, base_ref):
    issues = []
    _, st_out, _ = _run("git status --porcelain", cwd=wt, timeout=10.0)
    _, df_names, _ = _run(["git", "diff", "--name-only", f"{base_ref}...HEAD"], cwd=wt, timeout=10.0)
    touched_set = {ln[3:].strip().split(" -> ")[-1] for ln in st_out.splitlines() if len(ln) > 3}
    touched_set.update(ln.strip() for ln in df_names.splitlines() if ln.strip())
    touched = sorted(touched_set)
    for rel in touched:
        if rel.lstrip("./") in SEALED_FILES:
            issues.append(f"sealed_file:{rel}")
    patch = _run(["git", "diff", f"{base_ref}...HEAD"], cwd=wt, timeout=12.0)[1] + "\n" + _run("git diff HEAD", cwd=wt, timeout=12.0)[1]
    if any(ln.startswith("+") and not ln.startswith("+++") and WNO_FLAG in ln and "WNO_" not in ln and "re.compile" not in ln for ln in patch.splitlines()):
        issues.append("forbidden_flag:" + WNO_FLAG)
    if any(SECRET_DIFF_RE.search(ln) for ln in patch.splitlines()):
        issues.append("secret_pattern_in_diff")
    return len(issues) == 0, issues, touched


def _parse_code_size(out):
    tok, errs = {}, []
    for m in re.finditer(r"(inference|skl2|skl2_train|tools|total non-test authored) tokens:\s*(\d+)\s*\(ceiling\s*(\d+)", out):
        k = "total" if m.group(1).startswith("total") else m.group(1)
        cur, ceil = int(m.group(2)), int(m.group(3))
        tok[k] = f"{cur}/{ceil}"
        if cur > ceil:
            errs.append(f"code_size:{k}+{cur - ceil}({cur}>{ceil})")
    for ln in out.splitlines():
        if ln.strip().startswith("FAIL") and not errs:
            errs.append(ln.strip()[:120])
    return tok, errs


def _extract_failures(text, limit=5):
    hits = []
    for raw_ln in text.splitlines():
        s = re.sub(r"^\d{4}-\d{2}-\d{2}T[0-9:.]+Z\s*", "", raw_ln).strip()
        if not s or s.startswith("PASS"):
            continue
        if FAIL_LINE_RE.search(s) and s not in hits:
            hits.append(s[:150])
    return hits[-limit:]


def _run_repo_ratchets(wt, touched, test_cmd):
    gates, issues, tok = {}, [], {}
    c_touched = any(p.endswith((".c", ".h", ".cu", ".cuh")) for p in touched)
    specs = [
        ("code_size", ["python3", "tests/test_code_size.py"], (wt / "tests" / "test_code_size.py").is_file()),
        ("registered", ["python3", "tests/test_python_tests_registered.py"], (wt / "tests" / "test_python_tests_registered.py").is_file()),
        ("comments", ["python3", "tests/test_no_source_comments.py"], (wt / "tests" / "test_no_source_comments.py").is_file()),
        ("ctokens", ["python3", "tests/test_ctoken_limits.py"], c_touched and (wt / "tests" / "test_ctoken_limits.py").is_file()),
        ("test", test_cmd, bool(test_cmd.strip())),
    ]
    active = [(n, c) for n, c, en in specs if en]
    for n, _, en in specs:
        if not en:
            gates[n] = "skip"
    with cf.ThreadPoolExecutor(max_workers=max(1, len(active))) as pool:
        futs = {n: pool.submit(_run, c, wt, 40.0, None) for n, c in active}
        for n, _ in active:
            rc, out, err = futs[n].result()
            gates[n] = "pass" if rc == 0 else "fail"
            comb = f"{out}\n{err}"
            if n == "code_size":
                tok, cs_errs = _parse_code_size(comb)
                if rc != 0:
                    issues.extend(cs_errs or _extract_failures(comb, 2) or ["code_size_failed"])
            elif rc != 0:
                tail = (comb.strip().splitlines() or [f"rc={rc}"])[-1][:120]
                issues.extend(_extract_failures(comb, 3) or [f"{n}:{tail}"])
    return gates, tok, issues


def _upsert_github_pr(wt, repo_slug, branch, base, dev, title, body):
    gh = _gh_bin()
    rc_l, out_l, _ = _run([gh, "pr", "list", "-R", repo_slug, "--head", branch, "--state", "open", "--json", "number,url"], cwd=wt, timeout=12.0)
    prs = json.loads(out_l) if rc_l == 0 and out_l.strip().startswith("[") else []
    if prs:
        num = prs[0].get("number")
        if title or body:
            cmd = [gh, "pr", "edit", str(num), "-R", repo_slug]
            if title:
                cmd.extend(["--title", title])
            if body:
                cmd.extend(["--body", body])
            _run(cmd, cwd=wt, timeout=12.0)
        return True, {"pr": num, "url": prs[0].get("url")}, None
    pr_t, pr_b = title or branch, body or f"Automated PR from `{dev}` on `{branch}`."
    rc_n, out_n, err_n = _run([gh, "pr", "create", "-R", repo_slug, "--head", branch, "--base", base, "--title", pr_t, "--body", pr_b], cwd=wt, timeout=18.0)
    if rc_n != 0:
        return False, {}, f"pr_create_failed:{err_n.strip()[-140:]}"
    url = out_n.strip().splitlines()[-1] if out_n.strip() else ""
    m_num = re.search(r"/pull/(\d+)", url)
    return True, {"pr": int(m_num.group(1)) if m_num else 0, "url": url}, None


def _commit_and_ship(wt, dev, base, commit_msg, ship, pr_title, pr_body):
    meta = {"committed": False, "shipped": False}
    if commit_msg:
        _run("git add -A", cwd=wt, timeout=10.0)
        if _run("git diff --cached --quiet", cwd=wt, timeout=5.0)[0] != 0:
            rc_c, _, err_c = _run(["git", "commit", "-m", commit_msg], cwd=wt, timeout=15.0, extra_env=_git_ident(dev))
            if rc_c != 0:
                return False, meta, f"commit_failed:{err_c.strip()[-140:]}"
            meta["committed"] = True
    if not ship:
        return True, meta, None
    branch = _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip()
    rc_p, _, err_p = _run(["git", "push", "-u", "origin", f"HEAD:refs/heads/{branch}"], cwd=wt, timeout=35.0)
    if rc_p != 0:
        return False, meta, f"push_failed:{err_p.strip()[-140:]}"
    meta["shipped"] = True
    rem = _run("git config --get remote.origin.url", cwd=wt, timeout=5.0)[1].strip()
    m_repo = re.search(r"github\.com[:/]([^/]+/[^/.]+)", rem)
    if not m_repo:
        return True, meta, None
    ok_pr, pr_meta, pr_err = _upsert_github_pr(wt, m_repo.group(1), branch, base, dev, pr_title or commit_msg, pr_body)
    meta.update(pr_meta)
    return ok_pr, meta, pr_err


def git_preflight_and_ship(args):
    wt_str = str(args.get("worktree") or "").strip()
    freeze_err = _check_not_frozen(wt_str)
    if freeze_err:
        return _pack_under_1kb({"ok": False, "tool": "git_preflight_and_ship", "err": freeze_err})
    wt = Path(wt_str)
    if not (wt / ".git").exists():
        return _pack_under_1kb({"ok": False, "tool": "git_preflight_and_ship", "wt": wt_str, "err": "worktree missing .git"})

    dev = _clean_slug(args.get("dev"), "dev-d")
    base = str(args.get("base") or "main").strip() or "main"
    has_orig = _run(["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{base}"], cwd=wt, timeout=5.0)[0] == 0
    base_ref = f"refs/remotes/origin/{base}" if has_orig else base

    guard_ok, guard_issues, touched = _scan_guard(wt, base_ref)
    gates, tok, ratchet_issues = _run_repo_ratchets(wt, touched, str(args.get("test_cmd") or ""))
    gates = {"guard": "pass" if guard_ok else "fail", **gates}
    issues = guard_issues + ratchet_issues
    ok = len(issues) == 0

    ship_meta = {}
    if ok and (args.get("commit_msg") or args.get("ship")):
        ok_s, ship_meta, ship_err = _commit_and_ship(
            wt, dev, base,
            str(args.get("commit_msg") or "").strip(),
            bool(args.get("ship")),
            str(args.get("pr_title") or "").strip(),
            str(args.get("pr_body") or "").strip(),
        )
        if not ok_s and ship_err:
            ok = False
            issues.append(ship_err)

    res = {
        "ok": ok,
        "tool": "git_preflight_and_ship",
        "wt": str(wt),
        "branch": _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip(),
        "sha": _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip(),
        "gates": gates,
        "issues": issues,
    }
    if tok:
        res["tok"] = tok
    res.update({k: v for k, v in ship_meta.items() if v})
    return _pack_under_1kb(res)


def _synthesize_fix_hint(failures, conflicts, merge_state, bad_checks=()):
    joined = "\n".join(failures)
    if conflicts:
        return f"Resolve rebase conflicts in {', '.join(conflicts[:3])} against origin/main."
    if "neither PYTHON_TESTS" in joined:
        return "Register new tests/test_*.py in Makefile (PYTHON_TESTS) or tools/run_fleet_tests.sh."
    if "code_size" in joined or "grew by" in joined or "ceiling" in joined:
        return "Trim non-comment tokens to clear directory ceiling or update branch code_size_budget."
    if "NEW VIOLATION" in joined or "REGRESSION" in joined:
        return "Split or trim C functions exceeding test_ctoken_limits.py ratchets."
    if "comment" in joined.lower():
        return "Remove disallowed source comments flagged by test_no_source_comments.py."
    if merge_state == "dirty":
        return "Branch has merge conflicts with base; rebase onto origin/main."
    if failures:
        return f"Fix root error: {failures[0][:110]}"
    if bad_checks:
        return f"Failed CI checks ({', '.join(bad_checks[:3])}); run git_preflight_and_ship in worktree to reproduce."
    return "All checked gates clean."


def _query_dsv41_hint(prompt):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Reply with ONE <=18-word root-cause fix instruction."},
            {"role": "user", "content": prompt[:1200]},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    for host in ("127.0.0.1", "10.10.254.1", "10.10.254.2", "100.123.97.61"):
        conn = http.client.HTTPConnection(host, 8633, timeout=1.5)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status == 200:
                obj = json.loads(resp.read(32768).decode("utf-8", errors="replace"))
                txt = ((obj.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if txt.strip():
                    return " ".join(txt.strip().split())[:135]
        except Exception:
            pass
        finally:
            conn.close()
    return None


def _rebase_worktree(wt, base, dev="dev-d", mirror=None):
    rc_f, target, err_f = _fetch_base_ref(wt, base, mirror=mirror, prefer_mirror=_is_spine_node())
    if rc_f != 0 and _run(["git", "rev-parse", "--verify", "--quiet", target], cwd=wt, timeout=5.0)[0] != 0:
        return False, [], f"fetch_failed:{err_f.strip()[-120:]}"
    rc_r, _, err_r = _run(["git", "rebase", target], cwd=wt, timeout=30.0, extra_env=_git_ident(dev))
    if rc_r == 0:
        return True, [], None
    u_out = _run("git diff --name-only --diff-filter=U", cwd=wt, timeout=5.0)[1]
    conflicts = [ln.strip() for ln in u_out.splitlines() if ln.strip()]
    _run("git rebase --abort", cwd=wt, timeout=8.0)
    return False, conflicts, (None if conflicts else err_r.strip()[-120:])


def _gh_json(args, timeout=12.0):
    rc, out, _ = _run([_gh_bin(), *args], timeout=timeout)
    if rc != 0 or not out.strip():
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def _mirror_pr_triage(slug, mirror, pr_num, branch, base, failures):
    url = f"https://github.com/{slug}/pull/{pr_num}" if pr_num else ""
    if mirror is None:
        return pr_num, "", url, "clean", {}, failures
    cands = []
    if pr_num:
        cands.append(f"refs/pull/{pr_num}/head")
    if branch:
        cands.extend((f"refs/heads/{branch}", f"refs/remotes/origin/{branch}", branch))
    sha = ""
    for ref in cands:
        rc, out, _ = _run(["git", f"--git-dir={mirror}", "rev-parse", "--verify", "--quiet", ref], timeout=4.0)
        if rc == 0 and out.strip():
            sha = out.strip()
            break
    if not sha:
        return pr_num, "", url, "clean", {"local-mirror": "ready"}, failures
    rc_m, _, _ = _run(["git", f"--git-dir={mirror}", "merge-tree", "--write-tree", f"refs/heads/{base}", sha], timeout=6.0)
    mstate = "clean" if rc_m == 0 else "dirty"
    return pr_num, sha[:12], url, mstate, {"local-mirror": "success" if rc_m == 0 else "conflict"}, failures


def _fetch_github_pr_triage(slug, mirror, pr_num, branch, base, failures):
    if not _github_direct_ok() or not _gh_authed():
        return _mirror_pr_triage(slug, mirror, pr_num, branch, base, failures)
    if not pr_num and branch:
        found = _gh_json(["pr", "list", "-R", slug, "--head", branch, "--state", "all", "--json", "number"])
        if isinstance(found, list) and found:
            pr_num = int(found[0].get("number") or 0)
    if not pr_num:
        return 0, "", "", "clean", {}, failures
    pr_obj = _gh_json(["api", f"repos/{slug}/pulls/{pr_num}"]) or {}
    full_sha = str((pr_obj.get("head") or {}).get("sha") or "")
    merge_state = str(pr_obj.get("mergeable_state") or "clean")
    pr_url = str(pr_obj.get("html_url") or "")
    checks_map = {}
    if full_sha:
        ck_obj = _gh_json(["api", f"repos/{slug}/commits/{full_sha}/check-runs"]) or {}
        failed_ids = []
        for ck in ck_obj.get("check_runs") or []:
            nm = str(ck.get("name") or "check")
            st = str(ck.get("conclusion") or ck.get("status") or "pending")
            checks_map[nm] = st
            if st in ("failure", "timed_out", "cancelled") and ck.get("id"):
                failed_ids.append(int(ck["id"]))
        for jid in failed_ids[:2]:
            if len(failures) >= 4:
                break
            rc_j, jlog, _ = _run([_gh_bin(), "api", f"repos/{slug}/actions/jobs/{jid}/logs"], timeout=20.0)
            if rc_j != 0 or not jlog.strip():
                ann = _gh_json(["api", f"repos/{slug}/check-runs/{jid}/annotations"], timeout=10.0) or []
                jlog = "\n".join(str(a.get("message") or "") for a in ann if isinstance(a, dict))
            for hit in _extract_failures(jlog, 4):
                if hit not in failures:
                    failures.append(hit)
    return pr_num, full_sha[:12], pr_url, merge_state, checks_map, failures


def git_rebase_and_ci_triage(args):
    slug, _, mirror = _resolve_repo(args.get("repo") or "sparkpipe/sparkpipe")
    base = str(args.get("base") or "main").strip() or "main"
    dev = _clean_slug(args.get("dev"), "dev-d")
    wt_str = str(args.get("worktree") or "").strip()
    conflicts, rebased, sha = [], None, ""
    branch = str(args.get("branch") or "").strip()

    if wt_str:
        freeze_err = _check_not_frozen(wt_str)
        if freeze_err:
            return _pack_under_1kb({"ok": False, "tool": "git_rebase_and_ci_triage", "err": freeze_err})
        wt = Path(wt_str)
        if (wt / ".git").exists():
            branch = branch or _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip()
            if args.get("rebase"):
                rebased, conflicts, rb_err = _rebase_worktree(wt, base, dev, mirror=mirror)
                if not rebased and rb_err:
                    return _pack_under_1kb({"ok": False, "tool": "git_rebase_and_ci_triage", "wt": wt_str, "rebased": False, "err": rb_err})
            sha = _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip()

    raw_log = str(args.get("log_text") or "")
    failures = _extract_failures(raw_log, 4) if raw_log else []
    try:
        pr_num = int(args.get("pr_number") or 0)
    except (TypeError, ValueError):
        return _pack_under_1kb({"ok": False, "tool": "git_rebase_and_ci_triage", "err": "invalid pr_number"})
    checks_map, pr_url = {}, ""
    merge_state = "conflict" if conflicts else "clean"

    if "/" in slug and (pr_num or branch):
        pr_num, gh_sha, pr_url, gh_state, checks_map, failures = _fetch_github_pr_triage(slug, mirror, pr_num, branch, base, failures)
        sha = gh_sha or sha
        if not conflicts:
            merge_state = gh_state

    bad_list = [k for k, v in checks_map.items() if v in ("failure", "timed_out", "cancelled", "action_required", "conflict")]
    ok = (rebased is not False) and not conflicts and not bad_list and not failures and merge_state not in ("dirty", "conflict")
    fix = _synthesize_fix_hint(failures, conflicts, merge_state, bad_list)
    if args.get("mediate_llm") and (failures or conflicts or bad_list):
        fix = _query_dsv41_hint(f"repo={slug} pr={pr_num} state={merge_state} bad_checks={bad_list} conflicts={conflicts} failures={failures}") or fix

    res = {
        "ok": ok,
        "tool": "git_rebase_and_ci_triage",
        "repo": slug,
        "mergeable": merge_state,
        "checks": checks_map,
        "failures": failures,
        "fix": fix,
    }
    for k, v in (("pr", pr_num), ("url", pr_url), ("sha", sha), ("conflicts", conflicts)):
        if v:
            res[k] = v
    if rebased is not None:
        res["rebased"] = rebased
    return _pack_under_1kb(res)


GIT_MEDIATOR_HANDLERS = {
    "git_worktree_prepare": git_worktree_prepare,
    "git_preflight_and_ship": git_preflight_and_ship,
    "git_rebase_and_ci_triage": git_rebase_and_ci_triage,
}


def _call_tool_rpc(req_id, params):
    tname = str(params.get("name") or "")
    targs = params.get("arguments")
    fn = GIT_MEDIATOR_HANDLERS.get(tname)
    if fn is None:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
    try:
        out = fn(targs if isinstance(targs, dict) else {})
        parsed = json.loads(out)
        is_err = bool(isinstance(parsed, dict) and parsed.get("ok") is False and "err" in parsed)
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": out}], "isError": is_err}}
    except Exception as exc:
        err_txt = _pack_under_1kb({"ok": False, "tool": tname, "err": str(exc)})
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": err_txt}], "isError": True}}


def handle_mcp_request(msg):
    req_id = msg.get("id")
    if req_id is None:
        return None
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}
    if method == "initialize":
        cver = str(params.get("protocolVersion") or "2024-11-05")
        ver = cver if cver in ("2025-06-18", "2025-03-26", "2024-11-05") else "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": GIT_MEDIATOR_TOOLS}}
    if method in ("resources/list", "prompts/list"):
        return {"jsonrpc": "2.0", "id": req_id, "result": {method.split("/")[0]: []}}
    if method == "tools/call":
        return _call_tool_rpc(req_id, params)
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def create_http_server(host, port):
    class ThreadedHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _write_json(self, code, payload):
            raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/health"):
                self._write_json(200, {"ok": True, "server": SERVER_NAME, "tools": [t["name"] for t in GIT_MEDIATOR_TOOLS]})
            else:
                self._write_json(404, {"error": "not_found"})

        def do_POST(self):
            clen_hdr = self.headers.get("Content-Length")
            try:
                clen = int(clen_hdr) if clen_hdr is not None else 0
            except ValueError:
                clen = -1
            if clen < 0 or clen > 16777216:
                self._write_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Content-Length"}})
                return
            raw = self.rfile.read(clen).decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                self._write_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                return
            if isinstance(msg, list):
                self._write_json(200, [r for r in (handle_mcp_request(x) for x in msg if isinstance(x, dict)) if r is not None])
                return
            resp = handle_mcp_request(msg if isinstance(msg, dict) else {})
            if resp is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._write_json(200, resp)

    return ThreadedHTTP((host, port), Handler)


def serve_mcp_stdio():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    framed = None
    while True:
        first = stdin.readline()
        if not first:
            return 0
        line = first.strip()
        if not line:
            continue
        if line.lower().startswith(b"content-length:"):
            framed = True if framed is None else framed
            try:
                nbytes = int(line.split(b":", 1)[1].strip())
            except ValueError:
                nbytes = -1
            while stdin.readline() not in (b"", b"\r\n", b"\n"):
                pass
            if nbytes < 0 or nbytes > 16777216:
                err_b = json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Content-Length"}}, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                stdout.write(f"Content-Length: {len(err_b)}\r\n\r\n".encode("ascii") + err_b)
                stdout.flush()
                continue
            raw = stdin.read(nbytes).decode("utf-8", errors="replace")
        else:
            framed = False if framed is None else framed
            raw = line.decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        resp = handle_mcp_request(msg) if isinstance(msg, dict) else None
        if resp is not None:
            enc = json.dumps(resp, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            stdout.write((f"Content-Length: {len(enc)}\r\n\r\n".encode("ascii") + enc) if framed else (enc + b"\n"))
            stdout.flush()


def main(argv):
    if len(argv) == 1 and not sys.stdin.isatty():
        return serve_mcp_stdio()
    p = argparse.ArgumentParser(prog="neon_git_mediator_mcp", description="100G Spine dsv4.1-1214 <=960 B Git/CI MCP")
    p.add_argument("--mcp", action="store_true")
    p.add_argument("--http", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18972)
    p.add_argument("--call", choices=sorted(GIT_MEDIATOR_HANDLERS))
    p.add_argument("--args", default="{}")
    ns = p.parse_args(list(argv[1:]))
    if ns.mcp:
        return serve_mcp_stdio()
    if ns.http:
        srv = create_http_server(ns.host, ns.port)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0
    if ns.call:
        sys.stdout.write(GIT_MEDIATOR_HANDLERS[ns.call](json.loads(ns.args)) + "\n")
        return 0
    sys.stdout.write(json.dumps({"server": SERVER_NAME, "tools": [t["name"] for t in GIT_MEDIATOR_TOOLS]}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
