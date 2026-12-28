#!/usr/bin/env python3
"""Fast <=960 B Git/Worktree/Ratchet/CI/Telemetry Endpoints for 100G Spine dsv4.1-1214 Tool-Mediator MCP."""
import argparse, concurrent.futures as cf, hashlib, hmac, http.client, http.server
import json, os, re, shlex, socket, socketserver, subprocess, sys, time
from pathlib import Path

_SELF_DIR = str(Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)
import neon_mcp_telemetry as _tlm
from neon_mcp_telemetry import (
    GH_URL_SLUG_RE, MIRROR_SYNC_INTERVAL_SEC, _MIRROR_LAST_SYNC,
    normalize_repo_url as _normalize_repo_url, record_tool_telemetry,
    refresh_mirror_if_stale, reset_tool_telemetry, start_mirror_autosync_timer, sync_all_mirrors,
)

SERVER_NAME = "sparkpipe-git-mediator"
SERVER_VERSION = "1.4.0"
AXIOM_ID = "AXIOM-001"
LAW_ID = "100%_DRY_ZERO_DEBT"
MAX_MCP_BYTES = 960
MAX_CONTENT_LENGTH_BYTES = 16 * 1024 * 1024
FROZEN_PATHS = ("/Users/mac/sparkpipe", "/Users/mac/centaur", "/srv/workspace/sparkpipe", "/srv/workspace/centaur")
SEALED_FILES = tuple("tests/cmetric_lib.py tests/mmetric_lib.py tools/cmetric.py tools/mmetric.py site/rais.js site/rais-data.json model_contracts/must_work_targets.json tests/test_no_cheating.py memcore/src/longmem_metrics.c".split())
SPINE_HOSTS = json.loads('{"quad5090-1":"10.10.254.1","quad5090-2":"10.10.254.2"}')
SPINE_ALIASES = json.loads('{"10.10.254.1":"quad5090-1","10.10.254.2":"quad5090-2","172.30.0.36":"quad5090-1","172.30.3.235":"quad5090-2"}')
FAIL_LINE_RE = re.compile(
    r"(^FAIL\b|\bNEW VIOLATION\b|\bREGRESSION\b|\berror:|AssertionError|"
    r"ERRSITE|undefined reference|neither PYTHON_TESTS|grew by \d+ tokens)"
)
SECRET_DIFF_RE = re.compile(
    r"^\+.*(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
)
WNO_FLAG = "-Wno-" + "error"
SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_GH_CACHE = [0.0, False]
GIT_MEDIATOR_TOOLS = json.loads('[{"name":"git_worktree_prepare","description":"Create or refresh /srv/worktrees/neon-wt-<dev>-<topic> from /srv/mirrors/*.git with <=960 B JSON.","inputSchema":{"type":"object","properties":{"repo":{"type":"string"},"dev":{"type":"string"},"topic":{"type":"string"},"branch":{"type":"string"},"worktree":{"type":"string"},"base":{"type":"string"},"reset_to_base":{"type":"boolean"},"prefer_mirror":{"type":"boolean"},"fetch_remote":{"type":"boolean"},"spine_host":{"type":"string"}},"required":["repo"]}},{"name":"git_preflight_and_ship","description":"Enforce AXIOM-001 100% DRY + Zero-Grandfathering ratchets and guards with <=960 B JSON.","inputSchema":{"type":"object","properties":{"worktree":{"type":"string"},"dev":{"type":"string"},"base":{"type":"string"},"test_cmd":{"type":"string"},"commit_msg":{"type":"string"},"ship":{"type":"boolean"},"pr_title":{"type":"string"},"pr_body":{"type":"string"}},"required":["worktree"]}},{"name":"git_rebase_and_ci_triage","description":"Rebase worktree onto origin/<base> and distill PR/CI failures into <=960 B JSON.","inputSchema":{"type":"object","properties":{"repo":{"type":"string"},"pr_number":{"type":"integer"},"branch":{"type":"string"},"worktree":{"type":"string"},"rebase":{"type":"boolean"},"base":{"type":"string"},"log_text":{"type":"string"},"mediate_llm":{"type":"boolean"}}}},{"name":"mcp_tool_telemetry_stats","description":"Read-only MCP + dsv4.1 tool-call telemetry counters (calls, errors, p50/p95 ms by tool).","inputSchema":{"type":"object","properties":{"tool_filter":{"type":"string"},"include_types":{"type":"boolean"}}}}]')
def get_telemetry_snapshot(tool_filter="", include_types=True):
    return _tlm.get_telemetry_snapshot(SERVER_NAME, tool_filter=tool_filter, include_types=include_types)
def mcp_tool_telemetry_stats(args):
    a = args if isinstance(args, dict) else {}
    return _pack_under_1kb(get_telemetry_snapshot(a.get("tool_filter", ""), a.get("include_types", True) is not False))
def _clean_slug(val, fallback="dev-d"):
    out = SLUG_RE.sub("-", str(val or "").strip()).strip("-")
    return out if out else fallback
def _git_ident(dev):
    clean = _clean_slug(dev)
    name, mail = f"Autonomous Neon {clean}", f"neon-{clean}@sparkpipe.local"
    return {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": mail, "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": mail}
def _gh_bin():
    cand = str(Path.home() / ".local" / "bin" / "gh")
    return cand if os.path.isfile(cand) else "gh"
def _is_spine_node():
    return socket.gethostname().split(".")[0].lower() in SPINE_HOSTS
def _gh_authed():
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1": return False
    if os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"): return True
    return (Path.home() / ".config" / "gh" / "hosts.yml").is_file()
def _github_direct_ok(timeout=0.5):
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1": return False
    now = time.monotonic()
    if now - _GH_CACHE[0] < 5.0: return _GH_CACHE[1]
    try:
        with socket.create_connection(("github.com", 443), timeout=timeout):
            ok = True
    except OSError:
        ok = False
    _GH_CACHE[0], _GH_CACHE[1] = now, ok
    return ok
def _run(cmd, cwd=None, timeout=25.0, extra_env=None):
    lbin = str(Path.home() / ".local" / "bin")
    std_path = "/usr/lib/ccache:/opt/homebrew/opt/ccache/libexec:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    env = {
        **os.environ, "PATH": f"{lbin}:{std_path}:{os.environ.get('PATH', '')}",
        "GIT_TERMINAL_PROMPT": "0", "GH_PROMPT_DISABLED": "1",
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*",
    }
    if extra_env: env.update(extra_env)
    try:
        argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        proc = subprocess.run(
            argv, shell=False, cwd=str(cwd) if cwd else None,
            env=env, capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -9, "", f"timeout({timeout}s)"
    except OSError as exc:
        return -8, "", str(exc)
def _check_not_frozen(worktree):
    raw = os.path.normpath(str(worktree or "").strip())
    if not raw or ("mac" + "studio") in raw.lower(): return "blocked worktree target (empty or sleeping mac-studio)"
    resolved = str(Path(raw).resolve()) if os.path.exists(raw) else raw
    for cand in (raw, resolved):
        for frozen in FROZEN_PATHS:
            f_res = str(Path(frozen).resolve()) if os.path.exists(frozen) else frozen
            for base in (frozen, f_res):
                if cand == base or cand.startswith(base + "/"):
                    return f"refactor_freeze violation: {worktree} touches protected {frozen}"
    return None
def _resolve_repo(repo_arg):
    clean = _normalize_repo_url(repo_arg or "sparkpipe")
    m_gh = GH_URL_SLUG_RE.match(clean)
    if m_gh:
        clean = m_gh.group(1)
    else:
        local_p = Path(clean)
        if clean.startswith(("/", ".")) or local_p.exists():
            rp = local_p.resolve()
            is_bare = (rp / "objects").is_dir()
            return local_p.stem or "local", str(rp), (rp if is_bare else None)
        clean = re.sub(r"\.git$", "", clean, flags=re.I).strip("/")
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
            Path("/srv/mirrors") / f"{short}.git", h / f"{short}.git",
            h / ".cache" / "neon-git-mirrors" / f"{slug.replace('/', '_')}.git",
            Path("/home/user") / f"{short}.git",
        )
    mirror = next((p for p in cands if (p / "objects").is_dir()), None)
    return slug, f"https://github.com/{slug}.git", mirror
def _sanitize_worktree_origin(wt):
    rem = _run("git config --get remote.origin.url", cwd=wt, timeout=3.0)[1].strip()
    norm = _normalize_repo_url(rem)
    if rem and norm != rem:
        _run(["git", "remote", "set-url", "origin", norm], cwd=wt, timeout=3.0)
    return norm
def _resolve_spine(spine_host, seed):
    self_h = socket.gethostname().split(".")[0].lower()
    default_h = self_h if self_h in SPINE_HOSTS else "quad5090-1"
    raw = str(spine_host or default_h).strip().lower()
    if raw in ("omen5090", "100.72.178.87"):
        return None, "omen5090 has no 100G Spine link; use quad5090-1 or quad5090-2"
    host = SPINE_ALIASES.get(raw, raw)
    ip = SPINE_HOSTS.get(host)
    if not ip: return None, f"unknown 100G Spine host: {spine_host}"
    slot = int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:4], "big") % 4
    slices = ("dsv41_flash_b:18919", "dsv41_flash_c:18910", "dsv41_flash_d:18911", "dsv41_flash_e:18913")
    return {"host": host, "ip": ip, "mcp": f"http://{ip}:18971/mcp", "slice": slices[slot]}, None
def _pack_under_1kb(payload, limit=MAX_MCP_BYTES):
    data = dict(payload)
    dump = lambda obj: json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit: return raw
    if "dsv41_by_type" in data:
        data["dsv41_by_type"] = dict(list((data.get("dsv41_by_type") or {}).items())[:4])
        raw = dump(data)
        if len(raw.encode("utf-8")) <= limit: return raw
    if "by_tool" in data and isinstance(data["by_tool"], dict):
        items = sorted(data["by_tool"].items(), key=lambda kv: -kv[1].get("calls", 0))
        while items and len(raw.encode("utf-8")) > limit:
            items = items[:-1]
            data["by_tool"] = dict(items)
            data.pop("dsv41_by_type", None)
            raw = dump(data)
        if len(raw.encode("utf-8")) <= limit: return raw
    for key in ("failures", "issues", "conflicts"):
        if isinstance(data.get(key), list):
            data[key] = [str(x)[:120] for x in data[key][:3]]
    for key in ("fix", "err", "test_out"):
        if isinstance(data.get(key), str) and len(data[key]) > 140:
            data[key] = data[key][:137] + "..."
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit: return raw
    for key in ("failures", "issues", "conflicts"):
        if isinstance(data.get(key), list) and data[key]:
            data[key] = [str(data[key][0])[:96]]
    data.pop("tok", None)
    data.pop("spine", None)
    raw = dump(data)
    if len(raw.encode("utf-8")) <= limit: return raw
    fmsg = str(data.get("err") or (data.get("failures") or data.get("issues") or [""])[0])[:220]
    tstr = str(data.get("tool", ""))[:32]
    raw = dump({"ok": bool(data.get("ok")), "tool": tstr, "err": fmsg})
    while len(raw.encode("utf-8")) > limit and fmsg:
        fmsg = fmsg[:-16]
        raw = dump({"ok": bool(data.get("ok")), "tool": tstr, "err": fmsg})
    if len(raw.encode("utf-8")) <= limit: return raw
    return dump({"ok": bool(data.get("ok")), "tool": "", "err": ""})
def _ensure_excludes(wt):
    excl = wt / ".git" / "info" / "exclude"
    if not excl.parent.is_dir(): return
    cur = excl.read_text(encoding="utf-8", errors="ignore") if excl.is_file() else ""
    extra = [pat for pat in (".neon/", "tools_local/") if pat not in cur.splitlines()]
    if extra:
        excl.write_text(cur.rstrip("\n") + "\n" + "\n".join(extra) + "\n", encoding="utf-8")
def _sync_from_mirror(wt, mirror, remote_url=""):
    refresh_mirror_if_stale(mirror, remote_url=remote_url)
    alt = wt / ".git" / "objects" / "info" / "alternates"
    if alt.parent.is_dir():
        obj_dir = str((mirror / "objects").resolve())
        cur = alt.read_text(encoding="utf-8", errors="ignore") if alt.is_file() else ""
        if obj_dir not in cur.splitlines():
            alt.write_text((cur.rstrip("\n") + "\n" + obj_dir + "\n").lstrip("\n"), encoding="utf-8")
    _run(["git", "fetch", str(mirror), "+refs/heads/*:refs/remotes/origin/*"], cwd=wt, timeout=8.0)
def _fetch_base_ref(wt, base, mirror=None, prefer_mirror=False):
    rem = _sanitize_worktree_origin(wt)
    if mirror is not None:
        _sync_from_mirror(wt, mirror, remote_url=rem)
    is_gh = rem.startswith(("https://github.com/", "http://github.com/", "git@github.com:"))
    ref_name = f"refs/remotes/origin/{base}"
    has_orig = lambda: _run(["git", "show-ref", "--verify", "--quiet", ref_name], cwd=wt, timeout=3.0)[0] == 0
    offline_gh = is_gh and (not _github_direct_ok() or (mirror is not None and not _gh_authed()))
    if (prefer_mirror and mirror is not None) or offline_gh:
        return (0, ref_name, "") if has_orig() else (1, base, "offline_spine_missing_base")
    fspec = f"+refs/heads/{base}:{ref_name}"
    rc, _, err = _run(["git", "fetch", "--prune", "origin", fspec], cwd=wt, timeout=15.0)
    if rc == 0 or has_orig(): return 0, ref_name, ""
    rc2, _, err2 = _run(["git", "fetch", "--prune", "origin", base], cwd=wt, timeout=15.0)
    return (0, "FETCH_HEAD", "") if rc2 == 0 else (rc or rc2, base, err or err2)
def _init_clone_if_needed(wt, mirror, remote_url):
    remote_url = _normalize_repo_url(remote_url)
    if (wt / ".git").exists():
        _sanitize_worktree_origin(wt)
        if mirror is not None:
            _sync_from_mirror(wt, mirror, remote_url=remote_url)
            return 0, "", True
        alt = wt / ".git" / "objects" / "info" / "alternates"
        has_alt = alt.is_file() and bool(alt.read_text(encoding="utf-8", errors="ignore").strip())
        return 0, "", has_alt
    wt.parent.mkdir(parents=True, exist_ok=True)
    if mirror is not None:
        refresh_mirror_if_stale(mirror, remote_url=remote_url)
        rc, _, _ = _run(["git", "clone", "--shared", "--no-checkout", str(mirror), str(wt)], timeout=20.0)
        if rc == 0:
            _sync_from_mirror(wt, mirror, remote_url=remote_url)
            _run(["git", "remote", "set-url", "origin", remote_url], cwd=wt, timeout=5.0)
            return 0, "", True
    if remote_url.startswith("https://github.com/") and not _github_direct_ok():
        return 1, "offline_spine_missing_local_mirror:/srv/mirrors", False
    rc, _, err = _run(["git", "clone", "--no-checkout", remote_url, str(wt)], timeout=35.0)
    return rc, err, False
def _checkout_worktree_branch(wt, base, branch, mirror, args):
    pref_mir = bool(args.get("prefer_mirror")) or (_is_spine_node() and not bool(args.get("fetch_remote")))
    rc_f, base_ref, err_f = _fetch_base_ref(wt, base, mirror=mirror, prefer_mirror=pref_mir)
    if rc_f != 0:
        rem_ref = f"refs/remotes/origin/{base}"
        has_rem = _run(["git", "show-ref", "--verify", "--quiet", rem_ref], cwd=wt, timeout=5.0)[0] == 0
        base_ref = rem_ref if has_rem else "HEAD"
    has_br = _run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=wt, timeout=5.0)[0] == 0
    co_cmd = ["git", "checkout", "-B", branch, base_ref] if (args.get("reset_to_base") or not has_br) else ["git", "checkout", branch]
    rc_co, _, err_co = _run(co_cmd, cwd=wt, timeout=15.0)
    return rc_co, base_ref, (err_co or err_f).strip()[-200:]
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
    wt_str = str(args.get("worktree") or f"/srv/worktrees/neon-wt-{dev}-{topic}").strip()
    freeze_err = _check_not_frozen(wt_str)
    if freeze_err: return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "err": freeze_err})
    spine, spine_err = _resolve_spine(args.get("spine_host"), f"{dev}:{slug}:{branch}")
    if spine_err: return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "err": spine_err})
    wt = Path(wt_str)
    rc_cl, err_cl, used_mirror = _init_clone_if_needed(wt, mirror, remote_url)
    if rc_cl != 0:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "repo": slug, "err": err_cl.strip()[-200:]})
    rc_co, base_ref, err_msg = _checkout_worktree_branch(wt, base, branch, mirror, args)
    if rc_co != 0:
        return _pack_under_1kb({"ok": False, "tool": "git_worktree_prepare", "wt": str(wt), "err": err_msg})
    _ensure_excludes(wt)
    base_sha = _run(["git", "rev-parse", "--short=12", base_ref], cwd=wt, timeout=5.0)[1].strip()
    head_sha = _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip()
    st_lines = _run("git status --porcelain", cwd=wt, timeout=8.0)[1].splitlines()
    dirty = len([ln for ln in st_lines if ln.strip()])
    return _pack_under_1kb({
        "ok": True, "tool": "git_worktree_prepare", "repo": slug, "dev": dev,
        "wt": str(wt), "branch": branch, "base_sha": base_sha, "head_sha": head_sha,
        "mirror": used_mirror, "dirty": dirty, "spine": spine, "ms": int((time.monotonic() - t0) * 1000),
    })
BARE_INT_DECL_RE = re.compile(
    r"\b(?:unsigned|signed)\s+(?:long\s+long|long|short|int)\b|"
    r"\b(?:long\s+long|long|short|int|unsigned)\b"
)
MAIN_ENTRY_RE = re.compile(r"\bint\s+main\s*\([^)]*\)")
STRUCT_BLOCK_RE = re.compile(r"\b(?:typedef\s+)?(?:struct|enum)\s+[A-Za-z_][A-Za-z0-9_]*\s*\{([^}]{24,2400})\}", re.S)
SKL2_DEF_RE = re.compile(r"\b(?:kernel|macro)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{([^}]{32,3200})\}", re.S)
DATA_ARRAY_RE = re.compile(r"=\s*\{([^{}]{48,2400})\}\s*;", re.S)
def _norm_dry_sig(raw):
    s = re.sub(r"\s+", " ", raw).strip()
    s = re.sub(r"\b[a-z_][a-z0-9_]{0,18}\b", "ID", s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
def _scan_c_dry_file(norm, src, seen_structs, seen_macros, seen_tables, errs):
    no_pp = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(chr(35)))
    cleaned = MAIN_ENTRY_RE.sub("MAIN_ENTRY()", no_pp)
    if BARE_INT_DECL_RE.search(cleaned): errs.append(f"zero_debt_bare_int:{norm}")
    for m in STRUCT_BLOCK_RE.finditer(src):
        sig = _norm_dry_sig(m.group(1))
        prev = seen_structs.get(sig)
        if prev and prev != norm:
            errs.append(f"dry_dup_struct_or_enum:{norm}=={prev}")
            break
        seen_structs[sig] = norm
    def_prefix = chr(35) + "define "
    for ln in src.splitlines():
        ls = ln.lstrip()
        if ls.startswith(def_prefix):
            parts = ls[8:].strip().split(None, 1)
            if len(parts) == 2 and len(parts[1]) >= 24:
                msig = _norm_dry_sig(parts[1])
                prev_m = seen_macros.get(msig)
                if prev_m and prev_m != norm:
                    errs.append(f"dry_dup_c_macro:{norm}=={prev_m}")
                    break
                seen_macros[msig] = norm
    for m in DATA_ARRAY_RE.finditer(src):
        compact = re.sub(r"\s+", "", m.group(1)).encode("utf-8")
        tsig = hashlib.sha256(compact).hexdigest()[:16]
        prev_t = seen_tables.get(tsig)
        if prev_t and prev_t != norm:
            errs.append(f"dry_dup_data_table:{norm}=={prev_t}")
            break
        seen_tables[tsig] = norm
def _check_full_spectrum_dry_and_atomic(wt, touched):
    errs = []
    seen_structs, seen_macros, seen_skl2, seen_tables = {}, {}, {}, {}
    for rel in touched:
        norm = rel.lstrip("./")
        if norm == "tests/clone_dry_ratchet.json" and (wt / norm).is_file():
            errs.append("clone_dry_ratchet_banned:must_be_deleted")
            continue
        fp = wt / norm
        if not fp.is_file() or fp.is_symlink() or norm.startswith("tests/"): continue
        if not norm.endswith((".c", ".h", ".skl2", ".py", ".sh")): continue
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if norm.endswith((".c", ".h")):
            _scan_c_dry_file(norm, src, seen_structs, seen_macros, seen_tables, errs)
        elif norm.endswith(".skl2"):
            for m in SKL2_DEF_RE.finditer(src):
                ksig = _norm_dry_sig(m.group(2))
                prev_k = seen_skl2.get(ksig)
                if prev_k:
                    errs.append(f"dry_dup_skl2_kernel_or_macro:{norm}:{m.group(1)}=={prev_k}")
                    break
                seen_skl2[ksig] = f"{norm}:{m.group(1)}"
    return errs[:6]
def _extract_ratchet_map(obj):
    if isinstance(obj, dict) and isinstance(obj.get("files"), dict): return obj["files"]
    return obj if isinstance(obj, dict) else {}
def _check_ratchet_no_growth(wt, base_ref, touched):
    errs = []
    for rel in touched:
        norm = rel.lstrip("./")
        if not (norm.startswith("tests/") and "ratchet" in norm and norm.endswith(".json")): continue
        cur_p = wt / norm
        if not cur_p.is_file(): continue
        rc_b, base_raw, _ = _run(["git", "show", f"{base_ref}:{norm}"], cwd=wt, timeout=6.0)
        if rc_b != 0 or not base_raw.strip(): continue
        try:
            b_map = _extract_ratchet_map(json.loads(base_raw))
            c_map = _extract_ratchet_map(json.loads(cur_p.read_text(encoding="utf-8")))
        except Exception:
            errs.append(f"ratchet_invalid_json:{norm}")
            continue
        rname = Path(norm).name
        for fk, cv in c_map.items():
            if fk not in b_map:
                errs.append(f"ratchet_new_entry:{rname}:{fk}")
                break
            bv = b_map[fk]
            if isinstance(cv, (int, float)) and isinstance(bv, (int, float)) and cv > bv:
                errs.append(f"ratchet_growth:{rname}:{fk}({cv}>{bv})")
                break
            if isinstance(cv, dict) and isinstance(bv, dict):
                for mk, mv in cv.items():
                    bmv = bv.get(mk)
                    if isinstance(mv, (int, float)) and isinstance(bmv, (int, float)) and mv > bmv:
                        errs.append(f"ratchet_growth:{rname}:{fk}.{mk}({mv}>{bmv})")
                        break
    return errs
def _check_touched_zero_debt(wt, touched):
    errs = []
    exts = (".c", ".h", ".skl2", ".py", ".sh")
    for rel in touched:
        norm = rel.lstrip("./")
        if not norm.endswith(exts): continue
        fp = wt / norm
        if not fp.is_file() or fp.is_symlink(): continue
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        lines = src.splitlines()
        max_ch = max((len(ln) for ln in lines), default=0)
        if max_ch >= 2000:
            errs.append(f"zero_debt_line_ge_2000:{norm}({max_ch})")
            continue
        if norm.startswith("tests/"): continue
        if len(lines) > 1000: errs.append(f"zero_debt_lines_gt_1000:{norm}({len(lines)})")
        if norm.endswith((".c", ".h", ".skl2")) and max_ch > 120:
            errs.append(f"zero_debt_line_gt_120:{norm}({max_ch})")
    return errs[:6]
def _scan_guard(wt, base_ref):
    issues = []
    _, st_out, _ = _run("git status --porcelain -uall", cwd=wt, timeout=10.0)
    _, df_names, _ = _run(["git", "diff", "--name-only", f"{base_ref}...HEAD"], cwd=wt, timeout=10.0)
    touched_set = {ln[3:].strip().split(" -> ")[-1] for ln in st_out.splitlines() if len(ln) > 3}
    touched_set.update(ln.strip() for ln in df_names.splitlines() if ln.strip())
    touched = sorted(touched_set)
    for rel in touched:
        if rel.lstrip("./") in SEALED_FILES: issues.append(f"sealed_file:{rel}")
    d_br = _run(["git", "diff", f"{base_ref}...HEAD"], cwd=wt, timeout=12.0)[1]
    d_wk = _run("git diff HEAD", cwd=wt, timeout=12.0)[1]
    patch = d_br + "\n" + d_wk
    for ln in patch.splitlines():
        if ln.startswith("+") and not ln.startswith("+++") and WNO_FLAG in ln:
            if "WNO_" not in ln and "re.compile" not in ln:
                issues.append("forbidden_flag:" + WNO_FLAG)
                break
    if any(SECRET_DIFF_RE.search(ln) for ln in patch.splitlines()): issues.append("secret_pattern_in_diff")
    issues.extend(_check_ratchet_no_growth(wt, base_ref, touched))
    issues.extend(_check_touched_zero_debt(wt, touched))
    issues.extend(_check_full_spectrum_dry_and_atomic(wt, touched))
    return len(issues) == 0, issues, touched
def _parse_code_size(out):
    tok, errs = {}, []
    pat = r"(inference|skl2|skl2_train|tools|total non-test authored) tokens:\s*(\d+)\s*\(ceiling\s*(\d+)"
    for m in re.finditer(pat, out):
        k = "total" if m.group(1).startswith("total") else m.group(1)
        cur, ceil = int(m.group(2)), int(m.group(3))
        tok[k] = f"{cur}/{ceil}"
        if cur > ceil: errs.append(f"code_size:{k}+{cur - ceil}({cur}>{ceil})")
    for ln in out.splitlines():
        if ln.strip().startswith("FAIL") and not errs: errs.append(ln.strip()[:120])
    return tok, errs
def _extract_failures(text, limit=5):
    hits = []
    for raw_ln in text.splitlines():
        s = re.sub(r"^\d{4}-\d{2}-\d{2}T[0-9:.]+Z\s*", "", raw_ln).strip()
        if not s or s.startswith("PASS"): continue
        if FAIL_LINE_RE.search(s) and s not in hits:
            hits.append(s[:150])
    return hits[-limit:]
def _gate_cmd_for(wt, rel_py):
    gp = wt / rel_py
    if not gp.is_file(): return ["python3", rel_py], False
    gtxt = gp.read_text(encoding="utf-8", errors="ignore")
    extra = ["--enforce-touched-zero-debt"] if "--enforce-touched-zero-debt" in gtxt else []
    return ["python3", rel_py, *extra], True
def _parse_allowlisted_test_cmd(wt, raw_cmd):
    s = (raw_cmd or "").strip()
    if not s: return None, None
    if any(tok in s for tok in (";", "|", "&", "`", "$(", ">", "<", "\n", "\r")):
        return None, "test:shell_metachar_forbidden"
    try:
        argv = shlex.split(s)
    except ValueError:
        return None, "test:invalid_quoting"
    if not argv or any(a in ("-c", "-e", "--eval", "--command") or ".." in Path(a).parts for a in argv):
        return None, "test:disallowed_test_flag"
    exe = argv[0]
    if exe in ("python3", "pytest"):
        tfiles = [a for a in argv[1:] if not a.startswith("-") and a != "unittest"]
        ok = bool(tfiles) and all(re.fullmatch(r"tests/test_[A-Za-z0-9_]+\.py", a) and (wt / a).is_file() for a in tfiles)
        return (argv, None) if ok else (None, "test:disallowed_python_target")
    if exe == "make":
        targets = [a for a in argv[1:] if not a.startswith("-")]
        flags_ok = all(re.fullmatch(r"-(?:s|j\d+)", a) for a in argv[1:] if a.startswith("-"))
        ok = flags_ok and bool(targets) and all(a in ("test", "check", "all") or re.fullmatch(r"build/test_[A-Za-z0-9_]+", a) for a in targets)
        return (argv, None) if ok else (None, "test:disallowed_make_target")
    if exe == "ctest":
        ok = all(a in ("--output-on-failure", "-V", "-R") or re.fullmatch(r"[A-Za-z0-9_.-]+", a) for a in argv[1:])
        return (argv, None) if ok else (None, "test:disallowed_ctest_arg")
    if re.fullmatch(r"(?:\./)?build/test_[A-Za-z0-9_]+", exe):
        return (argv, None) if len(argv) == 1 else (None, "test:disallowed_binary_args")
    return None, "test:disallowed_test_executable"
def _run_repo_ratchets(wt, touched, test_cmd):
    gates, issues, tok = {}, [], {}
    src_exts = (".c", ".h", ".cu", ".cuh", ".skl2", ".py", ".sh")
    src_touched = any(p.endswith(src_exts) for p in touched)
    ct_cmd, ct_has = _gate_cmd_for(wt, "tests/test_ctoken_limits.py")
    sm_cmd, sm_has = _gate_cmd_for(wt, "tests/test_simplicity.py")
    cs_cmd, cs_has = _gate_cmd_for(wt, "tests/test_c_safety_style.py")
    nc_cmd, nc_has = _gate_cmd_for(wt, "tests/test_name_clarity.py")
    cd_cmd, cd_has = _gate_cmd_for(wt, "tests/test_clone_dry.py")
    reg_py = "tests/test_python_tests_registered.py"
    cmt_py = "tests/test_no_source_comments.py"
    specs = [
        ("code_size", ["python3", "tests/test_code_size.py"], (wt / "tests/test_code_size.py").is_file()),
        ("registered", ["python3", reg_py], (wt / reg_py).is_file()),
        ("comments", ["python3", cmt_py], (wt / cmt_py).is_file()),
        ("ctokens", ct_cmd, src_touched and ct_has),
        ("simplicity", sm_cmd, src_touched and sm_has),
        ("c_safety", cs_cmd, src_touched and cs_has),
        ("naming", nc_cmd, src_touched and nc_has),
        ("clone_dry", cd_cmd, src_touched and cd_has),
    ]
    test_argv, test_err = _parse_allowlisted_test_cmd(wt, test_cmd)
    if test_err:
        gates["test"] = "fail"
        issues.append(test_err)
    else:
        specs.append(("test", test_argv, test_argv is not None))
    active = [(n, c) for n, c, en in specs if en]
    for n, _, en in specs:
        if not en: gates[n] = "skip"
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
    list_cmd = [gh, "pr", "list", "-R", repo_slug, "--head", branch, "--state", "open", "--json", "number,url"]
    rc_l, out_l, _ = _run(list_cmd, cwd=wt, timeout=12.0)
    prs = json.loads(out_l) if rc_l == 0 and out_l.strip().startswith("[") else []
    if prs:
        num = prs[0].get("number")
        if title or body:
            cmd = [gh, "pr", "edit", str(num), "-R", repo_slug]
            if title: cmd.extend(["--title", title])
            if body: cmd.extend(["--body", body])
            _run(cmd, cwd=wt, timeout=12.0)
        return True, {"pr": num, "url": prs[0].get("url")}, None
    pr_t = title or branch
    pr_b = body or f"Automated PR from `{dev}` on `{branch}`."
    create_cmd = [gh, "pr", "create", "-R", repo_slug, "--head", branch, "--base", base, "--title", pr_t, "--body", pr_b]
    rc_n, out_n, err_n = _run(create_cmd, cwd=wt, timeout=18.0)
    if rc_n != 0: return False, {}, f"pr_create_failed:{err_n.strip()[-140:]}"
    url = out_n.strip().splitlines()[-1] if out_n.strip() else ""
    m_num = re.search(r"/pull/(\d+)", url)
    return True, {"pr": int(m_num.group(1)) if m_num else 0, "url": url}, None
def _commit_and_ship(wt, dev, base, commit_msg, ship, pr_title, pr_body):
    meta = {"committed": False, "shipped": False}
    if commit_msg:
        _run("git add -A", cwd=wt, timeout=10.0)
        if _run("git diff --cached --quiet", cwd=wt, timeout=5.0)[0] != 0:
            rc_c, _, err_c = _run(["git", "commit", "-m", commit_msg], cwd=wt, timeout=15.0, extra_env=_git_ident(dev))
            if rc_c != 0: return False, meta, f"commit_failed:{err_c.strip()[-140:]}"
            meta["committed"] = True
    if not ship: return True, meta, None
    rem = _sanitize_worktree_origin(wt)
    branch = _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip()
    rc_p, _, err_p = _run(["git", "push", "-u", "origin", f"HEAD:refs/heads/{branch}"], cwd=wt, timeout=35.0)
    if rc_p != 0: return False, meta, f"push_failed:{err_p.strip()[-140:]}"
    meta["shipped"] = True
    m_repo = re.search(r"github\.com[:/]([^/]+/[^/.]+)", rem)
    if not m_repo: return True, meta, None
    ok_pr, pr_meta, pr_err = _upsert_github_pr(wt, m_repo.group(1), branch, base, dev, pr_title or commit_msg, pr_body)
    meta.update(pr_meta)
    return ok_pr, meta, pr_err
def git_preflight_and_ship(args):
    wt_str = str(args.get("worktree") or "").strip()
    freeze_err = _check_not_frozen(wt_str)
    if freeze_err: return _pack_under_1kb({"ok": False, "tool": "git_preflight_and_ship", "err": freeze_err})
    wt = Path(wt_str)
    if not (wt / ".git").exists():
        return _pack_under_1kb({"ok": False, "tool": "git_preflight_and_ship", "wt": wt_str, "err": "worktree missing .git"})
    dev = _clean_slug(args.get("dev"), "dev-d")
    base = str(args.get("base") or "main").strip() or "main"
    orig_ref = f"refs/remotes/origin/{base}"
    has_orig = _run(["git", "show-ref", "--verify", "--quiet", orig_ref], cwd=wt, timeout=5.0)[0] == 0
    base_ref = orig_ref if has_orig else base
    guard_ok, guard_issues, touched = _scan_guard(wt, base_ref)
    gates, tok, ratchet_issues = _run_repo_ratchets(wt, touched, str(args.get("test_cmd") or ""))
    gates = {"guard": "pass" if guard_ok else "fail", **gates}
    issues = guard_issues + ratchet_issues
    ok = len(issues) == 0
    ship_meta = {}
    if ok and (args.get("commit_msg") or args.get("ship")):
        ok_s, ship_meta, ship_err = _commit_and_ship(
            wt, dev, base, str(args.get("commit_msg") or "").strip(),
            bool(args.get("ship")), str(args.get("pr_title") or "").strip(), str(args.get("pr_body") or "").strip(),
        )
        if not ok_s and ship_err:
            ok = False
            issues.append(ship_err)
    res = {
        "ok": ok, "tool": "git_preflight_and_ship", "axiom": AXIOM_ID, "law": LAW_ID,
        "wt": str(wt), "branch": _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip(),
        "sha": _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip(),
        "gates": gates, "issues": issues,
    }
    if tok: res["tok"] = tok
    res.update({k: v for k, v in ship_meta.items() if v})
    return _pack_under_1kb(res)
def _synthesize_fix_hint(failures, conflicts, merge_state, bad_checks=()):
    joined = "\n".join(failures)
    if conflicts: return f"Resolve rebase conflicts in {', '.join(conflicts[:3])} against origin/main."
    if "neither PYTHON_TESTS" in joined:
        return "Register new tests/test_*.py in Makefile (PYTHON_TESTS) or tools/run_fleet_tests.sh."
    if "code_size" in joined or "grew by" in joined or "ceiling" in joined:
        return "Trim non-comment tokens to clear directory ceiling or update branch code_size_budget."
    if "NEW VIOLATION" in joined or "REGRESSION" in joined:
        return "Split or trim C functions exceeding test_ctoken_limits.py ratchets."
    if "comment" in joined.lower(): return "Remove disallowed source comments flagged by test_no_source_comments.py."
    if merge_state == "dirty": return "Branch has merge conflicts with base; rebase onto origin/main."
    if failures: return f"Fix root error: {failures[0][:110]}"
    if bad_checks:
        return f"Failed CI checks ({', '.join(bad_checks[:3])}); run git_preflight_and_ship in worktree to reproduce."
    return "All checked gates clean."
def _query_dsv41_hint(prompt):
    ts = time.monotonic()
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Reply with ONE <=18-word root-cause fix instruction."},
            {"role": "user", "content": prompt[:1200]},
        ],
        "max_tokens": 64, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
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
                    record_tool_telemetry("dsv41:git_ci_hint", (time.monotonic() - ts) * 1000.0, is_error=False)
                    return " ".join(txt.strip().split())[:135]
        except Exception:
            pass
        finally:
            conn.close()
    record_tool_telemetry("dsv41:git_ci_hint", (time.monotonic() - ts) * 1000.0, is_error=True)
    return None
def _rebase_worktree(wt, base, dev="dev-d", mirror=None):
    rc_f, target, err_f = _fetch_base_ref(wt, base, mirror=mirror, prefer_mirror=_is_spine_node())
    if rc_f != 0 and _run(["git", "rev-parse", "--verify", "--quiet", target], cwd=wt, timeout=5.0)[0] != 0:
        return False, [], f"fetch_failed:{err_f.strip()[-120:]}"
    rc_r, _, err_r = _run(["git", "rebase", target], cwd=wt, timeout=30.0, extra_env=_git_ident(dev))
    if rc_r == 0: return True, [], None
    u_out = _run("git diff --name-only --diff-filter=U", cwd=wt, timeout=5.0)[1]
    conflicts = [ln.strip() for ln in u_out.splitlines() if ln.strip()]
    _run("git rebase --abort", cwd=wt, timeout=8.0)
    return False, conflicts, (None if conflicts else err_r.strip()[-120:])
def _gh_json(args, timeout=12.0):
    rc, out, _ = _run([_gh_bin(), *args], timeout=timeout)
    if rc != 0 or not out.strip(): return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None
def _mirror_pr_triage(slug, mirror, pr_num, branch, base, failures):
    url = f"https://github.com/{slug}/pull/{pr_num}" if pr_num else ""
    if mirror is None: return pr_num, "", url, "clean", {}, failures
    refresh_mirror_if_stale(mirror, remote_url=f"https://github.com/{slug}.git")
    cands = []
    if pr_num: cands.append(f"refs/pull/{pr_num}/head")
    if branch: cands.extend((f"refs/heads/{branch}", f"refs/remotes/origin/{branch}", branch))
    sha = ""
    for ref in cands:
        rc, out, _ = _run(["git", f"--git-dir={mirror}", "rev-parse", "--verify", "--quiet", ref], timeout=4.0)
        if rc == 0 and out.strip():
            sha = out.strip()
            break
    if not sha: return pr_num, "", url, "clean", {"local-mirror": "ready"}, failures
    mt_cmd = ["git", f"--git-dir={mirror}", "merge-tree", "--write-tree", f"refs/heads/{base}", sha]
    rc_m, _, _ = _run(mt_cmd, timeout=6.0)
    mstate = "clean" if rc_m == 0 else "dirty"
    return pr_num, sha[:12], url, mstate, {"local-mirror": "success" if rc_m == 0 else "conflict"}, failures
def _fetch_github_pr_triage(slug, mirror, pr_num, branch, base, failures):
    if not _github_direct_ok() or not _gh_authed():
        return _mirror_pr_triage(slug, mirror, pr_num, branch, base, failures)
    if not pr_num and branch:
        found = _gh_json(["pr", "list", "-R", slug, "--head", branch, "--state", "all", "--json", "number"])
        if isinstance(found, list) and found:
            pr_num = int(found[0].get("number") or 0)
    if not pr_num: return 0, "", "", "clean", {}, failures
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
            if len(failures) >= 4: break
            rc_j, jlog, _ = _run([_gh_bin(), "api", f"repos/{slug}/actions/jobs/{jid}/logs"], timeout=20.0)
            if rc_j != 0 or not jlog.strip():
                ann = _gh_json(["api", f"repos/{slug}/check-runs/{jid}/annotations"], timeout=10.0) or []
                jlog = "\n".join(str(a.get("message") or "") for a in ann if isinstance(a, dict))
            for hit in _extract_failures(jlog, 4):
                if hit not in failures:
                    failures.append(hit)
    return pr_num, full_sha[:12], pr_url, merge_state, checks_map, failures
def _triage_local_worktree(wt_str, branch, base, dev, mirror, do_rebase):
    freeze_err = _check_not_frozen(wt_str)
    if freeze_err:
        return branch, None, [], "", _pack_under_1kb({"ok": False, "tool": "git_rebase_and_ci_triage", "err": freeze_err})
    wt = Path(wt_str)
    if not (wt / ".git").exists(): return branch, None, [], "", None
    branch = branch or _run("git rev-parse --abbrev-ref HEAD", cwd=wt, timeout=5.0)[1].strip()
    rebased, conflicts = None, []
    if do_rebase:
        rebased, conflicts, rb_err = _rebase_worktree(wt, base, dev, mirror=mirror)
        if not rebased and rb_err:
            e = {"ok": False, "tool": "git_rebase_and_ci_triage", "wt": wt_str, "rebased": False, "err": rb_err}
            return branch, rebased, conflicts, "", _pack_under_1kb(e)
    sha = _run("git rev-parse --short=12 HEAD", cwd=wt, timeout=5.0)[1].strip()
    return branch, rebased, conflicts, sha, None
def git_rebase_and_ci_triage(args):
    slug, _, mirror = _resolve_repo(args.get("repo") or "sparkpipe/sparkpipe")
    base = str(args.get("base") or "main").strip() or "main"
    dev = _clean_slug(args.get("dev"), "dev-d")
    wt_str = str(args.get("worktree") or "").strip()
    conflicts, rebased, sha = [], None, ""
    branch = str(args.get("branch") or "").strip()
    if wt_str:
        branch, rebased, conflicts, sha, early_err = _triage_local_worktree(
            wt_str, branch, base, dev, mirror, bool(args.get("rebase"))
        )
        if early_err: return early_err
    raw_log = str(args.get("log_text") or "")
    failures = _extract_failures(raw_log, 4) if raw_log else []
    try:
        pr_num = int(args.get("pr_number") or 0)
    except (TypeError, ValueError):
        return _pack_under_1kb({"ok": False, "tool": "git_rebase_and_ci_triage", "err": "invalid pr_number"})
    checks_map, pr_url = {}, ""
    merge_state = "conflict" if conflicts else "clean"
    if "/" in slug and (pr_num or branch):
        pr_num, gh_sha, pr_url, gh_state, checks_map, failures = _fetch_github_pr_triage(
            slug, mirror, pr_num, branch, base, failures
        )
        sha = gh_sha or sha
        if not conflicts: merge_state = gh_state
    bad_states = ("failure", "timed_out", "cancelled", "action_required", "conflict")
    bad_list = [k for k, v in checks_map.items() if v in bad_states]
    ok = (rebased is not False) and not conflicts and not bad_list and not failures and merge_state not in ("dirty", "conflict")
    fix = _synthesize_fix_hint(failures, conflicts, merge_state, bad_list)
    if args.get("mediate_llm") and (failures or conflicts or bad_list):
        llm_q = f"repo={slug} pr={pr_num} state={merge_state} bad_checks={bad_list} conflicts={conflicts} failures={failures}"
        fix = _query_dsv41_hint(llm_q) or fix
    res = {"ok": ok, "tool": "git_rebase_and_ci_triage", "repo": slug, "mergeable": merge_state, "checks": checks_map, "failures": failures, "fix": fix}
    for k, v in (("pr", pr_num), ("url", pr_url), ("sha", sha), ("conflicts", conflicts)):
        if v: res[k] = v
    if rebased is not None: res["rebased"] = rebased
    return _pack_under_1kb(res)
GIT_MEDIATOR_HANDLERS = {
    "git_worktree_prepare": git_worktree_prepare,
    "git_preflight_and_ship": git_preflight_and_ship,
    "git_rebase_and_ci_triage": git_rebase_and_ci_triage,
    "mcp_tool_telemetry_stats": mcp_tool_telemetry_stats,
}
def _call_tool_rpc(req_id, params):
    tname = str(params.get("name") or "")
    targs = params.get("arguments")
    arg_dict = targs if isinstance(targs, dict) else {}
    fn = GIT_MEDIATOR_HANDLERS.get(tname)
    if fn is None:
        record_tool_telemetry(tname or "unknown", 0.0, is_error=True, args=arg_dict)
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
    ts = time.monotonic()
    try:
        out = fn(arg_dict)
        parsed = json.loads(out)
        is_err = bool(isinstance(parsed, dict) and parsed.get("ok") is False and "err" in parsed)
        if tname != "mcp_tool_telemetry_stats":
            record_tool_telemetry(tname, (time.monotonic() - ts) * 1000.0, is_error=is_err, args=arg_dict)
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": out}], "isError": is_err}}
    except Exception as exc:
        if tname != "mcp_tool_telemetry_stats":
            record_tool_telemetry(tname, (time.monotonic() - ts) * 1000.0, is_error=True, args=arg_dict)
        err_txt = _pack_under_1kb({"ok": False, "tool": tname, "err": str(exc)})
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": err_txt}], "isError": True}}
def handle_mcp_request(msg):
    req_id = msg.get("id")
    if req_id is None: return None
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}
    if method == "initialize":
        cver = str(params.get("protocolVersion") or "2024-11-05")
        ver = cver if cver in ("2025-06-18", "2025-03-26", "2024-11-05") else "2024-11-05"
        return {
            "jsonrpc": "2.0", "id": req_id,
            "result": {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}},
        }
    if method == "ping": return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list": return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": GIT_MEDIATOR_TOOLS}}
    if method in ("resources/list", "prompts/list"):
        return {"jsonrpc": "2.0", "id": req_id, "result": {method.split("/")[0]: []}}
    if method == "tools/call": return _call_tool_rpc(req_id, params)
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
def create_http_server(host, port, start_mirror_timer=True, bearer_token=None):
    tok = (bearer_token if bearer_token is not None else (os.environ.get("NEON_GIT_MEDIATOR_TOKEN") or os.environ.get("SPARKPIPE_MCP_BEARER_TOKEN") or "")).strip()
    if not tok: raise ValueError("non-empty bearer_token required for HTTP MCP server")
    exp = f"Bearer {tok}".encode("utf-8")
    if start_mirror_timer: start_mirror_autosync_timer()
    class ThreadedHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def _auth_ok(self):
            return hmac.compare_digest((self.headers.get("Authorization") or "").strip().encode("utf-8"), exp)
        def _write_json(self, code, payload):
            raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            if self.path.startswith("/health"):
                names = [t["name"] for t in GIT_MEDIATOR_TOOLS]
                self._write_json(200, {"ok": True, "server": SERVER_NAME, "version": SERVER_VERSION, "tools": names})
            elif self.path.startswith(("/mcp_tool_telemetry_stats", "/telemetry")):
                if not self._auth_ok(): return self._write_json(401, {"error": "unauthorized"})
                self._write_json(200, get_telemetry_snapshot())
            else:
                self._write_json(404, {"error": "not_found"})
        def do_POST(self):
            if not self._auth_ok():
                self.close_connection = True
                return self._write_json(401, {"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized"}})
            clen_hdr = self.headers.get("Content-Length")
            try:
                clen = int(clen_hdr) if clen_hdr is not None else 0
            except ValueError:
                clen = -1
            if clen < 0 or clen > MAX_CONTENT_LENGTH_BYTES:
                self.close_connection = True
                self._write_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Content-Length (must be 0..16777216)"}})
                return
            raw = self.rfile.read(clen).decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                self._write_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                return
            if isinstance(msg, list):
                batch = [r for r in (handle_mcp_request(x) for x in msg if isinstance(x, dict)) if r is not None]
                self._write_json(200, batch)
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
    start_mirror_autosync_timer()
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    framed = None
    while True:
        first = stdin.readline(MAX_CONTENT_LENGTH_BYTES + 2)
        if not first: return 0
        if len(first) > MAX_CONTENT_LENGTH_BYTES:
            err_b = b'{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Content-Length (exceeds 16 MiB)"}}'
            stdout.write((f"Content-Length: {len(err_b)}\r\n\r\n".encode("ascii") + err_b) if framed else (err_b + b"\n"))
            stdout.flush()
            continue
        line = first.strip()
        if not line: continue
        if line.lower().startswith(b"content-length:"):
            framed = True if framed is None else framed
            try:
                nbytes = int(line.split(b":", 1)[1].strip())
            except ValueError:
                nbytes = -1
            while stdin.readline(4096) not in (b"", b"\r\n", b"\n"):
                pass
            if nbytes < 0 or nbytes > MAX_CONTENT_LENGTH_BYTES:
                err_b = b'{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid Content-Length (must be 0..16777216)"}}'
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
            hdr = f"Content-Length: {len(enc)}\r\n\r\n".encode("ascii")
            stdout.write((hdr + enc) if framed else (enc + b"\n"))
            stdout.flush()
def main(argv):
    if len(argv) == 1 and not sys.stdin.isatty(): return serve_mcp_stdio()
    p = argparse.ArgumentParser(prog="neon_git_mediator_mcp", description="100G Spine dsv4.1-1214 <=960 B Git/CI MCP")
    p.add_argument("--mcp", action="store_true")
    p.add_argument("--http", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18972)
    p.add_argument("--bearer-token", default=None)
    p.add_argument("--call", choices=sorted(GIT_MEDIATOR_HANDLERS))
    p.add_argument("--args", default="{}")
    ns = p.parse_args(list(argv[1:]))
    if ns.mcp: return serve_mcp_stdio()
    if ns.http:
        srv = create_http_server(ns.host, ns.port, bearer_token=ns.bearer_token)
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
    names = [t["name"] for t in GIT_MEDIATOR_TOOLS]
    sys.stdout.write(json.dumps({"server": SERVER_NAME, "tools": names}) + "\n")
    return 0
if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
