#!/usr/bin/env python3
"""Telemetry counters, URL normalizer, and 60s /srv/mirrors auto-sync guard for Spine Git/CI MCP."""
import collections, os, re, socket, subprocess, sys, threading, time
from pathlib import Path

_TOOLS_ROOT = str(Path(__file__).resolve().parents[2])
if _TOOLS_ROOT not in sys.path:
    sys.path.insert(0, _TOOLS_ROOT)
from tool_mediator_pillars import (  # noqa: E402
    mcp_mediator_dispatch_audited,
    mcp_shadow_manager_emit_digest,
    normalize_repo_url,
    quantile_ms as _pct_ms,
)

MIRROR_SYNC_INTERVAL_SEC = 60.0
KNOWN_MIRROR_SLUGS = {"sparkpipe": "sparkpipe/sparkpipe", "centaur": "experiencenow-ai/centaur"}
GH_URL_SLUG_RE = re.compile(r"^(?:https?://github\.com/|git@github\.com:)([^/]+/[^/]+?)(?:\.git)?$", re.I)
_BOOT_MONO = time.monotonic()
_TELEM_LOCK = threading.Lock()
_TELEM_TOOLS = {}
_TELEM_TYPES = {}
_MIRROR_LOCK = threading.Lock()
_MIRROR_LAST_SYNC = {}
_MIRROR_STOP_EVT = None
_MIRROR_STATE = {"running": False, "cycles": 0, "last_sync_ts": 0.0, "synced": []}


def _bump_bucket(table, key, latency_ms, is_error):
    rec = table.get(key)
    if rec is None:
        rec = {"calls": 0, "errors": 0, "lat": collections.deque(maxlen=512)}
        table[key] = rec
    rec["calls"] += 1
    if is_error: rec["errors"] += 1
    rec["lat"].append(max(0.0, float(latency_ms)))

def record_tool_telemetry(tool_name, latency_ms, is_error=False, args=None):
    name = str(tool_name or "unknown").strip() or "unknown"
    a = args if isinstance(args, dict) else {}
    sub = None
    if name == "dsv41_offload_assistant":
        sub = f"dsv41:{str(a.get('role') or 'default').strip()}"
    elif name.startswith("dsv41:"):
        sub = name
    elif a.get("use_dsv41_mediator") is True:
        sub = f"dsv41:mediator:{name}"
    elif name == "git_rebase_and_ci_triage" and a.get("mediate_llm"):
        sub = "dsv41:git_ci_hint"
    with _TELEM_LOCK:
        if not name.startswith("dsv41:"):
            _bump_bucket(_TELEM_TOOLS, name, latency_ms, is_error)
        if sub:
            _bump_bucket(_TELEM_TYPES, sub, latency_ms, is_error)

def reset_tool_telemetry():
    with _TELEM_LOCK:
        _TELEM_TOOLS.clear()
        _TELEM_TYPES.clear()

def _format_bucket_map(table, filt=""):
    out = {}
    for k in sorted(table):
        if filt and filt not in k: continue
        rec = table[k]
        lats = list(rec["lat"])
        out[k] = {
            "calls": rec["calls"], "errors": rec["errors"],
            "p50_ms": _pct_ms(lats, 0.50), "p95_ms": _pct_ms(lats, 0.95),
        }
    return out

def get_telemetry_snapshot(server_name, tool_filter="", include_types=True):
    filt = str(tool_filter or "").strip()
    with _TELEM_LOCK:
        by_tool = _format_bucket_map(_TELEM_TOOLS, filt)
        by_type = _format_bucket_map(_TELEM_TYPES, filt) if include_types else {}
        tot_c = sum(v["calls"] for v in _TELEM_TOOLS.values())
        tot_e = sum(v["errors"] for v in _TELEM_TOOLS.values())
    snap = {
        "ok": True, "tool": "mcp_tool_telemetry_stats", "server": server_name,
        "uptime_s": round(time.monotonic() - _BOOT_MONO, 1),
        "total_calls": tot_c, "total_errors": tot_e, "by_tool": by_tool,
        "mirror_autosync": {
            "cycles": _MIRROR_STATE["cycles"],
            "interval_s": int(MIRROR_SYNC_INTERVAL_SEC),
            "running": _MIRROR_STATE["running"],
        },
    }
    if include_types: snap["dsv41_by_type"] = by_type
    return snap

def _gh_bin_path():
    cand = str(Path.home() / ".local" / "bin" / "gh")
    return cand if os.path.isfile(cand) else "gh"

def _gh_reachable():
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1": return False
    try:
        with socket.create_connection(("github.com", 443), timeout=0.5):
            return True
    except OSError:
        return False

def _mirror_git(args, timeout=15.0):
    lbin = str(Path.home() / ".local" / "bin")
    env = {
        **os.environ, "PATH": f"{lbin}:/usr/local/bin:/usr/bin:/bin:{os.environ.get('PATH', '')}",
        "GIT_TERMINAL_PROMPT": "0", "GH_PROMPT_DISABLED": "1",
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*",
    }
    try:
        p = subprocess.run(["git", *args], env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except (subprocess.TimeoutExpired, OSError):
        return -9, ""

def _mirror_upstream_url(mirror, remote_url=""):
    cand = normalize_repo_url(remote_url)
    if not cand or str(mirror.resolve()) == cand:
        _, cfg_u = _mirror_git([f"--git-dir={mirror}", "config", "--get", "remote.origin.url"], timeout=2.0)
        cand = normalize_repo_url(cfg_u)
    if not cand:
        slug = KNOWN_MIRROR_SLUGS.get(mirror.stem.lower())
        if slug: cand = f"https://github.com/{slug}.git"
    return cand

def refresh_mirror_if_stale(mirror, remote_url="", max_age_sec=MIRROR_SYNC_INTERVAL_SEC, force=False):
    if mirror is None or not (mirror / "objects").is_dir(): return False
    if os.environ.get("NEON_OFFLINE_MIRROR") == "1": return False
    key = str(mirror.resolve())
    stamp = mirror / ".neon_autosync_ts"
    now_wall = time.time()
    if not force:
        last_mem = _MIRROR_LAST_SYNC.get(key, 0.0)
        last_disk = stamp.stat().st_mtime if stamp.is_file() else 0.0
        if (now_wall - max(last_mem, last_disk)) < max_age_sec: return False
    up_url = _mirror_upstream_url(mirror, remote_url)
    if not up_url or up_url == key: return False
    is_gh = up_url.startswith(("https://github.com/", "http://github.com/", "git@github.com:"))
    if is_gh and not _gh_reachable(): return False
    with _MIRROR_LOCK:
        if not force and (time.time() - _MIRROR_LAST_SYNC.get(key, 0.0)) < max_age_sec:
            return False
        args = []
        gh_hosts = (Path.home() / ".config/gh/hosts.yml").is_file()
        has_auth = bool(os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or gh_hosts)
        if up_url.startswith("https://github.com/") and has_auth:
            args.extend(["-c", f"credential.helper=!{_gh_bin_path()} auth git-credential"])
        fspec = "+refs/heads/main:refs/heads/main" if is_gh else "+refs/heads/*:refs/heads/*"
        args.extend([f"--git-dir={mirror}", "fetch", "--prune", up_url, fspec])
        rc, _ = _mirror_git(args, timeout=15.0)
        if rc == 0:
            ts = time.time()
            _MIRROR_LAST_SYNC[key] = ts
            try:
                stamp.write_text(f"{ts:.3f}\n", encoding="utf-8")
            except OSError:
                pass
            return True
    return False

def sync_all_mirrors(mirror_root=None, force=False):
    root = Path(mirror_root or os.environ.get("NEON_MIRROR_ROOT") or "/srv/mirrors")
    synced = []
    if root.is_dir():
        for cand in sorted(root.glob("*.git")):
            if (cand / "objects").is_dir() and refresh_mirror_if_stale(cand, force=force):
                synced.append(cand.name)
    _MIRROR_STATE["cycles"] += 1
    _MIRROR_STATE["last_sync_ts"] = time.time()
    _MIRROR_STATE["synced"] = synced
    return synced

def start_mirror_autosync_timer(interval_sec=MIRROR_SYNC_INTERVAL_SEC, mirror_root=None):
    global _MIRROR_STOP_EVT
    if os.environ.get("NEON_DISABLE_MIRROR_TIMER") == "1": return None
    if _MIRROR_STOP_EVT is not None and not _MIRROR_STOP_EVT.is_set() and _MIRROR_STATE["running"]:
        return _MIRROR_STOP_EVT
    stop_evt = threading.Event()
    _MIRROR_STOP_EVT = stop_evt
    _MIRROR_STATE["running"] = True
    wait_s = max(0.05, float(interval_sec))
    def _loop():
        try:
            while not stop_evt.is_set():
                sync_all_mirrors(mirror_root=mirror_root, force=False)
                if stop_evt.wait(wait_s): break
        finally:
            _MIRROR_STATE["running"] = False
    threading.Thread(target=_loop, name="neon-mirror-autosync", daemon=True).start()
    return stop_evt
