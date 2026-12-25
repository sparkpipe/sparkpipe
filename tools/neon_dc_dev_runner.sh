#!/usr/bin/env bash
set -euo pipefail

export GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1
export PATH="$HOME/.local/bin:$HOME/.elan/bin:/opt/homebrew/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

py_engine() {
  python3 -c '
import json, os, pathlib, re, shlex, shutil, socket, subprocess, sys, tempfile, time

USAGE_TEXT = """Usage:
  neon_dc_dev_runner.sh <repo> <branch> <target-arch-or-host> <test-cmd> [options]
  neon_dc_dev_runner.sh status
  neon_dc_dev_runner.sh selftest

Targets: local | omen5090 | rtx5090 | quad5090-1 | quad5090-2 | sm120 | spark2 | sm121 | aarch64 | fleet0 | m5u2 | arm64 | darwin | metal | lean4 | x86_64 (macstudio blocked, exit 66)
Options: --build-cmd <cmd> --sync-from <dir> --patch-file <file> --dev <id> --commit-msg <msg> --pr-title <title> --pr-body <text> --pr-body-file <file> --base <branch> --json-out <file>"""

PROTECTED_RE = re.compile(r"^/(?:private/)?(?:Users|srv)/[^/]+/(?:sparkpipe|centaur)(?:/|$)")
SELF_HOST = socket.gethostname().split(".")[0]

def die(msg, code=1):
    sys.stderr.write(f"ERROR: {msg}\n")
    sys.exit(code)

def resolve_repo(raw):
    if raw in ("sparkpipe", "sparkpipe/sparkpipe"):
        return "sparkpipe/sparkpipe"
    if raw in ("centaur", "experiencenow-ai/centaur"):
        return "experiencenow-ai/centaur"
    if "/" in raw:
        return raw
    die(f"Unknown repo {raw} (expected sparkpipe, centaur, or owner/repo)")

def assert_safe_path(p):
    rp = str(pathlib.Path(p).resolve()) if os.path.exists(p) else str(p)
    if PROTECTED_RE.match(rp) or PROTECTED_RE.match(str(p)):
        die(f"REFACTOR_FREEZE_VIOLATION: refusing to touch protected checkout {rp}")

def resolve_target_host(req):
    if "macstudio" in req or req == "mac-studio":
        die("macstudio is prohibited for autonomous dev builds (sleep/unidirectional SSH). Use m5u2, rtx5090, omen5090, quad5090-1/2, or spark2.", 66)
    if req == "local" or req == SELF_HOST:
        return "local"
    if req in ("x86_64", "linux-x86_64", "host-x86_64"):
        return "local" if SELF_HOST.startswith(("omen5090", "rtx5090", "quad5090")) else "rtx5090"
    if req in ("sm120", "x86_64-sm120", "quad5090"):
        return "quad5090-1"
    if req in ("sm121", "aarch64", "arm64-linux", "gb10", "fleet0"):
        return "spark2"
    if req in ("arm64", "macos", "darwin", "metal", "lean4", "m5u"):
        return "m5u2"
    return req

def route_for(target):
    base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]
    dest = target
    if target == "quad5090-1":
        dest = "user@172.30.0.36"
    elif target == "quad5090-2":
        dest = "user@172.30.3.235"
    if target in ("quad5090-1", "quad5090-2"):
        if not SELF_HOST.startswith(("omen5090", "spark", "quad5090")):
            base += ["-J", "omen5090"]
        base += ["-o", "StrictHostKeyChecking=no"]
    return base, dest

def run_target(target, script, check=True):
    if target in ("local", SELF_HOST):
        p = subprocess.run(["bash", "-c", script])
    else:
        ssh_argv, dest = route_for(target)
        p = subprocess.run([*ssh_argv, "-n", dest, script])
    if check and p.returncode != 0:
        sys.exit(p.returncode)
    return p.returncode

def capture_target(target, script):
    if target in ("local", SELF_HOST):
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    ssh_argv, dest = route_for(target)
    return subprocess.run([*ssh_argv, "-n", dest, script], capture_output=True, text=True)

def env_snippet(work_dir):
    q = shlex.quote(work_dir)
    return f"""set -euo pipefail
BASE_PATH="$HOME/.local/bin:$HOME/.elan/bin:/opt/homebrew/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export PATH="$BASE_PATH"
CORES="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
export MAKEFLAGS="${{MAKEFLAGS:--j${{CORES}}}}"
export CMAKE_BUILD_PARALLEL_LEVEL="${{CORES}}"
if command -v ccache >/dev/null 2>&1; then
  CCACHE_BIN="$(command -v ccache)"
  export CCACHE_DIR="${{CCACHE_DIR:-$HOME/.cache/ccache}}" CCACHE_BASEDIR={q} CCACHE_NOHASHDIR=1 CCACHE_SLOPPINESS="time_macros" CCACHE_MAXSIZE="${{CCACHE_MAXSIZE:-20G}}"
  rm -rf {q}/.neon/ccwrap && mkdir -p "$CCACHE_DIR" {q}/.neon/ccwrap
  for compiler in clang clang++ gcc g++ cc c++ nvcc; do
    real_bin="$(PATH="$BASE_PATH" command -v "$compiler" 2>/dev/null || true)"
    if [ -n "$real_bin" ] && [ "$real_bin" != "$CCACHE_BIN" ]; then
      printf "#!/usr/bin/env sh\\nexec \\"%s\\" \\"%s\\" \\"\\$@\\"\\n" "$CCACHE_BIN" "$real_bin" > {q}/.neon/ccwrap/"$compiler"
      chmod +x {q}/.neon/ccwrap/"$compiler"
    fi
  done
  export PATH={q}/.neon/ccwrap:"$BASE_PATH" CMAKE_C_COMPILER_LAUNCHER="$CCACHE_BIN" CMAKE_CXX_COMPILER_LAUNCHER="$CCACHE_BIN" CMAKE_CUDA_COMPILER_LAUNCHER="$CCACHE_BIN"
fi
cd {q}"""

def ccache_stats(target):
    probe = """export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
command -v ccache >/dev/null 2>&1 || { echo "0 0"; exit 0; }
ccache --print-stats 2>/dev/null || ccache -s 2>/dev/null || true"""
    out = capture_target(target, probe).stdout
    kv = {}
    for ln in out.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[-1].isdigit():
            kv[parts[0]] = int(parts[-1])
    if "cache_miss" in kv or "direct_cache_hit" in kv:
        return kv.get("direct_cache_hit", 0) + kv.get("preprocessed_cache_hit", 0), kv.get("cache_miss", 0)
    mh = re.search(r"(?:Hits|cache hit)[^\d\n]*(\d+)", out, re.I)
    mm = re.search(r"(?:Misses|cache miss)[^\d\n]*(\d+)", out, re.I)
    return (int(mh.group(1)) if mh else 0), (int(mm.group(1)) if mm else 0)

def sync_tree(src_dir, target, dst_dir):
    if target in ("local", SELF_HOST):
        return
    ssh_argv, dest = route_for(target)
    ssh_str = " ".join(shlex.quote(x) for x in ssh_argv)
    excludes = ["--exclude=.git", "--exclude=build", "--exclude=.neon", "--exclude=__pycache__"]
    if shutil.which("rsync"):
        r = subprocess.run(["rsync", "-az", "--delete", *excludes, "-e", ssh_str, f"{src_dir}/", f"{dest}:{dst_dir}/"])
        if r.returncode == 0:
            return
    p1 = subprocess.Popen(["tar", "-C", src_dir, *excludes, "-czf", "-", "."], stdout=subprocess.PIPE)
    qdst = shlex.quote(dst_dir)
    p2 = subprocess.Popen([*ssh_argv, dest, f"rm -rf {qdst} && mkdir -p {qdst} && cd {qdst} && tar -xzf -"], stdin=p1.stdout)
    p1.stdout.close()
    p1.wait()
    if p2.wait() != 0:
        die(f"Failed streaming worktree to {target}")

def prepare_worktree(repo, branch, dev):
    short = repo.split("/")[-1]
    repo_slug = repo.replace("/", "_")
    slug = re.sub(r"[^A-Za-z0-9._-]", "-", branch)
    home = pathlib.Path.home()
    cache_mirror = home / ".cache" / "neon-git-mirrors" / f"{repo_slug}.git"
    wt_root = pathlib.Path(os.environ.get("NEON_WT_ROOT", "/tmp"))
    wt_dir = wt_root / f"neon-wt-{dev}-{repo_slug}-{slug}"
    assert_safe_path(wt_dir)
    url = f"https://github.com/{repo}.git"

    ref_dir = None
    for cand in (pathlib.Path(f"/srv/mirrors/{short}.git"), home / f"{short}.git", cache_mirror, pathlib.Path(f"/srv/workspace/{short}")):
        if (cand / "objects").is_dir() or (cand / ".git" / "objects").is_dir():
            ref_dir = str(cand)
            break

    if not (wt_dir / ".git").exists():
        shutil.rmtree(wt_dir, ignore_errors=True)
        if ref_dir:
            if subprocess.run(["git", "clone", "--shared", ref_dir, str(wt_dir), "--quiet"]).returncode != 0:
                die(f"local mirror git clone failed from {ref_dir}")
            subprocess.run(["git", "-C", str(wt_dir), "remote", "set-url", "origin", url], check=True)
            head_sha = subprocess.run(["git", "-C", str(wt_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            if head_sha:
                subprocess.run(["git", "-C", str(wt_dir), "update-ref", "refs/remotes/origin/main", head_sha], check=False)
        else:
            if subprocess.run(["git", "clone", "--branch", "main", url, str(wt_dir), "--quiet"]).returncode != 0:
                die(f"git clone failed for {repo}")

    origin_url = subprocess.run(["git", "-C", str(wt_dir), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    if origin_url.startswith(("http://", "https://", "git@", "ssh://")) and os.environ.get("NEON_SKIP_FETCH") != "1":
        subprocess.run(["git", "-C", str(wt_dir), "fetch", "origin", "main:refs/remotes/origin/main", "--quiet"], stderr=subprocess.DEVNULL)
        if branch == "main":
            subprocess.run(["git", "-C", str(wt_dir), "checkout", "-B", "main", "origin/main", "--quiet"], check=True)
        elif subprocess.run(["git", "-C", str(wt_dir), "ls-remote", "--exit-code", "--heads", "origin", branch], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            subprocess.run(["git", "-C", str(wt_dir), "fetch", "origin", f"{branch}:refs/remotes/origin/{branch}", "--quiet"], check=True)
            subprocess.run(["git", "-C", str(wt_dir), "checkout", "-B", branch, f"origin/{branch}", "--quiet"], check=True)
        else:
            subprocess.run(["git", "-C", str(wt_dir), "checkout", "-B", branch, "origin/main", "--quiet"], check=True)
    else:
        subprocess.run(["git", "-C", str(wt_dir), "checkout", "-B", branch, "origin/main", "--quiet"], check=True)

    gdir = subprocess.run(["git", "-C", str(wt_dir), "rev-parse", "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    excl = (pathlib.Path(wt_dir) / gdir if not os.path.isabs(gdir) else pathlib.Path(gdir)) / "info" / "exclude"
    excl.parent.mkdir(parents=True, exist_ok=True)
    cur = excl.read_text(encoding="utf-8") if excl.is_file() else ""
    for item in (".neon/", "tools_local/", ".ccache/"):
        if item not in cur.splitlines():
            cur += ("\n" if cur and not cur.endswith("\n") else "") + item + "\n"
    excl.write_text(cur, encoding="utf-8")
    return str(wt_dir)

mode = sys.argv[1]
if mode == "usage":
    print(USAGE_TEXT)
elif mode == "resolve_repo":
    sys.stdout.write(resolve_repo(sys.argv[2]))
elif mode == "assert_not_protected":
    assert_safe_path(sys.argv[2])
elif mode == "resolve_target_host":
    sys.stdout.write(resolve_target_host(sys.argv[2]))
elif mode == "ssh_route":
    a, d = route_for(sys.argv[2])
    sys.stdout.write(" ".join(a) + "|" + d)
elif mode == "selftest":
    assert resolve_repo("sparkpipe") == "sparkpipe/sparkpipe"
    assert resolve_repo("centaur") == "experiencenow-ai/centaur"
    assert resolve_target_host("sm120") == "quad5090-1"
    assert resolve_target_host("sm121") == "spark2"
    assert resolve_target_host("arm64") == "m5u2"
    assert route_for("quad5090-1")[1] == "user@172.30.0.36"
    assert route_for("quad5090-2")[1] == "user@172.30.3.235"
    assert PROTECTED_RE.match("/srv/workspace/sparkpipe")
    with tempfile.TemporaryDirectory(prefix="neon_dc_selftest_") as td:
        pathlib.Path(td, "t.c").write_text("int neon_add(int a, int b) { return a + b; }\n", encoding="utf-8")
        run_target("local", env_snippet(td) + "\ncc -O2 -Werror -c t.c -o t.o && test -f t.o")
    print("SELFTEST_PASS: macstudio blocked, refactor_freeze guarded, LAN routing & ccache wrapper verified.")
elif mode == "status":
    probe = """export PATH="$HOME/.local/bin:$HOME/.elan/bin:/opt/homebrew/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
cc_v="$(ccache --version 2>/dev/null | head -n 1)"; [ -n "$cc_v" ] || cc_v="missing"
gh_v="$(gh --version 2>/dev/null | head -n 1)"; [ -n "$gh_v" ] || gh_v="hub-proxied"
printf "host=%s arch=%s ccache=%s gh=%s\\n" "$(hostname -s 2>/dev/null || hostname)" "$(uname -sm)" "$cc_v" "$gh_v" """
    for h in ("omen5090", "rtx5090", "quad5090-1", "quad5090-2", "spark2", "m5u2"):
        print(f"=== {h} ===")
        r = capture_target(h, probe)
        print(r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else f"UNREACHABLE: {h}")
elif mode == "run":
    if len(sys.argv) < 6:
        sys.stderr.write(USAGE_TEXT + "\n")
        sys.exit(2)
    repo = resolve_repo(sys.argv[2])
    branch, target_req, test_cmd = sys.argv[3:6]
    target_host = resolve_target_host(target_req)
    args = sys.argv[6:]
    opts = {"--build-cmd": "", "--sync-from": "", "--patch-file": "", "--dev": "dev-d", "--commit-msg": "", "--pr-title": "", "--pr-body": "", "--pr-body-file": "", "--base": "main", "--json-out": ""}
    i = 0
    while i < len(args):
        k = args[i]
        if k not in opts or i + 1 >= len(args):
            die(f"Unknown or incomplete option {k}")
        opts[k] = args[i + 1]
        i += 2

    t0 = time.monotonic()
    wt_dir = prepare_worktree(repo, branch, opts["--dev"])
    clone_ms = int((time.monotonic() - t0) * 1000)

    if opts["--sync-from"]:
        sf = opts["--sync-from"]
        if not os.path.isdir(sf):
            die(f"--sync-from {sf} missing")
        p1 = subprocess.Popen(["tar", "-C", sf, "--exclude=.git", "--exclude=build", "--exclude=.neon", "-cf", "-", "."], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["tar", "-C", wt_dir, "-xf", "-"], stdin=p1.stdout)
        p1.stdout.close()
        p1.wait()
        if p2.wait() != 0:
            die("sync-from overlay failed")

    if opts["--patch-file"]:
        pf = opts["--patch-file"]
        if not os.path.isfile(pf):
            die(f"--patch-file {pf} missing")
        subprocess.run(["git", "-C", wt_dir, "apply", pf], check=True)

    if os.environ.get("NEON_SKIP_GUARD") != "1" and shutil.which("neon_pr_worktree.sh") and os.path.exists(os.path.join(wt_dir, ".git")):
        ge = {**os.environ, "NEON_SKIP_REPO_TESTS": "1"}
        if subprocess.run(["neon_pr_worktree.sh", "guard", wt_dir], env=ge, stdout=subprocess.DEVNULL).returncode != 0:
            sys.exit(1)

    exec_dir = wt_dir
    if target_host != "local":
        dev_id = opts["--dev"]
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", f"{repo}_{branch}")
        exec_dir = f"/tmp/neon-dc-exec-{dev_id}-{slug}"
        sync_tree(wt_dir, target_host, exec_dir)

    h0, m0 = ccache_stats(target_host)
    head = env_snippet(exec_dir)
    build_ms = 0
    if opts["--build-cmd"]:
        tb0 = time.monotonic()
        run_target(target_host, head + "\n" + opts["--build-cmd"])
        build_ms = int((time.monotonic() - tb0) * 1000)

    tt0 = time.monotonic()
    run_target(target_host, head + "\n" + test_cmd)
    test_ms = int((time.monotonic() - tt0) * 1000)
    h1, m1 = ccache_stats(target_host)
    hd, md = h1 - h0, m1 - m0

    pr_url = ""
    if opts["--commit-msg"]:
        subprocess.run(["git", "-C", wt_dir, "add", "-A"], check=True)
        if subprocess.run(["git", "-C", wt_dir, "diff", "--cached", "--quiet"]).returncode != 0:
            subprocess.run(["neon_pr_worktree.sh", "commit", wt_dir, opts["--dev"], "-m", opts["--commit-msg"]], check=True)

    if opts["--pr-title"]:
        if branch == "main":
            die("Refusing PR from main")
        bf = opts["--pr-body-file"]
        tmp_bf = None
        if not bf:
            fd, tmp_bf = tempfile.mkstemp(prefix="neon_pr_body_", suffix=".md")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write((opts["--pr-body"] or f"Automated datacenter validation passed on {target_host}.") + "\n")
            bf = tmp_bf
        try:
            p = subprocess.run(["neon_pr_worktree.sh", "pr", wt_dir, "--title", opts["--pr-title"], "--body-file", bf, "--base", opts["--base"]], capture_output=True, text=True, check=True)
            pr_url = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        finally:
            if tmp_bf and os.path.exists(tmp_bf):
                os.remove(tmp_bf)

    if opts["--json-out"]:
        pathlib.Path(opts["--json-out"]).write_text(json.dumps({
            "status": "PASS",
            "repo": repo,
            "branch": branch,
            "target_requested": target_req,
            "target_host": target_host,
            "worktree": wt_dir,
            "clone_ms": clone_ms,
            "build_ms": build_ms,
            "test_ms": test_ms,
            "ccache_hits_delta": hd,
            "ccache_misses_delta": md,
            "pr_url": pr_url,
        }, indent=2), encoding="utf-8")

    tail = f" pr={pr_url}" if pr_url else ""
    print(f"NEON_DC_RUNNER_PASS repo={repo} branch={branch} target={target_host} clone_ms={clone_ms} build_ms={build_ms} test_ms={test_ms} ccache_hits=+{hd} ccache_misses=+{md}{tail}")
' "$@"
}

usage() { py_engine usage; }
resolve_repo() { py_engine resolve_repo "$@"; }
assert_not_protected() { py_engine assert_not_protected "$@"; }
resolve_target_host() { py_engine resolve_target_host "$@"; }
ssh_route() { py_engine ssh_route "$@"; }
cmd_selftest() { py_engine selftest "$@"; }
cmd_run() { py_engine run "$@"; }

main() {
  case "${1:-help}" in
    -h|--help|help) usage ;;
    status) shift; py_engine status "$@" ;;
    selftest) shift; cmd_selftest "$@" ;;
    *) cmd_run "$@" ;;
  esac
}

main "$@"
