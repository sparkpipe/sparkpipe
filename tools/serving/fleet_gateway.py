import argparse
import asyncio
import grp
import hmac
import json
import math
import os
import posixpath
import re
import shlex
import signal
import stat
import sys
import time
from pathlib import Path, PurePosixPath

import aiohttp
from aiohttp import web

NODE_STATUS = (
    "echo uptime_s=$(cut -d. -f1 /proc/uptime); "
    "echo load=$(cut -d' ' -f1-3 /proc/loadavg); "
    "echo mem_available_gib=$(awk '/MemAvailable/ {printf \"%.1f\", $2 / 1048576}' /proc/meminfo); "
    "echo root_disk_used=$(df -P / | awk 'NR == 2 {print $5}'); "
    "nvidia-smi --query-gpu=clocks.gr,utilization.gpu,temperature.gpu,memory.used,power.draw --format=csv,noheader 2>/dev/null | sed 's/^/gpu=/'; "
    "ps -eo pcpu=,comm= --sort=-pcpu | head -5 | sed 's/^ */top=/'"
)
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\b([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|MASTER_KEY)[A-Z0-9_]*)\s*([=:])\s*\S+"),
)
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
CHAT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{7,127}$")
SAFE_PROPERTY = re.compile(r"^[A-Za-z0-9=_%./{}~@ -]+$")
ROOT_CAND = re.compile(r"\$HOME/([^\s;&|]+/root)(?:/|\s|$)")
ENGINE_REL_OK = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/root/logs$")
ENGINE_LOG_PY = (
    "import sys\nfrom pathlib import Path\n"
    "h = Path.home().resolve()\nd = (h / sys.argv[1]).resolve()\n"
    "if h not in d.parents or not d.is_dir(): sys.exit(0)\n"
    "fs = [p for p in d.glob('residentd-*.log') if not p.is_symlink() and p.is_file() and p.resolve().parent == d]\n"
    "if not fs: sys.exit(0)\n"
    "p = max(fs, key=lambda x: x.stat().st_mtime_ns)\n"
    "with p.open('rb') as f:\n"
    "    f.seek(0, 2); sz = f.tell(); f.seek(max(0, sz - 4194304))\n"
    "    ls = f.read().decode('utf-8', 'replace').splitlines()[-int(sys.argv[2]):]\n"
    "for x in ls: print(x)\n"
)


def canonical_engine_log_rel(node_start):
    m = ROOT_CAND.search(node_start) if isinstance(node_start, str) else None
    if not m or not re.fullmatch(r"[A-Za-z0-9_./-]+", m.group(1)):
        return None
    if ".." in PurePosixPath(m.group(1)).parts:
        return None
    norm = posixpath.normpath(m.group(1)) + "/logs"
    return norm if ENGINE_REL_OK.fullmatch(norm) else None


def valid_approver(val):
    return isinstance(val, str) and bool(val) and val == val.strip() and not any(c in val for c in "\r\n\x00")
DEFAULT_ALLOWED_COMMANDS = frozenset({
    "cat", "cp", "cut", "date", "df", "dmesg", "du", "echo", "egrep", "env",
    "ethtool", "false", "fgrep", "free", "grep", "gzip", "head", "hostname",
    "ibstat", "ibv_devinfo", "id", "ip", "journalctl", "less", "ls", "lsblk",
    "lscpu", "lspci", "md5sum", "mkdir", "mlxconfig", "mv", "nice", "nohup",
    "nvidia-smi", "pgrep", "ping", "printf", "ps", "pwd", "rdma",
    "sha256sum", "sleep", "sort", "ss", "stat", "tail", "tee", "test", "time",
    "timeout", "top", "touch", "tr", "true", "uname", "uniq", "uptime", "wc",
    "whoami", "zstd", "[",
})
SHELL_KEYWORDS = frozenset({"if", "then", "elif", "else", "fi", "for", "in", "do", "done", "while", "until", "case", "esac", "!"})
TRANSPARENT_WRAPPERS = frozenset({"env", "nice", "nohup", "time", "timeout"})
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
SUBSHELL_SUBST = re.compile(r"(?:`|\$\(|<\(|>\()")


def validate_command_allowlist(command, allowed, depth=0):
    if not isinstance(command, str) or any(c in command for c in "\r\n\x00"):
        return "newlines and control characters are not allowed"
    if depth > 4:
        return "nested shell depth exceeded"
    if SUBSHELL_SUBST.search(command):
        return "command substitution is not allowed"
    sanitized = re.sub(r"\b\d*>&\d+\b|\b\d*>&-|&>", " ", command)
    lex = shlex.shlex(sanitized, posix=True, punctuation_chars=";&|()")
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError:
        return "malformed shell quoting"
    expect_cmd = True
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if set(tok) <= set(";&|()"):
            expect_cmd = True
            i += 1
            continue
        if not expect_cmd:
            i += 1
            continue
        if ASSIGNMENT.match(tok) or tok in SHELL_KEYWORDS:
            if tok in ("for", "case") and i + 1 < len(tokens):
                i += 2
                continue
            i += 1
            continue
        prog = os.path.basename(tok)
        if not prog or prog not in allowed:
            return f"subcommand {prog or tok!r} is not in the fixed allowlist"
        if "/" in tok and tok not in ("/bin/" + prog, "/usr/bin/" + prog, "/sbin/" + prog, "/usr/sbin/" + prog):
            return f"subcommand path {tok!r} is not in a trusted system directory"
        if prog == "env":
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                flag = tokens[i]
                if flag in ("-i", "-0"):
                    i += 1
                elif flag == "-u":
                    if i + 1 >= len(tokens) or set(tokens[i + 1]) <= set(";&|()"):
                        return "env -u requires a variable name"
                    i += 2
                else:
                    return f"env flag {flag!r} is not allowed"
            continue
        if prog in TRANSPARENT_WRAPPERS:
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                flag = tokens[i]
                i += 1
                if prog in ("nice", "timeout") and flag in ("-n", "-k", "-s") and i < len(tokens):
                    i += 1
            if prog == "timeout" and i < len(tokens) and not set(tokens[i]) <= set(";&|()"):
                i += 1
            continue
        if prog in ("bash", "sh"):
            j, has_c = i + 1, False
            while j < len(tokens) and not set(tokens[j]) <= set(";&|()"):
                if tokens[j] == "-c" or (tokens[j].startswith("-") and not tokens[j].startswith("--") and "c" in tokens[j][1:]):
                    if j + 1 >= len(tokens):
                        return "missing -c script argument"
                    nested = validate_command_allowlist(tokens[j + 1], allowed, depth + 1)
                    if nested is not None:
                        return nested
                    has_c = True
                    break
                j += 1
            if not has_c:
                return "shell execution requires inline -c script"
        expect_cmd = False
        i += 1
    return None



def read_token(path):
    mode = os.stat(path).st_mode & 0o777
    if mode & 0o077:
        raise SystemExit(f"fleet_gateway: {path} has mode {mode:o}; a token file must be readable by its owner only")
    token = Path(path).read_text().strip()
    if len(token) < 32:
        raise SystemExit(f"fleet_gateway: the token in {path} must be at least 32 characters")
    return token


def seconds_of(value, default, ceiling):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(value)
    number = float(value)
    if not math.isfinite(number) or number < 1:
        raise ValueError(value)
    return min(number, ceiling)


async def json_object(request):
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return body if isinstance(body, dict) else None


def redact(text):
    for pattern in SECRET_PATTERNS:
        if pattern.groups == 2:
            text = pattern.sub(lambda match: f"{match.group(1)}{match.group(2)}[redacted]", text)
        else:
            text = pattern.sub("[redacted]", text)
    return text


def clip(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"


class Gateway:
    def __init__(self, config):
        for key in ("token_file", "controller_token_file", "audit_log", "hub", "nodes", "ssh", "status_url", "logs", "logs_dir", "swap_config", "refuse", "refuse_on_nodes"):
            if key not in config:
                raise SystemExit(f"fleet_gateway: the config needs {key}")
        self.token = read_token(config["token_file"])
        controller_token = read_token(config["controller_token_file"])
        self.controller_headers = {"Authorization": "Bearer " + controller_token}
        priv_path = config.get("privileged_token_file")
        self.privileged_token = read_token(priv_path) if priv_path else None
        if self.privileged_token is not None and (
            hmac.compare_digest(self.privileged_token, self.token)
            or hmac.compare_digest(self.privileged_token, controller_token)
        ):
            raise SystemExit("fleet_gateway: privileged_token_file must be cryptographically distinct from token_file and controller_token_file")
        raw_allow = config.get("allowed_commands")
        self.allowed_commands = frozenset(raw_allow) if raw_allow is not None else DEFAULT_ALLOWED_COMMANDS
        self.audit = Path(config["audit_log"])
        self.hub = config["hub"]
        self.nodes = list(config["nodes"])
        self.hosts = [self.hub] + self.nodes
        self.ssh = list(config["ssh"])
        self.status_url = config["status_url"]
        self.logs = dict(config["logs"])
        self.logs_dir = Path(config["logs_dir"])
        self.refuse = [(re.compile(rule["pattern"]), rule["reason"]) for rule in config["refuse"]]
        self.refuse_on_nodes = [(re.compile(rule["pattern"]), rule["reason"]) for rule in config["refuse_on_nodes"]]
        self.max_output = int(config.get("max_output_chars", 20000))
        self.max_output_bytes = int(config.get("max_output_bytes", max(self.max_output * 4, 65536)))
        self.default_timeout = float(config.get("default_timeout_seconds", 60))
        self.max_timeout = float(config.get("max_timeout_seconds", 600))
        self.max_lines = int(config.get("max_log_lines", 500))
        self.sandbox_runner = list(config.get("sandbox_runner") or [])
        self.sandbox_properties = list(config.get("sandbox_properties") or [])
        for prop in self.sandbox_properties:
            if not SAFE_PROPERTY.match(prop):
                raise SystemExit(f"fleet_gateway: sandbox property {prop!r} has characters the remote shell would interpret")
        self.grant_seconds = float(config.get("grant_hours", 8)) * 3600
        self.max_grants = int(config.get("max_grants", 64))
        self.grants = {}
        self.engine_logs = {}
        for model in json.loads(Path(config["swap_config"]).read_text())["models"]:
            rel = canonical_engine_log_rel(model.get("node_start"))
            if rel is not None:
                self.engine_logs[model["id"]] = rel
        self.session = None

    async def start(self, app):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))

    async def stop(self, app):
        await self.session.close()

    def record(self, entry):
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.audit, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a") as handle:
            handle.write(json.dumps(dict(entry, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")

    @web.middleware
    async def authorize(self, request, handler):
        hdr = request.headers.get("Authorization", "").encode()
        is_base = hmac.compare_digest(hdr, f"Bearer {self.token}".encode())
        is_priv = self.privileged_token is not None and hmac.compare_digest(hdr, f"Bearer {self.privileged_token}".encode())
        if not is_base and not is_priv:
            return web.json_response({"error": "unauthorized"}, status=401)
        request["token_role"] = "spec" if is_priv else ("sandbox" if self.privileged_token is not None else "legacy")
        return await handler(request)

    def sandbox_ready(self):
        return bool(self.sandbox_runner and self.sandbox_properties)

    def grant_for(self, chat_id):
        now = time.time()
        for stale in [key for key, grant in self.grants.items() if grant["expires"] <= now]:
            self.grants.pop(stale, None)
        return self.grants.get(chat_id)

    def sandbox_argv(self, host, command, timeout):
        seconds = str(math.ceil(timeout) + 5)
        if host == self.hub:
            home, group = str(Path.home()), grp.getgrgid(os.getgid()).gr_name
            props = [prop.replace("{home}", home).replace("{group}", group).replace("{timeout}", seconds) for prop in self.sandbox_properties]
            return self.sandbox_runner + props + ["--", "/bin/bash", "-lc", command]
        props = " ".join(
            '"' + prop.replace("{home}", "$HOME").replace("{group}", "$G").replace("{timeout}", seconds) + '"'
            for prop in self.sandbox_properties)
        remote = f"G=$(id -gn) && exec {' '.join(shlex.quote(word) for word in self.sandbox_runner)} {props} -- /bin/bash -lc {shlex.quote(command)}"
        return self.ssh + [host, remote]

    def plain_argv(self, host, command, timeout):
        if host == self.hub:
            return ["bash", "-lc", command]
        return self.ssh + [host, f"exec timeout -k 5 {math.ceil(timeout)} bash -lc {shlex.quote(command)}"]

    def engine_log_argv(self, host, rel_dir, lines):
        if not isinstance(rel_dir, str) or not ENGINE_REL_OK.fullmatch(rel_dir) or ".." in PurePosixPath(rel_dir).parts:
            raise ValueError("invalid engine log path")
        n = str(max(1, min(int(lines), self.max_lines)))
        if host == self.hub:
            return ["python3", "-c", ENGINE_LOG_PY, rel_dir, n]
        return self.ssh + [host, f"exec timeout -k 5 20 python3 -c {shlex.quote(ENGINE_LOG_PY)} {shlex.quote(rel_dir)} {shlex.quote(n)}"]

    async def _read_capped_stream(self, stream):
        cap = max(1024, self.max_output_bytes)
        half = cap // 2
        head = bytearray()
        tail = bytearray()
        total = 0
        while True:
            chunk = await stream.read(16384)
            if not chunk:
                break
            total += len(chunk)
            if len(head) < half:
                take = min(half - len(head), len(chunk))
                head.extend(chunk[:take])
                rem = chunk[take:]
            else:
                rem = chunk
            if rem:
                tail.extend(rem)
                if len(tail) > cap - half:
                    del tail[:len(tail) - (cap - half)]
        if total <= len(head) + len(tail):
            return bytes(head + tail)
        cut_bytes = total - len(head) - len(tail)
        return bytes(head) + f"\n[... {cut_bytes} bytes cut before redaction ...]\n".encode("utf-8") + bytes(tail)

    async def execute(self, argv, timeout):
        started = time.time()
        process = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        reader = asyncio.create_task(self._read_capped_stream(process.stdout))
        try:
            await asyncio.wait_for(asyncio.gather(asyncio.shield(reader), process.wait()), timeout)
            output = await reader
            code = process.returncode
        except asyncio.TimeoutError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(asyncio.gather(reader, process.wait()), 5)
                output = reader.result()
            except (asyncio.TimeoutError, asyncio.CancelledError):
                reader.cancel()
                try:
                    await reader
                except (asyncio.CancelledError, Exception):
                    pass
                output = b""
            code = None
        text = clip(redact(output.decode("utf-8", "replace")), self.max_output)
        return code, text, round(time.time() - started, 1)

    async def status(self, request):
        try:
            async with self.session.get(self.status_url, headers=self.controller_headers) as response:
                swap = await response.json(content_type=None)
                if response.status != 200:
                    return web.json_response({"error": f"swap controller answered {response.status}: {swap}"}, status=503)
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as error:
            return web.json_response({"error": f"swap controller unavailable: {error}"}, status=503)
        keep = ("active", "state", "target", "wanted", "phase", "swap_elapsed_s", "draining", "error", "memory")
        summary = {key: swap.get(key) for key in keep}
        summary["recent_switches"] = (swap.get("history") or [])[-5:]
        return web.json_response(summary)

    async def node_status(self, request):
        results = await asyncio.gather(*(self.execute(self.plain_argv(host, NODE_STATUS, 20), 25) for host in self.hosts))
        return web.json_response({host: {"exit": code, "status": text} for host, (code, text, _) in zip(self.hosts, results)})

    async def read_log(self, request):
        name = request.query.get("name", "")
        node = request.query.get("node", "")
        try:
            lines = max(1, min(int(request.query.get("lines", "100")), self.max_lines))
        except ValueError:
            return web.json_response({"error": "lines must be a number"}, status=400)
        if name == "engine":
            if node not in self.nodes:
                return web.json_response({"error": f"engine logs need node, one of {', '.join(self.nodes)}"}, status=400)
            try:
                async with self.session.get(self.status_url, headers=self.controller_headers) as response:
                    swap = await response.json(content_type=None)
                    if response.status != 200:
                        return web.json_response({"error": f"swap controller answered {response.status}: {swap}"}, status=503)
                    active = swap.get("active")
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as error:
                return web.json_response({"error": f"swap controller unavailable: {error}"}, status=503)
            path = self.engine_logs.get(active)
            if path is None:
                return web.json_response({"error": f"no engine log known for the loaded model {active!r}"}, status=404)
            code, text, _ = await self.execute(self.engine_log_argv(node, path, lines), 25)
            return web.json_response({"name": f"engine log of {active} on {node}", "exit": code, "text": text})
        if name in self.logs:
            path = Path(self.logs[name])
        elif name.startswith("api:") and NAME.match(name[4:]):
            path = self.logs_dir / f"{name[4:]}-kv-api.log"
            if path.is_symlink() or path.resolve().parent != self.logs_dir.resolve():
                return web.json_response({"error": f"{name} has no log file"}, status=404)
        else:
            known = sorted(self.logs) + ["api:<name>", "engine"]
            return web.json_response({"error": f"unknown log {name!r}; known: {', '.join(known)}"}, status=404)
        try:
            fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except OSError:
            return web.json_response({"error": f"{name} has no log file"}, status=404)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return web.json_response({"error": f"{name} has no log file"}, status=404)
        with os.fdopen(fd, "rb") as handle:
            handle.seek(max(0, st.st_size - 4 * 1024 * 1024))
            tail = handle.read().decode("utf-8", "replace").splitlines()[-lines:]
        return web.json_response({"name": name, "text": clip(redact("\n".join(tail)), self.max_output)})

    async def grant(self, request):
        if request.get("token_role") == "sandbox":
            return web.json_response({"error": "privileged token required to grant fleet access"}, status=403)
        body = await json_object(request)
        if body is None:
            return web.json_response({"error": "the body must be a JSON object"}, status=400)
        chat_id = body.get("chat_id")
        approved_by = body.get("approved_by")
        if not isinstance(chat_id, str) or not CHAT_ID.match(chat_id):
            return web.json_response({"error": "chat_id must name a saved chat"}, status=400)
        if not valid_approver(approved_by):
            return web.json_response({"error": "approved_by must name the admin who granted access"}, status=400)
        if not self.sandbox_ready():
            return web.json_response({"error": "the command sandbox is not configured"}, status=503)
        self.grant_for(chat_id)
        if chat_id not in self.grants and len(self.grants) >= self.max_grants:
            return web.json_response({"error": f"{self.max_grants} chats already hold fleet access; revoke one first"}, status=429)
        expires = time.time() + self.grant_seconds
        self.grants[chat_id] = {"expires": expires, "approved_by": approved_by}
        self.record({"event": "grant", "chat_id": chat_id, "approved_by": approved_by, "hours": self.grant_seconds / 3600})
        return web.json_response({"chat_id": chat_id, "expires_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires))})

    async def grant_status(self, request):
        chat_id = request.query.get("chat_id", "")
        grant = self.grant_for(chat_id) if CHAT_ID.match(chat_id) else None
        return web.json_response({"chat_id": chat_id, "granted": grant is not None, "ready": self.sandbox_ready(),
                                  "expires_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(grant["expires"])) if grant else None})

    async def revoke(self, request):
        if request.get("token_role") == "sandbox":
            return web.json_response({"error": "privileged token required to revoke fleet access"}, status=403)
        chat_id = request.query.get("chat_id", "")
        removed = self.grants.pop(chat_id, None) is not None
        if removed:
            self.record({"event": "revoke", "chat_id": chat_id})
        return web.json_response({"chat_id": chat_id, "revoked": removed})

    async def run(self, request):
        body = await json_object(request)
        if body is None:
            return web.json_response({"error": "the body must be a JSON object"}, status=400)
        host = body.get("host")
        command = body.get("command")
        default_mode = "sandbox" if request.get("token_role") == "sandbox" else "spec"
        mode = body.get("as", default_mode)
        chat_id = body.get("chat_id")
        if host not in self.hosts:
            return web.json_response({"error": f"host must be one of {', '.join(self.hosts)}"}, status=400)
        if not isinstance(command, str) or not command.strip() or len(command) > 4000:
            return web.json_response({"error": "command must be a non-empty string of at most 4000 characters"}, status=400)
        if mode == "sandbox":
            grant = self.grant_for(chat_id) if isinstance(chat_id, str) else None
            if grant is None:
                return web.json_response({"error": "this chat has no fleet grant, or it expired"}, status=403)
            if not self.sandbox_ready():
                return web.json_response({"error": "the command sandbox is not configured"}, status=503)
            approved_by = grant["approved_by"]
        elif mode == "spec":
            if request.get("token_role") == "sandbox":
                return web.json_response({"error": "privileged token required for spec execution"}, status=403)
            approved_by = body.get("approved_by")
            if not valid_approver(approved_by):
                return web.json_response({"error": "approved_by must name the admin who approved the command"}, status=400)
        else:
            return web.json_response({"error": "as must be sandbox or spec"}, status=400)
        try:
            timeout = seconds_of(body.get("timeout"), self.default_timeout, self.max_timeout)
        except (TypeError, ValueError):
            return web.json_response({"error": "timeout must be a finite number of seconds, at least 1"}, status=400)
        rules = self.refuse + (self.refuse_on_nodes if host != self.hub else [])
        for pattern, reason in rules:
            if pattern.search(command):
                self.record({"event": "refused", "host": host, "as": mode, "chat_id": chat_id, "command": command, "approved_by": approved_by, "reason": reason})
                return web.json_response({"error": f"refused: {reason}"}, status=403)
        allow_err = validate_command_allowlist(command, self.allowed_commands)
        if allow_err is not None:
            self.record({"event": "refused", "host": host, "as": mode, "chat_id": chat_id, "command": command, "approved_by": approved_by, "reason": allow_err})
            return web.json_response({"error": f"refused: {allow_err}"}, status=403)
        self.record({"event": "run", "host": host, "as": mode, "chat_id": chat_id, "command": command, "approved_by": approved_by, "timeout": timeout})
        argv = self.sandbox_argv(host, command, timeout) if mode == "sandbox" else self.plain_argv(host, command, timeout)
        code, text, seconds = await self.execute(argv, timeout)
        self.record({"event": "done", "host": host, "as": mode, "exit": code, "seconds": seconds, "output_chars": len(text)})
        return web.json_response({"host": host, "as": mode, "exit": code, "timed_out": code is None, "seconds": seconds, "output": text})


def build(config):
    gateway = Gateway(config)
    app = web.Application(middlewares=[gateway.authorize])
    app.on_startup.append(gateway.start)
    app.on_cleanup.append(gateway.stop)
    app.router.add_get("/v1/status", gateway.status)
    app.router.add_get("/v1/nodes", gateway.node_status)
    app.router.add_get("/v1/logs", gateway.read_log)
    app.router.add_post("/v1/run", gateway.run)
    app.router.add_post("/v1/grant", gateway.grant)
    app.router.add_get("/v1/grant", gateway.grant_status)
    app.router.add_delete("/v1/grant", gateway.revoke)
    return app


def main():
    parser = argparse.ArgumentParser(description="Admin fleet access for SparkPipe Chat: status, logs, sandboxed and approved commands.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    arguments = parser.parse_args()
    app = build(json.loads(Path(arguments.config).read_text()))
    print(json.dumps({"event": "fleet_gateway_ready", "host": arguments.host, "port": arguments.port}), file=sys.stderr, flush=True)
    web.run_app(app, host=arguments.host, port=arguments.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
