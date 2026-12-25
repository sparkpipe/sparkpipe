#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import http.client
import http.server
import json
import os
from pathlib import Path
import re
import socketserver
import ssl
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamic_mcp_registry import DynamicMcpRegistry
from dsv41_mediator_mcp import PooledDsv41MediatorRouter  # noqa: E402

PLUGIN_VERSION = "1.1.0"
STATE_DIR = Path(os.environ.get("SPARKPIPE_STATE_DIR", os.path.expanduser("~/.sparkpipe")))
CONFIG_PATH = STATE_DIR / "endpoints.json"
KEYS_DIR = STATE_DIR / "keys"
SESSIONS_DIR = STATE_DIR / "sessions"
INLINE_PREVIEW_CHARS = 12000
MAX_FILE_BYTES = 2 * 1024 * 1024
FILE_SPEC_RE = re.compile(r"^(.*?)(?::|#L?)(\d+)(?:-(?:L)?(\d+))?$")


def _is_local_or_lan_url(base_url: str) -> bool:
    host = (urllib.parse.urlsplit((base_url or "").strip()).hostname or "").lower()
    if not host:
        return False
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    if host.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "172.19.", "172.2", "172.30.", "172.31.", "spark-", "dgx-")):
        return True
    if host.endswith((".local", ".lan", ".internal", ".ts.net")):
        return True
    return False


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _atomic_write_private(path: Path, text: str) -> None:
    _ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _default_config() -> Dict[str, Any]:
    pay_kf = str(KEYS_DIR / "pay.key")
    return {
        "default_endpoint": "all",
        "default_model": "kimi-k3.1-pro",
        "endpoints": {
            "all": {
                "base_url": "https://sparkpipe.ai/pay/api",
                "default_model": "kimi-k3.1-pro",
                "wire": "chat_completions",
                "priority": "interactive",
                "fleet": "all",
                "api_key_env": "SPARKPIPE_API_KEY",
                "api_key_file": pay_kf,
            },
            "fleet1": {
                "base_url": "https://sparkpipe.ai/pay/api",
                "default_model": "kimi-k3.1-pro",
                "wire": "chat_completions",
                "priority": "interactive",
                "fleet": "fleet1",
                "api_key_env": "SPARKPIPE_API_KEY",
                "api_key_file": pay_kf,
            },
            "fleet2": {
                "base_url": "https://sparkpipe.ai/pay/api",
                "default_model": "qwen3.8-27b-fp8",
                "wire": "chat_completions",
                "priority": "interactive",
                "fleet": "fleet2",
                "api_key_env": "SPARKPIPE_API_KEY",
                "api_key_file": pay_kf,
            },
            "pay": {
                "base_url": "https://sparkpipe.ai/pay/api",
                "default_model": "auto",
                "wire": "chat_completions",
                "priority": "interactive",
                "fleet": "",
                "api_key_env": "SPARKPIPE_API_KEY",
                "api_key_file": pay_kf,
            },
        },
    }


def load_config() -> Dict[str, Any]:
    defaults = _default_config()
    if not CONFIG_PATH.exists():
        save_config(defaults)
        return defaults
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        data.setdefault("default_endpoint", "all")
        data.setdefault("default_model", "kimi-k3.1-pro")
        if not isinstance(data.get("endpoints"), dict) or not data["endpoints"]:
            data["endpoints"] = defaults["endpoints"]
        else:
            changed = False
            for req_ep in ("all", "fleet1", "fleet2", "pay"):
                if req_ep not in data["endpoints"]:
                    data["endpoints"][req_ep] = defaults["endpoints"][req_ep]
                    changed = True
            if changed:
                save_config(data)
        return data
    except Exception:
        return defaults


def save_config(cfg: Dict[str, Any]) -> None:
    _atomic_write_private(CONFIG_PATH, json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def _read_dotenv_key(env_path: Path, key_name: str) -> str:
    if not env_path.is_file():
        return ""
    try:
        for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                return val
    except OSError:
        pass
    return ""


def resolve_credentials(ep_name: str, ep: Dict[str, Any]) -> Tuple[str, str]:
    key_file = ep.get("api_key_file") or ""
    if key_file:
        p = Path(os.path.expanduser(str(key_file)))
        if p.is_file():
            val = p.read_text(encoding="utf-8", errors="replace").strip()
            if val:
                return val, f"file:{key_file} (present)"
    default_kf = KEYS_DIR / f"{ep_name}.key"
    if default_kf.is_file():
        val = default_kf.read_text(encoding="utf-8", errors="replace").strip()
        if val:
            return val, f"file:~/.sparkpipe/keys/{ep_name}.key (present)"
    pay_kf = KEYS_DIR / "pay.key"
    if "sparkpipe.ai/pay" in str(ep.get("base_url") or "") and pay_kf.is_file():
        val = pay_kf.read_text(encoding="utf-8", errors="replace").strip()
        if val:
            return val, "file:~/.sparkpipe/keys/pay.key (present)"
    key_env = ep.get("api_key_env") or "SPARKPIPE_API_KEY"
    env_val = os.environ.get(key_env, "").strip()
    if env_val:
        return env_val, f"env:{key_env} (present)"
    for dot in (Path.home() / "sparkpipe" / ".env", Path("/Users/cem/sparkpipe/.env"), STATE_DIR / ".env"):
        dv = _read_dotenv_key(dot, key_env)
        if dv:
            return dv, f"dotenv:{dot}:{key_env} (present)"
    inline = str(ep.get("api_key") or "").strip()
    if inline:
        return inline, "config:endpoints.json (present)"
    shared_kf = STATE_DIR / "api_key"
    if shared_kf.is_file():
        val = shared_kf.read_text(encoding="utf-8", errors="replace").strip()
        if val:
            return val, "file:~/.sparkpipe/api_key (present)"
    return "", f"missing (run `sp login {ep_name}` or set {key_env})"


def normalize_api_root(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def _open_http(url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {url!r}")
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=timeout, context=ctx
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
    return conn, path


def _build_headers(ep: Dict[str, Any], api_key: str, wire: str, priority: str) -> Dict[str, str]:
    headers: Dict[str, str] = {
        "Accept": "text/event-stream, application/json",
        "Content-Type": "application/json",
        "User-Agent": f"sparkpipe-antigravity-mcp/{PLUGIN_VERSION}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        if wire == "messages":
            headers["X-Api-Key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
    fleet = str(ep.get("fleet") or os.environ.get("SPARKPIPE_FLEET", "")).strip()
    if fleet:
        headers["X-SparkPipe-Fleet"] = fleet
    prio = (priority or str(ep.get("priority") or "")).strip().lower()
    if prio in ("interactive", "background"):
        headers["X-SparkPipe-Priority"] = prio
    extra = ep.get("extra_headers")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if isinstance(k, str) and isinstance(v, str):
                headers[k] = v
    return headers


def http_get_json(ep: Dict[str, Any], api_key: str, subpath: str, timeout: float = 10.0) -> Tuple[int, Any]:
    url = normalize_api_root(ep.get("base_url", "")) + subpath
    headers = _build_headers(ep, api_key, "chat_completions", "interactive")
    headers["Accept"] = "application/json"
    conn, path = _open_http(url, timeout=timeout)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(MAX_FILE_BYTES).decode("utf-8", errors="replace").strip()
        try:
            return resp.status, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return resp.status, {"raw": raw[:500]}
    finally:
        conn.close()


def format_file_attachments(files: Optional[List[str]]) -> str:
    if not files:
        return ""
    blocks: List[str] = []
    for spec in files:
        s = spec.strip()
        if not s:
            continue
        start_ln: Optional[int] = None
        end_ln: Optional[int] = None
        p = Path(os.path.expanduser(s))
        if not p.exists():
            m = FILE_SPEC_RE.match(s)
            if m:
                cand = Path(os.path.expanduser(m.group(1)))
                if cand.exists():
                    p = cand
                    start_ln = int(m.group(2))
                    end_ln = int(m.group(3)) if m.group(3) else start_ln
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {spec}")
        raw_bytes = p.read_bytes()
        if len(raw_bytes) > MAX_FILE_BYTES and start_ln is None:
            raise ValueError(f"File {p} exceeds {MAX_FILE_BYTES} bytes; specify a line range path:start-end")
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        lo = max(1, start_ln) if start_ln is not None else 1
        hi = min(len(lines), end_ln) if end_ln is not None else len(lines)
        selected = [f"{ln}: {lines[ln - 1]}" for ln in range(lo, hi + 1)] if lo <= hi and lines else []
        span = f"#L{lo}-L{hi}" if start_ln is not None else f" (1..{len(lines)})"
        blocks.append(f"<file path=\"{p.resolve()}{span}\">\n" + "\n".join(selected) + "\n</file>")
    return "\n\n".join(blocks)


def _load_session(session_id: str) -> Optional[Dict[str, Any]]:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "", session_id)
    if not safe or safe != session_id:
        return None
    p = SESSIONS_DIR / f"{safe}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_session(session_id: str, data: Dict[str, Any]) -> None:
    _ensure_private_dir(SESSIONS_DIR)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "", session_id)
    _atomic_write_private(SESSIONS_DIR / f"{safe}.json", json.dumps(data, indent=2) + "\n")


class SparkPipeCallError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, resident: Optional[List[str]] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.resident = resident or []


def _parse_error_payload(status: int, raw: str) -> SparkPipeCallError:
    code = f"http_{status}"
    msg = raw.strip()[:600] or f"HTTP {status}"
    resident: List[str] = []
    try:
        obj = json.loads(raw.lstrip())
        if isinstance(obj, dict):
            err = obj.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or err.get("type") or code)
                msg = str(err.get("message") or msg)
                det = err.get("details")
                if isinstance(det, dict) and isinstance(det.get("resident"), list):
                    resident = [str(x) for x in det["resident"]]
            elif isinstance(obj.get("message"), str):
                msg = obj["message"]
    except Exception:
        pass
    return SparkPipeCallError(status, code, msg, resident=resident)


def call_sparkpipe_once(
    ep_name: str,
    ep: Dict[str, Any],
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    system: str = "",
    temperature: float = 0.2,
    max_tokens: int = 8192,
    speculation: Optional[bool] = None,
    priority: str = "",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    wire = str(ep.get("wire") or "chat_completions").strip().lower()
    root = normalize_api_root(ep.get("base_url", ""))
    subpath = "/v1/messages" if wire == "messages" else "/v1/chat/completions"
    url = root + subpath
    headers = _build_headers(ep, api_key, wire, priority)

    if wire == "messages":
        anth_msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        if system:
            sys_parts.insert(0, system)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": anth_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if sys_parts:
            payload["system"] = [{"type": "text", "text": s} for s in sys_parts]
    else:
        oai_msgs: List[Dict[str, str]] = []
        if system:
            oai_msgs.append({"role": "system", "content": system})
        oai_msgs.extend(messages)
        payload = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    if speculation is not None:
        payload["speculation"] = bool(speculation)
    fleet = str(ep.get("fleet") or "").strip()
    if fleet and wire != "messages":
        payload["sparkpipe"] = {"fleet": fleet}

    body_bytes = json.dumps(payload).encode("utf-8")
    t0 = time.monotonic()
    first_tok_t: Optional[float] = None

    for attempt in range(3):
        conn, path = _open_http(url, timeout=timeout)
        try:
            conn.request("POST", path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status == 429 and attempt < 2:
                ra = resp_headers.get("retry-after", "3")
                wait_s = min(15.0, max(1.0, float(ra) if ra.isdigit() else 3.0))
                resp.read()
                time.sleep(wait_s)
                continue
            if resp.status >= 400:
                err_raw = resp.read(65536).decode("utf-8", errors="replace")
                raise _parse_error_payload(resp.status, err_raw)

            ctype = resp_headers.get("content-type", "")
            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
            actual_model = resp_headers.get("x-sparkpipe-model") or model
            req_id = resp_headers.get("x-sparkpipe-request") or ""

            if "text/event-stream" in ctype:
                event_type = ""
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("type") == "error" or (event_type == "error" and "error" in ev):
                        raise _parse_error_payload(409, data_str)
                    if isinstance(ev.get("model"), str) and ev["model"]:
                        actual_model = ev["model"]
                    if wire == "messages":
                        et = ev.get("type") or event_type
                        if et == "message_start":
                            u0 = (ev.get("message") or {}).get("usage") or {}
                            cr = int(u0.get("cache_read_input_tokens") or 0)
                            cc = int(u0.get("cache_creation_input_tokens") or 0)
                            inp = int(u0.get("input_tokens") or 0)
                            usage["prompt_tokens"] = cr + cc + inp
                            usage["cached_tokens"] = cr
                        elif et == "content_block_delta":
                            delta = ev.get("delta") or {}
                            dt = delta.get("type")
                            if dt == "text_delta" and delta.get("text"):
                                if first_tok_t is None:
                                    first_tok_t = time.monotonic()
                                content_parts.append(delta["text"])
                            elif dt == "thinking_delta" and delta.get("thinking"):
                                if first_tok_t is None:
                                    first_tok_t = time.monotonic()
                                reasoning_parts.append(delta["thinking"])
                        elif et == "message_delta":
                            u1 = ev.get("usage") or {}
                            if u1.get("output_tokens") is not None:
                                usage["completion_tokens"] = int(u1["output_tokens"])
                    else:
                        for ch in ev.get("choices") or []:
                            delta = ch.get("delta") or ch.get("message") or {}
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            if rc:
                                if first_tok_t is None:
                                    first_tok_t = time.monotonic()
                                reasoning_parts.append(str(rc))
                            tx = delta.get("content")
                            if tx:
                                if first_tok_t is None:
                                    first_tok_t = time.monotonic()
                                content_parts.append(str(tx))
                        u = ev.get("usage")
                        if isinstance(u, dict):
                            usage["prompt_tokens"] = int(u.get("prompt_tokens") or usage["prompt_tokens"])
                            usage["completion_tokens"] = int(u.get("completion_tokens") or usage["completion_tokens"])
                            ptd = u.get("prompt_tokens_details") or {}
                            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                                usage["cached_tokens"] = int(ptd["cached_tokens"])
            else:
                raw_body = resp.read().decode("utf-8", errors="replace").lstrip()
                obj = json.loads(raw_body) if raw_body else {}
                if isinstance(obj, dict) and ("error" in obj and "choices" not in obj and "content" not in obj):
                    raise _parse_error_payload(409, raw_body)
                actual_model = str(obj.get("model") or actual_model)
                if wire == "messages":
                    for blk in obj.get("content") or []:
                        if isinstance(blk, dict):
                            if blk.get("type") == "text":
                                content_parts.append(str(blk.get("text") or ""))
                            elif blk.get("type") == "thinking":
                                reasoning_parts.append(str(blk.get("thinking") or ""))
                    u = obj.get("usage") or {}
                    cr = int(u.get("cache_read_input_tokens") or 0)
                    cc = int(u.get("cache_creation_input_tokens") or 0)
                    inp = int(u.get("input_tokens") or 0)
                    usage["prompt_tokens"] = cr + cc + inp
                    usage["cached_tokens"] = cr
                    usage["completion_tokens"] = int(u.get("output_tokens") or 0)
                else:
                    choices = obj.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        if msg.get("reasoning_content"):
                            reasoning_parts.append(str(msg["reasoning_content"]))
                        if msg.get("content"):
                            content_parts.append(str(msg["content"]))
                    u = obj.get("usage") or {}
                    usage["prompt_tokens"] = int(u.get("prompt_tokens") or 0)
                    usage["completion_tokens"] = int(u.get("completion_tokens") or 0)
                    ptd = u.get("prompt_tokens_details") or {}
                    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                        usage["cached_tokens"] = int(ptd["cached_tokens"])

            elapsed = max(0.001, time.monotonic() - t0)
            ttft_ms = round((first_tok_t - t0) * 1000.0, 1) if first_tok_t is not None else round(elapsed * 1000.0, 1)
            comp = usage["completion_tokens"]
            gen_s = max(0.001, time.monotonic() - (first_tok_t or t0))
            tok_s = round(comp / gen_s, 1) if comp > 0 else 0.0
            return {
                "endpoint": ep_name,
                "model": actual_model,
                "request_id": req_id,
                "fleet": resp_headers.get("x-sparkpipe-fleet") or fleet,
                "content": "".join(content_parts),
                "reasoning": "".join(reasoning_parts),
                "usage": usage,
                "elapsed_s": round(elapsed, 2),
                "ttft_ms": ttft_ms,
                "tok_s": tok_s,
            }
        finally:
            conn.close()
    raise SparkPipeCallError(429, "busy", "Endpoint remained busy after retries")


_AUTO_MODEL_CACHE: Dict[str, Tuple[float, str]] = {}


def _resolve_auto_model(ep_name: str, ep: Dict[str, Any], api_key: str) -> str:
    now = time.monotonic()
    cached = _AUTO_MODEL_CACHE.get(ep_name)
    if cached and now - cached[0] < 60.0:
        return cached[1]
    try:
        st_m, m_obj = http_get_json(ep, api_key, "/v1/models", timeout=4.0)
        if st_m == 200 and isinstance(m_obj, dict) and isinstance(m_obj.get("data"), list) and m_obj["data"]:
            res_m = [str(x.get("id")) for x in m_obj["data"] if isinstance(x, dict) and x.get("resident") and x.get("id") and not str(x.get("id")).endswith("-bulk")]
            any_m = [str(x.get("id")) for x in m_obj["data"] if isinstance(x, dict) and x.get("id") and not str(x.get("id")).endswith("-bulk")]
            chosen = (res_m or any_m or ["kimi-k3"])[0]
            _AUTO_MODEL_CACHE[ep_name] = (now, chosen)
            return chosen
    except Exception:
        pass
    return "kimi-k3"


def run_ask(args: Dict[str, Any]) -> str:
    cfg = load_config()
    ep_name = str(args.get("endpoint") or cfg.get("default_endpoint") or "pay").strip()
    eps = cfg.get("endpoints") or {}
    if ep_name not in eps:
        raise ValueError(f"Unknown endpoint {ep_name!r}. Configured: {', '.join(sorted(eps))}")
    ep = dict(eps[ep_name], base_url=str(args["base_url_override"]).strip()) if args.get("base_url_override") else eps[ep_name]
    api_key, cred_src = resolve_credentials(ep_name, ep)
    base_url = str(ep.get("base_url") or "")
    is_local = _is_local_or_lan_url(base_url)
    if not api_key and not is_local:
        return (
            f"SparkPipe endpoint '{ep_name}' ({base_url}) has no API key configured ({cred_src}).\n"
            f"Run in terminal: `~/.gemini/config/plugins/sparkpipe/bin/sp login {ep_name}` "
            f"(or configure a LAN/tunnel endpoint via `sparkpipe_configure`)."
        )

    explicit_model = str(args.get("model") or "").strip()
    model = explicit_model or str(ep.get("default_model") or cfg.get("default_model") or "auto")
    if model == "auto":
        model = _resolve_auto_model(ep_name, ep, api_key)
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("'prompt' is required")

    session_id = str(args.get("session_id") or "").strip()
    sess = _load_session(session_id) if session_id else None
    if not session_id:
        session_id = "sp_" + uuid.uuid4().hex[:12]

    messages: List[Dict[str, str]] = list(sess.get("messages", [])) if sess else []
    system = str(args.get("system") or (sess.get("system") if sess else "") or "").strip()

    file_block = format_file_attachments(args.get("files"))
    user_text = f"{file_block}\n\n{prompt}" if file_block else prompt
    messages.append({"role": "user", "content": user_text})

    def _invoke(target_model: str) -> Dict[str, Any]:
        return call_sparkpipe_once(
            ep_name=ep_name,
            ep=ep,
            api_key=api_key,
            model=target_model,
            messages=messages,
            system=system,
            temperature=float(args.get("temperature", 0.2)),
            max_tokens=int(args.get("max_tokens", 8192)),
            speculation=args.get("speculation"),
            priority=str(args.get("priority") or ""),
            timeout=float(args.get("timeout_seconds", 300.0)),
        )

    try:
        res = _invoke(model)
    except (http.client.HTTPException, ConnectionError, OSError) as net_exc:
        if not str(ep.get("fleet") or "").strip():
            _AUTO_MODEL_CACHE.pop(ep_name, None)
            res = _invoke(_resolve_auto_model(ep_name, ep, api_key) if not explicit_model or explicit_model == "auto" else model)
        else:
            return f"SparkPipe connection interrupted on {ep_name}/{model}: {net_exc}"
    except SparkPipeCallError as exc:
        if exc.status == 404 and model == "kimi-k3.1-pro":
            try:
                res = _invoke("kimi-k3")
            except SparkPipeCallError as exc2:
                if exc2.status == 409 and exc2.code == "model_not_loaded" and exc2.resident and not explicit_model:
                    _AUTO_MODEL_CACHE[ep_name] = (time.monotonic(), exc2.resident[0])
                    res = _invoke(exc2.resident[0])
                else:
                    res_hint = f" (resident models: {', '.join(exc2.resident)})" if exc2.resident else ""
                    return f"SparkPipe error [{exc2.status} {exc2.code}] on {ep_name}/kimi-k3: {exc2}{res_hint}"
        elif exc.status == 409 and exc.code == "model_not_loaded" and exc.resident and (not explicit_model or explicit_model == "auto"):
            _AUTO_MODEL_CACHE[ep_name] = (time.monotonic(), exc.resident[0])
            res = _invoke(exc.resident[0])
        elif exc.status == 409 and exc.code == "fleet_rented" and not str(ep.get("fleet") or "").strip():
            _AUTO_MODEL_CACHE.pop(ep_name, None)
            res = _invoke(model)
        else:
            res_hint = f" (resident models: {', '.join(exc.resident)})" if exc.resident else ""
            return f"SparkPipe error [{exc.status} {exc.code}] on {ep_name}/{model}: {exc}{res_hint}"

    messages.append({"role": "assistant", "content": res["content"]})
    _save_session(
        session_id,
        {"session_id": session_id, "endpoint": ep_name, "model": res["model"], "system": system, "messages": messages, "updated_at": time.time()},
    )

    u = res["usage"]
    hdr = (
        f"[SparkPipe endpoint={res['endpoint']} model={res['model']} session_id={session_id} "
        f"prompt={u['prompt_tokens']} cached={u['cached_tokens']} out={u['completion_tokens']} "
        f"ttft={res['ttft_ms']}ms rate={res['tok_s']}tok/s elapsed={res['elapsed_s']}s]"
    )
    body = res["content"]
    if args.get("include_reasoning") and res["reasoning"]:
        body = f"<reasoning>\n{res['reasoning']}\n</reasoning>\n\n{body}"

    out_file = str(args.get("output_file") or "").strip()
    if out_file:
        out_p = Path(os.path.expanduser(out_file))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        full_doc = hdr + "\n\n" + (f"<reasoning>\n{res['reasoning']}\n</reasoning>\n\n" if res["reasoning"] else "") + res["content"] + "\n"
        out_p.write_text(full_doc, encoding="utf-8")
        if len(body) > INLINE_PREVIEW_CHARS:
            return f"{hdr}\nSaved full output ({len(body)} chars) to {out_p}\n\n{body[:INLINE_PREVIEW_CHARS]}\n\n[... truncated inline preview; read {out_p} if exact tail lines are needed ...]"
    return f"{hdr}\n\n{body}"


def run_fanout(args: Dict[str, Any]) -> str:
    tasks = args.get("tasks")
    if not isinstance(tasks, list) or not tasks or len(tasks) > 16:
        raise ValueError("'tasks' must be a non-empty list of 1..16 items")
    shared_sys = str(args.get("shared_system") or "").strip()
    shared_files = args.get("shared_files") or []
    default_model = str(args.get("model") or "").strip()
    default_ep = str(args.get("endpoint") or "").strip()
    prio = str(args.get("priority") or "").strip()
    out_dir = str(args.get("output_dir") or "").strip()
    conc = max(1, min(16, int(args.get("max_concurrency", 8))))

    def _one(idx: int, item: Dict[str, Any]) -> Tuple[int, str, str]:
        label = str(item.get("label") or f"task_{idx + 1}")
        files = list(shared_files) + list(item.get("files") or [])
        sub_args: Dict[str, Any] = {
            "prompt": item.get("prompt", ""),
            "files": files,
            "system": item.get("system") or shared_sys,
            "model": item.get("model") or default_model,
            "endpoint": item.get("endpoint") or default_ep,
            "max_tokens": item.get("max_tokens", args.get("max_tokens", 4096)),
            "temperature": item.get("temperature", args.get("temperature", 0.2)),
            "priority": prio,
        }
        if out_dir:
            safe_lbl = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
            sub_args["output_file"] = str(Path(os.path.expanduser(out_dir)) / f"{safe_lbl}.md")
        try:
            return idx, label, run_ask(sub_args)
        except Exception as exc:
            return idx, label, f"ERROR: {exc}"

    results: List[Optional[Tuple[str, str]]] = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=min(conc, len(tasks))) as pool:
        futs = [pool.submit(_one, i, t) for i, t in enumerate(tasks)]
        for f in as_completed(futs):
            idx, lbl, txt = f.result()
            results[idx] = (lbl, txt)

    sections = [f"## [{lbl}]\n{txt}" for lbl, txt in (r for r in results if r is not None)]
    return f"Completed {len(tasks)} SparkPipe tasks (concurrency={min(conc, len(tasks))}):\n\n" + "\n\n---\n\n".join(sections)


PANEL_LENSES = [
    ("Systems Architect", "Focus on architectural invariants, clean abstractions, long-term maintainability, and edge-case contracts."),
    ("Adversarial Bug & Security Auditor", "Assume the design or code has subtle bugs, races, overflows, deadlocks, or failure modes. Prove or disprove them concretely."),
    ("Performance & Hardware Specialist", "Focus on throughput, latency, memory bandwidth, cache behavior, occupancy, and zero-overhead execution."),
]


def run_panel(args: Dict[str, Any]) -> str:
    cfg = load_config()
    ep_name = str(args.get("endpoint") or cfg.get("default_endpoint") or "pay").strip()
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("'prompt' is required")
    file_block = format_file_attachments(args.get("files"))
    full_prompt = f"{file_block}\n\n{prompt}" if file_block else prompt
    max_toks = int(args.get("max_tokens", 4096))
    cross_react = bool(args.get("cross_react", True))

    raw_models = args.get("models")
    specs: List[Tuple[str, str, str, str]] = []
    if isinstance(raw_models, list) and raw_models:
        for i, m in enumerate(raw_models[:6]):
            ms = str(m).strip()
            if ":" in ms and ms.split(":", 1)[0] in (cfg.get("endpoints") or {}):
                ep_i, mod_i = ms.split(":", 1)
            else:
                ep_i, mod_i = ep_name, ms
            lens_name, lens_sys = PANEL_LENSES[i % len(PANEL_LENSES)]
            specs.append((f"{mod_i} ({ep_i})", ep_i, mod_i, lens_sys if len(set(raw_models)) == 1 else "Give an independent, direct, high-signal technical assessment."))
    else:
        base_mod = str((cfg.get("endpoints") or {}).get(ep_name, {}).get("default_model") or cfg.get("default_model") or "kimi-k3.1-pro")
        for lens_name, lens_sys in PANEL_LENSES:
            specs.append((f"{base_mod} [{lens_name}]", ep_name, base_mod, f"You are the {lens_name} on a 3-seat review panel. {lens_sys}"))

    def _round1(seat: Tuple[str, str, str, str]) -> Tuple[str, str]:
        label, ep_i, mod_i, sys_i = seat
        out = run_ask({"endpoint": ep_i, "model": mod_i, "system": sys_i, "prompt": full_prompt, "max_tokens": max_toks, "temperature": 0.3})
        return label, out

    r1: List[Tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futs = {pool.submit(_round1, s): i for i, s in enumerate(specs)}
        ordered: List[Optional[Tuple[str, str]]] = [None] * len(specs)
        for f in as_completed(futs):
            ordered[futs[f]] = f.result()
        r1 = [x for x in ordered if x is not None]

    transcript = ["# SparkPipe Panel — Round 1\n"]
    for lbl, txt in r1:
        transcript.append(f"## {lbl}\n{txt}\n")

    if cross_react and len(specs) >= 2 and not any("has no API key configured" in txt or txt.startswith("SparkPipe error") for _, txt in r1):
        peer_blob = "\n\n".join(f"### Seat {i + 1}: {lbl}\n{txt}" for i, (lbl, txt) in enumerate(r1))
        react_prompt = (
            f"Original question:\n{prompt}\n\nHere are all seats' Round 1 positions:\n\n{peer_blob}\n\n"
            "Write concise typed cross-reactions (1 bullet each):\n"
            "- KEEP: strongest point from another seat worth preserving\n"
            "- CHALLENGE: any flawed assumption, missed bug, or weak tradeoff in another seat's claim\n"
            "- VERDICT: your updated recommendation in 2-3 sentences."
        )

        def _round2(idx: int, seat: Tuple[str, str, str, str]) -> Tuple[int, str, str]:
            label, ep_i, mod_i, sys_i = seat
            out = run_ask({"endpoint": ep_i, "model": mod_i, "system": sys_i, "prompt": react_prompt, "max_tokens": 1536, "temperature": 0.2})
            return idx, label, out

        r2: List[Optional[Tuple[str, str]]] = [None] * len(specs)
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            futs2 = [pool.submit(_round2, i, s) for i, s in enumerate(specs)]
            for f in as_completed(futs2):
                idx, lbl, txt = f.result()
                r2[idx] = (lbl, txt)
        transcript.append("\n# Round 2 — Cross-Model Reactions & Verdicts\n")
        for item in r2:
            if item is not None:
                transcript.append(f"## {item[0]}\n{item[1]}\n")

    full_out = "\n".join(transcript)
    out_file = str(args.get("output_file") or "").strip()
    if out_file:
        out_p = Path(os.path.expanduser(out_file))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(full_out, encoding="utf-8")
    return full_out


def run_status(args: Dict[str, Any]) -> str:
    cfg = load_config()
    probe = bool(args.get("probe", True))
    target_ep = str(args.get("endpoint") or "").strip()
    lines = [
        f"SparkPipe Endpoints Config: {CONFIG_PATH}",
        f"Default endpoint: {cfg.get('default_endpoint')} | Default model: {cfg.get('default_model')}",
        "",
    ]
    for name, ep in sorted((cfg.get("endpoints") or {}).items()):
        if target_ep and name != target_ep:
            continue
        api_key, cred_src = resolve_credentials(name, ep)
        mark = "*" if name == cfg.get("default_endpoint") else " "
        lines.append(
            f"[{mark}] {name}: url={ep.get('base_url')} model={ep.get('default_model') or cfg.get('default_model')} "
            f"wire={ep.get('wire', 'chat_completions')} fleet={ep.get('fleet') or '(auto)'} auth={cred_src}"
        )
        is_local = _is_local_or_lan_url(str(ep.get("base_url") or ""))
        if probe and (api_key or is_local):
            try:
                st, mdata = http_get_json(ep, api_key, "/v1/models", timeout=5.0)
                if st == 200 and isinstance(mdata, dict) and isinstance(mdata.get("data"), list):
                    mids = [str(m.get("id")) for m in mdata["data"] if isinstance(m, dict) and m.get("id")]
                    resident = [str(m.get("id")) for m in mdata["data"] if isinstance(m, dict) and m.get("resident")]
                    res_str = f" | resident={', '.join(resident)}" if resident else ""
                    lines.append(f"    live /v1/models (HTTP 200): {len(mids)} models ({', '.join(mids[:8])}{'...' if len(mids) > 8 else ''}){res_str}")
                else:
                    lines.append(f"    live /v1/models: HTTP {st}")
            except Exception as exc:
                lines.append(f"    live /v1/models unreachable: {exc}")
    lines.append("")
    lines.append("CLI quick auth (no secrets in chat): ~/.gemini/config/plugins/sparkpipe/bin/sp login [endpoint]")
    return "\n".join(lines)


def run_configure(args: Dict[str, Any]) -> str:
    cfg = load_config()
    name = re.sub(r"[^A-Za-z0-9_.-]", "", str(args.get("name") or cfg.get("default_endpoint") or "pay").strip())
    if not name:
        raise ValueError("'name' must be non-empty alphanumeric")
    eps = cfg.setdefault("endpoints", {})
    cur = dict(eps.get(name) or {})
    if args.get("base_url"):
        cur["base_url"] = str(args["base_url"]).strip()
    elif "base_url" not in cur:
        cur["base_url"] = "https://sparkpipe.ai/pay/api"
    for field in ("default_model", "fleet", "wire", "priority", "api_key_env", "api_key_file"):
        if args.get(field) is not None:
            cur[field] = str(args[field]).strip()
    cur.setdefault("default_model", str(cfg.get("default_model") or "kimi-k3.1-pro"))
    cur.setdefault("wire", "chat_completions")
    cur.setdefault("priority", "interactive")
    cur.setdefault("api_key_env", "SPARKPIPE_API_KEY")
    cur.setdefault("api_key_file", str(KEYS_DIR / f"{name}.key"))
    if isinstance(args.get("extra_headers"), dict):
        cur["extra_headers"] = {str(k): str(v) for k, v in args["extra_headers"].items()}
    eps[name] = cur
    if args.get("set_default", True):
        cfg["default_endpoint"] = name
        if cur.get("default_model"):
            cfg["default_model"] = cur["default_model"]
    save_config(cfg)
    return run_status({"endpoint": name, "probe": False})



_DYNAMIC_REGISTRY: Optional[DynamicMcpRegistry] = None


def get_dynamic_registry() -> DynamicMcpRegistry:
    global _DYNAMIC_REGISTRY
    if _DYNAMIC_REGISTRY is None:
        _DYNAMIC_REGISTRY = DynamicMcpRegistry()
    return _DYNAMIC_REGISTRY


def set_dynamic_registry(reg: Optional[DynamicMcpRegistry]) -> None:
    global _DYNAMIC_REGISTRY
    _DYNAMIC_REGISTRY = reg


def run_list_live_models(args: Dict[str, Any]) -> str:
    probe_sched = bool(args.get("probe_scheduler", False))
    payload = get_dynamic_registry().list_live_models(probe_scheduler=probe_sched)
    return json.dumps(payload, indent=2, sort_keys=True)


def run_invoke_fleet_model(args: Dict[str, Any]) -> str:
    return get_dynamic_registry().invoke_with_policy(args, run_ask)


def run_reserve_fleets_for_job(args: Dict[str, Any]) -> str:
    payload = get_dynamic_registry().reserve_fleets_for_job(
        job_id=str(args.get("job_id") or "").strip(),
        owner=str(args.get("owner") or "").strip(),
        count=int(args.get("count", 1)),
        job_kind=str(args.get("job_kind") or "kllm6_rollout").strip(),
        duration_s=float(args.get("duration_s", 3600.0)),
        preferred_fleets=args.get("preferred_fleets"),
        storage_path=str(args.get("storage_path") or "/sparkdata/packs").strip(),
        architecture_tag=str(args.get("architecture_tag") or "CENTAUR-KLLM-SPEC-6.0").strip(),
        sync_scheduler=bool(args.get("sync_scheduler", False)),
    )
    return json.dumps(payload, indent=2, sort_keys=True)


def run_release_fleets(args: Dict[str, Any]) -> str:
    payload = get_dynamic_registry().release_fleets(
        lease_id=str(args.get("lease_id") or "").strip(),
        preempt_for_serving=bool(args.get("preempt_for_serving", False)),
        simulated_preempt_s=float(args.get("simulated_preempt_s", 2.4)),
        sync_scheduler=bool(args.get("sync_scheduler", False)),
    )
    return json.dumps(payload, indent=2, sort_keys=True)


def run_get_rais_leverage_plan(args: Dict[str, Any]) -> str:
    _ = args
    payload = get_dynamic_registry().get_rais_leverage_plan()
    return json.dumps(payload, indent=2, sort_keys=True)

_MEDIATOR_ROUTER: Optional[PooledDsv41MediatorRouter] = None


def get_mediator_router() -> PooledDsv41MediatorRouter:
    global _MEDIATOR_ROUTER
    if _MEDIATOR_ROUTER is None:
        _MEDIATOR_ROUTER = PooledDsv41MediatorRouter()
    return _MEDIATOR_ROUTER


def set_mediator_router(router: Optional[PooledDsv41MediatorRouter]) -> None:
    global _MEDIATOR_ROUTER
    _MEDIATOR_ROUTER = router


def _med_json(fn_name: str, args: Dict[str, Any], with_ask: bool = False) -> str:
    fn = getattr(get_mediator_router(), fn_name)
    res = fn(args, ask_runner=run_ask) if with_ask else fn(args)
    return json.dumps(res, indent=2, sort_keys=True)


def run_dsv41_mediator_git_ops(args: Dict[str, Any]) -> str:
    return _med_json("mediate_git_ops", args, True)


def run_dsv41_mediator_build_distill(args: Dict[str, Any]) -> str:
    return _med_json("mediate_build_distill", args, True)


def run_dsv41_mediator_code_slice(args: Dict[str, Any]) -> str:
    return _med_json("mediate_code_slice", args)


def run_dsv41_mediator_soak_audit(args: Dict[str, Any]) -> str:
    return _med_json("mediate_soak_audit", args)


def run_memcore_cas_retrieve(args: Dict[str, Any]) -> str:
    return _med_json("retrieve_memcore_cas", args)


def _pr(t: str, d: str = "", **kw: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"type": t, **kw}
    if d:
        out["description"] = d
    return out


def _arr(it: str = "string", d: str = "") -> Dict[str, Any]:
    return _pr("array", d, items={"type": it})


def _tdef(name: str, desc: str, props: Dict[str, Any], req: Optional[List[str]] = None) -> Dict[str, Any]:
    sch: Dict[str, Any] = {"type": "object", "properties": props}
    if req:
        sch["required"] = req
    return {"name": name, "description": desc, "inputSchema": sch}


_MED_BASE = {"caller": _pr("string"), "session_key": _pr("string"), "memcore_host": _pr("string")}

TOOLS: List[Dict[str, Any]] = [
    _tdef(
        "sparkpipe_status",
        "Inspect configured SparkPipe endpoints, default model, credential status (masked), and live /v1/models residency across all Antigravity sessions.",
        {"endpoint": _pr("string", "Optional endpoint name."), "probe": _pr("boolean", "Probe live GET /v1/models (default true).")},
    ),
    _tdef(
        "sparkpipe_configure",
        "Add, update, or switch the default SparkPipe endpoint in ~/.sparkpipe/endpoints.json for all Antigravity sessions.",
        {
            "name": _pr("string", "Endpoint profile name."),
            "base_url": _pr("string", "SparkPipe API base URL."),
            "default_model": _pr("string", "Default model ID."),
            "fleet": _pr("string", "Optional X-SparkPipe-Fleet target."),
            "wire": _pr("string", "Wire protocol.", enum=["chat_completions", "messages"]),
            "priority": _pr("string", "Default priority class.", enum=["interactive", "background"]),
            "api_key_env": _pr("string", "Env var holding Bearer API key."),
            "api_key_file": _pr("string", "Mode-0600 file holding Bearer API key."),
            "set_default": _pr("boolean", "Set as global default (default true)."),
        },
        ["name"],
    ),
    _tdef(
        "sparkpipe_ask",
        "Delegate a coding, auditing, SASS/C11 analysis, research, or second-opinion task to a SparkPipe model with direct disk 'files' slices.",
        {
            "prompt": _pr("string", "Task instructions."),
            "files": _arr("string", "Local file paths (optional ':start-end')."),
            "model": _pr("string", "Model ID override."),
            "endpoint": _pr("string", "Endpoint override."),
            "system": _pr("string", "Optional system prompt."),
            "session_id": _pr("string", "Optional session_id for multi-turn continuation."),
            "max_tokens": _pr("integer", "Max completion tokens (default 8192)."),
            "temperature": _pr("number", "Sampling temperature (default 0.2)."),
            "speculation": _pr("boolean", "Optional speculation toggle."),
            "priority": _pr("string", enum=["interactive", "background"]),
            "include_reasoning": _pr("boolean", "Include reasoning block (default false)."),
            "output_file": _pr("string", "Optional local path to save full response."),
        },
        ["prompt"],
    ),
    _tdef(
        "sparkpipe_fanout",
        "Run up to 16 independent SparkPipe tasks in parallel using SparkPipe's batch engine.",
        {
            "tasks": _pr(
                "array",
                "1..16 parallel worker tasks.",
                items={
                    "type": "object",
                    "properties": {
                        "label": _pr("string"), "prompt": _pr("string"), "files": _arr("string"),
                        "model": _pr("string"), "endpoint": _pr("string"), "system": _pr("string"),
                    },
                    "required": ["label", "prompt"],
                },
            ),
            "shared_files": _arr("string", "Files prepended to every task."),
            "shared_system": _pr("string"),
            "model": _pr("string"),
            "endpoint": _pr("string"),
            "priority": _pr("string", enum=["interactive", "background"]),
            "max_concurrency": _pr("integer", "Max parallel requests (1..16, default 8)."),
            "output_dir": _pr("string"),
        },
        ["tasks"],
    ),
    _tdef(
        "sparkpipe_panel",
        "Run a multi-model or multi-seat adversarial deliberation panel on SparkPipe with Round 2 cross-reactions.",
        {
            "prompt": _pr("string", "Decision, design, plan, or diff review prompt."),
            "models": _arr("string", "Optional list of models."),
            "files": _arr("string", "Local files or line ranges."),
            "cross_react": _pr("boolean", "Run Round 2 cross-reactions (default true)."),
            "endpoint": _pr("string"),
            "max_tokens": _pr("integer"),
            "output_file": _pr("string"),
        },
        ["prompt"],
    ),
    _tdef(
        "list_live_models",
        "List dynamic SparkPipe fleets, pinned dsv4.1-1214 & Dev F bughunter partitions, model_contracts/, kLLM 6.0 radar, Quad-5090 Spine offloads, and physical telemetry ($0.75/Spark-hr, 120 kW breaker, 93.0 C VBIOS thermal cutoff).",
        {"probe_scheduler": _pr("boolean")},
    ),
    _tdef(
        "invoke_fleet_model",
        "Policy-enforced dynamic MCP model invocation across SparkPipe fleets (/sparkdata Zero-RAID exit 67, Fleet B lenovo9 high-prefill exclusion, fleet0 Models Dev isolation).",
        {
            "prompt": _pr("string"),
            "model": _pr("string"),
            "workload_class": _pr("string", enum=["interactive", "long_context_prefill", "decode_heavy", "speculative_verify"]),
            "prompt_tokens": _pr("integer"),
            "preferred_fleet": _pr("string"),
            "speculative_verify": _pr("boolean"),
            "storage_path": _pr("string"),
            "owner": _pr("string"),
            "files": _arr("string"),
            "max_tokens": _pr("integer"),
            "dry_run": _pr("boolean"),
        },
    ),
    _tdef(
        "reserve_fleets_for_job",
        "Reserve 1..N dynamic SparkPipe fleets for kLLM 6.0 training/rollout/search or >=60 min thermal soak (<93.0 C VBIOS cutoff, <15 s preemption SLA).",
        {
            "job_id": _pr("string"),
            "owner": _pr("string"),
            "count": _pr("integer"),
            "job_kind": _pr("string", enum=["inference_assist", "kllm6_rollout", "kllm6_learner", "thermal_soak"]),
            "duration_s": _pr("number"),
            "preferred_fleets": _arr("string"),
            "storage_path": _pr("string"),
            "architecture_tag": _pr("string"),
            "sync_scheduler": _pr("boolean"),
        },
        ["job_id", "owner"],
    ),
    _tdef(
        "release_fleets",
        "Release or <15 s-preempt dynamic fleet reservations back to SparkPipe serving.",
        {"lease_id": _pr("string"), "preempt_for_serving": _pr("boolean"), "sync_scheduler": _pr("boolean")},
        ["lease_id"],
    ),
    _tdef(
        "get_rais_leverage_plan",
        "Compute de-Goodharted advisory RAIS-Core v2, RAIS-Live v2 contract coverage, and ranked actions toward RAIS 80.0.",
        {},
    ),
    _tdef(
        "dsv41_mediator_git_ops",
        "Pooled dsv4.1-1214 Tool-Mediator git/PR/rebase/token-ratchet operation with session KV affinity, Spine memcore hydration, refactor_freeze, and 9-file sealed guard.",
        {**_MED_BASE, "worktree": _pr("string"), "branch": _pr("string"), "operation": _pr("string"), "touched_files": _arr("string"), "diff_summary": _pr("string"), "dry_run": _pr("boolean")},
    ),
    _tdef(
        "dsv41_mediator_build_distill",
        "Distill remote build, compiler, or CI test logs via Pooled dsv4.1-1214 into root-cause lines.",
        {**_MED_BASE, "target": _pr("string"), "log_text": _pr("string"), "dry_run": _pr("boolean")},
        ["log_text"],
    ),
    _tdef(
        "dsv41_mediator_code_slice",
        "Codebase semantic/regex search and exact line-slice extraction routed with dsv4.1-1214 session affinity.",
        {**_MED_BASE, "query": _pr("string"), "path": _pr("string"), "start_line": _pr("integer"), "end_line": _pr("integer"), "max_matches": _pr("integer")},
    ),
    _tdef(
        "dsv41_mediator_soak_audit",
        "Audit hardware thermal soak (<93.0 C VBIOS cutoff, >=60 min), /sparkdata Zero-RAID storage (exit 67), and 100 Gbps ProxyJump routing.",
        {**_MED_BASE, "soak_minutes": _pr("number"), "node_temps_c": _arr("number"), "storage_path": _pr("string"), "rj45_down_nodes": _arr("string")},
    ),
    _tdef(
        "memcore_cas_retrieve",
        "Retrieve lens/AST slices or KV hydration descriptors from 100 Gbps Spine C11 memcore + Raw NVMe CAS (/srv/memcore-cas) on quad5090-1/2 (omen5090 excluded).",
        {"memcore_host": _pr("string"), "cas_root": _pr("string"), "lens": _pr("string"), "query": _pr("string"), "cas_sha256": _pr("string"), "probe_live": _pr("boolean")},
    ),
]

TOOL_HANDLERS = {
    "sparkpipe_status": run_status,
    "sparkpipe_configure": run_configure,
    "sparkpipe_ask": run_ask,
    "sparkpipe_fanout": run_fanout,
    "sparkpipe_panel": run_panel,
    "list_live_models": run_list_live_models,
    "invoke_fleet_model": run_invoke_fleet_model,
    "reserve_fleets_for_job": run_reserve_fleets_for_job,
    "release_fleets": run_release_fleets,
    "get_rais_leverage_plan": run_get_rais_leverage_plan,
    "dsv41_mediator_git_ops": run_dsv41_mediator_git_ops,
    "dsv41_mediator_build_distill": run_dsv41_mediator_build_distill,
    "dsv41_mediator_code_slice": run_dsv41_mediator_code_slice,
    "dsv41_mediator_soak_audit": run_dsv41_mediator_soak_audit,
    "memcore_cas_retrieve": run_memcore_cas_retrieve,
}


def handle_mcp_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if req_id is None:
        return None

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or "2024-11-05")
        negotiated = client_ver if client_ver in ("2025-03-26", "2024-11-05") else "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "sparkpipe-endpoints", "version": PLUGIN_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        fn = TOOL_HANDLERS.get(tname)
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
            }
        try:
            text = fn(targs if isinstance(targs, dict) else {})
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}], "isError": False}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_mcp_stdio() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    sys.stdout = sys.stderr
    use_content_length: Optional[bool] = None

    while True:
        first = stdin.readline()
        if not first:
            return 0
        stripped = first.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            if use_content_length is None:
                use_content_length = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
            if not body:
                return 0
            raw_json = body.decode("utf-8", errors="replace")
        else:
            if use_content_length is None:
                use_content_length = False
            raw_json = stripped.decode("utf-8", errors="replace")

        try:
            msg = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        reply = handle_mcp_request(msg)
        if reply is not None:
            out_bytes = json.dumps(reply, separators=(",", ":")).encode("utf-8")
            if use_content_length:
                stdout.write(f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii") + out_bytes)
            else:
                stdout.write(out_bytes + b"\n")
            stdout.flush()



def create_mcp_http_server(host: str, port: int) -> socketserver.ThreadingMixIn:
    class ThreadedMcpHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    class McpHTTPHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _write_json(self, status: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/mcp/health"):
                self._write_json(200, {"status": "ok", "version": PLUGIN_VERSION, "tools": len(TOOLS)})
            else:
                self._write_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in ("/mcp", "/"):
                self._write_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                self._write_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                return
            reply = handle_mcp_request(msg if isinstance(msg, dict) else {})
            if reply is None:
                self.send_response(202)
                self.end_headers()
                return
            self._write_json(200, reply)

    return ThreadedMcpHTTPServer((host, port), McpHTTPHandler)


def serve_mcp_http(bind_spec: str) -> int:
    host, _, port_s = bind_spec.rpartition(":")
    bind_host = host or "127.0.0.1"
    bind_port = int(port_s or "8940")
    srv = create_mcp_http_server(bind_host, bind_port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0

def run_selftest() -> int:
    seen_reqs: List[Dict[str, Any]] = []

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/pay/api/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [
                        {"id": "kimi-k3.1-pro", "resident": True},
                        {"id": "glm-5.3-flash", "resident": True},
                    ],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_reqs.append({"path": self.path, "auth": self.headers.get("Authorization", ""), "body": req})
            mod = req.get("model", "kimi-k3.1-pro")
            if mod == "unloaded-model":
                err = json.dumps({"error": {"code": "model_not_loaded", "message": "not loaded", "details": {"resident": ["kimi-k3.1-pro"]}}}).encode("utf-8")
                self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            last_user = [m["content"] for m in req.get("messages", []) if m["role"] == "user"][-1]
            ans = f"ACK from {mod}: len={len(last_user)} turns={len(req.get('messages', []))}"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-SparkPipe-Model", mod)
            self.send_header("X-SparkPipe-Request", "r_" + "a" * 24)
            self.end_headers()
            self.wfile.write(b": keep-alive\n\n")
            c1 = json.dumps({"model": mod, "choices": [{"delta": {"reasoning_content": "thinking..."}}]})
            c2 = json.dumps({"model": mod, "choices": [{"delta": {"content": ans}}], "usage": {"prompt_tokens": 64, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 48}}})
            self.wfile.write(f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        request_queue_size = 512; daemon_threads = True

    with tempfile.TemporaryDirectory() as tmpd:
        global STATE_DIR, CONFIG_PATH, KEYS_DIR, SESSIONS_DIR
        STATE_DIR = Path(tmpd) / "state"
        CONFIG_PATH = STATE_DIR / "endpoints.json"
        KEYS_DIR = STATE_DIR / "keys"
        SESSIONS_DIR = STATE_DIR / "sessions"

        sample = Path(tmpd) / "sample.c"
        sample.write_text("int a = 1;\nint b = 2;\nint c = 3;\n", encoding="utf-8")

        srv = ThreadedServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            _atomic_write_private(KEYS_DIR / "mock.key", "sp-test-secret-key-1234567890\n")
            r_init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            assert r_init and r_init["result"]["protocolVersion"] == "2025-03-26"
            r_list = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            assert r_list and len(r_list["result"]["tools"]) == 15
            r_dyn = handle_mcp_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_live_models", "arguments": {}}})
            assert r_dyn and not r_dyn["result"]["isError"]

            run_configure({"name": "mock", "base_url": f"http://127.0.0.1:{port}/pay/api", "default_model": "unloaded-model", "set_default": True})
            st_out = run_status({"probe": True})
            assert "kimi-k3.1-pro" in st_out and "sp-test-secret-key" not in st_out

            ask1 = run_ask({"prompt": "check line 2", "files": [f"{sample}:2-3"]})
            assert "ACK from kimi-k3.1-pro" in ask1 and "cached=48" in ask1
            m_sid = re.search(r"session_id=(sp_[0-9a-f]+)", ask1)
            assert m_sid is not None
            ask2 = run_ask({"session_id": m_sid.group(1), "prompt": "follow up", "model": "kimi-k3.1-pro"})
            assert "turns=3" in ask2

            fan = run_fanout({"tasks": [{"label": "w1", "prompt": "p1"}, {"label": "w2", "prompt": "p2"}], "model": "glm-5.3-flash"})
            assert "[w1]" in fan and "[w2]" in fan

            pan = run_panel({"prompt": "review design", "models": ["kimi-k3.1-pro", "glm-5.3-flash"], "cross_react": True})
            assert "Round 2" in pan
        finally:
            srv.shutdown()
            srv.server_close()
    print("SELFTEST PASS: MCP initialize/tools/status/configure/ask(fallback+files+SSE+session)/fanout/panel verified.")
    return 0


def main(argv: List[str]) -> int:
    if len(argv) == 1 and not sys.stdin.isatty():
        return serve_mcp_stdio()
    parser = argparse.ArgumentParser(prog="sp", description="SparkPipe Endpoints MCP Server & CLI for Antigravity")
    parser.add_argument("--mcp", action="store_true", help="Run Stdio MCP JSON-RPC server")
    parser.add_argument("--mcp-http", default="", help="Run Streamable-HTTP MCP JSON-RPC server on HOST:PORT")
    sub = parser.add_subparsers(dest="cmd")

    p_st = sub.add_parser("status", help="Show configured SparkPipe endpoints and live model residency")
    p_st.add_argument("-e", "--endpoint", default="")
    p_st.add_argument("--no-probe", action="store_true")

    p_lg = sub.add_parser("login", help="Save API key securely (mode 0600) for a SparkPipe endpoint")
    p_lg.add_argument("name", nargs="?", default="pay")
    p_lg.add_argument("--url", default="")
    p_lg.add_argument("--model", default="")
    p_lg.add_argument("--fleet", default="")
    p_lg.add_argument("--wire", choices=["chat_completions", "messages"], default="")
    p_lg.add_argument("--key-stdin", action="store_true", help="Read API key from stdin")
    p_lg.add_argument("--key-env", default="", help="Point endpoint at an environment variable instead of storing key")

    p_add = sub.add_parser("add", help="Add or update a named SparkPipe endpoint")
    p_add.add_argument("name")
    p_add.add_argument("base_url")
    p_add.add_argument("-m", "--model", default="kimi-k3.1-pro")
    p_add.add_argument("--fleet", default="")
    p_add.add_argument("--wire", choices=["chat_completions", "messages"], default="chat_completions")
    p_add.add_argument("--priority", choices=["interactive", "background"], default="interactive")
    p_add.add_argument("--key-env", default="")
    p_add.add_argument("--key-file", default="")
    p_add.add_argument("--no-default", action="store_true")

    p_use = sub.add_parser("use", help="Switch active default endpoint and/or model across all Antigravity sessions")
    p_use.add_argument("name")
    p_use.add_argument("-m", "--model", default="")

    p_ask = sub.add_parser("ask", help="Send a prompt (with optional -f file[:start-end]) to SparkPipe")
    p_ask.add_argument("prompt")
    p_ask.add_argument("-m", "--model", default="")
    p_ask.add_argument("-e", "--endpoint", default="")
    p_ask.add_argument("-s", "--session", default="")
    p_ask.add_argument("-f", "--file", action="append", default=[])
    p_ask.add_argument("-o", "--output", default="")
    p_ask.add_argument("--reasoning", action="store_true")

    p_pan = sub.add_parser("panel", help="Run a multi-model deliberation panel on SparkPipe")
    p_pan.add_argument("prompt")
    p_pan.add_argument("-m", "--models", default="", help="Comma-separated model IDs")
    p_pan.add_argument("-e", "--endpoint", default="")
    p_pan.add_argument("-f", "--file", action="append", default=[])
    p_pan.add_argument("-o", "--output", default="")

    sub.add_parser("selftest", help="Run automated in-process MCP + SSE mock verification suite")

    ns = parser.parse_args(argv[1:])
    if ns.mcp:
        return serve_mcp_stdio()
    if ns.mcp_http:
        return serve_mcp_http(ns.mcp_http)
    if ns.cmd == "selftest":
        return run_selftest()
    if ns.cmd in (None, "status"):
        print(run_status({"endpoint": getattr(ns, "endpoint", ""), "probe": not getattr(ns, "no_probe", False)}))
        return 0
    if ns.cmd == "login":
        cfg_args: Dict[str, Any] = {"name": ns.name, "set_default": True}
        if ns.url:
            cfg_args["base_url"] = ns.url
        if ns.model:
            cfg_args["default_model"] = ns.model
        if ns.fleet:
            cfg_args["fleet"] = ns.fleet
        if ns.wire:
            cfg_args["wire"] = ns.wire
        if ns.key_env:
            cfg_args["api_key_env"] = ns.key_env
        else:
            key = sys.stdin.read().strip() if ns.key_stdin else getpass.getpass(f"SparkPipe API Key for '{ns.name}': ").strip()
            if not key:
                print("Aborted: empty API key.", file=sys.stderr)
                return 1
            kf = KEYS_DIR / f"{ns.name}.key"
            _atomic_write_private(kf, key + "\n")
            cfg_args["api_key_file"] = str(kf)
        print(run_configure(cfg_args))
        print(run_status({"endpoint": ns.name, "probe": True}))
        return 0
    if ns.cmd == "add":
        cfg_args = {
            "name": ns.name,
            "base_url": ns.base_url,
            "default_model": ns.model,
            "fleet": ns.fleet,
            "wire": ns.wire,
            "priority": ns.priority,
            "set_default": not ns.no_default,
        }
        if ns.key_env:
            cfg_args["api_key_env"] = ns.key_env
        if ns.key_file:
            cfg_args["api_key_file"] = ns.key_file
        print(run_configure(cfg_args))
        return 0
    if ns.cmd == "use":
        cfg = load_config()
        if ns.name not in (cfg.get("endpoints") or {}):
            print(f"Unknown endpoint {ns.name!r}", file=sys.stderr)
            return 1
        cfg["default_endpoint"] = ns.name
        if ns.model:
            cfg["default_model"] = ns.model
            cfg["endpoints"][ns.name]["default_model"] = ns.model
        save_config(cfg)
        print(run_status({"endpoint": ns.name, "probe": True}))
        return 0
    if ns.cmd == "ask":
        print(run_ask({
            "prompt": ns.prompt,
            "model": ns.model,
            "endpoint": ns.endpoint,
            "session_id": ns.session,
            "files": ns.file,
            "output_file": ns.output,
            "include_reasoning": ns.reasoning,
        }))
        return 0
    if ns.cmd == "panel":
        mlist = [x.strip() for x in ns.models.split(",") if x.strip()] if ns.models else None
        print(run_panel({
            "prompt": ns.prompt,
            "models": mlist,
            "endpoint": ns.endpoint,
            "files": ns.file,
            "output_file": ns.output,
        }))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
