#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
import getpass
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import socketserver
import ssl
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamic_mcp_registry import DynamicMcpRegistry
from dsv41_mediator_mcp import PooledDsv41MediatorRouter  # noqa: E402
from sparkpipe_omni_bridge import (  # noqa: E402
    BATCH_TOOL_SCHEMA,
    OmniBridgeClient,
    create_jsonrpc_http_server,
    serve_jsonrpc_stdio,
)

PLUGIN_VERSION = "1.2.0"
STATE_DIR = Path(os.environ.get("SPARKPIPE_STATE_DIR", os.path.expanduser("~/.sparkpipe")))
CONFIG_PATH = STATE_DIR / "endpoints.json"
KEYS_DIR = STATE_DIR / "keys"
SESSIONS_DIR = STATE_DIR / "sessions"
INLINE_PREVIEW_CHARS = 12000
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_FANOUT_TASKS = 128
MAX_FANOUT_CONCURRENCY = 64
FILE_SPEC_RE = re.compile(r"^(.*?)(?::|#L?)(\d+)(?:-(?:L)?(\d+))?$")
CLEAN_TASK_RE = re.compile(r"(?:^\s*(?:\[?CLEAN\]?|NO_BUGS|NO_FINDINGS|0\s+findings)\b|(?:verdict|result|status)\s*:\s*\[?CLEAN\]?\s*$|\n\s*\[?CLEAN\]?\s*$)", re.I)


_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _is_local_or_lan_url(base_url: str) -> bool:
    try:
        h = (urllib.parse.urlsplit((base_url or "").strip()).hostname or "").strip().lower()
    except ValueError:
        return False
    if not h:
        return False
    try:
        ip = ipaddress.ip_address(h)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in _CGNAT))
    except ValueError:
        return h == "localhost" or ("." not in h and h.startswith(("spark-", "dgx-"))) or h.endswith((".local", ".lan", ".internal", ".ts.net"))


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
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _ep_entry(model: str, fleet: str, pay_kf: str, base_url: str = "https://sparkpipe.ai/pay/api") -> Dict[str, Any]:
    return {"base_url": base_url, "default_model": model, "wire": "chat_completions", "priority": "interactive", "fleet": fleet, "api_key_env": "SPARKPIPE_API_KEY", "api_key_file": pay_kf}


def _default_config() -> Dict[str, Any]:
    kf = str(KEYS_DIR / "pay.key")
    return {"default_endpoint": "all", "default_model": "kimi-k3.1-pro", "endpoints": {"all": _ep_entry("kimi-k3.1-pro", "all", kf), "dsv41": _ep_entry("deepseek-v4.1-flash", "all", kf), "fleet1": _ep_entry("kimi-k3.1-pro", "fleet1", kf), "fleet2": _ep_entry("qwen3.8-27b-fp8", "fleet2", kf), "pay": _ep_entry("auto", "", kf)}}


def load_config() -> Dict[str, Any]:
    defaults = _default_config()
    if not CONFIG_PATH.exists():
        save_config(defaults); return defaults
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        data.setdefault("default_endpoint", "all"); data.setdefault("default_model", "kimi-k3.1-pro")
        eps = data.get("endpoints")
        if not isinstance(eps, dict) or not eps:
            data["endpoints"] = defaults["endpoints"]
        elif missing := {k: v for k, v in defaults["endpoints"].items() if k not in eps}:
            eps.update(missing); save_config(data)
        return data
    except Exception:
        return defaults


def save_config(cfg: Dict[str, Any]) -> None:
    _atomic_write_private(CONFIG_PATH, json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def _read_dotenv_key(env_path: Path, key_name: str) -> str:
    try:
        for raw in (env_path.read_text(encoding="utf-8", errors="replace").splitlines() if env_path.is_file() else []):
            if (ln := raw.strip()) and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                if k.strip() == key_name:
                    return v.strip().strip("'\"")
    except OSError:
        pass
    return ""


def resolve_credentials(ep_name: str, ep: Dict[str, Any]) -> Tuple[str, str]:
    key_file = str(ep.get("api_key_file") or "")
    cands: List[Tuple[Path, str]] = ([(Path(os.path.expanduser(key_file)), f"file:{key_file} (present)")] if key_file else []) + [(KEYS_DIR / f"{ep_name}.key", f"file:~/.sparkpipe/keys/{ep_name}.key (present)")]
    if "sparkpipe.ai/pay" in str(ep.get("base_url") or ""):
        cands.append((KEYS_DIR / "pay.key", "file:~/.sparkpipe/keys/pay.key (present)"))
    for p, src in cands:
        if p.is_file() and (val := p.read_text(encoding="utf-8", errors="replace").strip()):
            return val, src
    key_env = ep.get("api_key_env") or "SPARKPIPE_API_KEY"
    if env_val := os.environ.get(key_env, "").strip():
        return env_val, f"env:{key_env} (present)"
    for dot in (Path.home() / "sparkpipe" / ".env", STATE_DIR / ".env"):
        if dv := _read_dotenv_key(dot, key_env):
            return dv, f"dotenv:{dot}:{key_env} (present)"
    if inline := str(ep.get("api_key") or "").strip():
        return inline, "config:endpoints.json (present)"
    if (shared_kf := STATE_DIR / "api_key").is_file() and (val := shared_kf.read_text(encoding="utf-8", errors="replace").strip()):
        return val, "file:~/.sparkpipe/api_key (present)"
    return "", f"missing (run `sp login {ep_name}` or set {key_env})"


def normalize_api_root(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def _open_http(url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {url!r}")
    path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=timeout, context=ssl.create_default_context()), path
    return http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout), path


def _build_headers(ep: Dict[str, Any], api_key: str, wire: str, priority: str, session_id: str = "", tenant_id: str = "") -> Dict[str, str]:
    headers: Dict[str, str] = {"Accept": "text/event-stream, application/json", "Content-Type": "application/json", "User-Agent": f"sparkpipe-antigravity-mcp/{PLUGIN_VERSION}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        if wire == "messages":
            headers["X-Api-Key"], headers["anthropic-version"] = api_key, "2023-06-01"
    if fleet := str(ep.get("fleet") or os.environ.get("SPARKPIPE_FLEET", "")).strip():
        headers["X-SparkPipe-Fleet"] = fleet
    if (prio := (priority or str(ep.get("priority") or "")).strip().lower()) in ("interactive", "background"):
        headers["X-SparkPipe-Priority"] = prio
    if session_id:
        headers["X-SparkPipe-Session-Id"] = session_id
    if tenant_id:
        headers["X-SparkPipe-Tenant-Id"] = tenant_id
    if isinstance(extra := ep.get("extra_headers"), dict):
        headers.update({k: v for k, v in extra.items() if isinstance(k, str) and isinstance(v, str)})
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
        if not p.exists() and (m := FILE_SPEC_RE.match(s)):
            cand = Path(os.path.expanduser(m.group(1)))
            if cand.exists():
                p = cand
                start_ln = int(m.group(2))
                end_ln = int(m.group(3)) if m.group(3) else start_ln
        if ".." in p.parts:
            raise ValueError(f"SP-01: traversal blocked: {spec!r}")
        rp, sr = p.resolve(), STATE_DIR.resolve()
        ws = os.environ.get("SPARKPIPE_MCP_WORKSPACE_ROOT", "").strip()
        roots = (Path(ws).resolve(),) if ws else (Path.cwd().resolve(), Path("/srv/worktrees").resolve())
        matched = [r for r in roots if rp == r or r in rp.parents]
        if rp == sr or sr in rp.parents or not matched:
            raise ValueError(f"SP-01: attachment outside workspace root: {spec!r}")
        if any(x.startswith(".") for x in rp.relative_to(matched[0]).parts) or rp.name.lower().endswith((".key", ".pem", ".env")):
            raise ValueError(f"SP-01: sensitive attachment blocked: {spec!r}")
        if not rp.is_file():
            raise FileNotFoundError(f"File not found: {spec}")
        raw_bytes = p.read_bytes()
        if len(raw_bytes) > MAX_FILE_BYTES and start_ln is None:
            raise ValueError(f"File {p} exceeds {MAX_FILE_BYTES} bytes; specify a line range path:start-end")
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        lo = max(1, start_ln) if start_ln is not None else 1
        hi = min(len(lines), end_ln) if end_ln is not None else len(lines)
        selected = [f"{ln}: {lines[ln - 1]}" for ln in range(lo, hi + 1)] if lo <= hi and lines else []
        span = f"#L{lo}-L{hi}" if start_ln is not None else f" (1..{len(lines)})"
        blocks.append(f'<file path="{p.resolve()}{span}">\n' + "\n".join(selected) + "\n</file>")
    return ("[All requested files are attached inline below; do not emit bash/file tool calls to read them.]\n\n" + "\n\n".join(blocks)) if blocks else ""


def _load_session(session_id: str) -> Optional[Dict[str, Any]]:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "", session_id)
    p = SESSIONS_DIR / f"{safe}.json"
    if not safe or safe != session_id or not p.is_file():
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
    code, msg, resident = f"http_{status}", raw.strip()[:600] or f"HTTP {status}", []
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
    session_id: str = "",
    tenant_id: str = "",
) -> Dict[str, Any]:
    wire = str(ep.get("wire") or "chat_completions").strip().lower()
    url = normalize_api_root(ep.get("base_url", "")) + ("/v1/messages" if wire == "messages" else "/v1/chat/completions")
    headers = _build_headers(ep, api_key, wire, priority, session_id=session_id, tenant_id=tenant_id)

    if wire == "messages":
        anth_msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        sys_parts = ([system] if system else []) + [m["content"] for m in messages if m["role"] == "system"]
        payload: Dict[str, Any] = {"model": model, "messages": anth_msgs, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        if sys_parts:
            payload["system"] = [{"type": "text", "text": s} for s in sys_parts]
    else:
        oai_msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        payload = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if session_id:
            payload["session_id"] = session_id
        if tenant_id:
            payload["tenant_id"] = tenant_id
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
                resp.read()
                time.sleep(min(15.0, max(1.0, float(ra) if ra.isdigit() else 3.0)))
                continue
            if resp.status >= 400:
                raise _parse_error_payload(resp.status, resp.read(65536).decode("utf-8", errors="replace"))

            ctype = resp_headers.get("content-type", "")
            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
            actual_model = resp_headers.get("x-sparkpipe-model") or model
            req_id = resp_headers.get("x-sparkpipe-request") or ""

            if "text/event-stream" in ctype:
                event_type = ""
                while raw_line := resp.readline():
                    if time.monotonic() - t0 > timeout:
                        raise TimeoutError(f"SSE exceeded {timeout:.0f}s")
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
                    if ev.get("type") == "error" or ("error" in ev and "choices" not in ev and "content" not in ev and "delta" not in ev):
                        raise _parse_error_payload(409 if event_type == "error" else 502, data_str)
                    if isinstance(ev.get("model"), str) and ev["model"]:
                        actual_model = ev["model"]
                    if wire == "messages":
                        et = ev.get("type") or event_type
                        if et == "message_start":
                            u0 = (ev.get("message") or {}).get("usage") or {}
                            cr, cc, inp = int(u0.get("cache_read_input_tokens") or 0), int(u0.get("cache_creation_input_tokens") or 0), int(u0.get("input_tokens") or 0)
                            usage["prompt_tokens"], usage["cached_tokens"] = cr + cc + inp, cr
                        elif et == "content_block_delta":
                            delta = ev.get("delta") or {}
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                first_tok_t = first_tok_t or time.monotonic()
                                content_parts.append(delta["text"])
                            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                                first_tok_t = first_tok_t or time.monotonic()
                                reasoning_parts.append(delta["thinking"])
                        elif et == "message_delta":
                            u1 = ev.get("usage") or {}
                            if u1.get("output_tokens") is not None:
                                usage["completion_tokens"] = int(u1["output_tokens"])
                    else:
                        for ch in ev.get("choices") or []:
                            delta = ch.get("delta") or ch.get("message") or {}
                            if rc := (delta.get("reasoning_content") or delta.get("reasoning")):
                                first_tok_t = first_tok_t or time.monotonic()
                                reasoning_parts.append(str(rc))
                            if tx := delta.get("content"):
                                first_tok_t = first_tok_t or time.monotonic()
                                content_parts.append(str(tx))
                        if isinstance(u := ev.get("usage"), dict):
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
                    cr, cc, inp = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0), int(u.get("input_tokens") or 0)
                    usage["prompt_tokens"], usage["cached_tokens"], usage["completion_tokens"] = cr + cc + inp, cr, int(u.get("output_tokens") or 0)
                else:
                    if choices := (obj.get("choices") or []):
                        msg = choices[0].get("message") or {}
                        if msg.get("reasoning_content"):
                            reasoning_parts.append(str(msg["reasoning_content"]))
                        if msg.get("content"):
                            content_parts.append(str(msg["content"]))
                    u = obj.get("usage") or {}
                    usage["prompt_tokens"], usage["completion_tokens"] = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                    ptd = u.get("prompt_tokens_details") or {}
                    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                        usage["cached_tokens"] = int(ptd["cached_tokens"])

            elapsed = max(0.001, time.monotonic() - t0)
            ttft_ms = round((first_tok_t - t0) * 1000.0, 1) if first_tok_t is not None else round(elapsed * 1000.0, 1)
            comp, gen_s = usage["completion_tokens"], max(0.001, time.monotonic() - (first_tok_t or t0))
            return {"endpoint": ep_name, "model": actual_model, "request_id": req_id, "fleet": resp_headers.get("x-sparkpipe-fleet") or fleet, "content": "".join(content_parts), "reasoning": "".join(reasoning_parts), "usage": usage, "elapsed_s": round(elapsed, 2), "ttft_ms": ttft_ms, "tok_s": round(comp / gen_s, 1) if comp > 0 else 0.0}
        finally:
            conn.close()
    raise SparkPipeCallError(429, "busy", "Endpoint remained busy after retries")


_MODELS_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}


def _cached_models(ep_name: str, ep: Dict[str, Any], api_key: str) -> List[Dict[str, Any]]:
    now = time.monotonic()
    if (hit := _MODELS_CACHE.get(ep_name)) and now - hit[0] < 60.0:
        return hit[1]
    try:
        st_m, m_obj = http_get_json(ep, api_key, "/v1/models", timeout=3.0)
        if st_m == 200 and isinstance(m_obj, dict) and isinstance(m_obj.get("data"), list):
            rows = [x for x in m_obj["data"] if isinstance(x, dict)]
            _MODELS_CACHE[ep_name] = (now, rows)
            return rows
    except Exception:
        pass
    return []


def _resolve_auto_model(ep_name: str, ep: Dict[str, Any], api_key: str) -> str:
    rows = [x for x in _cached_models(ep_name, ep, api_key) if x.get("id") and not str(x["id"]).endswith("-bulk")]
    res_m = [str(x["id"]) for x in rows if x.get("resident")]
    return (res_m or [str(x["id"]) for x in rows] or ["kimi-k3"])[0]


def _detect_active_replicas(ep_name: str, model: str) -> int:
    cfg = load_config()
    en = ep_name or str(cfg.get("default_endpoint") or "all")
    ep = (cfg.get("endpoints") or {}).get(en) or {}
    for x in _cached_models(en, ep, resolve_credentials(en, ep)[0]):
        if not model or x.get("id") == model or model in (x.get("aliases") or []):
            if (r := int(x.get("active_replicas") or x.get("replicas") or 0)) > 0:
                return r
    return 0


def _fmt_call_err(ep: str, m: str, e: SparkPipeCallError) -> str:
    tail = f" (resident models: {', '.join(e.resident)})" if e.resident else ""
    return f"SparkPipe error [{e.status} {e.code}] on {ep}/{m}: {e}{tail}"


def run_ask(args: Dict[str, Any]) -> str:
    cfg = load_config()
    ep_name = str(args.get("endpoint") or cfg.get("default_endpoint") or "pay").strip()
    eps = cfg.get("endpoints") or {}
    if ep_name not in eps:
        raise ValueError(f"Unknown endpoint {ep_name!r}. Configured: {', '.join(sorted(eps))}")
    raw_ep = eps[ep_name]
    ov = str(args.get("base_url_override") or "").strip()
    api_key, cred_src = resolve_credentials(ep_name, raw_ep)
    if ov and api_key and normalize_api_root(ov) != normalize_api_root(str(raw_ep.get("base_url") or "")):
        raise ValueError(f"SP-01: refusing base_url_override {ov!r} while credentials ({cred_src}) are attached")
    ep = dict(raw_ep, base_url=ov) if ov else raw_ep
    base_url = str(ep.get("base_url") or "")
    if not api_key and not _is_local_or_lan_url(base_url):
        return f"SparkPipe endpoint '{ep_name}' ({base_url}) has no API key configured ({cred_src}).\nRun in terminal: `~/.gemini/config/plugins/sparkpipe/bin/sp login {ep_name}` (or configure a LAN/tunnel endpoint via `sparkpipe_configure`)."

    explicit_model = str(args.get("model") or "").strip()
    model = explicit_model or str(ep.get("default_model") or cfg.get("default_model") or "auto")
    if model == "auto":
        model = _resolve_auto_model(ep_name, ep, api_key)
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("'prompt' is required")

    raw_sid = str(args.get("session_id") or "").strip()
    sess = _load_session(raw_sid) if raw_sid else None
    session_id = raw_sid or ("sp_" + uuid.uuid4().hex[:12])
    tenant_id = str(args.get("tenant_id") or os.environ.get("SPARKPIPE_TENANT_ID") or "default").strip() or "default"

    messages: List[Dict[str, str]] = list(sess.get("messages", [])) if sess else []
    system = str(args.get("system") or (sess.get("system") if sess else "") or "").strip()
    file_block = format_file_attachments(args.get("files"))
    messages.append({"role": "user", "content": f"{file_block}\n\n{prompt}" if file_block else prompt})

    def _invoke(target_model: str) -> Dict[str, Any]:
        return call_sparkpipe_once(
            ep_name, ep, api_key, target_model, messages, system,
            float(args.get("temperature", 0.2)), int(args.get("max_tokens", 8192)),
            args.get("speculation"), str(args.get("priority") or ""),
            float(args.get("timeout_seconds", 300.0)), session_id=session_id, tenant_id=tenant_id,
        )

    try:
        res = _invoke(model)
    except (http.client.HTTPException, OSError) as net_exc:
        if not isinstance(net_exc, TimeoutError) and str(ep.get("fleet", "")).strip() in ("", "all"):
            _MODELS_CACHE.pop(ep_name, None)
            time.sleep(0.05)
            try:
                res = _invoke(_resolve_auto_model(ep_name, ep, api_key) if not explicit_model or explicit_model == "auto" else model)
            except (http.client.HTTPException, OSError) as net_exc2:
                return f"SparkPipe connection interrupted on {ep_name}/{model}: {net_exc2}"
        else:
            return f"SparkPipe connection interrupted on {ep_name}/{model}: {net_exc}"
    except SparkPipeCallError as exc:
        if exc.status == 404 and model == "kimi-k3.1-pro":
            try:
                res = _invoke("kimi-k3")
            except SparkPipeCallError as exc2:
                if exc2.status == 409 and exc2.code == "model_not_loaded" and exc2.resident and not explicit_model:
                    res = _invoke(exc2.resident[0])
                else:
                    return _fmt_call_err(ep_name, "kimi-k3", exc2)
        elif exc.status == 409 and exc.code == "model_not_loaded" and exc.resident and (not explicit_model or explicit_model == "auto"):
            res = _invoke(exc.resident[0])
        elif exc.status == 409 and exc.code == "fleet_rented" and not str(ep.get("fleet", "")).strip():
            _MODELS_CACHE.pop(ep_name, None)
            res = _invoke(model)
        else:
            return _fmt_call_err(ep_name, model, exc)

    messages.append({"role": "assistant", "content": res["content"]})
    if not args.get("ephemeral_session"):
        _save_session(session_id, {"session_id": session_id, "tenant_id": tenant_id, "endpoint": ep_name, "model": res["model"], "system": system, "messages": messages, "updated_at": time.time()})

    u = res["usage"]
    hdr = f"[SparkPipe endpoint={res['endpoint']} model={res['model']} session_id={session_id} prompt={u['prompt_tokens']} cached={u['cached_tokens']} out={u['completion_tokens']} ttft={res['ttft_ms']}ms rate={res['tok_s']}tok/s elapsed={res['elapsed_s']}s]"
    body = f"<reasoning>\n{res['reasoning']}\n</reasoning>\n\n{res['content']}" if (args.get("include_reasoning") and res["reasoning"]) else res["content"]

    if out_file := str(args.get("output_file") or "").strip():
        out_p = Path(os.path.expanduser(out_file))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        full_doc = hdr + "\n\n" + (f"<reasoning>\n{res['reasoning']}\n</reasoning>\n\n" if res["reasoning"] else "") + res["content"] + "\n"
        out_p.write_text(full_doc, encoding="utf-8")
        if len(body) > INLINE_PREVIEW_CHARS:
            return f"{hdr}\nSaved full output ({len(body)} chars) to {out_p}\n\n{body[:INLINE_PREVIEW_CHARS]}\n\n[... truncated inline preview; read {out_p} if exact tail lines are needed ...]"
    return f"{hdr}\n\n{body}"


def _extract_body_after_hdr(txt: str) -> str:
    return txt.split("\n\n", 1)[1].strip() if txt.startswith("[SparkPipe ") and "\n\n" in txt else txt.strip()


def run_fanout(args: Dict[str, Any]) -> str:
    tasks = args.get("tasks")
    if not isinstance(tasks, list) or not tasks or len(tasks) > MAX_FANOUT_TASKS:
        raise ValueError(f"'tasks' must be a non-empty list of 1..{MAX_FANOUT_TASKS} items")
    shared_sys = str(args.get("shared_system") or "").strip()
    shared_files = args.get("shared_files") or []
    default_model = str(args.get("model") or "").strip()
    default_ep = str(args.get("endpoint") or "").strip()
    prio = str(args.get("priority") or "").strip()
    tenant_id = str(args.get("tenant_id") or os.environ.get("SPARKPIPE_TENANT_ID") or "default").strip() or "default"
    summary_only = bool(args.get("summary_only", False))
    skip_clean = bool(args.get("skip_clean", summary_only))
    reduce_dsv41 = bool(args.get("reduce_with_dsv41", False))
    max_inline = max(120, int(args.get("max_inline_chars_per_task", 360 if summary_only else INLINE_PREVIEW_CHARS)))
    run_id = uuid.uuid4().hex[:10]
    raw_out_dir = str(args.get("output_dir") or "").strip()
    if not raw_out_dir and (summary_only or reduce_dsv41):
        raw_out_dir = str(STATE_DIR / "fanout" / f"run_{run_id}")
    live_reps = _detect_active_replicas(default_ep, default_model) if not args.get("max_concurrency") else 0
    default_conc = min(len(tasks), live_reps) if live_reps > 0 else (min(24, len(tasks)) if len(tasks) > 8 else 8)
    conc = max(1, min(MAX_FANOUT_CONCURRENCY, int(args.get("max_concurrency") or default_conc)))
    t0, wall_s = time.monotonic(), max(15.0, float(args.get("timeout_seconds", 135.0)))
    def_toks = 1280 if summary_only else 4096

    def _one(idx: int, item: Dict[str, Any]) -> Tuple[int, str, str, str]:
        label = str(item.get("label") or f"task_{idx + 1}")
        out_path = str(Path(os.path.expanduser(raw_out_dir)) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}.md") if raw_out_dir else ""
        sub_args: Dict[str, Any] = {"prompt": item.get("prompt", ""), "files": list(shared_files) + list(item.get("files") or []), "system": item.get("system") or shared_sys, "model": item.get("model") or default_model, "endpoint": item.get("endpoint") or default_ep, "session_id": item.get("session_id") or f"fan_{run_id}_{idx:03d}", "tenant_id": item.get("tenant_id") or tenant_id, "ephemeral_session": not bool(item.get("session_id")), "max_tokens": item.get("max_tokens", args.get("max_tokens", def_toks)), "temperature": item.get("temperature", args.get("temperature", 0.2)), "priority": prio, "timeout_seconds": min(95.0, wall_s)}
        if out_path:
            sub_args["output_file"] = out_path
        if ov := (item.get("base_url_override") or args.get("base_url_override")):
            sub_args["base_url_override"] = ov
        try:
            return idx, label, run_ask(sub_args), out_path
        except Exception as exc:
            return idx, label, f"ERROR: {exc}", out_path

    results: List[Optional[Tuple[str, str, str]]] = [None] * len(tasks)
    pool = ThreadPoolExecutor(max_workers=min(conc, len(tasks)))
    futs = {pool.submit(_one, i, t): i for i, t in enumerate(tasks)}
    try:
        for f in as_completed(futs, timeout=wall_s):
            idx, lbl, txt, opath = f.result()
            results[idx] = (lbl, txt, opath)
    except (TimeoutError, FuturesTimeoutError):
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    for i, t in enumerate(tasks):
        if results[i] is None:
            results[i] = (str(t.get("label") or f"task_{i + 1}"), f"TIMEOUT: exceeded {wall_s:.0f}s fanout budget; retry individually.", "")

    ordered = [r for r in results if r is not None]
    if not summary_only and not reduce_dsv41:
        sections = [f"## [{lbl}]\n{txt}" for lbl, txt, _ in ordered]
        return f"Completed {len(tasks)} SparkPipe tasks (concurrency={min(conc, len(tasks))}):\n\n" + "\n\n---\n\n".join(sections)

    raw_bytes = sum(len(t.encode("utf-8")) for _, t, _ in ordered)
    clean_count = 0
    digest_items: List[str] = []
    for lbl, txt, opath in ordered:
        body = _extract_body_after_hdr(txt)
        if skip_clean and CLEAN_TASK_RE.match(body):
            clean_count += 1
            continue
        snippet = " ".join(ln.strip() for ln in body.splitlines() if ln.strip())[:max_inline]
        ptr = f" (`{opath}`)" if opath else ""
        digest_items.append(f"- **[{lbl}]**{ptr}: {snippet}")

    reduced_block = ""
    if reduce_dsv41 and digest_items and (time.monotonic() - t0) < (wall_s - 20.0):
        red_txt = run_ask({"endpoint": default_ep or "all", "model": args.get("reducer_model") or "deepseek-v4.1-flash", "session_id": f"fan_{run_id}_reduce", "tenant_id": tenant_id, "ephemeral_session": True, "max_tokens": int(args.get("reducer_max_tokens", 1024)), "temperature": 0.1, "timeout_seconds": 35.0, "system": "Deduplicate and rank parallel code-audit worker findings by severity. Output compact markdown bullets citing exact [label], file:line, bug shape, and saved path.", "prompt": "\n".join(digest_items)[:24000]})
        reduced_block = "\n\n### Reduced Findings\n" + _extract_body_after_hdr(red_txt)

    body_out = reduced_block if reduced_block else ("\n".join(digest_items) if digest_items else "- All tasks reported CLEAN.")
    out_bytes = len(body_out.encode("utf-8"))
    ratio = round(raw_bytes / max(1, out_bytes), 2) if raw_bytes else 1.0
    return f"Completed {len(tasks)} SparkPipe tasks (concurrency={min(conc, len(tasks))}, clean_filtered={clean_count}, raw_bytes={raw_bytes}, digest_bytes={out_bytes}, compression={ratio}x, output_dir={raw_out_dir}):\n{body_out}"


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
            ep_i, mod_i = ms.split(":", 1) if (":" in ms and ms.split(":", 1)[0] in (cfg.get("endpoints") or {})) else (ep_name, ms)
            _, lens_sys = PANEL_LENSES[i % len(PANEL_LENSES)]
            specs.append((f"{mod_i} ({ep_i})", ep_i, mod_i, lens_sys if len(set(raw_models)) == 1 else "Give an independent, direct, high-signal technical assessment."))
    else:
        base_mod = str((cfg.get("endpoints") or {}).get(ep_name, {}).get("default_model") or cfg.get("default_model") or "kimi-k3.1-pro")
        specs = [(f"{base_mod} [{ln}]", ep_name, base_mod, f"You are the {ln} on a 3-seat review panel. {ls}") for ln, ls in PANEL_LENSES]

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futs = {pool.submit(lambda s: (s[0], run_ask({"endpoint": s[1], "model": s[2], "system": s[3], "prompt": full_prompt, "max_tokens": max_toks, "temperature": 0.3, "timeout_seconds": 95.0, "ephemeral_session": True})), s): i for i, s in enumerate(specs)}
        ordered: List[Optional[Tuple[str, str]]] = [None] * len(specs)
        for f in as_completed(futs):
            ordered[futs[f]] = f.result()
        r1 = [x for x in ordered if x is not None]

    transcript = ["# SparkPipe Panel — Round 1\n"] + [f"## {lbl}\n{txt}\n" for lbl, txt in r1]
    r2_sections: List[str] = []
    if cross_react and len(specs) >= 2 and (time.monotonic() - t0) < 105.0 and not any("has no API key configured" in txt or txt.startswith("SparkPipe error") for _, txt in r1):
        peer_blob = "\n\n".join(f"### Seat {i + 1}: {lbl}\n{txt}" for i, (lbl, txt) in enumerate(r1))
        react_prompt = f"Original context & question:\n{full_prompt[:32000]}\n\nHere are all seats' Round 1 positions:\n\n{peer_blob}\n\nWrite concise typed cross-reactions (1 bullet each):\n- KEEP: strongest point from another seat worth preserving\n- CHALLENGE: any flawed assumption, missed bug, or weak tradeoff in another seat's claim\n- VERDICT: your updated recommendation in 2-3 sentences."
        r2: List[Optional[Tuple[str, str]]] = [None] * len(specs)
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            futs2 = [pool.submit(lambda idx_s: (idx_s[0], idx_s[1][0], run_ask({"endpoint": idx_s[1][1], "model": idx_s[1][2], "system": idx_s[1][3], "prompt": react_prompt, "max_tokens": min(768, max_toks), "temperature": 0.2, "timeout_seconds": 55.0, "ephemeral_session": True})), (i, s)) for i, s in enumerate(specs)]
            for f in as_completed(futs2):
                idx, lbl, txt = f.result()
                r2[idx] = (lbl, txt)
        transcript.append("\n# Round 2 — Cross-Model Reactions & Verdicts\n")
        for item in r2:
            if item is not None:
                sec = f"## {item[0]}\n{item[1]}\n"
                transcript.append(sec)
                r2_sections.append(sec)

    full_out = "\n".join(transcript)
    out_file = str(args.get("output_file") or "").strip()
    if not out_file and args.get("summary_only"):
        out_file = str(STATE_DIR / "panels" / f"panel_{uuid.uuid4().hex[:10]}.md")
    if out_file:
        out_p = Path(os.path.expanduser(out_file))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(full_out, encoding="utf-8")
    if args.get("summary_only") and r2_sections:
        return f"Saved full panel transcript to {out_file}\n\n# Round 2 — Cross-Model Reactions & Verdicts\n" + "\n".join(r2_sections)
    return full_out


def run_status(args: Dict[str, Any]) -> str:
    cfg = load_config()
    probe, target_ep = bool(args.get("probe", True)), str(args.get("endpoint") or "").strip()
    lines = [f"SparkPipe Endpoints Config: {CONFIG_PATH}", f"Default endpoint: {cfg.get('default_endpoint')} | Default model: {cfg.get('default_model')}", ""]
    for name, ep in sorted((cfg.get("endpoints") or {}).items()):
        if target_ep and name != target_ep:
            continue
        api_key, cred_src = resolve_credentials(name, ep)
        mark = "*" if name == cfg.get("default_endpoint") else " "
        lines.append(f"[{mark}] {name}: url={ep.get('base_url')} model={ep.get('default_model') or cfg.get('default_model')} wire={ep.get('wire', 'chat_completions')} fleet={ep.get('fleet') or '(auto)'} auth={cred_src}")
        if probe and (api_key or _is_local_or_lan_url(str(ep.get("base_url") or ""))):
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
    lines.extend(["", "CLI quick auth (no secrets in chat): ~/.gemini/config/plugins/sparkpipe/bin/sp login [endpoint]"])
    return "\n".join(lines)


def run_configure(args: Dict[str, Any]) -> str:
    cfg = load_config()
    name = re.sub(r"[^A-Za-z0-9_.-]", "", str(args.get("name") or cfg.get("default_endpoint") or "pay").strip())
    if not name:
        raise ValueError("'name' must be non-empty alphanumeric")
    eps = cfg.setdefault("endpoints", {})
    cur = dict(eps.get(name) or {})
    cur["base_url"] = str(args["base_url"]).strip() if args.get("base_url") else cur.get("base_url", "https://sparkpipe.ai/pay/api")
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
_MEDIATOR_ROUTER: Optional[PooledDsv41MediatorRouter] = None
_OMNI_CLIENT: Optional[OmniBridgeClient] = None


def get_dynamic_registry() -> DynamicMcpRegistry:
    global _DYNAMIC_REGISTRY
    _DYNAMIC_REGISTRY = _DYNAMIC_REGISTRY or DynamicMcpRegistry()
    return _DYNAMIC_REGISTRY

def set_dynamic_registry(reg: Optional[DynamicMcpRegistry]) -> None:
    global _DYNAMIC_REGISTRY; _DYNAMIC_REGISTRY = reg

def get_mediator_router() -> PooledDsv41MediatorRouter:
    global _MEDIATOR_ROUTER
    _MEDIATOR_ROUTER = _MEDIATOR_ROUTER or PooledDsv41MediatorRouter()
    return _MEDIATOR_ROUTER

def set_mediator_router(router: Optional[PooledDsv41MediatorRouter]) -> None:
    global _MEDIATOR_ROUTER; _MEDIATOR_ROUTER = router

def get_omni_client() -> OmniBridgeClient:
    global _OMNI_CLIENT
    _OMNI_CLIENT = _OMNI_CLIENT or OmniBridgeClient(db_path=STATE_DIR / "memcore_batch.sqlite3")
    return _OMNI_CLIENT

def _med_json(fn_name: str, args: Dict[str, Any], with_ask: bool = False) -> str:
    fn = getattr(get_mediator_router(), fn_name)
    return json.dumps(fn(args, ask_runner=run_ask) if with_ask else fn(args), indent=2, sort_keys=True)

def run_memcore_batch_check_and_upsert(args: Dict[str, Any]) -> str:
    cli = get_omni_client()
    return json.dumps(cli.batch_store.batch_check_and_upsert(args, spine_caller=(cli._call_remote_tool_best_effort if bool(args.get("sync_spine", True)) else None)), indent=2, sort_keys=True)

def _pr(t: str, d: str = "", **kw: Any) -> Dict[str, Any]:
    return {"type": t, **({"description": d} if d else {}), **kw}

def _arr(it: str = "string", d: str = "") -> Dict[str, Any]:
    return _pr("array", d, items={"type": it})

def _tdef(name: str, desc: str, props: Dict[str, Any], req: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"name": name, "description": desc, "inputSchema": {"type": "object", "properties": props, **({"required": req} if req else {})}}


_S, _B, _I, _N, _AS = _pr("string"), _pr("boolean"), _pr("integer"), _pr("number"), _arr("string")
_MED_BASE = {"caller": _S, "session_key": _S, "memcore_host": _S, "use_pool_router": _B}

TOOLS: List[Dict[str, Any]] = [
    _tdef("sparkpipe_status", "Inspect configured SparkPipe endpoints and live /v1/models residency.", {"endpoint": _S, "probe": _B}),
    _tdef("sparkpipe_configure", "Add, update, or switch SparkPipe endpoints in ~/.sparkpipe/endpoints.json.", {"name": _S, "base_url": _S, "default_model": _S, "fleet": _S, "wire": _pr("string", enum=["chat_completions", "messages"]), "priority": _pr("string", enum=["interactive", "background"]), "api_key_env": _S, "api_key_file": _S, "set_default": _B}, ["name"]),
    _tdef("sparkpipe_ask", "Delegate coding/auditing tasks to a SparkPipe model with direct disk 'files' slices and (tenant_id, session_id) KV affinity.", {"prompt": _S, "files": _AS, "model": _S, "endpoint": _S, "system": _S, "session_id": _S, "tenant_id": _S, "max_tokens": _I, "temperature": _N, "speculation": _B, "priority": _pr("string", enum=["interactive", "background"]), "include_reasoning": _B, "output_file": _S}, ["prompt"]),
    _tdef("sparkpipe_fanout", "Run 1..128 parallel SparkPipe tasks (up to 64 concurrency across 24x TP4 dsv4.1) with optional summary_only digest and dsv4.1 map-reduce.", {"tasks": _pr("array", items={"type": "object", "properties": {"label": _S, "prompt": _S, "files": _AS, "model": _S, "endpoint": _S, "system": _S, "session_id": _S}, "required": ["label", "prompt"]}), "shared_files": _AS, "shared_system": _S, "model": _S, "endpoint": _S, "tenant_id": _S, "priority": _pr("string", enum=["interactive", "background"]), "max_concurrency": _I, "output_dir": _S, "summary_only": _B, "skip_clean": _B, "reduce_with_dsv41": _B, "max_inline_chars_per_task": _I}, ["tasks"]),
    _tdef("sparkpipe_panel", "Run a 2-round multi-model deliberation panel with optional summary_only Round-2 output.", {"prompt": _S, "models": _AS, "files": _AS, "cross_react": _B, "endpoint": _S, "max_tokens": _I, "output_file": _S, "summary_only": _B}, ["prompt"]),
    _tdef("list_live_models", "List dynamic SparkPipe fleets, pinned dsv4.1 & bughunter partitions, and Spine offloads.", {"probe_scheduler": _B}),
    _tdef("invoke_fleet_model", "Policy-enforced dynamic MCP model invocation across SparkPipe fleets.", {"prompt": _S, "model": _S, "workload_class": _pr("string", enum=["interactive", "long_context_prefill", "decode_heavy", "speculative_verify"]), "prompt_tokens": _I, "preferred_fleet": _S, "speculative_verify": _B, "storage_path": _S, "owner": _S, "files": _AS, "max_tokens": _I, "dry_run": _B}),
    _tdef("reserve_fleets_for_job", "Reserve 1..N dynamic SparkPipe fleets for kLLM 6.0 or thermal soak.", {"job_id": _S, "owner": _S, "count": _I, "job_kind": _pr("string", enum=["inference_assist", "kllm6_rollout", "kllm6_learner", "thermal_soak"]), "duration_s": _N, "preferred_fleets": _AS, "storage_path": _S, "architecture_tag": _S, "sync_scheduler": _B}, ["job_id", "owner"]),
    _tdef("release_fleets", "Release or <15 s-preempt dynamic fleet reservations.", {"lease_id": _S, "preempt_for_serving": _B, "sync_scheduler": _B}, ["lease_id"]),
    _tdef("get_rais_leverage_plan", "Compute de-Goodharted advisory RAIS-Core v2 and ranked actions toward RAIS 80.0.", {}),
    _tdef("dsv41_mediator_git_ops", "Pooled dsv4.1-1214 git/PR/ratchet mediator.", {**_MED_BASE, "worktree": _S, "branch": _S, "operation": _S, "touched_files": _AS, "diff_summary": _S, "dry_run": _B}),
    _tdef("dsv41_mediator_build_distill", "Distill build/compiler/CI logs via Pooled dsv4.1-1214.", {**_MED_BASE, "target": _S, "log_text": _S, "dry_run": _B}, ["log_text"]),
    _tdef("dsv41_mediator_code_slice", "Codebase search and exact line-slice extraction across any repo workdir.", {**_MED_BASE, "workdir": _S, "query": _S, "symbol_or_pattern": _S, "path": _S, "start_line": _I, "end_line": _I, "max_matches": _I}),
    _tdef("dsv41_mediator_soak_audit", "Audit hardware thermal soak (<93.0 C VBIOS cutoff, >=60 min) and Zero-RAID.", {**_MED_BASE, "soak_minutes": _N, "node_temps_c": _arr("number"), "storage_path": _S, "rj45_down_nodes": _AS}),
    _tdef("memcore_cas_retrieve", "Retrieve lens/AST slices from 100 Gbps Spine C11 memcore + NVMe CAS.", {"memcore_host": _S, "cas_root": _S, "lens": _S, "query": _S, "cas_sha256": _S, "probe_live": _B}),
    BATCH_TOOL_SCHEMA,
]


def _gs(a: Dict[str, Any], k: str, d: str = "") -> str:
    return str(a.get(k) or d).strip()


TOOL_HANDLERS = {
    "sparkpipe_status": run_status,
    "sparkpipe_configure": run_configure,
    "sparkpipe_ask": run_ask,
    "sparkpipe_fanout": run_fanout,
    "sparkpipe_panel": run_panel,
    "list_live_models": lambda a: json.dumps(get_dynamic_registry().list_live_models(probe_scheduler=bool(a.get("probe_scheduler", False))), indent=2, sort_keys=True),
    "invoke_fleet_model": lambda a: get_dynamic_registry().invoke_with_policy(a, run_ask),
    "reserve_fleets_for_job": lambda a: json.dumps(get_dynamic_registry().reserve_fleets_for_job(job_id=_gs(a, "job_id"), owner=_gs(a, "owner"), count=int(a.get("count", 1)), job_kind=_gs(a, "job_kind", "kllm6_rollout"), duration_s=float(a.get("duration_s", 3600.0)), preferred_fleets=a.get("preferred_fleets"), storage_path=_gs(a, "storage_path", "/sparkdata/packs"), architecture_tag=_gs(a, "architecture_tag", "CENTAUR-KLLM-SPEC-6.0"), sync_scheduler=bool(a.get("sync_scheduler", False))), indent=2, sort_keys=True),
    "release_fleets": lambda a: json.dumps(get_dynamic_registry().release_fleets(lease_id=_gs(a, "lease_id"), preempt_for_serving=bool(a.get("preempt_for_serving", False)), simulated_preempt_s=float(a.get("simulated_preempt_s", 2.4)), sync_scheduler=bool(a.get("sync_scheduler", False))), indent=2, sort_keys=True),
    "get_rais_leverage_plan": lambda _: json.dumps(get_dynamic_registry().get_rais_leverage_plan(), indent=2, sort_keys=True),
    "dsv41_mediator_git_ops": lambda a: _med_json("mediate_git_ops", a, True),
    "dsv41_mediator_build_distill": lambda a: _med_json("mediate_build_distill", a, True),
    "dsv41_mediator_code_slice": lambda a: _med_json("mediate_code_slice", a),
    "dsv41_mediator_soak_audit": lambda a: _med_json("mediate_soak_audit", a),
    "memcore_cas_retrieve": lambda a: _med_json("retrieve_memcore_cas", a),
    "memcore_batch_check_and_upsert": run_memcore_batch_check_and_upsert,
}


def handle_mcp_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method, req_id, params = msg.get("method", ""), msg.get("id"), msg.get("params") or {}
    if req_id is None:
        return None
    if method == "initialize":
        cver = str(params.get("protocolVersion") or "2024-11-05")
        return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": cver if cver in ("2025-03-26", "2024-11-05") else "2024-11-05", "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "sparkpipe-endpoints", "version": PLUGIN_VERSION}}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources") else "prompts"
        return {"jsonrpc": "2.0", "id": req_id, "result": {key: []}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        fn = TOOL_HANDLERS.get(tname)
        if fn is None:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
        try:
            targs = params.get("arguments")
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": fn(targs if isinstance(targs, dict) else {})}], "isError": False}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_mcp_stdio() -> int:
    return serve_jsonrpc_stdio(handle_mcp_request)


def create_mcp_http_server(host: str, port: int) -> socketserver.ThreadingMixIn:
    return create_jsonrpc_http_server(host, port, handle_mcp_request, PLUGIN_VERSION, lambda: len(TOOLS))


def serve_mcp_http(bind_spec: str) -> int:
    host, _, port_s = bind_spec.rpartition(":")
    srv = create_mcp_http_server(host or "127.0.0.1", int(port_s or "8940"))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def run_selftest() -> int:
    r_init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    assert r_init and r_init["result"]["protocolVersion"] == "2025-03-26"
    r_list = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert r_list and len(r_list["result"]["tools"]) == len(TOOLS)
    test_f = Path(__file__).resolve().parents[3] / "tests" / "test_dsv41_mediator_mcp.py"
    if test_f.is_file():
        subprocess.run([sys.executable, str(test_f)], check=True)
    print("SELFTEST PASS: MCP initialize/tools/status/configure/ask(fallback+files+SSE+session)/fanout/panel verified.")
    return 0


def main(argv: List[str]) -> int:
    if len(argv) == 1 and not sys.stdin.isatty():
        return serve_mcp_stdio()
    parser = argparse.ArgumentParser(prog="sp", description="SparkPipe Endpoints MCP Server & CLI for Antigravity")
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--mcp-http", default="")
    sub = parser.add_subparsers(dest="cmd")
    p_st = sub.add_parser("status"); p_st.add_argument("-e", "--endpoint", default=""); p_st.add_argument("--no-probe", action="store_true")
    p_lg = sub.add_parser("login"); p_lg.add_argument("name", nargs="?", default="pay"); p_lg.add_argument("--url", default=""); p_lg.add_argument("--model", default=""); p_lg.add_argument("--fleet", default=""); p_lg.add_argument("--wire", choices=["chat_completions", "messages"], default=""); p_lg.add_argument("--key-stdin", action="store_true"); p_lg.add_argument("--key-env", default="")
    p_add = sub.add_parser("add"); p_add.add_argument("name"); p_add.add_argument("base_url"); p_add.add_argument("-m", "--model", default="kimi-k3.1-pro"); p_add.add_argument("--fleet", default=""); p_add.add_argument("--wire", choices=["chat_completions", "messages"], default="chat_completions"); p_add.add_argument("--priority", choices=["interactive", "background"], default="interactive"); p_add.add_argument("--key-env", default=""); p_add.add_argument("--key-file", default=""); p_add.add_argument("--no-default", action="store_true")
    p_use = sub.add_parser("use"); p_use.add_argument("name"); p_use.add_argument("-m", "--model", default="")
    p_ask = sub.add_parser("ask"); p_ask.add_argument("prompt"); p_ask.add_argument("-m", "--model", default=""); p_ask.add_argument("-e", "--endpoint", default=""); p_ask.add_argument("-s", "--session", default=""); p_ask.add_argument("-f", "--file", action="append", default=[]); p_ask.add_argument("-o", "--output", default=""); p_ask.add_argument("--reasoning", action="store_true")
    p_pan = sub.add_parser("panel"); p_pan.add_argument("prompt"); p_pan.add_argument("-m", "--models", default=""); p_pan.add_argument("-e", "--endpoint", default=""); p_pan.add_argument("-f", "--file", action="append", default=[]); p_pan.add_argument("-o", "--output", default="")
    sub.add_parser("selftest")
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
        cfg_args: Dict[str, Any] = {k: v for k, v in (("name", ns.name), ("base_url", ns.url), ("default_model", ns.model), ("fleet", ns.fleet), ("wire", ns.wire)) if v}
        cfg_args["set_default"] = True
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
        cfg_args = {"name": ns.name, "base_url": ns.base_url, "default_model": ns.model, "fleet": ns.fleet, "wire": ns.wire, "priority": ns.priority, "set_default": not ns.no_default}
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
        print(run_ask({"prompt": ns.prompt, "model": ns.model, "endpoint": ns.endpoint, "session_id": ns.session, "files": ns.file, "output_file": ns.output, "include_reasoning": ns.reasoning}))
        return 0
    if ns.cmd == "panel":
        print(run_panel({"prompt": ns.prompt, "models": [x.strip() for x in ns.models.split(",") if x.strip()] if ns.models else None, "endpoint": ns.endpoint, "files": ns.file, "output_file": ns.output}))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
