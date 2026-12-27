#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import http.server
import json
import os
from pathlib import Path
import socketserver
import sqlite3
import ssl
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

TAILSCALE_SPINE_HOSTS: Tuple[str, ...] = ("100.84.14.59", "100.110.88.108")


def _state_dir() -> Path:
    return Path(os.environ.get("SPARKPIPE_STATE_DIR", os.path.expanduser("~/.sparkpipe")))


def _load_omni_token(state_dir: Optional[Path] = None) -> str:
    if env_tok := os.environ.get("SPARKPIPE_MCP_DEV_TOKEN", "").strip():
        return env_tok
    kf = (state_dir or _state_dir()) / "keys" / "omni_dev.key"
    return kf.read_text(encoding="utf-8", errors="replace").strip() if kf.is_file() else ""


def resolve_omni_urls(state_dir: Optional[Path] = None) -> Tuple[List[str], str]:
    tok = _load_omni_token(state_dir)
    if explicit := os.environ.get("SPARKPIPE_OMNI_MCP_URL", "").strip():
        return [explicit], tok
    if tok:
        return [*(f"http://{h}:18972/mcp_dev_{tok}/v1" for h in TAILSCALE_SPINE_HOSTS), f"https://sparkpipe.ai/mcp_dev_{tok}/v1"], tok
    return [f"http://{h}:18971/mcp" for h in TAILSCALE_SPINE_HOSTS], ""


def normalize_spine_tool_args(tool_name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
    ad = dict(raw_args or {})
    if tool_name == "dsv41_offload_assistant":
        txt = ad.get("raw_text") if ad.get("raw_text") is not None else ad.get("payload_text")
        if txt is not None:
            ad.setdefault("raw_text", str(txt))
            ad.setdefault("payload_text", str(txt))
    elif tool_name in ("cas_put_raw", "shadow_mgr_cas_put"):
        txt = ad.get("raw_text") if ad.get("raw_text") is not None else (ad.get("content") if ad.get("content") is not None else ad.get("payload_text"))
        if txt is not None:
            ad.setdefault("raw_text", str(txt))
    elif tool_name == "memcore_check_dead_end":
        prop = ad.get("proposal") if ad.get("proposal") is not None else ad.get("query")
        if prop is not None:
            ad.setdefault("proposal", str(prop))
    elif tool_name == "code_locate_and_slice":
        sym = ad.get("symbol_or_pattern") if ad.get("symbol_or_pattern") is not None else ad.get("query")
        if sym is not None:
            ad.setdefault("symbol_or_pattern", str(sym))
    elif tool_name == "memcore_get_lens" and not ad.get("max_budget_bytes"):
        ad["max_budget_bytes"] = 16384
    return ad


class LocalMemcoreBatchStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (_state_dir() / "memcore_batch.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path), timeout=5.0) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS file_coverage ("
                "scope TEXT NOT NULL, repo_sha TEXT NOT NULL, file_path TEXT NOT NULL, "
                "file_sha256 TEXT NOT NULL, shapes_json TEXT NOT NULL, notes TEXT NOT NULL, "
                "updated_at REAL NOT NULL, PRIMARY KEY (scope, repo_sha, file_path))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS epistemic_slots ("
                "slot_key TEXT PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL, "
                "value_json TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS dead_ends ("
                "dead_end_key TEXT PRIMARY KEY, scope TEXT NOT NULL, pattern TEXT NOT NULL, "
                "reason TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            conn.commit()

    def batch_check_and_upsert(
        self,
        args: Dict[str, Any],
        spine_caller: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        scope = str(args.get("scope") or "default").strip() or "default"
        repo_sha = str(args.get("repo_sha") or "HEAD").strip() or "HEAD"
        now = time.time()
        synced_spine = 0
        upserted_files = 0
        upserted_slots = 0
        upserted_graves = 0

        with sqlite3.connect(str(self.db_path), timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            for rec in args.get("upsert_completed") or []:
                fpath_raw = (rec.get("path") or rec.get("file_path")) if isinstance(rec, dict) else None
                if not fpath_raw:
                    continue
                fpath = str(fpath_raw).strip()
                fsha = str(rec.get("sha256") or "").strip()
                new_shapes = sorted({str(s).strip() for s in (rec.get("shapes") or []) if str(s).strip()})
                row = conn.execute(
                    "SELECT file_sha256, shapes_json FROM file_coverage WHERE scope=? AND repo_sha=? AND file_path=?",
                    (scope, repo_sha, fpath),
                ).fetchone()
                if row and (not fsha or row["file_sha256"] == fsha):
                    merged = sorted(set(json.loads(row["shapes_json"])) | set(new_shapes))
                else:
                    merged = new_shapes
                conn.execute(
                    "INSERT INTO file_coverage VALUES (?,?,?,?,?,?,?) "
                    "ON CONFLICT(scope, repo_sha, file_path) DO UPDATE SET "
                    "file_sha256=excluded.file_sha256, shapes_json=excluded.shapes_json, "
                    "notes=excluded.notes, updated_at=excluded.updated_at",
                    (scope, repo_sha, fpath, fsha, json.dumps(merged), str(rec.get("notes") or "")[:400], now),
                )
                upserted_files += 1

            for sl in args.get("upsert_slots") or []:
                if not isinstance(sl, dict) or not sl.get("slot_key"):
                    continue
                skey = str(sl["slot_key"]).strip()
                skind = str(sl.get("kind") or "STATE").strip().upper()
                sval = sl.get("value") if isinstance(sl.get("value"), dict) else {"value": sl.get("value")}
                conn.execute(
                    "INSERT INTO epistemic_slots VALUES (?,?,?,?,?) "
                    "ON CONFLICT(slot_key) DO UPDATE SET kind=excluded.kind, scope=excluded.scope, "
                    "value_json=excluded.value_json, updated_at=excluded.updated_at",
                    (skey, skind, scope, json.dumps(sval, sort_keys=True), now),
                )
                upserted_slots += 1
                if spine_caller is not None:
                    sr = spine_caller("shadow_mgr_supersede_slot", {"slot_key": skey, "kind": skind, "scope": scope, "value": sval, "source": scope})
                    if sr and not sr.get("isError"):
                        synced_spine += 1

            for gr in args.get("upsert_dead_ends") or []:
                dkey_raw = (gr.get("dead_end_key") or gr.get("signature") or gr.get("key")) if isinstance(gr, dict) else None
                if not dkey_raw:
                    continue
                dkey = str(dkey_raw).strip()
                pat = str(gr.get("pattern") or gr.get("file_path") or dkey).strip()
                rsn = str(gr.get("reason") or "").strip()
                conn.execute(
                    "INSERT INTO dead_ends VALUES (?,?,?,?,?) "
                    "ON CONFLICT(dead_end_key) DO UPDATE SET scope=excluded.scope, pattern=excluded.pattern, "
                    "reason=excluded.reason, updated_at=excluded.updated_at",
                    (dkey, scope, pat, rsn, now),
                )
                upserted_graves += 1
                if spine_caller is not None:
                    sr = spine_caller("shadow_mgr_record_dead_end", {"dead_end_key": dkey, "scope": scope, "pattern": pat, "reason": rsn})
                    if sr and not sr.get("isError"):
                        synced_spine += 1

            conn.commit()

            unvisited: List[Dict[str, Any]] = []
            already_covered = 0
            for chk in args.get("check_files") or []:
                cpath_raw = (chk.get("path") or chk.get("file_path")) if isinstance(chk, dict) else None
                if not cpath_raw:
                    continue
                fpath = str(cpath_raw).strip()
                fsha = str(chk.get("sha256") or "").strip()
                req_shapes = sorted({str(s).strip() for s in (chk.get("shapes") or []) if str(s).strip()})
                row = conn.execute(
                    "SELECT file_sha256, shapes_json FROM file_coverage WHERE scope=? AND repo_sha=? AND file_path=?",
                    (scope, repo_sha, fpath),
                ).fetchone()
                if not row or (fsha and row["file_sha256"] and row["file_sha256"] != fsha):
                    unvisited.append({"path": fpath, "missing_shapes": req_shapes})
                else:
                    done_s = set(json.loads(row["shapes_json"]))
                    miss = [s for s in req_shapes if s not in done_s]
                    if miss:
                        unvisited.append({"path": fpath, "missing_shapes": miss})
                    else:
                        already_covered += 1

            q_str = str(args.get("query") or "").strip().lower()
            slots_out: List[Dict[str, Any]] = []
            graves_out: List[Dict[str, Any]] = []
            if args.get("include_active_state", True):
                for r in conn.execute("SELECT slot_key, kind, value_json FROM epistemic_slots WHERE scope=? ORDER BY updated_at DESC LIMIT 24", (scope,)):
                    if not q_str or q_str in r["slot_key"].lower() or q_str in r["value_json"].lower():
                        slots_out.append({"slot_key": r["slot_key"], "kind": r["kind"], "value": json.loads(r["value_json"])})
                for r in conn.execute("SELECT dead_end_key, pattern, reason FROM dead_ends WHERE scope IN (?, 'global') ORDER BY updated_at DESC LIMIT 24", (scope,)):
                    if not q_str or q_str in r["dead_end_key"].lower() or q_str in r["pattern"].lower() or q_str in r["reason"].lower():
                        graves_out.append({"dead_end_key": r["dead_end_key"], "pattern": r["pattern"], "reason": r["reason"]})

            tot_cov = conn.execute("SELECT COUNT(*) FROM file_coverage WHERE scope=? AND repo_sha=?", (scope, repo_sha)).fetchone()[0]

        return {
            "ok": True,
            "scope": scope,
            "repo_sha": repo_sha,
            "upserted": {"files": upserted_files, "slots": upserted_slots, "dead_ends": upserted_graves, "spine_synced": synced_spine},
            "coverage": {"total_recorded_files": tot_cov, "checked_already_covered": already_covered, "unvisited_count": len(unvisited), "unvisited": unvisited[:64]},
            "active_slots": slots_out[:16],
            "dead_ends": graves_out[:16],
        }


_FILE_ITEM_PROPS: Dict[str, Any] = {
    "path": {"type": "string"},
    "file_path": {"type": "string"},
    "sha256": {"type": "string"},
    "shapes": {"type": "array", "items": {"type": "string"}},
    "notes": {"type": "string"},
    "worker": {"type": "string"},
    "findings_count": {"type": "integer"},
}

BATCH_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "memcore_batch_check_and_upsert",
    "description": "Batch-check (repo_sha, file_path, sha256, shapes) coverage to skip already-audited pairs across compactions/waves, and atomically persist completed files, confirmed bug-shape slots, and [DEAD-END] graves with Spine MemCore sync.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "scope": {"type": "string"},
            "repo_sha": {"type": "string"},
            "query": {"type": "string"},
            "include_active_state": {"type": "boolean"},
            "sync_spine": {"type": "boolean"},
            "check_files": {"type": "array", "items": {"type": "object", "properties": _FILE_ITEM_PROPS}},
            "upsert_completed": {"type": "array", "items": {"type": "object", "properties": _FILE_ITEM_PROPS}},
            "upsert_slots": {"type": "array", "items": {"type": "object", "properties": {"slot_key": {"type": "string"}, "kind": {"type": "string"}, "value": {"type": "string"}}}},
            "upsert_dead_ends": {"type": "array", "items": {"type": "object", "properties": {"dead_end_key": {"type": "string"}, "signature": {"type": "string"}, "pattern": {"type": "string"}, "file_path": {"type": "string"}, "reason": {"type": "string"}}}},
        },
    },
}


class OmniBridgeClient:
    def __init__(self, urls: Optional[List[str]] = None, token: str = "", db_path: Optional[Path] = None, timeout: float = 30.0) -> None:
        self._explicit = urls is not None
        resolved_urls, resolved_tok = resolve_omni_urls()
        self.urls = list(urls) if urls is not None else resolved_urls
        self.token = token if urls is not None else resolved_tok
        self.timeout = timeout
        self.session_id: Optional[str] = None
        self.batch_store = LocalMemcoreBatchStore(db_path)

    def _post_raw(self, payload: Dict[str, Any]) -> Tuple[int, str, Optional[Dict[str, Any]]]:
        if not self._explicit:
            self.urls, self.token = resolve_omni_urls()
        raw = json.dumps(payload).encode("utf-8")
        last_err = "no omni urls configured"
        for url in self.urls:
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
                headers["X-SparkPipe-MCP-Key"] = self.token
            if self.session_id:
                headers["Mcp-Session-Id"] = self.session_id
            req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
            try:
                ctx = ssl.create_default_context() if url.startswith("https://") else None
                with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:
                    sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
                    if sid:
                        self.session_id = sid
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    if resp.status == 202 or not body:
                        return 202, url, None
                    if "text/event-stream" in ctype:
                        last_ev = None
                        for ln in body.splitlines():
                            s = ln.strip()
                            if s.startswith("data:") and s[5:].strip() not in ("", "[DONE]"):
                                last_ev = json.loads(s[5:].strip())
                        return 200, url, last_ev
                    return resp.status, url, json.loads(body)
            except urllib.error.HTTPError as exc:
                eb = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = f"HTTP {exc.code} on {url}: {eb}"
                if exc.code in (401, 403, 404, 502, 503, 504) and len(self.urls) > 1:
                    continue
            except Exception as exc:
                last_err = f"{url}: {exc}"
        return 502, "", {"error": {"code": -32000, "message": last_err}}

    def _call_remote_tool_best_effort(self, name: str, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        st, _, obj = self._post_raw({
            "jsonrpc": "2.0",
            "id": "sync_" + hashlib.sha256(name.encode()).hexdigest()[:8],
            "method": "tools/call",
            "params": {"name": name, "arguments": normalize_spine_tool_args(name, arguments)},
        })
        return (obj or {}).get("result") if st == 200 and isinstance(obj, dict) else None

    def handle_request(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}
        if req_id is None or method.startswith("notifications/"):
            self._post_raw(msg)
            return None
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if tname == "memcore_batch_check_and_upsert":
                sync_fn = self._call_remote_tool_best_effort if bool(targs.get("sync_spine", True)) else None
                out = self.batch_store.batch_check_and_upsert(targs, spine_caller=sync_fn)
                return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}], "isError": False}}
            norm_msg = dict(msg, params=dict(params, arguments=normalize_spine_tool_args(tname, targs)))
            st, _, obj = self._post_raw(norm_msg)
            if st == 200 and isinstance(obj, dict):
                obj["id"] = req_id
                return obj
            return {"jsonrpc": "2.0", "id": req_id, "error": (obj or {}).get("error") or {"code": -32000, "message": "Omni upstream error"}}
        st, _, obj = self._post_raw(msg)
        if method == "tools/list" and st == 200 and isinstance(obj, dict) and isinstance(obj.get("result"), dict):
            tools = list(obj["result"].get("tools") or [])
            if not any(isinstance(t, dict) and t.get("name") == BATCH_TOOL_SCHEMA["name"] for t in tools):
                tools.append(BATCH_TOOL_SCHEMA)
            obj["result"]["tools"] = tools
            obj["id"] = req_id
            return obj
        if method == "initialize" and st != 200:
            cver = str(params.get("protocolVersion") or "2024-11-05")
            return {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": cver, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "sparkpipe-omni-bridge", "version": "1.2.0"}}}
        if method == "tools/list" and st != 200:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [BATCH_TOOL_SCHEMA]}}
        if isinstance(obj, dict):
            obj["id"] = req_id
            return obj
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "Empty omni response"}}


def serve_jsonrpc_stdio(handler_fn: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]) -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    sys.stdout = sys.stderr
    use_cl: Optional[bool] = None
    write_lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=16)

    def _dispatch(m: Dict[str, Any], framed: bool) -> None:
        reply = handler_fn(m)
        if reply is not None:
            out_bytes = json.dumps(reply, separators=(",", ":")).encode("utf-8")
            with write_lock:
                if framed:
                    stdout.write(f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii") + out_bytes)
                else:
                    stdout.write(out_bytes + b"\n")
                stdout.flush()

    try:
        while True:
            first = stdin.readline()
            if not first:
                return 0
            stripped = first.strip()
            if not stripped:
                continue
            if stripped.lower().startswith(b"content-length:"):
                if use_cl is None:
                    use_cl = True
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
                if use_cl is None:
                    use_cl = False
                raw_json = stripped.decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                pool.submit(_dispatch, msg, bool(use_cl))
    finally:
        pool.shutdown(wait=True)


def create_jsonrpc_http_server(
    host: str,
    port: int,
    handler_fn: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
    version: str,
    tool_count_fn: Callable[[], int],
) -> socketserver.ThreadingMixIn:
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
                self._write_json(200, {"status": "ok", "version": version, "tools": tool_count_fn()})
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
            reply = handler_fn(msg if isinstance(msg, dict) else {})
            if reply is None:
                self.send_response(202)
                self.end_headers()
                return
            self._write_json(200, reply)

    return ThreadedMcpHTTPServer((host, port), McpHTTPHandler)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="SparkPipe Omni-MCP & Spine MemCore stdio bridge")
    ap.add_argument("--mcp", action="store_true")
    ap.add_argument("--url", default="")
    ns = ap.parse_args(argv[1:])
    urls = [ns.url.strip()] if ns.url.strip() else None
    client = OmniBridgeClient(urls=urls)
    return serve_jsonrpc_stdio(client.handle_request)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
