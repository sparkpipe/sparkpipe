#!/usr/bin/env python3
"""Dynamic logical discovery HTTP router for SparkPipe serving pools (:8933 & local pools).

Policy invariants:
- Zero hard fleet-model pinning: routes dynamically across registered healthy workers.
- Global cross-fleet KV-cache is enabled ONLY for compact-KV / MLA models (dsv4.1-1214).
- Heavy GQA/MHA models (GLM-5.x, Ling-3.3-flash, etc.) use local KV only with soft fleet
  affinity on reload (preferring last_resident_fleet whenever that fleet has capacity).
- Strips inbound client X-SparkPipe-* privilege headers (SD-05) and enforces bearer auth
  whenever configured or bound on a non-loopback interface.
"""
from __future__ import annotations

import argparse
import hmac
import http.client
import http.server
import itertools
import json
import os
from pathlib import Path
import socketserver
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
COMPACT_GLOBAL_KV_PREFIXES = (
    "deepseek-v4.1",
    "deepseek-ai/deepseek-v4.1",
    "dsv4.1",
    "dsv41",
)
HEAVY_LOCAL_KV_PREFIXES = (
    "glm-5",
    "zai-org/glm-5",
    "radixark/glm-5",
    "ling-3",
    "inclusionai/ling-3",
)


def is_compact_global_kv_model(model_id: str, spec: Optional[Dict[str, Any]] = None) -> bool:
    if isinstance(spec, dict) and spec.get("global_kv_enabled") is not None:
        return bool(spec["global_kv_enabled"])
    low = (model_id or "").strip().lower()
    if any(low.startswith(pfx) for pfx in HEAVY_LOCAL_KV_PREFIXES):
        return False
    return any(low.startswith(pfx) or f"/{pfx}" in low for pfx in COMPACT_GLOBAL_KV_PREFIXES)


def select_fleet_for_reload(
    model_id: str,
    candidate_fleets: List[Dict[str, Any]],
    last_resident_fleet: Dict[str, str],
    spec: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    eligible: List[Tuple[int, int, str]] = []
    for idx, item in enumerate(candidate_fleets):
        fleet_id = str(item.get("fleet") or "").strip()
        if not fleet_id:
            continue
        if item.get("reserved") or item.get("excluded") or item.get("available", True) is False:
            continue
        load = int(item.get("active_load") or 0)
        eligible.append((load, idx, fleet_id))
    if not eligible:
        return None
    if not is_compact_global_kv_model(model_id, spec):
        preferred = (last_resident_fleet.get(model_id) or "").strip()
        if preferred:
            for _, _, fid in eligible:
                if fid == preferred:
                    return fid
    eligible.sort()
    return eligible[0][2]


def _read_bearer_token(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    token = Path(path).read_text(encoding="utf-8").strip()
    if len(token) < 16:
        raise SystemExit(f"pinned_fleet_router: token in {path} must be at least 16 characters")
    return token


def _open_upstream(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError(f"Upstream must be http://host:port, got {base_url!r}")
    return http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout), parsed.path.rstrip("/")


class PoolState:
    def __init__(
        self,
        config_path: Path,
        health_interval: float = 5.0,
        bearer_token: Optional[str] = None,
    ):
        self.config_path = config_path
        self.health_interval = health_interval
        self.bearer_token = bearer_token
        self.lock = threading.Lock()
        self._mtime_ns: int = -1
        self.fleet: str = "dynamic"
        self.default_model: str = ""
        self.models: Dict[str, Dict[str, Any]] = {}
        self.alias_map: Dict[str, str] = {}
        self.upstream_fleet: Dict[str, str] = {}
        self.last_resident_fleet: Dict[str, str] = {}
        self.inflight: Dict[str, int] = {}
        self.health: Dict[str, Tuple[bool, int]] = {}
        self._rr = itertools.count()
        self.reload_if_needed()

    def _parse_scheduler_format(
        self, raw: Dict[str, Any]
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, str]]:
        backends = raw.get("backends") or {}
        routes = raw.get("routes") or {}
        models: Dict[str, Dict[str, Any]] = {}
        aliases: Dict[str, str] = {}
        ufleet: Dict[str, str] = {}
        for mid_raw, route in routes.items():
            mid = str(mid_raw).strip()
            if not mid or not isinstance(route, dict):
                continue
            bnames = route.get("backends") or []
            upstreams: List[str] = []
            for bn in bnames:
                binfo = backends.get(bn) if isinstance(backends, dict) else None
                if isinstance(binfo, dict) and binfo.get("url"):
                    u = str(binfo["url"]).rstrip("/")
                    upstreams.append(u)
                    if binfo.get("fleet"):
                        ufleet[u] = str(binfo["fleet"]).strip()
            if not upstreams:
                continue
            compact = is_compact_global_kv_model(mid, route)
            spec = {
                "id": mid,
                "upstream_model": str(route.get("upstream_model") or mid),
                "context_window": int(route.get("context_window") or 131072),
                "max_output_tokens": int(route.get("max_output_tokens") or 32768),
                "upstreams": upstreams,
                "aliases": [str(a).strip() for a in (route.get("aliases") or []) if str(a).strip()],
                "global_kv_enabled": compact,
                "kv_policy": "global_compact_mla" if compact else "local_soft_fleet_affinity",
            }
            models[mid] = spec
            aliases[mid] = mid
            aliases[mid.lower()] = mid
            for a in spec["aliases"]:
                aliases[a] = mid
                aliases[a.lower()] = mid
        return models, aliases, ufleet

    def reload_if_needed(self) -> None:
        st = self.config_path.stat()
        if st.st_mtime_ns == self._mtime_ns:
            return
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        fleet = str(raw.get("fleet") or "dynamic")
        models: Dict[str, Dict[str, Any]] = {}
        aliases: Dict[str, str] = {}
        ufleet: Dict[str, str] = {}
        if isinstance(raw.get("routes"), dict) and isinstance(raw.get("backends"), dict):
            models, aliases, ufleet = self._parse_scheduler_format(raw)
        for entry in raw.get("models") or []:
            mid = str(entry["id"]).strip()
            upstreams = [str(u).rstrip("/") for u in (entry.get("upstreams") or []) if str(u).strip()]
            if not mid or not upstreams:
                continue
            entry_fleet = str(entry.get("fleet") or fleet).strip()
            for u in upstreams:
                if entry_fleet and entry_fleet != "dynamic":
                    ufleet.setdefault(u, entry_fleet)
            compact = is_compact_global_kv_model(mid, entry)
            spec = {
                "id": mid,
                "upstream_model": str(entry.get("upstream_model") or mid),
                "context_window": int(entry.get("context_window") or 131072),
                "max_output_tokens": int(entry.get("max_output_tokens") or 32768),
                "upstreams": upstreams,
                "aliases": [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()],
                "global_kv_enabled": compact,
                "kv_policy": "global_compact_mla" if compact else "local_soft_fleet_affinity",
            }
            models[mid] = spec
            aliases[mid] = mid
            aliases[mid.lower()] = mid
            for a in spec["aliases"]:
                aliases[a] = mid
                aliases[a.lower()] = mid
        saved_affinity = raw.get("last_resident_fleet")
        default_model = str(raw.get("default_model") or (next(iter(models)) if models else ""))
        with self.lock:
            self._mtime_ns = st.st_mtime_ns
            self.fleet = fleet
            self.default_model = default_model
            self.models = models
            self.alias_map = aliases
            self.upstream_fleet.update(ufleet)
            if isinstance(saved_affinity, dict):
                for k, v in saved_affinity.items():
                    if k and v:
                        self.last_resident_fleet.setdefault(str(k), str(v))
            for mid, m in models.items():
                for u in m["upstreams"]:
                    self.inflight.setdefault(u, 0)
                    self.health.setdefault(u, (True, 0))
                    if u in self.upstream_fleet:
                        self.last_resident_fleet.setdefault(mid, self.upstream_fleet[u])

    def record_fleet_residency(self, model_id: str, fleet_id: str) -> None:
        if not model_id or not fleet_id or fleet_id == "dynamic":
            return
        with self.lock:
            self.last_resident_fleet[model_id] = fleet_id

    def select_reload_fleet(
        self, model_id: str, candidate_fleets: List[Dict[str, Any]]
    ) -> Optional[str]:
        with self.lock:
            canonical = self.alias_map.get(model_id) or self.alias_map.get(model_id.lower()) or model_id
            spec = self.models.get(canonical)
            snapshot = dict(self.last_resident_fleet)
        return select_fleet_for_reload(canonical, candidate_fleets, snapshot, spec)

    def probe_once(self) -> None:
        try:
            self.reload_if_needed()
        except Exception:
            pass
        with self.lock:
            urls = sorted({u for m in self.models.values() for u in m["upstreams"]})
        updates: Dict[str, Tuple[bool, int]] = {}
        for u in urls:
            try:
                conn, prefix = _open_upstream(u, timeout=2.5)
                try:
                    conn.request("GET", prefix + "/health")
                    resp = conn.getresponse()
                    body = json.loads(resp.read(65536).decode("utf-8", errors="replace") or "{}")
                    up = resp.status == 200 and (body.get("status") == "ok" or body.get("ok") is True)
                    live = int(body.get("live_requests") or 0) if isinstance(body, dict) else 0
                    updates[u] = (up, max(0, live))
                finally:
                    conn.close()
            except Exception:
                updates[u] = (False, 0)
        with self.lock:
            self.health.update(updates)
            for mid, spec in self.models.items():
                for u in spec["upstreams"]:
                    if self.health.get(u, (False, 0))[0] and u in self.upstream_fleet:
                        self.last_resident_fleet[mid] = self.upstream_fleet[u]

    def run_prober(self) -> None:
        self.probe_once()
        while True:
            time.sleep(self.health_interval)
            self.probe_once()

    def resolve(self, requested: Optional[str]) -> Optional[Dict[str, Any]]:
        self.reload_if_needed()
        with self.lock:
            name = (requested or "").strip()
            if not name or name == "auto":
                cand = self.models.get(self.default_model)
                if cand and any(self.health.get(u, (True, 0))[0] for u in cand["upstreams"]):
                    return dict(cand)
                for m in self.models.values():
                    if any(self.health.get(u, (True, 0))[0] for u in m["upstreams"]):
                        return dict(m)
                return dict(cand) if cand else None
            canonical = self.alias_map.get(name) or self.alias_map.get(name.lower())
            return dict(self.models[canonical]) if canonical and canonical in self.models else None

    def resident_ids(self) -> List[str]:
        with self.lock:
            return [
                mid
                for mid, spec in self.models.items()
                if any(self.health.get(u, (True, 0))[0] for u in spec["upstreams"])
            ]

    def ordered_upstreams(self, spec: Dict[str, Any]) -> List[str]:
        with self.lock:
            pref_fleet = (
                self.last_resident_fleet.get(spec["id"])
                if not spec.get("global_kv_enabled")
                else None
            )
            healthy = []
            unhealthy = []
            for u in spec["upstreams"]:
                up, live = self.health.get(u, (True, 0))
                load = self.inflight.get(u, 0) + live
                affinity_rank = 0 if (pref_fleet and self.upstream_fleet.get(u) == pref_fleet) else 1
                tie = next(self._rr)
                if up:
                    healthy.append((load, affinity_rank, tie, u))
                else:
                    unhealthy.append((load, affinity_rank, tie, u))
            healthy.sort()
            return [u for _, _, _, u in healthy] or [u for _, _, _, u in unhealthy]

    def health_summary(self) -> Dict[str, Any]:
        self.reload_if_needed()
        with self.lock:
            models_out = {}
            any_up = False
            for mid, spec in self.models.items():
                up_cnt = sum(1 for u in spec["upstreams"] if self.health.get(u, (True, 0))[0])
                if up_cnt > 0:
                    any_up = True
                models_out[mid] = {
                    "status": 200 if up_cnt > 0 else 503,
                    "healthy_replicas": up_cnt,
                    "total_replicas": len(spec["upstreams"]),
                    "kv_policy": spec["kv_policy"],
                    "preferred_reload_fleet": self.last_resident_fleet.get(mid),
                }
            return {
                "ok": any_up,
                "fleet": self.fleet,
                "routing_mode": "dynamic_logical_discovery",
                "models": models_out,
            }

    def models_list(self) -> Dict[str, Any]:
        self.reload_if_needed()
        now_ts = int(time.time())
        with self.lock:
            data = []
            for mid, spec in self.models.items():
                up_cnt = sum(1 for u in spec["upstreams"] if self.health.get(u, (True, 0))[0])
                data.append({
                    "id": mid,
                    "object": "model",
                    "owned_by": "sparkpipe",
                    "created": now_ts,
                    "max_model_len": spec["context_window"],
                    "context_window": spec["context_window"],
                    "max_output_tokens": spec["max_output_tokens"],
                    "resident": up_cnt > 0,
                    "replicas": up_cnt,
                    "total_replicas": len(spec["upstreams"]),
                    "pinned": False,
                    "routing_mode": "dynamic_logical_discovery",
                    "global_kv_enabled": spec["global_kv_enabled"],
                    "kv_policy": spec["kv_policy"],
                    "preferred_reload_fleet": self.last_resident_fleet.get(mid),
                })
            return {"object": "list", "fleet": self.fleet, "data": data}


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    request_queue_size = 512
    daemon_threads = True


HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})


def _strip_client_header(name: str) -> bool:
    low = name.lower()
    return low in HOP_HEADERS or low.startswith("x-sparkpipe-")


def make_handler(pool: PoolState):
    class RouterHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def _authorized(self, path: str) -> bool:
            if pool.bearer_token is None or path in ("/health", "/api/hello"):
                return True
            auth = self.headers.get("Authorization") or ""
            if auth.startswith("Bearer "):
                cand = auth[len("Bearer "):].strip()
            else:
                cand = (self.headers.get("X-Api-Key") or "").strip()
            if not cand:
                return False
            return hmac.compare_digest(cand.encode("utf-8"), pool.bearer_token.encode("utf-8"))

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if not self._authorized(path):
                return self._send_json(401, {"error": {"code": "invalid_api_key", "message": "authentication required"}})
            if path == "/health":
                summary = pool.health_summary()
                return self._send_json(200 if summary["ok"] else 503, summary)
            if path == "/api/hello":
                return self._send_json(200, {"ok": True, "fleet": pool.fleet})
            if path in ("/v1/models", "/v1/codex/models"):
                return self._send_json(200, pool.models_list())
            return self._send_json(404, {"error": {"code": "not_found", "message": f"Not found: {path}"}})

        def do_HEAD(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if not self._authorized(path):
                status = 401
            else:
                status = 200 if path in ("/health", "/api/hello", "/v1/models") else 404
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def do_POST(self) -> None:
            parts = urllib.parse.urlsplit(self.path)
            path = parts.path
            if not self._authorized(path):
                return self._send_json(401, {"error": {"code": "invalid_api_key", "message": "authentication required"}})
            if path not in ("/v1/chat/completions", "/v1/tokenize", "/v1/detokenize"):
                return self._send_json(
                    404,
                    {"error": {"code": "not_supported", "message": f"{pool.fleet} dynamic router serves /v1/chat/completions and /v1/models"}},
                )
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            if length <= 0 or length > 32 * 1024 * 1024:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Invalid Content-Length"}})
            raw_body = self.rfile.read(length)
            try:
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Body must be a JSON object"}})

            req_model = body.get("model")
            spec = pool.resolve(str(req_model) if req_model is not None else "auto")
            if spec is None:
                resident = pool.resident_ids()
                return self._send_json(
                    409,
                    {
                        "error": {
                            "code": "model_not_loaded",
                            "message": (
                                f"Model {req_model!r} has no active registered worker in {pool.fleet}. "
                                f"Resident workers: {', '.join(resident) or 'none'}."
                            ),
                            "details": {"resident": resident},
                        }
                    },
                )

            body["model"] = spec["upstream_model"]
            out_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            candidates = pool.ordered_upstreams(spec)
            fwd_headers = [
                (k, v) for k, v in self.headers.items()
                if not _strip_client_header(k)
            ]
            fwd_headers.append(("Content-Length", str(len(out_body))))
            fwd_headers.append(("Connection", "close"))

            last_err = "no healthy replica"
            for upstream_url in candidates:
                with pool.lock:
                    pool.inflight[upstream_url] = pool.inflight.get(upstream_url, 0) + 1
                    served_fleet = pool.upstream_fleet.get(upstream_url) or pool.fleet
                conn: Optional[http.client.HTTPConnection] = None
                try:
                    conn, prefix = _open_upstream(upstream_url, timeout=900.0)
                    conn.connect()
                except OSError as exc:
                    last_err = str(exc)
                    with pool.lock:
                        pool.inflight[upstream_url] = max(0, pool.inflight.get(upstream_url, 1) - 1)
                        pool.health[upstream_url] = (False, 0)
                    if conn:
                        conn.close()
                    continue

                headers_sent = False
                try:
                    target = prefix + path + ("?" + parts.query if parts.query else "")
                    conn.putrequest("POST", target, skip_accept_encoding=True)
                    for hk, hv in fwd_headers:
                        conn.putheader(hk, hv)
                    conn.endheaders()
                    conn.send(out_body)
                    resp = conn.getresponse()
                    pool.record_fleet_residency(spec["id"], served_fleet)
                    ctype = (resp.getheader("Content-Type") or "").lower()
                    if "text/event-stream" not in ctype:
                        resp_bytes = resp.read()
                        self.send_response(resp.status, resp.reason)
                        for rk, rv in resp.getheaders():
                            if rk.lower() not in HOP_HEADERS and rk.lower() not in ("server", "date", "x-sparkpipe-model"):
                                self.send_header(rk, rv)
                        self.send_header("X-SparkPipe-Model", spec["id"])
                        self.send_header("X-SparkPipe-Fleet", served_fleet)
                        self.send_header("Connection", "close")
                        self.send_header("Content-Length", str(len(resp_bytes)))
                        self.end_headers()
                        headers_sent = True
                        self.wfile.write(resp_bytes)
                    else:
                        self.send_response(resp.status, resp.reason)
                        for rk, rv in resp.getheaders():
                            if rk.lower() not in HOP_HEADERS and rk.lower() not in ("server", "date", "x-sparkpipe-model"):
                                self.send_header(rk, rv)
                        self.send_header("X-SparkPipe-Model", spec["id"])
                        self.send_header("X-SparkPipe-Fleet", served_fleet)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        while True:
                            chunk = resp.read1(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    self.close_connection = True
                    return
                except (OSError, http.client.HTTPException) as exc:
                    last_err = str(exc)
                    with pool.lock:
                        pool.health[upstream_url] = (False, 0)
                    if headers_sent:
                        self.close_connection = True
                        return
                    continue
                finally:
                    with pool.lock:
                        pool.inflight[upstream_url] = max(0, pool.inflight.get(upstream_url, 1) - 1)
                    conn.close()

            return self._send_json(502, {"error": {"code": "upstream_error", "message": f"All {spec['id']} replicas unreachable: {last_err}"}})

    return RouterHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Dynamic logical worker discovery SparkPipe router")
    parser.add_argument("--config", required=True, help="Path to JSON pool or scheduler config")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--health-interval", type=float, default=5.0)
    parser.add_argument("--bearer-token-file", default=os.environ.get("SPARKPIPE_ROUTER_TOKEN_FILE"))
    ns = parser.parse_args()

    bearer = _read_bearer_token(ns.bearer_token_file)
    if ns.host not in LOOPBACK_HOSTS and not bearer:
        raise SystemExit("pinned_fleet_router: non-loopback --host requires --bearer-token-file")

    pool = PoolState(Path(ns.config).resolve(), health_interval=ns.health_interval, bearer_token=bearer)
    if ns.health_interval > 0:
        threading.Thread(target=pool.run_prober, daemon=True).start()
    srv = ThreadedHTTPServer((ns.host, ns.port), make_handler(pool))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
