#!/usr/bin/env python3
"""Dynamic logical discovery HTTP router for SparkPipe serving pools (:8933 & local pools)."""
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
COMPACT_GLOBAL_KV_FAMILIES = frozenset({"dsv41_flash", "k3"})
HEAVY_LOCAL_KV_FAMILIES = frozenset({"glm52", "glm54", "ling"})
COMPACT_KV_MAX_BYTES_PER_TOKEN = 32768
HEAVY_LOCAL_KV_PREFIXES = ("glm-5", "zai-org/glm-5", "radixark/glm-5", "ling-3", "inclusionai/ling-3")
FALLBACK_COMPACT_KV_PREFIXES = (
    "deepseek-v4.1", "deepseek-ai/deepseek-v4.1", "dsv4.1", "dsv41", "kimi-k3", "moonshotai/kimi-k3",
)
HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})


def _has_prefix(low: str, prefixes: Tuple[str, ...]) -> bool:
    return any(low.startswith(p) or f"/{p}" in low for p in prefixes)


def _load_catalog_kv_policy() -> Dict[str, bool]:
    here = Path(__file__).resolve().parent
    cat = next((p for p in (here.parents[1] / "site" / "models-catalog.json", here / "models-catalog.json") if p.is_file()), None)
    if cat is None:
        return {}
    try:
        raw = json.loads(cat.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries: Dict[str, Dict[str, Any]] = {}
    for grp in ("fleet_models", "staging_models", "variants"):
        for it in raw.get(grp) or []:
            mid = str(it.get("id") or "").strip()
            if mid and isinstance(it.get("rais"), dict):
                entries[mid] = dict(it["rais"])
    resolved: Dict[str, Dict[str, Any]] = {}

    def resolve(mid: str) -> Dict[str, Any]:
        if mid not in resolved:
            cur = dict(entries.get(mid) or {})
            base = cur.pop("base", None)
            if base and base in entries:
                cur = {**resolve(str(base)), **cur}
            resolved[mid] = cur
        return resolved[mid]

    policy: Dict[str, bool] = {}
    for mid in entries:
        cfg = resolve(mid)
        fam = str(cfg.get("family") or "").strip().lower()
        kv_b = int(cfg.get("kv_bytes_per_token") or 0)
        low = mid.lower()
        if fam in HEAVY_LOCAL_KV_FAMILIES or _has_prefix(low, HEAVY_LOCAL_KV_PREFIXES):
            compact = False
        elif fam in COMPACT_GLOBAL_KV_FAMILIES:
            compact = True
        else:
            compact = fam == "hy4" and 0 < kv_b <= COMPACT_KV_MAX_BYTES_PER_TOKEN
        policy[low] = compact
        for al in cfg.get("aliases") or []:
            s = str(al).strip().lower()
            if s:
                policy[s] = compact
    return policy


CATALOG_COMPACT_KV_POLICY = _load_catalog_kv_policy()


def is_compact_global_kv_model(model_id: str, spec: Optional[Dict[str, Any]] = None) -> bool:
    if isinstance(spec, dict) and spec.get("global_kv_enabled") is not None:
        return bool(spec["global_kv_enabled"])
    low = (model_id or "").strip().lower()
    if not low or _has_prefix(low, HEAVY_LOCAL_KV_PREFIXES):
        return False
    if low in CATALOG_COMPACT_KV_POLICY:
        return CATALOG_COMPACT_KV_POLICY[low]
    short = low.rsplit("/", 1)[-1]
    if short in CATALOG_COMPACT_KV_POLICY:
        return CATALOG_COMPACT_KV_POLICY[short]
    return _has_prefix(low, FALLBACK_COMPACT_KV_PREFIXES)


def select_fleet_for_reload(
    model_id: str,
    candidate_fleets: List[Dict[str, Any]],
    last_resident_fleet: Dict[str, str],
    spec: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    eligible: List[Tuple[int, int, str]] = []
    for idx, it in enumerate(candidate_fleets):
        fid = str(it.get("fleet") or "").strip()
        if fid and not it.get("reserved") and not it.get("excluded") and it.get("available", True) is not False:
            eligible.append((int(it.get("active_load") or 0), idx, fid))
    if not eligible:
        return None
    if not is_compact_global_kv_model(model_id, spec):
        pref = (last_resident_fleet.get(model_id) or "").strip()
        if pref and any(fid == pref for _, _, fid in eligible):
            return pref
    return min(eligible)[2]


def _read_bearer_token(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    tok = Path(path).read_text(encoding="utf-8").strip()
    if len(tok) < 16:
        raise SystemExit(f"pinned_fleet_router: token in {path} must be at least 16 characters")
    return tok


def _open_upstream(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    p = urllib.parse.urlsplit(base_url.rstrip("/"))
    if p.scheme != "http" or not p.hostname:
        raise ValueError(f"Upstream must be http://host:port, got {base_url!r}")
    return http.client.HTTPConnection(p.hostname, p.port or 80, timeout=timeout), p.path.rstrip("/")


def _register_spec(
    models: Dict[str, Dict[str, Any]],
    aliases: Dict[str, str],
    mid: str,
    cfg: Dict[str, Any],
    upstreams: List[str],
) -> None:
    compact = is_compact_global_kv_model(mid, cfg)
    al_list = [str(a).strip() for a in (cfg.get("aliases") or []) if str(a).strip()]
    models[mid] = {
        "id": mid,
        "upstream_model": str(cfg.get("upstream_model") or mid),
        "context_window": int(cfg.get("context_window") or 131072),
        "max_output_tokens": int(cfg.get("max_output_tokens") or 32768),
        "upstreams": upstreams,
        "aliases": al_list,
        "global_kv_enabled": compact,
        "kv_policy": "global_compact_mla" if compact else "local_soft_fleet_affinity",
    }
    for name in (mid, *al_list):
        aliases[name] = mid
        aliases[name.lower()] = mid


class PoolState:
    def __init__(
        self,
        config_path: Path,
        health_interval: float = 5.0,
        bearer_token: Optional[str] = None,
        allow_unauthenticated_loopback: bool = False,
    ):
        self.config_path = config_path
        self.health_interval = health_interval
        self.bearer_token = bearer_token
        self.allow_unauthenticated_loopback = allow_unauthenticated_loopback
        self.lock = threading.Lock()
        self._mtime_ns = -1
        self.fleet = "dynamic"
        self.default_model = ""
        self.models: Dict[str, Dict[str, Any]] = {}
        self.alias_map: Dict[str, str] = {}
        self.upstream_fleet: Dict[str, str] = {}
        self.last_resident_fleet: Dict[str, str] = {}
        self.inflight: Dict[str, int] = {}
        self.health: Dict[str, Tuple[bool, int]] = {}
        self._rr = itertools.count()
        self.reload_if_needed()

    def reload_if_needed(self) -> None:
        st = self.config_path.stat()
        if st.st_mtime_ns == self._mtime_ns:
            return
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        fleet = str(raw.get("fleet") or "dynamic")
        models: Dict[str, Dict[str, Any]] = {}
        aliases: Dict[str, str] = {}
        ufleet: Dict[str, str] = {}
        backends = raw.get("backends")
        routes = raw.get("routes")
        if isinstance(routes, dict) and isinstance(backends, dict):
            for mid_raw, route in routes.items():
                mid = str(mid_raw).strip()
                if not mid or not isinstance(route, dict):
                    continue
                ups: List[str] = []
                for bn in route.get("backends") or []:
                    bi = backends.get(bn)
                    if isinstance(bi, dict) and bi.get("url"):
                        u = str(bi["url"]).rstrip("/")
                        ups.append(u)
                        if bi.get("fleet"):
                            ufleet[u] = str(bi["fleet"]).strip()
                if ups:
                    _register_spec(models, aliases, mid, route, ups)
        for entry in raw.get("models") or []:
            mid = str(entry["id"]).strip()
            ups = [str(u).rstrip("/") for u in (entry.get("upstreams") or []) if str(u).strip()]
            if not mid or not ups:
                continue
            ef = str(entry.get("fleet") or fleet).strip()
            if ef and ef != "dynamic":
                for u in ups:
                    ufleet.setdefault(u, ef)
            _register_spec(models, aliases, mid, entry, ups)
        saved = raw.get("last_resident_fleet")
        default_model = str(raw.get("default_model") or (next(iter(models)) if models else ""))
        with self.lock:
            self._mtime_ns = st.st_mtime_ns
            self.fleet = fleet
            self.default_model = default_model
            self.models = models
            self.alias_map = aliases
            self.upstream_fleet.update(ufleet)
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k and v:
                        self.last_resident_fleet.setdefault(str(k), str(v))
            for mid, m in models.items():
                for u in m["upstreams"]:
                    self.inflight.setdefault(u, 0)
                    self.health.setdefault(u, (True, 0))
                    if u in self.upstream_fleet:
                        self.last_resident_fleet.setdefault(mid, self.upstream_fleet[u])

    def record_fleet_residency(self, model_id: str, fleet_id: str) -> None:
        if model_id and fleet_id and fleet_id != "dynamic":
            with self.lock:
                self.last_resident_fleet[model_id] = fleet_id

    def select_reload_fleet(self, model_id: str, candidate_fleets: List[Dict[str, Any]]) -> Optional[str]:
        with self.lock:
            canon = self.alias_map.get(model_id) or self.alias_map.get(model_id.lower()) or model_id
            return select_fleet_for_reload(canon, candidate_fleets, dict(self.last_resident_fleet), self.models.get(canon))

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
                conn, pfx = _open_upstream(u, timeout=2.5)
                try:
                    conn.request("GET", pfx + "/health")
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

    def _up_count(self, spec: Dict[str, Any]) -> int:
        return sum(1 for u in spec["upstreams"] if self.health.get(u, (True, 0))[0])

    def resolve(self, requested: Optional[str]) -> Optional[Dict[str, Any]]:
        self.reload_if_needed()
        with self.lock:
            name = (requested or "").strip()
            if not name or name == "auto":
                cand = self.models.get(self.default_model)
                if cand and self._up_count(cand) > 0:
                    return dict(cand)
                for m in self.models.values():
                    if self._up_count(m) > 0:
                        return dict(m)
                return dict(cand) if cand else None
            canon = self.alias_map.get(name) or self.alias_map.get(name.lower())
            return dict(self.models[canon]) if canon and canon in self.models else None

    def resident_ids(self) -> List[str]:
        with self.lock:
            return [mid for mid, s in self.models.items() if self._up_count(s) > 0]

    def ordered_upstreams(self, spec: Dict[str, Any]) -> List[str]:
        with self.lock:
            pref = None if spec.get("global_kv_enabled") else self.last_resident_fleet.get(spec["id"])
            up_list, down_list = [], []
            for u in spec["upstreams"]:
                up, live = self.health.get(u, (True, 0))
                key = (self.inflight.get(u, 0) + live, 0 if (pref and self.upstream_fleet.get(u) == pref) else 1, next(self._rr), u)
                (up_list if up else down_list).append(key)
            up_list.sort()
            return [u for *_, u in up_list] or [u for *_, u in down_list]

    def health_summary(self) -> Dict[str, Any]:
        self.reload_if_needed()
        with self.lock:
            out = {}
            any_up = False
            for mid, s in self.models.items():
                cnt = self._up_count(s)
                any_up = any_up or cnt > 0
                out[mid] = {
                    "status": 200 if cnt > 0 else 503,
                    "healthy_replicas": cnt,
                    "total_replicas": len(s["upstreams"]),
                    "kv_policy": s["kv_policy"],
                    "preferred_reload_fleet": self.last_resident_fleet.get(mid),
                }
            return {"ok": any_up, "fleet": self.fleet, "routing_mode": "dynamic_logical_discovery", "models": out}

    def models_list(self) -> Dict[str, Any]:
        self.reload_if_needed()
        ts = int(time.time())
        with self.lock:
            data = [
                {
                    "id": mid,
                    "object": "model",
                    "owned_by": "sparkpipe",
                    "created": ts,
                    "max_model_len": s["context_window"],
                    "context_window": s["context_window"],
                    "max_output_tokens": s["max_output_tokens"],
                    "resident": (cnt := self._up_count(s)) > 0,
                    "replicas": cnt,
                    "total_replicas": len(s["upstreams"]),
                    "pinned": False,
                    "routing_mode": "dynamic_logical_discovery",
                    "global_kv_enabled": s["global_kv_enabled"],
                    "kv_policy": s["kv_policy"],
                    "preferred_reload_fleet": self.last_resident_fleet.get(mid),
                }
                for mid, s in self.models.items()
            ]
            return {"object": "list", "fleet": self.fleet, "data": data}


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    request_queue_size = 512
    daemon_threads = True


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
            if path in ("/health", "/api/hello"):
                return True
            if pool.bearer_token is None:
                host = self.client_address[0] if self.client_address else ""
                return bool(pool.allow_unauthenticated_loopback and host in LOOPBACK_HOSTS)
            auth = self.headers.get("Authorization") or ""
            cand = auth[7:].strip() if auth.startswith("Bearer ") else (self.headers.get("X-Api-Key") or "").strip()
            return bool(cand) and hmac.compare_digest(cand.encode("utf-8"), pool.bearer_token.encode("utf-8"))

        def _forward_resp_headers(self, resp: http.client.HTTPResponse, model_id: str, fleet_id: str, clen: Optional[int]) -> None:
            self.send_response(resp.status, resp.reason)
            for rk, rv in resp.getheaders():
                rl = rk.lower()
                if rl not in HOP_HEADERS and rl not in ("server", "date", "x-sparkpipe-model"):
                    self.send_header(rk, rv)
            self.send_header("X-SparkPipe-Model", model_id)
            self.send_header("X-SparkPipe-Fleet", fleet_id)
            self.send_header("Connection", "close")
            if clen is not None:
                self.send_header("Content-Length", str(clen))
            self.end_headers()

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if not self._authorized(path):
                return self._send_json(401, {"error": {"code": "invalid_api_key", "message": "authentication required"}})
            if path == "/health":
                s = pool.health_summary()
                return self._send_json(200 if s["ok"] else 503, s)
            if path == "/api/hello":
                return self._send_json(200, {"ok": True, "fleet": pool.fleet})
            if path in ("/v1/models", "/v1/codex/models"):
                return self._send_json(200, pool.models_list())
            return self._send_json(404, {"error": {"code": "not_found", "message": f"Not found: {path}"}})

        def do_HEAD(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            status = 401 if not self._authorized(path) else (200 if path in ("/health", "/api/hello", "/v1/models") else 404)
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
                return self._send_json(404, {"error": {"code": "not_supported", "message": f"{pool.fleet} dynamic router"}})
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = -1
            if length <= 0 or length > 32 * 1024 * 1024:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Invalid Content-Length"}})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Body must be a JSON object"}})

            req_model = body.get("model")
            spec = pool.resolve(str(req_model) if req_model is not None else "auto")
            if spec is None:
                res = pool.resident_ids()
                return self._send_json(
                    409,
                    {"error": {"code": "model_not_loaded", "message": f"Model {req_model!r} not resident in {pool.fleet}", "details": {"resident": res}}},
                )

            body["model"] = spec["upstream_model"]
            out_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            fwd_headers = [(k, v) for k, v in self.headers.items() if not _strip_client_header(k)]
            fwd_headers.extend([("Content-Length", str(len(out_body))), ("Connection", "close")])

            last_err = "no healthy replica"
            for u in pool.ordered_upstreams(spec):
                with pool.lock:
                    pool.inflight[u] = pool.inflight.get(u, 0) + 1
                    served_fleet = pool.upstream_fleet.get(u) or pool.fleet
                conn: Optional[http.client.HTTPConnection] = None
                try:
                    conn, pfx = _open_upstream(u, timeout=900.0)
                    conn.connect()
                except OSError as exc:
                    last_err = str(exc)
                    with pool.lock:
                        pool.inflight[u] = max(0, pool.inflight.get(u, 1) - 1)
                        pool.health[u] = (False, 0)
                    if conn:
                        conn.close()
                    continue

                sent = False
                try:
                    conn.putrequest("POST", pfx + path + ("?" + parts.query if parts.query else ""), skip_accept_encoding=True)
                    for hk, hv in fwd_headers:
                        conn.putheader(hk, hv)
                    conn.endheaders()
                    conn.send(out_body)
                    resp = conn.getresponse()
                    pool.record_fleet_residency(spec["id"], served_fleet)
                    if "text/event-stream" not in (resp.getheader("Content-Type") or "").lower():
                        data = resp.read()
                        self._forward_resp_headers(resp, spec["id"], served_fleet, len(data))
                        sent = True
                        self.wfile.write(data)
                    else:
                        self._forward_resp_headers(resp, spec["id"], served_fleet, None)
                        sent = True
                        while chunk := resp.read1(65536):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    self.close_connection = True
                    return
                except (OSError, http.client.HTTPException) as exc:
                    last_err = str(exc)
                    with pool.lock:
                        pool.health[u] = (False, 0)
                    if sent:
                        self.close_connection = True
                        return
                finally:
                    with pool.lock:
                        pool.inflight[u] = max(0, pool.inflight.get(u, 1) - 1)
                    conn.close()

            return self._send_json(502, {"error": {"code": "upstream_error", "message": f"All {spec['id']} replicas unreachable: {last_err}"}})

    return RouterHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Dynamic logical worker discovery SparkPipe router")
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--health-interval", type=float, default=5.0)
    ap.add_argument("--bearer-token-file", default=os.environ.get("SPARKPIPE_ROUTER_TOKEN_FILE"))
    ap.add_argument("--allow-unauthenticated-loopback", action="store_true")
    ns = ap.parse_args()

    bearer = _read_bearer_token(ns.bearer_token_file)
    if not bearer and (ns.host not in LOOPBACK_HOSTS or not ns.allow_unauthenticated_loopback):
        raise SystemExit("pinned_fleet_router: --bearer-token-file is required (or pass --allow-unauthenticated-loopback on 127.0.0.1)")

    pool = PoolState(
        Path(ns.config).resolve(),
        health_interval=ns.health_interval,
        bearer_token=bearer,
        allow_unauthenticated_loopback=bool(ns.allow_unauthenticated_loopback and ns.host in LOOPBACK_HOSTS),
    )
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
