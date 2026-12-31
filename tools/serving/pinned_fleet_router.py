#!/usr/bin/env python3
import argparse, hmac, http.client, http.server, itertools, json, os, socketserver, sys, threading, time, urllib.parse
from pathlib import Path

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
COMPACT_GLOBAL_KV_FAMILIES = frozenset({"dsv41_flash", "k3"})
HEAVY_LOCAL_KV_FAMILIES = frozenset({"glm52", "glm54", "ling"})
COMPACT_KV_MAX_BYTES_PER_TOKEN = 32768
HEAVY_LOCAL_KV_PREFIXES = ("glm-5", "zai-org/glm-5", "radixark/glm-5", "ling-3", "inclusionai/ling-3")
FALLBACK_COMPACT_KV_PREFIXES = ("deepseek-v4.1", "deepseek-ai/deepseek-v4.1", "dsv4.1", "dsv41", "kimi-k3", "moonshotai/kimi-k3")
HOP_HEADERS = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length"})


def _has_prefix(low, pfxs):
    return any(low.startswith(p) or f"/{p}" in low for p in pfxs)


def _load_catalog_kv_policy():
    here = Path(__file__).resolve().parent
    cat = next((p for p in (here.parents[1] / "site/models-catalog.json", here / "models-catalog.json") if p.is_file()), None)
    if not cat:
        return {}
    try:
        raw = json.loads(cat.read_text())
    except (OSError, ValueError):
        return {}
    ents, res = {}, {}
    for g in ("fleet_models", "staging_models", "variants"):
        for it in raw.get(g) or []:
            mid = str(it.get("id") or "").strip()
            if mid and isinstance(it.get("rais"), dict):
                ents[mid] = dict(it["rais"])

    def resolve(mid):
        if mid not in res:
            c = dict(ents.get(mid) or {})
            b = c.pop("base", None)
            res[mid] = {**resolve(str(b)), **c} if b and b in ents else c
        return res[mid]

    pol = {}
    for mid in ents:
        c = resolve(mid)
        fam, low = str(c.get("family") or "").strip().lower(), mid.lower()
        if fam in HEAVY_LOCAL_KV_FAMILIES or _has_prefix(low, HEAVY_LOCAL_KV_PREFIXES):
            ok = False
        elif fam in COMPACT_GLOBAL_KV_FAMILIES:
            ok = True
        else:
            ok = fam == "hy4" and 0 < int(c.get("kv_bytes_per_token") or 0) <= COMPACT_KV_MAX_BYTES_PER_TOKEN
        pol[low] = ok
        for a in c.get("aliases") or []:
            if s := str(a).strip().lower():
                pol[s] = ok
    return pol


CATALOG_COMPACT_KV_POLICY = _load_catalog_kv_policy()


def is_compact_global_kv_model(model_id, spec=None):
    if isinstance(spec, dict) and spec.get("global_kv_enabled") is not None:
        return bool(spec["global_kv_enabled"])
    low = (model_id or "").strip().lower()
    if not low or _has_prefix(low, HEAVY_LOCAL_KV_PREFIXES):
        return False
    if low in CATALOG_COMPACT_KV_POLICY:
        return CATALOG_COMPACT_KV_POLICY[low]
    short = low.rsplit("/", 1)[-1]
    return CATALOG_COMPACT_KV_POLICY[short] if short in CATALOG_COMPACT_KV_POLICY else _has_prefix(low, FALLBACK_COMPACT_KV_PREFIXES)


def select_fleet_for_reload(model_id, candidate_fleets, last_resident_fleet, spec=None):
    elig = [(int(it.get("active_load") or 0), i, fid) for i, it in enumerate(candidate_fleets) if (fid := str(it.get("fleet") or "").strip()) and not it.get("reserved") and not it.get("excluded") and it.get("available", True) is not False]
    if not elig:
        return None
    if not is_compact_global_kv_model(model_id, spec):
        pref = (last_resident_fleet.get(model_id) or "").strip()
        if pref and any(f == pref for *_, f in elig):
            return pref
    return min(elig)[2]


def _read_bearer_token(path):
    if not path:
        return None
    tok = Path(path).read_text().strip()
    if len(tok) < 16:
        raise SystemExit(f"pinned_fleet_router: token in {path} must be >= 16 chars")
    return tok


def _open_upstream(base_url, timeout):
    p = urllib.parse.urlsplit(base_url.rstrip("/"))
    if p.scheme != "http" or not p.hostname:
        raise ValueError(f"Invalid upstream: {base_url!r}")
    return http.client.HTTPConnection(p.hostname, p.port or 80, timeout=timeout), p.path.rstrip("/")


def _register_spec(models, aliases, mid, cfg, upstreams):
    compact = is_compact_global_kv_model(mid, cfg)
    al = [str(a).strip() for a in (cfg.get("aliases") or []) if str(a).strip()]
    models[mid] = {"id": mid, "upstream_model": str(cfg.get("upstream_model") or mid), "context_window": int(cfg.get("context_window") or 131072), "max_output_tokens": int(cfg.get("max_output_tokens") or 32768), "upstreams": upstreams, "aliases": al, "global_kv_enabled": compact, "kv_policy": "global_compact_mla" if compact else "local_soft_fleet_affinity"}
    for n in (mid, *al):
        aliases[n] = aliases[n.lower()] = mid


class PoolState:
    def __init__(self, config_path, health_interval=5.0, bearer_token=None, allow_unauthenticated_loopback=False):
        self.config_path, self.health_interval, self.bearer_token, self.allow_unauthenticated_loopback = config_path, health_interval, bearer_token, allow_unauthenticated_loopback
        self.lock, self._mtime_ns, self.fleet, self.default_model = threading.Lock(), -1, "dynamic", ""
        self.models, self.alias_map, self.upstream_fleet, self.last_resident_fleet, self.inflight, self.health = {}, {}, {}, {}, {}, {}
        self._rr = itertools.count()
        self.reload_if_needed()

    def reload_if_needed(self):
        st = self.config_path.stat()
        if st.st_mtime_ns == self._mtime_ns:
            return
        raw = json.loads(self.config_path.read_text())
        fleet, models, aliases, ufleet = str(raw.get("fleet") or "dynamic"), {}, {}, {}
        bks, rts = raw.get("backends"), raw.get("routes")
        if isinstance(rts, dict) and isinstance(bks, dict):
            for mr, rt in rts.items():
                mid = str(mr).strip()
                if mid and isinstance(rt, dict):
                    ups = []
                    for bn in rt.get("backends") or []:
                        bi = bks.get(bn)
                        if isinstance(bi, dict) and bi.get("url"):
                            u = str(bi["url"]).rstrip("/")
                            ups.append(u)
                            if bi.get("fleet"):
                                ufleet[u] = str(bi["fleet"]).strip()
                    if ups:
                        _register_spec(models, aliases, mid, rt, ups)
        for e in raw.get("models") or []:
            mid = str(e["id"]).strip()
            ups = [str(u).rstrip("/") for u in (e.get("upstreams") or []) if str(u).strip()]
            if mid and ups:
                ef = str(e.get("fleet") or fleet).strip()
                if ef and ef != "dynamic":
                    for u in ups:
                        ufleet.setdefault(u, ef)
                _register_spec(models, aliases, mid, e, ups)
        saved = raw.get("last_resident_fleet")
        dm = str(raw.get("default_model") or (next(iter(models)) if models else ""))
        with self.lock:
            self._mtime_ns, self.fleet, self.default_model, self.models, self.alias_map = st.st_mtime_ns, fleet, dm, models, aliases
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

    def record_fleet_residency(self, model_id, fleet_id):
        if model_id and fleet_id and fleet_id != "dynamic":
            with self.lock:
                self.last_resident_fleet[model_id] = fleet_id

    def select_reload_fleet(self, model_id, candidate_fleets):
        with self.lock:
            c = self.alias_map.get(model_id) or self.alias_map.get(model_id.lower()) or model_id
            return select_fleet_for_reload(c, candidate_fleets, dict(self.last_resident_fleet), self.models.get(c))

    def probe_once(self):
        try:
            self.reload_if_needed()
        except Exception:
            pass
        with self.lock:
            urls = sorted({u for m in self.models.values() for u in m["upstreams"]})
        upd = {}
        for u in urls:
            try:
                conn, pfx = _open_upstream(u, 2.5)
                try:
                    conn.request("GET", pfx + "/health")
                    r = conn.getresponse()
                    b = json.loads(r.read(65536).decode("utf-8", errors="replace") or "{}")
                    upd[u] = (r.status == 200 and (b.get("status") == "ok" or b.get("ok") is True), max(0, int(b.get("live_requests") or 0)) if isinstance(b, dict) else 0)
                finally:
                    conn.close()
            except Exception:
                upd[u] = (False, 0)
        with self.lock:
            self.health.update(upd)
            for mid, s in self.models.items():
                for u in s["upstreams"]:
                    if self.health.get(u, (False, 0))[0] and u in self.upstream_fleet:
                        self.last_resident_fleet[mid] = self.upstream_fleet[u]

    def run_prober(self):
        self.probe_once()
        while True:
            time.sleep(self.health_interval)
            self.probe_once()

    def _up_count(self, spec):
        return sum(1 for u in spec["upstreams"] if self.health.get(u, (True, 0))[0])

    def resolve(self, requested):
        self.reload_if_needed()
        with self.lock:
            n = (requested or "").strip()
            if not n or n == "auto":
                c = self.models.get(self.default_model)
                if c and self._up_count(c) > 0:
                    return dict(c)
                return next((dict(m) for m in self.models.values() if self._up_count(m) > 0), dict(c) if c else None)
            c = self.alias_map.get(n) or self.alias_map.get(n.lower())
            return dict(self.models[c]) if c and c in self.models else None

    def resident_ids(self):
        with self.lock:
            return [mid for mid, s in self.models.items() if self._up_count(s) > 0]

    def ordered_upstreams(self, spec):
        with self.lock:
            pref = None if spec.get("global_kv_enabled") else self.last_resident_fleet.get(spec["id"])
            up_l, dn_l = [], []
            for u in spec["upstreams"]:
                up, live = self.health.get(u, (True, 0))
                (up_l if up else dn_l).append((self.inflight.get(u, 0) + live, 0 if (pref and self.upstream_fleet.get(u) == pref) else 1, next(self._rr), u))
            up_l.sort()
            return [u for *_, u in up_l] or [u for *_, u in dn_l]

    def health_summary(self):
        self.reload_if_needed()
        with self.lock:
            out, ok = {}, False
            for mid, s in self.models.items():
                cnt = self._up_count(s)
                ok = ok or cnt > 0
                out[mid] = {"status": 200 if cnt > 0 else 503, "healthy_replicas": cnt, "total_replicas": len(s["upstreams"]), "kv_policy": s["kv_policy"], "preferred_reload_fleet": self.last_resident_fleet.get(mid)}
            return {"ok": ok, "fleet": self.fleet, "routing_mode": "dynamic_logical_discovery", "models": out}

    def models_list(self):
        self.reload_if_needed()
        ts = int(time.time())
        with self.lock:
            return {"object": "list", "fleet": self.fleet, "data": [{"id": mid, "object": "model", "owned_by": "sparkpipe", "created": ts, "max_model_len": s["context_window"], "context_window": s["context_window"], "max_output_tokens": s["max_output_tokens"], "resident": (c := self._up_count(s)) > 0, "replicas": c, "total_replicas": len(s["upstreams"]), "pinned": False, "routing_mode": "dynamic_logical_discovery", "global_kv_enabled": s["global_kv_enabled"], "kv_policy": s["kv_policy"], "preferred_reload_fleet": self.last_resident_fleet.get(mid)} for mid, s in self.models.items()]}


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    request_queue_size = 512
    daemon_threads = True


def make_handler(pool):
    class RouterHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, status, payload):
            raw = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(raw))), ("Connection", "close")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def _authorized(self, path):
            if path in ("/health", "/api/hello"):
                return True
            if pool.bearer_token is None:
                return bool(pool.allow_unauthenticated_loopback and (self.client_address[0] if self.client_address else "") in LOOPBACK_HOSTS)
            a = self.headers.get("Authorization") or ""
            c = a[7:].strip() if a.startswith("Bearer ") else (self.headers.get("X-Api-Key") or "").strip()
            return bool(c) and hmac.compare_digest(c.encode(), pool.bearer_token.encode())

        def _forward_headers(self, resp, mid, fid, clen):
            self.send_response(resp.status, resp.reason)
            for rk, rv in resp.getheaders():
                rl = rk.lower()
                if rl not in HOP_HEADERS and rl not in ("server", "date", "x-sparkpipe-model"):
                    self.send_header(rk, rv)
            for k, v in (("X-SparkPipe-Model", mid), ("X-SparkPipe-Fleet", fid), ("Connection", "close")):
                self.send_header(k, v)
            if clen is not None:
                self.send_header("Content-Length", str(clen))
            self.end_headers()

        def do_GET(self):
            p = urllib.parse.urlsplit(self.path).path
            if not self._authorized(p):
                return self._send_json(401, {"error": {"code": "invalid_api_key", "message": "authentication required"}})
            if p == "/health":
                s = pool.health_summary()
                return self._send_json(200 if s["ok"] else 503, s)
            if p == "/api/hello":
                return self._send_json(200, {"ok": True, "fleet": pool.fleet})
            if p in ("/v1/models", "/v1/codex/models"):
                return self._send_json(200, pool.models_list())
            return self._send_json(404, {"error": {"code": "not_found", "message": f"Not found: {p}"}})

        def do_HEAD(self):
            p = urllib.parse.urlsplit(self.path).path
            self.send_response(401 if not self._authorized(p) else (200 if p in ("/health", "/api/hello", "/v1/models") else 404))
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def do_POST(self):
            pts = urllib.parse.urlsplit(self.path)
            if not self._authorized(pts.path):
                return self._send_json(401, {"error": {"code": "invalid_api_key", "message": "authentication required"}})
            if pts.path not in ("/v1/chat/completions", "/v1/tokenize", "/v1/detokenize"):
                return self._send_json(404, {"error": {"code": "not_supported", "message": f"{pool.fleet} dynamic router"}})
            try:
                n = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                n = -1
            if n <= 0 or n > 33554432:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Invalid Content-Length"}})
            try:
                body = json.loads(self.rfile.read(n).decode())
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return self._send_json(400, {"error": {"code": "invalid_request", "message": "Body must be a JSON object"}})
            rm = body.get("model")
            spec = pool.resolve(str(rm) if rm is not None else "auto")
            if spec is None:
                return self._send_json(409, {"error": {"code": "model_not_loaded", "message": f"Model {rm!r} not resident in {pool.fleet}", "details": {"resident": pool.resident_ids()}}})
            body["model"] = spec["upstream_model"]
            ob = json.dumps(body, ensure_ascii=False).encode()
            fh = [(k, v) for k, v in self.headers.items() if k.lower() not in HOP_HEADERS and not k.lower().startswith("x-sparkpipe-")] + [("Content-Length", str(len(ob))), ("Connection", "close")]
            err = "no healthy replica"
            for u in pool.ordered_upstreams(spec):
                with pool.lock:
                    pool.inflight[u] = pool.inflight.get(u, 0) + 1
                    sf = pool.upstream_fleet.get(u) or pool.fleet
                conn = None
                try:
                    conn, pfx = _open_upstream(u, 900.0)
                    conn.connect()
                except OSError as exc:
                    err = str(exc)
                    with pool.lock:
                        pool.inflight[u] = max(0, pool.inflight.get(u, 1) - 1)
                        pool.health[u] = (False, 0)
                    if conn:
                        conn.close()
                    continue
                sent = False
                try:
                    conn.putrequest("POST", pfx + pts.path + (f"?{pts.query}" if pts.query else ""), skip_accept_encoding=True)
                    for hk, hv in fh:
                        conn.putheader(hk, hv)
                    conn.endheaders()
                    conn.send(ob)
                    resp = conn.getresponse()
                    pool.record_fleet_residency(spec["id"], sf)
                    if "text/event-stream" not in (resp.getheader("Content-Type") or "").lower():
                        data = resp.read()
                        self._forward_headers(resp, spec["id"], sf, len(data))
                        sent = True
                        self.wfile.write(data)
                    else:
                        self._forward_headers(resp, spec["id"], sf, None)
                        sent = True
                        while chunk := resp.read1(65536):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    self.close_connection = True
                    return
                except (OSError, http.client.HTTPException) as exc:
                    err = str(exc)
                    with pool.lock:
                        pool.health[u] = (False, 0)
                    if sent:
                        self.close_connection = True
                        return
                finally:
                    with pool.lock:
                        pool.inflight[u] = max(0, pool.inflight.get(u, 1) - 1)
                    conn.close()
            return self._send_json(502, {"error": {"code": "upstream_error", "message": f"All {spec['id']} replicas unreachable: {err}"}})

    return RouterHandler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--health-interval", type=float, default=5.0)
    ap.add_argument("--bearer-token-file", default=os.environ.get("SPARKPIPE_ROUTER_TOKEN_FILE"))
    ap.add_argument("--allow-unauthenticated-loopback", action="store_true")
    ns = ap.parse_args()
    tok = _read_bearer_token(ns.bearer_token_file)
    if not tok and (ns.host not in LOOPBACK_HOSTS or not ns.allow_unauthenticated_loopback):
        raise SystemExit("pinned_fleet_router: --bearer-token-file required")
    pool = PoolState(Path(ns.config).resolve(), ns.health_interval, tok, bool(ns.allow_unauthenticated_loopback and ns.host in LOOPBACK_HOSTS))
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
