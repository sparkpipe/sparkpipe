#!/usr/bin/env python3
import http.client
import http.server
import json
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "serving"))

import pinned_fleet_router as pfr


class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def make_mock_engine(name: str, live_reqs_ref: list, seen: list):
    class EngineHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                raw = json.dumps({"status": "ok", "live_requests": live_reqs_ref[0]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode())
            seen.append((name, body["model"]))
            out = json.dumps({"choices": [{"message": {"content": f"from-{name}:{body['model']}"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return EngineHandler


def call_json(port: int, method: str, path: str, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        raw = json.dumps(body).encode() if body is not None else None
        hdrs = {"Content-Type": "application/json"} if raw else {}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), json.loads(resp.read().decode())
    finally:
        conn.close()


def main():
    seen = []
    live_a, live_b = [3], [0]
    eng_a = ThreadedServer(("127.0.0.1", 0), make_mock_engine("gpuA", live_a, seen))
    eng_b = ThreadedServer(("127.0.0.1", 0), make_mock_engine("gpuB", live_b, seen))
    threading.Thread(target=eng_a.serve_forever, daemon=True).start()
    threading.Thread(target=eng_b.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "pool.json"
        cfg_path.write_text(json.dumps({
            "fleet": "fleet2",
            "default_model": "qwen3.8-27b-fp8",
            "models": [
                {
                    "id": "qwen3.8-27b-fp8",
                    "aliases": ["qwen3.8-27b"],
                    "upstream_model": "sparkpipe-model",
                    "context_window": 131072,
                    "upstreams": [
                        f"http://127.0.0.1:{eng_a.server_address[1]}",
                        f"http://127.0.0.1:{eng_b.server_address[1]}",
                    ],
                }
            ],
        }))
        pool = pfr.PoolState(cfg_path, health_interval=60.0, allow_unauthenticated_loopback=True)
        pool.probe_once()
        router = ThreadedServer(("127.0.0.1", 0), pfr.make_handler(pool))
        threading.Thread(target=router.serve_forever, daemon=True).start()
        rport = router.server_address[1]
        try:
            st, _, h = call_json(rport, "GET", "/health")
            assert st == 200 and h["ok"] is True and h["models"]["qwen3.8-27b-fp8"]["healthy_replicas"] == 2, h

            st, _, ml = call_json(rport, "GET", "/v1/models")
            assert st == 200 and ml["data"][0]["id"] == "qwen3.8-27b-fp8" and ml["data"][0]["resident"] is True, ml

            # Least-load steers away from gpuA (live_requests=3) to idle gpuB (live_requests=0) and rewrites model name
            st, hdrs, ans = call_json(rport, "POST", "/v1/chat/completions", {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "hi"}]})
            assert st == 200 and ans["choices"][0]["message"]["content"] == "from-gpuB:sparkpipe-model", ans
            assert hdrs.get("X-SparkPipe-Model") == "qwen3.8-27b-fp8"

            # Unpinned model must return 409 model_not_loaded with zero swaps
            st, _, err = call_json(rport, "POST", "/v1/chat/completions", {"model": "glm-5.3", "messages": [{"role": "user", "content": "hi"}]})
            assert st == 409 and err["error"]["code"] == "model_not_loaded" and err["error"]["details"]["resident"] == ["qwen3.8-27b-fp8"], err
        finally:
            router.shutdown()
            eng_a.shutdown()
            eng_b.shutdown()

    assert pfr.is_compact_global_kv_model("deepseek-v4.1-flash-1214") is True
    assert pfr.is_compact_global_kv_model("kimi-k3-1-pro") is True
    assert pfr.is_compact_global_kv_model("glm-5.4") is False
    assert pfr.is_compact_global_kv_model(" glm-5.3-flash ".strip()) is False
    assert pfr.is_compact_global_kv_model("ling-3.3-flash") is False

    cands = [
        {"fleet": "fleet1", "available": True, "active_load": 0},
        {"fleet": "fleet2", "available": True, "active_load": 0},
    ]
    assert pfr.select_fleet_for_reload("glm-5.4", cands, {"glm-5.4": "fleet2"}) == "fleet2"
    cands_busy = [
        {"fleet": "fleet1", "available": True, "active_load": 0},
        {"fleet": "fleet2", "available": False, "active_load": 1},
    ]
    assert pfr.select_fleet_for_reload("glm-5.4", cands_busy, {"glm-5.4": "fleet2"}) == "fleet1"

    rx_headers = []
    class HeaderEchoHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass
        def do_GET(self):
            raw = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_POST(self):
            rx_headers.append({k.lower(): v for k, v in self.headers.items()})
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    eng_h = ThreadedServer(("127.0.0.1", 0), HeaderEchoHandler)
    threading.Thread(target=eng_h.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp2:
        sched_path = Path(tmp2) / "sched.json"
        sched_path.write_text(json.dumps({
            "backends": {"b_f2": {"url": f"http://127.0.0.1:{eng_h.server_address[1]}", "fleet": "fleet2"}},
            "routes": {"glm-5.4": {"backends": ["b_f2"], "aliases": ["glm-5.4-fp8"]}},
        }))
        pool2 = pfr.PoolState(sched_path, health_interval=60.0, allow_unauthenticated_loopback=True)
        pool2.probe_once()
        router2 = ThreadedServer(("127.0.0.1", 0), pfr.make_handler(pool2))
        threading.Thread(target=router2.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", router2.server_address[1], timeout=5)
            payload = json.dumps({"model": "glm-5.4-fp8", "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=payload, headers={
                "Content-Type": "application/json",
                "X-SparkPipe-Account": "spoofed",
                "X-SparkPipe-Allow-Swap": "1",
            })
            resp = conn.getresponse()
            assert resp.status == 200
            _ = resp.read()
            conn.close()
            assert "x-sparkpipe-account" not in rx_headers[0], rx_headers[0]
            assert "x-sparkpipe-allow-swap" not in rx_headers[0], rx_headers[0]
            assert pool2.select_reload_fleet("glm-5.4", cands) == "fleet2"
            pool_denied = pfr.PoolState(sched_path, health_interval=60.0)
            router_denied = ThreadedServer(("127.0.0.1", 0), pfr.make_handler(pool_denied))
            threading.Thread(target=router_denied.serve_forever, daemon=True).start()
            try:
                st_d, _, _ = call_json(router_denied.server_address[1], "GET", "/v1/models")
                assert st_d == 401, st_d
            finally:
                router_denied.shutdown()
        finally:
            router2.shutdown()
            eng_h.shutdown()

    print("PASS test_pinned_fleet_router: dynamic discovery, compact-only global KV, soft fleet affinity, X-SparkPipe-* strip, and least-load verified")


if __name__ == "__main__":
    main()
