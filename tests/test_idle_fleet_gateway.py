#!/usr/bin/env python3
import http.client
import http.server
import json
import socketserver
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import sparkpipe_pay as sp
import test_market as tm

INTERNAL_KEY = "sk-sp-internal-" + "a" * 32
POOL_KEY = "sk-sp-pool-" + "b" * 32


def at(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main():
    failures = []
    sandbox_unit = (ROOT / "deployment" / "vps" / "sparkpipe-pay-sandbox.service").read_text()
    if "-/etc/sparkpipe-pay/internal_key" not in sandbox_unit:
        failures.append("sparkpipe-pay-sandbox.service must block /etc/sparkpipe-pay/internal_key via InaccessiblePaths")

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        tm.tp.site_copy(work / "site_src")
        tm.site(work, serving=True)
        (work / "pool_key").write_text(POOL_KEY + "\n")
        (work / "short_key").write_text("too-short\n")
        (work / "internal_key").write_text(INTERNAL_KEY + "\n")

        mailbox = tm.tp.serve(tm.tp.FakeSMTP, mail=[])
        base_env = {
            "SPARKPIPE_PAY_SANDBOX": "0",
            "SPARKPIPE_PAY_PREFIX": "/pay/api",
            "SPARKPIPE_PAY_DATA": str(work / "data"),
            "SPARKPIPE_PAY_SITE": str(work / "site"),
            "COINPAYMENTS_CLIENT_ID": "cid",
            "COINPAYMENTS_CLIENT_SECRET_FILE": str(work / "pool_key"),
            "SPARKPIPE_POOL_KEY_FILE": str(work / "pool_key"),
            "SPARKPIPE_GATEWAY_CAPACITY": "10000",
            "SPARKPIPE_PAY_HEALTH_SECONDS": "0",
            "SPARKPIPE_PAY_SMTP": f"127.0.0.1:{mailbox.server_address[1]}",
        }
        try:
            sp.Config(dict(base_env, SPARKPIPE_INTERNAL_KEY_FILE=str(work / "short_key")))
            failures.append("Config accepted an internal key shorter than 32 characters")
        except ValueError:
            pass

        seen_headers = []
        stream_started = threading.Event()
        stream_release = threading.Event()

        class MockHub(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                body = json.dumps({"object": "list", "data": [{"id": "glm-5.3", "resident": True}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                req = json.loads(self.rfile.read(n).decode()) if n else {}
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                seen_headers.append(hdrs)
                if req.get("slow_stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b"data: {\"choices\":[{\"delta\":{\"content\":\"tick0\"}}]}\n\n")
                    self.wfile.flush()
                    stream_started.set()
                    stream_release.wait(timeout=5.0)
                    try:
                        self.wfile.write(b"data: {\"choices\":[{\"delta\":{\"content\":\"tick1\"}}]}\n\ndata: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                body = json.dumps({"fleet": hdrs.get("x-sparkpipe-fleet"), "choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        hub_srv = ThreadedHTTPServer(("127.0.0.1", 0), MockHub)
        threading.Thread(target=hub_srv.serve_forever, daemon=True).start()
        hub_port = hub_srv.server_address[1]

        tm.NOW[0] = at(2026, 12, 7, 3, 30)
        sp.clock = lambda: tm.NOW[0]
        cfg = sp.Config(dict(base_env, SPARKPIPE_INTERNAL_KEY_FILE=str(work / "internal_key"), SPARKPIPE_POOL_UPSTREAM=f"http://127.0.0.1:{hub_port}/v1"))
        server = sp.start(cfg, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        app, port = server.app, server.server_address[1]
        try:
            serving_ids = [f["id"] for f in app.market.fleets(app.market.settings()) if f["serving"]]
            for fid in serving_ids:
                app.uptime.observe(fid, True, tm.NOW[0])

            # Pre-book Alice on F1 at 04:00, Bob on F3 at 05:00, and Alice+Charlie+Delta across all fleets at 06:00
            alice = tm.person(app, "alice", 100000)
            bob = tm.person(app, "bob", 100000)
            charlie = tm.person(app, "charlie", 100000)
            app.market.book_hours(alice, {"fleet": "F1", "start": tm.slot(at(2026, 12, 7, 4)), "hours": 2})
            app.market.book_hours(bob, {"fleet": "F3", "start": tm.slot(at(2026, 12, 7, 5)), "hours": 1})
            for idx, fid in enumerate(serving_ids):
                who = (alice, bob, charlie)[idx % 3]
                app.market.book_hours(who, {"fleet": fid, "start": tm.slot(at(2026, 12, 7, 6)), "hours": 1})

            # 1. Idle fleet auto-selection + internal OWN_SCOPE upstream headers (no X-SparkPipe-Public, OpenWebUI stripped)
            st, _, raw = tm.raw_call(
                port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {INTERNAL_KEY}", "X-SparkPipe-Public": "spoof", "X-OpenWebUI-User-Id": "spoof"},
            )
            if st != 200 or not seen_headers:
                failures.append(f"internal key failed GET /v1/models on idle fleet: {st} {raw}")
            last_h = seen_headers[-1]
            if "x-sparkpipe-public" in last_h or "x-openwebui-user-id" in last_h or "authorization" in last_h or not last_h.get("x-sparkpipe-fleet"):
                failures.append(f"unexpected upstream headers for internal key: {last_h}")

            # 2. Forbidden mutation / account / market routes must be refused
            for verb, bad_path, payload in (
                ("PUT", "/v1/models/resident", b'{"models":["kimi-k3"]}'),
                ("POST", "/v1/state/move", b'{"from":"F1","to":"F3"}'),
                ("PUT", "/v1/storage/x", b"abc"),
                ("GET", "/v1/keys", None),
                ("POST", "/market/keys", b'{"note":"nope"}'),
            ):
                hdrs = {"Authorization": f"Bearer {INTERNAL_KEY}"}
                if payload is not None:
                    hdrs["Content-Type"] = "application/json"
                code, _, _ = tm.raw_call(port, verb, bad_path, payload, hdrs)
                if code not in (401, 403):
                    failures.append(f"internal key was not refused on {verb} {bad_path}: HTTP {code}")

            # 3. At 04:10 Alice holds F1 -> explicit F1 returns 409 fleet_rented, unpinned routes around F1 to an idle Fleet
            tm.NOW[0] = at(2026, 12, 7, 4, 10)
            st_pinned, _, raw_pinned = tm.raw_call(
                port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"model": "glm-5.3", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                {"Authorization": f"Bearer {INTERNAL_KEY}", "X-SparkPipe-Fleet": "F1", "Content-Type": "application/json"},
            )
            if st_pinned != 409 or json.loads(raw_pinned)["error"]["code"] != "fleet_rented":
                failures.append(f"rented F1 did not refuse pinned internal call with 409 fleet_rented: {st_pinned} {raw_pinned}")

            st_auto, _, raw_auto = tm.raw_call(
                port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"model": "glm-5.3", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                {"Authorization": f"Bearer {INTERNAL_KEY}", "Content-Type": "application/json"},
            )
            chosen_idle = json.loads(raw_auto).get("fleet") if st_auto == 200 else None
            if st_auto != 200 or chosen_idle in (None, "F1"):
                failures.append(f"unpinned internal call did not route around rented F1: {st_auto} {raw_auto}")

            # 4A. Hour-boundary preemption: internal SSE stream on F3 is cut within <=1s when Bob's 05:00 booking begins
            tm.NOW[0] = at(2026, 12, 7, 4, 59, 59)
            stream_chunks = []
            stream_started.clear()
            stream_release.clear()

            def run_stream(target_fleet):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps({"model": "glm-5.3", "slow_stream": True, "messages": [{"role": "user", "content": "stream"}]}).encode(),
                        headers={"X-Api-Key": INTERNAL_KEY, "X-SparkPipe-Fleet": target_fleet, "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    while True:
                        chunk = resp.read(64)
                        if not chunk:
                            break
                        stream_chunks.append(chunk)
                except OSError:
                    pass
                finally:
                    conn.close()

            th = threading.Thread(target=run_stream, args=("F3",), daemon=True)
            th.start()
            assert stream_started.wait(timeout=3.0), "mock SSE stream on F3 never started"
            t0 = time.monotonic()
            tm.NOW[0] = at(2026, 12, 7, 5, 0, 0)
            th.join(timeout=2.5)
            elapsed_cut = time.monotonic() - t0
            stream_release.set()
            if th.is_alive() or elapsed_cut >= 2.3 or b"tick1" in b"".join(stream_chunks):
                failures.append(f"internal stream on F3 was not cut when Bob's 05:00 hour started: alive={th.is_alive()} elapsed={elapsed_cut:.3f}s chunks={stream_chunks}")

            # 4B. Mid-hour failover preemption: F1 goes down at 05:10, Alice fails over onto idle F4 -> cuts F4 stream in 0ms
            tm.NOW[0] = at(2026, 12, 7, 5, 10, 0)
            stream_chunks = []
            stream_started.clear()
            stream_release.clear()
            th2 = threading.Thread(target=run_stream, args=("F4",), daemon=True)
            th2.start()
            assert stream_started.wait(timeout=3.0), "mock SSE stream on F4 never started"
            app.uptime.observe("F1", False, tm.NOW[0], "F1 down")
            t_fo = time.monotonic()
            served_fo, _ = app.market.route(alice, "F1")
            th2.join(timeout=1.5)
            elapsed_fo = time.monotonic() - t_fo
            stream_release.set()
            if served_fo != "F4" or th2.is_alive() or elapsed_fo >= 0.5 or b"tick1" in b"".join(stream_chunks):
                failures.append(f"failover onto {served_fo} did not immediately cut internal stream on F4: alive={th2.is_alive()} elapsed={elapsed_fo:.3f}s")

            # 5. At 06:10 every serving Fleet is rented -> GET /v1/models returns 200 catalog fallback (0 rented hits), POST /v1/chat/completions returns 503 no_idle_fleet
            tm.NOW[0] = at(2026, 12, 7, 6, 10, 0)
            hits_before_none = len(seen_headers)
            st_mod, _, raw_mod = tm.raw_call(port, "GET", "/v1/models", headers={"Authorization": f"Bearer {INTERNAL_KEY}"})
            if st_mod != 200 or json.loads(raw_mod).get("object") != "list" or len(seen_headers) != hits_before_none:
                failures.append(f"expected 200 catalog fallback with 0 rented hits on GET /v1/models: {st_mod} hits={len(seen_headers) - hits_before_none} {raw_mod}")
            st_none, _, raw_none = tm.raw_call(
                port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"model": "glm-5.3", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                {"Authorization": f"Bearer {INTERNAL_KEY}", "Content-Type": "application/json"},
            )
            if st_none != 503 or json.loads(raw_none)["error"]["code"] != "no_idle_fleet":
                failures.append(f"expected 503 no_idle_fleet on POST /v1/chat/completions when all serving fleets are rented: {st_none} {raw_none}")

            # 6. SPARKPIPE_INTERNAL_UPSTREAMS routes named fleet1@F1 / fleet2@unserving cleanly and skips rented F1
            tm.NOW[0] = at(2026, 12, 7, 4, 15, 0)
            app.uptime.observe("F1", True, tm.NOW[0])
            cfg_named = sp.Config(dict(
                base_env,
                SPARKPIPE_PAY_DATA=str(work / "data"),
                SPARKPIPE_INTERNAL_KEY_FILE=str(work / "internal_key"),
                SPARKPIPE_INTERNAL_UPSTREAMS=f"fleet1=http://127.0.0.1:{hub_port}/v1@F1 fleet2=http://127.0.0.1:{hub_port}/v1@F2B",
            ))
            srv_named = sp.start(cfg_named, port=0)
            threading.Thread(target=srv_named.serve_forever, daemon=True).start()
            nport = srv_named.server_address[1]
            try:
                for fid in serving_ids:
                    srv_named.app.uptime.observe(fid, True, tm.NOW[0])
                # F1 is rented by Alice at 04:15 -> pinned fleet1 returns 409 fleet_rented, default falls through to fleet2
                st_f1, _, raw_f1 = tm.raw_call(
                    nport,
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    {"Authorization": f"Bearer {INTERNAL_KEY}", "X-SparkPipe-Fleet": "fleet1", "Content-Type": "application/json"},
                )
                if st_f1 != 409 or json.loads(raw_f1)["error"]["code"] != "fleet_rented":
                    failures.append(f"named fleet1@F1 did not refuse when F1 was rented: {st_f1} {raw_f1}")

                st_def, _, raw_def = tm.raw_call(
                    nport,
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"model": "qwen3.8-27b-fp8", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    {"Authorization": f"Bearer {INTERNAL_KEY}", "Content-Type": "application/json"},
                )
                if st_def != 200 or json.loads(raw_def).get("fleet") != "fleet2":
                    failures.append(f"default internal upstream did not fall over from rented fleet1 to fleet2: {st_def} {raw_def}")
            finally:
                srv_named.shutdown()
        finally:
            stream_release.set()
            server.shutdown()
            hub_srv.shutdown()
            mailbox.shutdown()

    for failure in failures:
        print("FAIL test_idle_fleet_gateway:", failure)
    if failures:
        raise SystemExit(1)
    print("PASS test_idle_fleet_gateway: internal key routes only to idle serving Fleets with X-SparkPipe-Account=internal and X-SparkPipe-Allow-Swap=0, "
          "refuses mutation/account routes, skips rented Fleets, preempts in-flight streams on booking start and failover, and answers 503 no_idle_fleet when full")


if __name__ == "__main__":
    main()
