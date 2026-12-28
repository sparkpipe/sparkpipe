#!/usr/bin/env python3
"""Earned Six-Pillar T13 & M13 unit/E2E test suite for Shadow Manager & Tool-Mediator MCP."""
from __future__ import annotations
import http.server
import importlib.util
import json
import os
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
def _load_shadow_mcp_module() -> types.ModuleType:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "tools/agy-plugin-sparkpipe/bin/sparkpipe_shadow_manager_mcp.py",
        here / "sparkpipe_shadow_manager_mcp.py",
        Path("/srv/sparkpipe-memoryd/app/sparkpipe_shadow_manager_mcp.py"),
    ]
    target = next((c for c in candidates if c.is_file()), None)
    if target is None:
        raise FileNotFoundError("sparkpipe_shadow_manager_mcp.py not found")
    if "neon_git_mediator_mcp" not in sys.modules and not (target.parent / "neon_git_mediator_mcp.py").is_file():
        stub = types.ModuleType("neon_git_mediator_mcp")
        stub.GIT_MEDIATOR_TOOLS = []
        stub.GIT_MEDIATOR_HANDLERS = {}
        stub.start_mirror_autosync_timer = lambda: None
        stub.get_telemetry_snapshot = lambda: {"ok": True}
        stub.record_tool_telemetry = lambda *a, **kw: None
        sys.modules["neon_git_mediator_mcp"] = stub
    spec = importlib.util.spec_from_file_location("shadow_mcp_t13", str(target))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
class TestShadowManagerTp4T13(unittest.TestCase):
    def test_select_tp4_mediator_and_override_precedence(self) -> None:
        mod = _load_shadow_mcp_module()
        sel = mod.sparkpipe_mcp_select_tp4_mediator([
            {"model_id": "deepseek-v4.1-flash-1214", "tp_degree": 4, "healthy": True, "distilled_schema_ok": True, "crucible_score": 93.4},
            {"model_id": "Hy4.1-Flash-INT4", "tp_degree": 4, "healthy": True, "distilled_schema_ok": True, "crucible_score": 94.8},
            {"model_id": "qwen3.8-max", "tp_degree": 16, "healthy": True, "distilled_schema_ok": True, "crucible_score": 99.1},
        ])
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["invariant"], "T13")
        self.assertEqual(sel["selected_model"], "Hy4.1-Flash-INT4")
        state = {"hy4_up": False}
        class RouterH(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass
            def _send(self, code, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_GET(self):
                if self.path == "/v1/models":
                    return self._send(200, {"data": [
                        {"id": "deepseek-v4.1-flash", "tp": 4, "resident": True, "active_replicas": 4, "crucible_score": 93.4, "aliases": ["deepseek-v4.1-flash-1214", "dsv41-flash"]},
                        {"id": "Hy4.1-Flash-INT4", "tp": 4, "resident": state["hy4_up"], "active_replicas": 2 if state["hy4_up"] else 0, "crucible_score": 94.8, "aliases": []},
                    ]})
                if self.path == "/health":
                    return self._send(200, {"models": {
                        "deepseek-v4.1-flash": {"status": 200, "healthy_replicas": 4},
                        "Hy4.1-Flash-INT4": {"status": 200 if state["hy4_up"] else 503, "healthy_replicas": 2 if state["hy4_up"] else 0},
                    }})
                return self._send(404, {})
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                m = body.get("model", "")
                ok_set = {"deepseek-v4.1-flash", "deepseek-v4.1-flash-1214", "dsv41-flash"}
                if state["hy4_up"]:
                    ok_set.add("Hy4.1-Flash-INT4")
                if m not in ok_set:
                    return self._send(503, {"error": "offline"})
                return self._send(200, {"model": m, "choices": [{"message": {"content": f"OK:{m}"}}], "usage": {"total_tokens": 12}})
        class MemH(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass
            def do_GET(self):
                raw = json.dumps({"ok": True, "greeted": True, "protocol": 1, "active_claims": 500}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                if ln > 0:
                    self.rfile.read(ln)
                raw = json.dumps({"ok": True, "protocol": 1, "greeted": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True
        rs = Srv(("127.0.0.1", 0), RouterH)
        ms = Srv(("127.0.0.1", 0), MemH)
        threading.Thread(target=rs.serve_forever, daemon=True).start()
        threading.Thread(target=ms.serve_forever, daemon=True).start()
        ep = f"http://127.0.0.1:{rs.server_address[1]}/v1"
        mod._V5_UNIFIED_8933_ENDPOINTS[:] = [ep]
        with tempfile.TemporaryDirectory() as td:
            store = mod.MemcoreShadowStore(os.path.join(td, "s.db"), f"http://127.0.0.1:{ms.server_address[1]}", "")
            pool = mod.Dsv41AssistantPool([ep], "deepseek-v4.1-flash", ["deepseek-v4.1-flash-1214"])
            app = mod.ShadowManagerMCPApplication(store, pool)
            with self.assertRaises(ValueError):
                mod.make_http_handler(app, "")
            with self.assertRaises(ValueError):
                mod.MemcoreShadowStore("/tmp/shadow_mcp.db", f"http://127.0.0.1:{ms.server_address[1]}", "")
            hs = Srv(("127.0.0.1", 0), mod.make_http_handler(app, "test-shadow-secret"))
            threading.Thread(target=hs.serve_forever, daemon=True).start()
            hp = hs.server_address[1]
            def call(name, args, hdrs=None):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{hp}/mcp",
                    data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-shadow-secret", **(hdrs or {})},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    return json.loads(json.loads(r.read().decode())["result"]["content"][0]["text"])
            r1 = call("dsv41_offload_assistant", {"role": "ops_telemetry", "raw_text": "t1"})
            self.assertEqual(r1["served_model"], "deepseek-v4.1-flash")
            self.assertEqual(r1["tp4_mediator_selection_mode"], "auto_leaderboard")
            state["hy4_up"] = True
            mod._v6_discover_tp4_leaderboard(pool, force_refresh=True)
            r2 = call("dsv41_offload_assistant", {"role": "ops_telemetry", "raw_text": "t2"})
            self.assertEqual(r2["served_model"], "Hy4.1-Flash-INT4")
            call("shadow_mgr_set_tenant_config", {"tenant_id": "t-pin", "tp4_mediator_model": "deepseek-v4.1-flash-1214", "share_opt_in": 1, "current_epoch": 5, "min_commitment_epochs": 2})
            self.assertFalse(call("shadow_mgr_set_tenant_config", {"tenant_id": "t-pin", "share_opt_in": 0, "current_epoch": 6})["ok"])
            r3 = call("dsv41_offload_assistant", {"role": "ops_telemetry", "raw_text": "t3"}, {"X-SparkPipe-Tenant-Id": "t-pin"})
            self.assertEqual(r3["served_model"], "deepseek-v4.1-flash-1214")
            self.assertEqual(r3["tp4_mediator_override_source"], "tenant_config")
            r4 = call("dsv41_parallel_4x", {"ops_telemetry": "a", "code_anticheat": "b"}, {"X-SparkPipe-Tenant-Id": "t-pin", "X-SparkPipe-TP4-Mediator-Model": "Hy4.1-Flash-INT4"})
            self.assertTrue(r4["par4x_ok"])
            self.assertEqual(r4["tp4_mediator_override_source"], "http_header")
            self.assertEqual(r4["results"]["ops_telemetry"]["served_model"], "Hy4.1-Flash-INT4")
            r5 = call("dsv41_offload_assistant", {"role": "ops_telemetry", "raw_text": "t5", "tp4_mediator_model": "dsv41-flash"}, {"X-SparkPipe-Tenant-Id": "t-pin", "X-SparkPipe-TP4-Mediator-Model": "Hy4.1-Flash-INT4"})
            self.assertEqual(r5["served_model"], "dsv41-flash")
            self.assertEqual(r5["tp4_mediator_override_source"], "call_arg")
            r6 = call("dsv41_offload_assistant", {"role": "code_anticheat", "payload_text": "int x = 1;"})
            self.assertTrue(r6["ok"])
            r_batch = call("memcore_batch_check_and_upsert", {
                "scope": "ext-cem",
                "repo_sha": "e745b2d62609de5496f979e3ad04643f275994fb",
                "upsert_completed": [{"path": "df/programs/AUCTIONS.c", "sha256": "abc123", "shapes": ["S1", "S3"]}],
                "upsert_dead_ends": [{"dead_end_key": "fp:2d-array-inner", "pattern": "merged[64][2]", "reason": "outer bound is 64"}],
                "check_files": [
                    {"path": "df/programs/AUCTIONS.c", "sha256": "abc123", "shapes": ["S1", "S3"]},
                    {"path": "df/programs/PERP.c", "sha256": "def456", "shapes": ["S1", "S5"]},
                ],
            })
            self.assertTrue(r_batch["ok"])
            self.assertEqual(r_batch["coverage"]["checked_already_covered"], 1)
            self.assertEqual(r_batch["coverage"]["unvisited_count"], 1)
            self.assertEqual(r_batch["coverage"]["unvisited"][0]["path"], "df/programs/PERP.c")
            r_dead = call("memcore_check_dead_end", {"query": "merged", "scope": "ext-cem"})
            self.assertTrue(r_dead["ok"])
            for bad_sha in ("HEAD", "origin/main", "e745b2d626"):
                r_bad = call("memcore_batch_check_and_upsert", {"scope": "ext-cem", "repo_sha": bad_sha})
                self.assertFalse(r_bad["ok"])
                self.assertEqual(r_bad.get("error_code"), "E_INVALID_REPO_SHA")
                self.assertEqual(r_bad.get("status"), 400)
            fsha64 = "55e51ee63872ab839f6bff0d960eb43de943ca0c55e51ee63872ab839f6bff0d"
            r_fsha = call("memcore_batch_check_and_upsert", {
                "scope": "ext-cem",
                "upsert_completed": [{"path": "df/programs/SPOT.c", "file_sha256": fsha64, "shapes": ["S2"]}],
                "check_files": [{"path": "df/programs/SPOT.c", "file_sha256": fsha64, "shapes": ["S2"]}],
            })
            self.assertTrue(r_fsha["ok"])
            self.assertEqual(r_fsha["coverage"]["checked_already_covered"], 1)
            for _ in range(15):
                t_s = time.monotonic()
                r_lde = call("shadow_mgr_list_dead_ends", {"scope": "ext-cem", "limit": 16})
                dt_ms = (time.monotonic() - t_s) * 1000.0
                self.assertTrue(r_lde["ok"])
                self.assertGreaterEqual(r_lde["count"], 1)
                self.assertLess(dt_ms, 50.0)
            hs.shutdown()
            rs.shutdown()
            ms.shutdown()
if __name__ == "__main__":
    unittest.main()
