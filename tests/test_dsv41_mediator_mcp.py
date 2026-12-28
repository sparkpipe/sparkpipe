#!/usr/bin/env python3
"""Unit and 4x concurrent integration tests for Pooled dsv4.1-1214 Tool-Mediator & Spine memcore CAS MCP Router."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import http.server
import json
from pathlib import Path
import socketserver
import sys
import threading
import unittest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
PLUGIN_BIN = REPO_ROOT / "tools" / "agy-plugin-sparkpipe" / "bin"
if PLUGIN_BIN.is_dir():
    sys.path.insert(0, str(PLUGIN_BIN))
else:
    sys.path.insert(0, str(HERE))
    REPO_ROOT = HERE

import dynamic_mcp_registry as dmr  # noqa: E402
import dsv41_mediator_mcp as dmm  # noqa: E402
import sparkpipe_mcp as smcp  # noqa: E402




def run_hot_rotatable_tp4_mediator_checks():
    import importlib.util as _ilu, pathlib as _pl, sys as _sys
    mod_file = _pl.Path(__file__).resolve().parents[1] / "tools/agy-plugin-sparkpipe/bin/dsv41_mediator_mcp.py"
    mod_dir = str(mod_file.parent)
    if mod_dir not in _sys.path:
        _sys.path.insert(0, mod_dir)
    spec = _ilu.spec_from_file_location("dsv41_mediator_mcp_rot", str(mod_file))
    mod = _ilu.module_from_spec(spec)
    _sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    slot = mod.Tp4MediatorSlot()
    b0 = slot.active_binding()
    assert b0["active_model_id"] == "deepseek-v4.1-flash"
    ling_ready = mod.Tp4MediatorCandidate("ling-3.3-flash", "http://100.123.97.61:8634", "ling33_flash", 0.985, 250.0, 0.93, True, True, True, 4, 46.0)
    b1 = slot.register_candidate(ling_ready)
    assert b1["active_model_id"] == "ling-3.3-flash"
    r_pin = slot.hot_rotate("deepseek-v4.1-flash")
    assert r_pin["active_model_id"] == "deepseek-v4.1-flash" and r_pin["rotated"] is True
    r_auto = slot.hot_rotate("")
    assert r_auto["active_model_id"] == "ling-3.3-flash"
    ling_degraded = mod.Tp4MediatorCandidate("ling-3.3-flash", "http://100.123.97.61:8634", "ling33_flash", 0.985, 250.0, 0.93, True, False, True, 4, 94.5)
    b2 = slot.register_candidate(ling_degraded)
    assert b2["active_model_id"] == "deepseek-v4.1-flash"
    shielded = slot.shield_envelope("X" * 4096)
    assert len(shielded.encode("utf-8")) <= 960


class PooledDsv41MediatorMcpTests(unittest.TestCase):
    def test_tp4_mediator_hot_rotation(self):
        run_hot_rotatable_tp4_mediator_checks()

    def setUp(self) -> None:
        self.router = dmm.PooledDsv41MediatorRouter(repo_root=REPO_ROOT)
        smcp.set_mediator_router(self.router)

    def tearDown(self) -> None:
        smcp.set_mediator_router(None)

    def test_omen5090_rejected_from_100g_spine_memcore_and_quad5090_18970_accepted(self) -> None:
        with self.assertRaises(dmr.FleetPolicyError) as ctx:
            dmm.validate_spine_memcore_host("omen5090")
        self.assertIn("NO 100 Gbps", str(ctx.exception))

        h1 = dmm.validate_spine_memcore_host("quad5090-1")
        self.assertEqual(h1.spine_ip, "172.30.0.36")
        self.assertEqual(h1.memcore_port, 18970)
        self.assertEqual(h1.shadow_mcp_port, 18971)
        self.assertEqual(h1.cas_root, "/srv/memcore-cas")
        h2 = dmm.validate_spine_memcore_host("quad5090-2")
        self.assertEqual(h2.spine_ip, "172.30.3.235")
        self.assertEqual(h2.ram_gb, 256)
        self.assertEqual(h2.nvme_tb, 32)

        with self.assertRaises(dmr.FleetPolicyError):
            dmm.validate_spine_memcore_host("quad5090-1", cas_path="/srv/memcore-cas-evil")

    def test_soft_session_hash_affinity_and_stateless_memcore_failover(self) -> None:
        r1 = self.router.route_session("dev-b:session-alpha", caller="dev-b")
        r2 = self.router.route_session("dev-b:session-alpha", caller="dev-b")
        self.assertEqual(r1["selected_slice"], r2["selected_slice"])
        self.assertTrue(r1["affinity_hit"])
        self.assertIsNone(r1["failover_from"])
        self.assertFalse(r1["memcore_hydration"]["hydrated_on_failover"])
        self.assertEqual(r1["memcore_hydration"]["spine_ip"], "172.30.0.36")
        self.assertEqual(r1["memcore_hydration"]["memcore_url"], "http://172.30.0.36:18970")
        self.assertEqual(r1["memcore_hydration"]["shadow_mcp_url"], "http://172.30.0.36:18971")
        self.assertTrue(r1["memcore_hydration"]["omen5090_excluded"])

        primary_slice = r1["selected_slice"]
        self.router.set_slice_health(primary_slice, healthy=False)
        failover = self.router.route_session(
            "dev-b:session-alpha", caller="dev-b", memcore_host="quad5090-2"
        )
        self.assertNotEqual(failover["selected_slice"], primary_slice)
        self.assertFalse(failover["affinity_hit"])
        self.assertEqual(failover["failover_from"], primary_slice)
        self.assertTrue(failover["memcore_hydration"]["hydrated_on_failover"])
        self.assertEqual(failover["memcore_hydration"]["spine_ip"], "172.30.3.235")

    def test_dynamic_burst_slice_absorbs_when_pinned_fleet_hits_vbios_cutoff(self) -> None:
        for s in ("dsv41_flash_b", "dsv41_flash_c", "dsv41_flash_d", "dsv41_flash_e"):
            self.router.set_slice_health(s, healthy=True, max_temp_c=93.5, hw_thermal_slowdown=1)
        self.router.register_burst_slice(
            "dsv41_burst_fleet6_0",
            "http://127.0.0.1:18930",
            ("spark60", "spark61", "spark62", "spark63"),
        )
        routed = self.router.route_session("manager:council-review", caller="manager")
        self.assertEqual(routed["selected_slice"], "dsv41_burst_fleet6_0")
        self.assertEqual(routed["selected_tier"], "dynamic_mcp_burst")

    def test_five_mediator_mcp_tools_and_compression_telemetry(self) -> None:
        r_list = smcp.handle_mcp_request({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
        names = {t["name"] for t in r_list["result"]["tools"]}
        for expected in (
            "dsv41_mediator_git_ops",
            "dsv41_mediator_build_distill",
            "dsv41_mediator_code_slice",
            "dsv41_mediator_soak_audit",
            "memcore_cas_retrieve",
        ):
            self.assertIn(expected, names)

        bad_git = smcp.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "dsv41_mediator_git_ops",
                "arguments": {"worktree": "/Users/mac/sparkpipe", "dry_run": True},
            },
        })
        self.assertTrue(bad_git["result"]["isError"])

        bad_sealed = smcp.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "dsv41_mediator_git_ops",
                "arguments": {
                    "worktree": "/tmp/neon-wt-dev-c",
                    "touched_files": ["tools/cmetric.py"],
                    "dry_run": True,
                },
            },
        })
        self.assertTrue(bad_sealed["result"]["isError"])

        ok_git = smcp.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "dsv41_mediator_git_ops",
                "arguments": {
                    "caller": "dev-c",
                    "worktree": "/tmp/neon-wt-dev-c",
                    "operation": "token_ratchet_trim",
                    "touched_files": ["inference/runner/stage_runner.c"],
                    "diff_summary": "+int x;\n" * 300,
                    "dry_run": True,
                },
            },
        })
        self.assertFalse(ok_git["result"]["isError"])
        git_obj = json.loads(ok_git["result"]["content"][0]["text"])
        self.assertTrue(git_obj["refactor_freeze_ok"])
        self.assertTrue(git_obj["sealed_files_untouched"])
        self.assertGreater(git_obj["compression_ratio"], 1.0)

        verbose_log = ("INFO compile unit ok\n" * 200) + "inference/runner/stage_runner.c:975: error: ERRSITE status=1\n"
        ok_distill = smcp.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "dsv41_mediator_build_distill",
                "arguments": {
                    "caller": "dev-f",
                    "target": "light-tests",
                    "log_text": verbose_log,
                    "dry_run": True,
                },
            },
        })
        self.assertFalse(ok_distill["result"]["isError"])
        dist_obj = json.loads(ok_distill["result"]["content"][0]["text"])
        self.assertEqual(len(dist_obj["matched_error_lines"]), 1)
        self.assertGreater(dist_obj["compression_ratio"], 5.0)

        ok_soak = smcp.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "dsv41_mediator_soak_audit",
                "arguments": {
                    "caller": "manager",
                    "soak_minutes": 65,
                    "node_temps_c": [65.1, 74.0, 84.0],
                    "nvme_temps_c": [58.9, 63.9, 68.8],
                    "hw_thermal_slowdown_count": 0,
                    "storage_path": "/sparkdata/dsv41flash-1214.mxfp4.tp4",
                    "rj45_down_nodes": ["spark75", "spark76", "spark77"],
                },
            },
        })
        self.assertFalse(ok_soak["result"]["isError"])
        soak_obj = json.loads(ok_soak["result"]["content"][0]["text"])
        self.assertTrue(soak_obj["certified"])
        self.assertEqual(len(soak_obj["mgmt_100g_proxyjump_plan"]), 3)

    def test_4x_concurrent_end_to_end_mcp_load_benchmark(self) -> None:
        class MockSpineAndDsv41Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                body = json.dumps({"status": "ok", "service": "spine_memcore"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/v1/client.lens":
                    payload = {"ok": True, "lens_bytes": 384, "tier0": "CENTAUR-KLLM-SPEC-6.0", "omen5090_excluded": True}
                else:
                    payload = {
                        "id": "cmpl-4x",
                        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
                        "choices": [{"message": {"content": "- Root cause verified: 0 regressions."}}],
                        "usage": {"prompt_tokens": 96, "completion_tokens": 12},
                    }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class ThreadedHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 64

        backend = ThreadedHTTP(("127.0.0.1", 0), MockSpineAndDsv41Handler)
        b_port = backend.server_address[1]
        threading.Thread(target=backend.serve_forever, daemon=True).start()

        slices = tuple(
            dmm.Dsv41SliceEndpoint(s.slice_id, f"http://127.0.0.1:{b_port}", s.ranks)
            for s in dmm.DEFAULT_PINNED_DSV41_SLICES
        )
        live_router = dmm.PooledDsv41MediatorRouter(
            slices=slices,
            repo_root=REPO_ROOT,
            pool_router_url=f"http://127.0.0.1:{b_port}",
            spine_hosts=(dmm.SpineMemcoreHost("quad5090-1", "127.0.0.1", memcore_port=b_port, shadow_mcp_port=b_port),),
        )
        for bad_arg in (
            {"query": "q", "probe_live": True, "token_file": "/etc/passwd"},
            {"query": "q", "probe_live": True, "memcore_url_override": f"http://127.0.0.1:{b_port}"},
            {"query": "q", "probe_live": True, "shadow_mcp_url_override": f"http://127.0.0.1:{b_port}"},
        ):
            with self.assertRaises(dmm.FleetPolicyError):
                live_router.retrieve_memcore_cas(bad_arg)
        smcp.set_mediator_router(live_router)
        mcp_srv = smcp.create_mcp_http_server("127.0.0.1", 0)
        m_port = mcp_srv.server_address[1]
        threading.Thread(target=mcp_srv.serve_forever, daemon=True).start()

        target_rel = "dsv41_mediator_mcp.py" if (REPO_ROOT / "dsv41_mediator_mcp.py").is_file() else "tools/agy-plugin-sparkpipe/bin/dsv41_mediator_mcp.py"
        reqs = [
            ("dev-a", "dsv41_mediator_git_ops", {
                "caller": "dev-a",
                "worktree": "/tmp/neon-wt-dev-a-mcp",
                "operation": "pr_ratchet_check",
                "touched_files": [target_rel],
                "diff_summary": ("+line\n" * 400),
                "dry_run": False,
            }),
            ("dev-b", "dsv41_mediator_build_distill", {
                "caller": "dev-b",
                "target": "host-tests",
                "log_text": ("PASS unit check\n" * 350) + "stage_runner.c:687: error: ERRSITE mesh timeout\n",
                "dry_run": False,
            }),
            ("dev-c", "dsv41_mediator_code_slice", {
                "caller": "dev-c",
                "path": target_rel,
                "start_line": 1,
                "end_line": 28,
            }),
            ("dev-d", "memcore_cas_retrieve", {
                "memcore_host": "quad5090-1",
                "lens": "dev-d",
                "query": "StageRunnerCreateCollective",
                "probe_live": True,
            }),
        ]

        def call_mcp(idx_item: tuple[int, tuple[str, str, dict]]) -> dict:
            idx, (_, tool_name, arguments) = idx_item
            conn = http.client.HTTPConnection("127.0.0.1", m_port, timeout=10.0)
            try:
                rpc = json.dumps({
                    "jsonrpc": "2.0",
                    "id": 100 + idx,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }).encode("utf-8")
                conn.request("POST", "/mcp", body=rpc, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertFalse(body["result"]["isError"])
                return json.loads(body["result"]["content"][0]["text"])
            finally:
                conn.close()

        try:
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(call_mcp, enumerate(reqs)))
            self.assertEqual(len(results), 4)
            for out in results:
                self.assertGreaterEqual(out["compression_ratio"], 1.0)
                self.assertGreaterEqual(out["elapsed_ms"], 0.0)
        finally:
            mcp_srv.shutdown()
            mcp_srv.server_close()
            backend.shutdown()
            backend.server_close()

    def test_24x_fanout_summary_only_external_workdir_and_omni_bridge(self) -> None:
        import tempfile
        import sparkpipe_omni_bridge as sob

        seen_headers: list[dict] = []
        seen_bodies: list[dict] = []
        lock = threading.Lock()

        class Mock24xAndOmniHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                raw = json.dumps({"object": "list", "data": [{"id": "deepseek-v4.1-flash", "resident": True, "active_replicas": 4}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                if any("TRIGGER_SSE_ERR" in str(m.get("content")) for m in (body.get("messages") or [])):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b': sparkpipe-prefill\n\ndata: {"error":{"code":"upstream_error","message":"All deepseek-v4.1-flash replicas unreachable"}}\n\ndata: [DONE]\n\n')
                    self.wfile.flush()
                    return
                if self.path == "/mcp":
                    if body.get("id") is None:
                        self.send_response(202)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    method = body.get("method")
                    if method == "tools/list":
                        res = {"tools": [{"name": "dsv41_offload_assistant"}]}
                    elif method == "tools/call":
                        p = body.get("params") or {}
                        args = p.get("arguments") or {}
                        res = {"content": [{"type": "text", "text": json.dumps({"tool": p.get("name"), "args": args})}], "isError": False}
                    else:
                        res = {"protocolVersion": "2024-11-05"}
                    raw = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": res}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "omni-sess-99")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                with lock:
                    seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                    seen_bodies.append(body)
                user_msg = [m["content"] for m in body.get("messages", []) if m["role"] == "user"][-1]
                if "Deduplicate and rank" in (body.get("messages", [{}])[0].get("content") or ""):
                    ans = "- **[c_003]**: HIGH overflow at contract_3.c:12"
                elif "contract_3.c" in user_msg:
                    ans = "HIGH bug at contract_3.c:12 — signed int64_t overflow (* 10000LL)"
                else:
                    ans = "CLEAN: 0 findings"
                raw = json.dumps({
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"message": {"content": ans}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 16},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class ThreadedHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 64

        srv = ThreadedHTTP(("127.0.0.1", 0), Mock24xAndOmniHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        old_state, old_cfg, old_keys, old_sess = smcp.STATE_DIR, smcp.CONFIG_PATH, smcp.KEYS_DIR, smcp.SESSIONS_DIR
        try:
            with tempfile.TemporaryDirectory() as td:
                tpath = Path(td)
                smcp.STATE_DIR = tpath / "sp_state"
                smcp.CONFIG_PATH = smcp.STATE_DIR / "endpoints.json"
                smcp.KEYS_DIR = smcp.STATE_DIR / "keys"
                smcp.SESSIONS_DIR = smcp.STATE_DIR / "sessions"
                smcp._OMNI_CLIENT = None

                ext_repo = tpath / "valis_ext"
                smcp.os.environ["SPARKPIPE_MCP_WORKSPACE_ROOT"] = str(ext_repo)
                (ext_repo / "df" / "programs").mkdir(parents=True)
                for idx in range(24):
                    (ext_repo / "df" / "programs" / f"contract_{idx}.c").write_text(
                        f"int handler_{idx}(long long x) {{ return (int)(x * 10000LL); }}\n",
                        encoding="utf-8",
                    )

                sl_res = self.router.mediate_code_slice({
                    "workdir": str(ext_repo),
                    "symbol_or_pattern": "10000LL",
                    "max_matches": 5,
                })
                self.assertEqual(len(sl_res["matches"]), 5)
                self.assertEqual(dmm.POOL_ROUTER_8933_URL, "http://100.123.97.61:8933")

                smcp.run_configure({
                    "name": "dsv41_mock",
                    "base_url": f"http://127.0.0.1:{port}",
                    "default_model": "deepseek-v4.1-flash",
                    "fleet": "all",
                    "set_default": True,
                })
                tasks = [
                    {
                        "label": f"c_{i:03d}",
                        "prompt": f"Audit contract_{i}.c for Shapes S1-S8; reply CLEAN if none.",
                        "files": [str(ext_repo / "df" / "programs" / f"contract_{i}.c")],
                    }
                    for i in range(24)
                ]
                out = smcp.run_fanout({
                    "tasks": tasks,
                    "endpoint": "dsv41_mock",
                    "model": "deepseek-v4.1-flash",
                    "tenant_id": "ext-cem",
                    "max_concurrency": 24,
                    "summary_only": True,
                    "skip_clean": True,
                    "reduce_with_dsv41": True,
                })
                self.assertIn("clean_filtered=23", out)
                self.assertIn("Reduced Findings", out)
                self.assertIn("c_003", out)
                sids = {b.get("session_id") for b in seen_bodies}
                self.assertEqual(len(sids), 25)
                self.assertTrue(all(b.get("sparkpipe") == {"fleet": "all"} for b in seen_bodies))
                self.assertTrue(all(h.get("x-sparkpipe-tenant-id") == "ext-cem" for h in seen_headers))

                # Auto-concurrency detects active_replicas=4 when max_concurrency is omitted
                smcp._MODELS_CACHE.clear()
                auto_out = smcp.run_fanout({
                    "tasks": tasks[:8],
                    "endpoint": "dsv41_mock",
                    "model": "deepseek-v4.1-flash",
                    "summary_only": True,
                    "skip_clean": True,
                })
                self.assertIn("concurrency=4", auto_out)

                # Router mid-stream SSE data: {"error": ...} is never swallowed as empty 200 OK
                err_out = smcp.run_ask({"endpoint": "dsv41_mock", "model": "deepseek-v4.1-flash", "prompt": "TRIGGER_SSE_ERR"})
                self.assertIn("SparkPipe error [502 upstream_error]", err_out)

                bridge = sob.OmniBridgeClient(urls=[f"http://127.0.0.1:{port}/mcp"], token="tok1", db_path=tpath / "mc.db")
                b_out = bridge.batch_store.batch_check_and_upsert({
                    "scope": "valis-test",
                    "repo_sha": "6c3688e909de5496f979e3ad04643f275994fb00",
                    "upsert_completed": [{"file_path": "df/programs/CSWAP.c", "sha256": "abc", "shapes": ["S1"]}],
                    "upsert_dead_ends": [{"signature": "fp_apimeter", "file_path": "df/programs/APIMETER.c", "reason": "row 0 is customer"}],
                    "check_files": [{"file_path": "df/programs/CSWAP.c", "sha256": "abc", "shapes": ["S1"]}],
                })
                self.assertEqual(b_out["upserted"]["files"], 1)
                self.assertEqual(b_out["upserted"]["dead_ends"], 1)
                self.assertEqual(b_out["coverage"]["checked_already_covered"], 1)
                self.assertIsNone(bridge.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))
                tl = bridge.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                tnames = {t["name"] for t in tl["result"]["tools"]}
                self.assertIn("memcore_batch_check_and_upsert", tnames)
                off = bridge.handle_request({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "dsv41_offload_assistant", "arguments": {"role": "code_anticheat", "payload_text": "hello"}},
                })
                parsed_off = json.loads(off["result"]["content"][0]["text"])
                self.assertEqual(parsed_off["args"]["raw_text"], "hello")
                self.assertEqual(parsed_off["args"]["payload_text"], "hello")
                self.assertEqual(bridge.session_id, "omni-sess-99")
        finally:
            smcp.os.environ.pop("SPARKPIPE_MCP_WORKSPACE_ROOT", None)
            smcp.STATE_DIR, smcp.CONFIG_PATH, smcp.KEYS_DIR, smcp.SESSIONS_DIR = old_state, old_cfg, old_keys, old_sess
            smcp._OMNI_CLIENT = None
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
