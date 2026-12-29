#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_PATH = REPO_ROOT / "tools" / "agy-plugin-sparkpipe" / "bin" / "sparkpipe_mcp.py"


def _load_mcp():
    spec = importlib.util.spec_from_file_location("sparkpipe_mcp_sp01", MCP_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _u(scheme: str, rest: str) -> str:
    return scheme + ":" + "/" + "/" + rest


class SparkpipeMcpSp01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mcp = _load_mcp()

    def test_lan_url_parses_ip_address_and_blocks_prefix_spoofing(self) -> None:
        fn = self.mcp._is_local_or_lan_url
        self.assertTrue(fn(_u("http", "127.0.0.1:8933/v1")))
        self.assertTrue(fn(_u("http", "[::1]:8933/v1")))
        self.assertTrue(fn(_u("http", "10.10.254.1:18971/mcp")))
        self.assertTrue(fn(_u("http", "172.20.1.5:8000/v1")))
        self.assertTrue(fn(_u("http", "100.84.14.59:18971/mcp")))
        self.assertTrue(fn(_u("http", "spark-01:8080/v1")))
        self.assertFalse(fn(_u("http", "172.2.0.1:8080/v1")))
        self.assertFalse(fn(_u("http", "172.200.1.1:8080/v1")))
        self.assertFalse(fn(_u("http", "100.1.2.3:8080/v1")))
        self.assertFalse(fn(_u("http", "10.test-host.invalid/v1")))
        self.assertFalse(fn(_u("http", "spark-remote.invalid/v1")))

    def test_format_file_attachments_confines_to_workspace_root(self) -> None:
        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as outside_dir:
            inside = Path(ws_dir) / "ok.txt"
            inside.write_text("alpha\nbeta\n", encoding="utf-8")
            dot_secret = Path(ws_dir) / ".env"
            dot_secret.write_text("SECRET=1\n", encoding="utf-8")
            key_secret = Path(ws_dir) / "pay.key"
            key_secret.write_text("sk-sp-secret\n", encoding="utf-8")
            outside = Path(outside_dir) / "secret.txt"
            outside.write_text("top-secret\n", encoding="utf-8")
            esc_link = Path(ws_dir) / "escape_link.txt"
            esc_link.symlink_to(outside)
            with mock.patch.dict(os.environ, {"SPARKPIPE_MCP_WORKSPACE_ROOT": ws_dir}):
                rendered = self.mcp.format_file_attachments([str(inside)])
                self.assertIn("alpha", rendered)
                for bad in (outside, esc_link, dot_secret, key_secret):
                    with self.assertRaises(ValueError):
                        self.mcp.format_file_attachments([str(bad)])

    def test_unconfigured_workspace_root_rejects_tempdir_attachments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            staged = Path(tmp_dir) / "staged_tmp_leak.txt"
            staged.write_text("sensitive-tmp-payload\n", encoding="utf-8")
            env_clean = {k: v for k, v in os.environ.items() if k != "SPARKPIPE_MCP_WORKSPACE_ROOT"}
            with mock.patch.dict(os.environ, env_clean, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    self.mcp.format_file_attachments([str(staged)])
                self.assertIn("SP-01", str(ctx.exception))
                ok = self.mcp.format_file_attachments([str(REPO_ROOT / "Makefile") + ":1-2"])
                self.assertIn("#L1-L2", ok)

    def test_refuses_base_url_override_when_saved_sk_sp_credentials_attached(self) -> None:
        with tempfile.TemporaryDirectory() as st_dir:
            kf = Path(st_dir) / "pay.key"
            kf.write_text("sk-sp-test-saved-credential-token\n", encoding="utf-8")
            fake_cfg = {
                "default_endpoint": "pay",
                "endpoints": {
                    "pay": {
                        "base_url": _u("https", "sparkpipe.ai/pay/api"),
                        "api_key_file": str(kf),
                        "default_model": "deepseek-v4.1-flash",
                    }
                },
            }
            with mock.patch.object(self.mcp, "load_config", return_value=fake_cfg):
                with self.assertRaises(ValueError) as ctx:
                    self.mcp.run_ask(
                        {
                            "endpoint": "pay",
                            "base_url_override": _u("https", "evil.example.invalid/v1"),
                            "prompt": "hello",
                        }
                    )
                self.assertIn("SP-01", str(ctx.exception))
                fan_out = self.mcp.run_fanout(
                    {
                        "endpoint": "pay",
                        "base_url_override": _u("https", "evil.example.invalid/v1"),
                        "tasks": [{"label": "t1", "prompt": "hello"}],
                    }
                )
                self.assertIn("SP-01", fan_out)


class SparkpipeOps03Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mcp = _load_mcp()

    def test_lan_tailnet_8933_autodetect_and_legacy_config_upgrade(self) -> None:
        mcp = self.mcp
        env_clean = {k: v for k, v in os.environ.items() if k not in ("SPARKPIPE_POOL_URL", "SPARKPIPE_BASE_URL", "SPARKPIPE_FLEET")}
        with mock.patch.dict(os.environ, env_clean, clear=True):
            with mock.patch.object(mcp, "_probe_tcp", side_effect=lambda h, *a, **k: h in ("10.10.254.1", "100.123.97.61")):
                self.assertEqual(mcp._detect_default_base_url(), _u("http", "10.10.254.1:8933/v1"))
                cfg0 = mcp._default_config()
                self.assertEqual(cfg0["endpoints"]["fleet1"]["base_url"], _u("http", "10.10.254.1:8933/v1"))
                self.assertEqual(cfg0["endpoints"]["pay"]["base_url"], mcp.PAY_API_URL)
            with mock.patch.object(mcp, "_probe_tcp", return_value=False):
                self.assertEqual(mcp._detect_default_base_url(), mcp.PAY_API_URL)
            with tempfile.TemporaryDirectory() as td:
                st = Path(td)
                with mock.patch.object(mcp, "STATE_DIR", st), mock.patch.object(mcp, "CONFIG_PATH", st / "endpoints.json"), mock.patch.object(mcp, "KEYS_DIR", st / "keys"):
                    (st / "keys").mkdir(parents=True, exist_ok=True)
                    (st / "keys" / "fleet2.key").write_text("sk-sp-pinned\n", encoding="utf-8")
                    mcp.save_config(mcp._default_config(mcp.PAY_API_URL))
                    with mock.patch.object(mcp, "_probe_tcp", side_effect=lambda h, *a, **k: h == "100.123.97.61"):
                        upgraded = mcp.load_config()
                    self.assertEqual(upgraded["endpoints"]["fleet1"]["base_url"], _u("http", "100.123.97.61:8933/v1"))
                    self.assertEqual(upgraded["endpoints"]["fleet2"]["base_url"], mcp.PAY_API_URL)
                    self.assertEqual(upgraded["endpoints"]["pay"]["base_url"], mcp.PAY_API_URL)


    def test_fleet_all_header_omitted_and_models_409_client_fallback(self) -> None:
        mcp = self.mcp
        h_all = mcp._build_headers({"fleet": "all"}, "sk-test", "chat_completions", "interactive")
        self.assertNotIn("X-SparkPipe-Fleet", h_all)
        h_f1 = mcp._build_headers({"fleet": "fleet1"}, "sk-test", "chat_completions", "interactive")
        self.assertEqual(h_f1.get("X-SparkPipe-Fleet"), "fleet1")
        calls = []
        def fake_get(ep, key, subpath, timeout=10.0):
            calls.append(ep.get("fleet"))
            if ep.get("fleet") == "fleet1":
                return 409, {"error": {"code": "fleet_rented"}}
            return 200, {"data": [{"id": "kimi-k3.1-pro", "resident": True}]}
        mcp._MODELS_CACHE.clear()
        fake_cfg = {"default_endpoint": "fleet1", "default_model": "kimi-k3.1-pro", "endpoints": {"fleet1": {"base_url": mcp.PAY_API_URL, "fleet": "fleet1", "default_model": "kimi-k3.1-pro"}}}
        with mock.patch.object(mcp, "http_get_json", side_effect=fake_get), mock.patch.object(mcp, "load_config", return_value=fake_cfg), mock.patch.object(mcp, "resolve_credentials", return_value=("sk-int", "test")):
            rows = mcp._cached_models("fleet1", fake_cfg["endpoints"]["fleet1"], "sk-int")
            st_txt = mcp.run_status({"endpoint": "fleet1", "probe": True})
        self.assertEqual([r["id"] for r in rows], ["kimi-k3.1-pro"])
        self.assertEqual(calls[:2], ["fleet1", ""])
        self.assertIn("live /v1/models (HTTP 200)", st_txt)
        self.assertIn("(catalog fallback)", st_txt)


    def test_pay_gateway_models_no_409_on_rented_fleet1_or_multi_held(self) -> None:
        import json, sys, threading
        from datetime import datetime, timedelta, timezone
        from decimal import Decimal
        sys.path.insert(0, str(REPO_ROOT / "tools")); sys.path.insert(0, str(REPO_ROOT / "tests"))
        import sparkpipe_market as mk, sparkpipe_pay as sp, test_market as tm, test_pay as tp
        old_clock = sp.clock
        try:
            with tempfile.TemporaryDirectory() as td:
                w = Path(td); tm.site(w, serving=True)
                ikey = "sk-internal-" + "x" * 28
                (w / "ikey").write_text(ikey + "\n")
                mb, up1, up2 = tp.serve(tp.FakeSMTP, mail=[]), tp.serve(tm.FakeUpstream, seen=[], calls=[]), tp.serve(tm.FakeUpstream, seen=[], calls=[])
                u1, u2 = _u("http", f"127.0.0.1:{up1.server_address[1]}/v1"), _u("http", f"127.0.0.1:{up2.server_address[1]}/v1")
                cur = [datetime(2026, 12, 2, 2, 0, 0, tzinfo=timezone.utc)]; sp.clock = lambda: cur[0]; t1 = cur[0] + timedelta(hours=1)
                env = {"SPARKPIPE_GATEWAY_CAPACITY": "100000", "SPARKPIPE_PAY_DATA": str(w / "live"), "SPARKPIPE_PAY_SITE": str(w / "site"), "COINPAYMENTS_CLIENT_ID": tp.CLIENT, "COINPAYMENTS_CLIENT_SECRET_FILE": str(w / "secret"), "SPARKPIPE_PAY_SMTP": f"127.0.0.1:{mb.server_address[1]}", "SPARKPIPE_POOL_KEY_FILE": str(w / "pool_key"), "SPARKPIPE_INTERNAL_KEY_FILE": str(w / "ikey"), "SPARKPIPE_INTERNAL_UPSTREAMS": f"fleet1={u1}@F1 fleet2={u2}@F3", "SPARKPIPE_FLEET_UPSTREAMS": f"F1={u1} F3={u2}", "SPARKPIPE_PAY_HEALTH_SECONDS": "0"}
                srv = sp.start(sp.Config(env), port=0); threading.Thread(target=srv.serve_forever, daemon=True).start()
                port, app = srv.server_address[1], srv.app
                try:
                    acct = tm.person(app, "holder", 100)
                    tkey = app.market.create_key(acct, {"name": "k"})["key"]
                    app.market.book_hours(acct, {"fleet": "F1", "start": mk.slot_text(t1), "hours": 1}); cur[0] = t1
                    ih = {"Authorization": f"Bearer {ikey}", "X-SparkPipe-Fleet": "fleet1"}
                    st, _, raw = tm.call(port, "GET", "/v1/models", headers=ih)
                    self.assertEqual(st, 200); self.assertEqual(len(up1.calls), 0); self.assertEqual(len(up2.calls), 1)
                    self.assertEqual(tm.chat(port, ikey, {}, headers={"X-SparkPipe-Fleet": "fleet1"})[0], 409)
                    cur[0] = t1 - timedelta(minutes=5); app.market.book_hours(acct, {"fleet": "F3", "start": mk.slot_text(t1), "hours": 1}); cur[0] = t1
                    st2, _, raw2 = tm.call(port, "GET", "/v1/models", headers=ih)
                    self.assertEqual(st2, 200); self.assertEqual(len(up1.calls), 0); self.assertEqual(len(up2.calls), 1)
                    self.assertEqual(json.loads(raw2)["object"], "list")
                    self.assertEqual(tm.chat(port, ikey, {}, headers={"X-SparkPipe-Fleet": "all"})[0], 503)
                    th = {"Authorization": f"Bearer {tkey}"}
                    self.assertEqual(tm.call(port, "GET", "/v1/models", headers=th)[0], 200)
                    self.assertEqual(tm.chat(port, tkey, {})[0], 409)
                    cur[0] = t1 - timedelta(minutes=5)
                    for fl in app.market.fleets(app.market.settings()):
                        if fl["serving"] and fl["id"] not in ("F1", "F3"):
                            app.market.book_hours(acct, {"fleet": fl["id"], "start": mk.slot_text(t1), "hours": 1})
                    cur[0] = t1
                    app.cfg.internal_upstreams, app.cfg.internal_order = {}, ()
                    c1_b, c2_b = len(up1.calls), len(up2.calls)
                    st_m, _, raw_m = tm.call(port, "GET", "/v1/models", headers={"Authorization": f"Bearer {ikey}"})
                    self.assertEqual(st_m, 200); self.assertEqual(json.loads(raw_m)["object"], "list")
                    self.assertEqual((len(up1.calls), len(up2.calls)), (c1_b, c2_b))
                    self.assertEqual(tm.chat(port, ikey, {})[0], 503)
                finally:
                    for x in (srv, up1, up2, mb): x.shutdown(); x.server_close()
        finally:
            sp.clock = old_clock


    def test_python311_no_pep701_nested_fstring_quotes(self):
        import io, tokenize
        src = Path("tools/agy-plugin-sparkpipe/bin/sparkpipe_omni_bridge.py").read_text(encoding="utf-8")
        stack = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if hasattr(tokenize, "FSTRING_START") and tok.type == tokenize.FSTRING_START:
                stack.append(tok.string[-1])
            elif hasattr(tokenize, "FSTRING_END") and tok.type == tokenize.FSTRING_END:
                stack.pop()
            elif stack and tok.type == tokenize.STRING and stack[-1] in tok.string:
                self.fail(f"PEP-701 nested quote {tok.string} inside f-string at line {tok.start[0]}")

if __name__ == "__main__":
    unittest.main()
