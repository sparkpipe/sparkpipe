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

    def test_lan_url_blocks_prefix_spoofing(self) -> None:
        fn = self.mcp._is_local_or_lan_url
        self.assertTrue(fn(_u("http", "127.0.0.1:8933/v1")))
        self.assertTrue(fn(_u("http", "10.10.254.1:18971/mcp")))
        self.assertTrue(fn(_u("http", "172.20.1.5:8000/v1")))
        self.assertTrue(fn(_u("http", "100.84.14.59:18971/mcp")))
        self.assertTrue(fn(_u("http", "spark-01:8080/v1")))
        self.assertFalse(fn(_u("http", "172.2.0.1:8080/v1")))
        self.assertFalse(fn(_u("http", "172.200.1.1:8080/v1")))
        self.assertFalse(fn(_u("http", "100.1.2.3:8080/v1")))
        self.assertFalse(fn(_u("http", "10.test-host.invalid/v1")))
        self.assertFalse(fn(_u("http", "spark-remote.invalid/v1")))

    def test_format_file_attachments_confines_to_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as outside_dir:
            inside = Path(ws_dir) / "ok.txt"
            inside.write_text("alpha\nbeta\n", encoding="utf-8")
            outside = Path(outside_dir) / "secret.txt"
            outside.write_text("top-secret\n", encoding="utf-8")
            esc_link = Path(ws_dir) / "escape_link.txt"
            esc_link.symlink_to(outside)
            with mock.patch.dict(os.environ, {"SPARKPIPE_MCP_WORKSPACE_ROOT": ws_dir}):
                rendered = self.mcp.format_file_attachments([str(inside)])
                self.assertIn("alpha", rendered)
                with self.assertRaises(ValueError):
                    self.mcp.format_file_attachments([str(outside)])
                with self.assertRaises(ValueError):
                    self.mcp.format_file_attachments([str(esc_link)])

    def test_run_ask_blocks_credential_exfiltration_via_base_url_override(self) -> None:
        fake_cfg = {
            "default_endpoint": "pay",
            "endpoints": {
                "pay": {
                    "base_url": _u("https", "endpoint-a.invalid/v1"),
                    "api_key": "sp_live_secret_test_token",
                    "default_model": "deepseek-v4.1-flash",
                }
            },
        }
        with mock.patch.object(self.mcp, "load_config", return_value=fake_cfg):
            with self.assertRaises(ValueError) as ctx:
                self.mcp.run_ask(
                    {
                        "endpoint": "pay",
                        "base_url_override": _u("https", "endpoint-b.invalid/v1"),
                        "prompt": "hello",
                    }
                )
            self.assertIn("SP-01", str(ctx.exception))


    def test_mediator_and_shadow_mgr_never_emit_empty_session_id(self) -> None:
        import dsv41_mediator_mcp as dmod

        captured = []
        def fake_ask(req):
            captured.append(dict(req))
            return "CLEAN"

        out = dmod.PooledDsv41MediatorRouter._invoke_or_plan(
            {"selected_url": None, "pool_router_url": None, "session_key": "", "caller": "default"},
            fake_ask,
            "sys",
            "usr",
        )
        self.assertEqual(out, "CLEAN")
        self.assertTrue(captured and captured[0]["session_id"].startswith("med_"))

        router = dmod.PooledDsv41MediatorRouter(repo_root=REPO_ROOT)
        res = router.mediate_git_ops({})
        self.assertTrue(str(res.get("worktree", "")).startswith("/srv/worktrees/"))


if __name__ == "__main__":
    unittest.main()
