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


if __name__ == "__main__":
    unittest.main()
