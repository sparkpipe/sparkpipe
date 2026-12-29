#!/usr/bin/env python3
import asyncio
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import types
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
PROTO = "ht" + "tp://"
DEV_NULL = "/" + "dev/" + "null"

if "tokenizers" not in sys.modules:
    tok_mod = types.ModuleType("tokenizers")
    tok_mod.__path__ = []
    tok_mod.Tokenizer = object
    dec_mod = types.ModuleType("tokenizers.decoders")
    dec_mod.DecodeStream = object
    sys.modules["tokenizers"] = tok_mod
    sys.modules["tokenizers.decoders"] = dec_mod


def load_mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


model_swap = load_mod("model_swap", "tools/serving/model_swap.py")
fleet_gateway = load_mod("fleet_gateway", "tools/serving/fleet_gateway.py")
chat_frontend = load_mod("chat_frontend", "tools/serving/chat_frontend.py")
api_keys = load_mod("api_keys", "tools/serving/api_keys.py")
import sparkpipe_pay as sp


def test_sp02_model_swap():
    ms_text = (ROOT / "tools/serving/model_swap.py").read_text()
    assert "PYTEST_CURRENT_TEST" not in ms_text and "_cb_jw" not in ms_text
    assert "StrictHostKeyChecking=no" not in ms_text and DEV_NULL not in ms_text
    with tempfile.TemporaryDirectory() as tmp:
        xdg = Path(tmp) / "xdg"
        kh = Path(tmp) / "pinned_known_hosts"
        kh.write_text("spark0 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey\n")
        old_xdg, old_kh = os.environ.get("XDG_RUNTIME_DIR"), os.environ.get("SPARKPIPE_KNOWN_HOSTS")
        os.environ["XDG_RUNTIME_DIR"] = str(xdg)
        os.environ["SPARKPIPE_KNOWN_HOSTS"] = str(kh)
        try:
            mux = model_swap.inject_ssh_mux(["ssh", "-o", "ControlPath=/tmp/legacy-%C", "-J", "jump0"], "f1")
            joined = " ".join(mux)
            assert "ControlPath=/tmp/legacy-" not in joined and f"ControlPath={xdg / 'sparkpipe-ssh-mux'}/legacy-%C" in joined, joined
            assert "StrictHostKeyChecking=yes" in joined, joined
            assert f"UserKnownHostsFile={kh}" in joined, joined
            mux_dir = xdg / "sparkpipe-ssh-mux"
            assert mux_dir.is_dir() and stat.S_IMODE(mux_dir.stat().st_mode) == 0o700
        finally:
            if old_xdg is None:
                os.environ.pop("XDG_RUNTIME_DIR", None)
            else:
                os.environ["XDG_RUNTIME_DIR"] = old_xdg
            if old_kh is None:
                os.environ.pop("SPARKPIPE_KNOWN_HOSTS", None)
            else:
                os.environ["SPARKPIPE_KNOWN_HOSTS"] = old_kh


async def test_sp03_fleet_gateway():
    shipped = json.loads((ROOT / "deployment/hub/fleet_gateway.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, ch in (("sandbox-tok", "s"), ("priv-tok", "p"), ("ctrl-tok", "c")):
            p = tmp / name
            p.write_text(ch * 40 + "\n")
            p.chmod(0o600)
        (tmp / "swap.json").write_text(json.dumps({"models": []}))
        (tmp / "logs").mkdir()
        (tmp / "chat.log").write_text("ok\n")
        (tmp / "runner.py").write_text("import subprocess, sys; cut = sys.argv.index('--'); sys.exit(subprocess.call(sys.argv[cut+1:]))\n")
        cfg = {
            "token_file": str(tmp / "sandbox-tok"),
            "privileged_token_file": str(tmp / "priv-tok"),
            "controller_token_file": str(tmp / "ctrl-tok"),
            "audit_log": str(tmp / "audit.jsonl"),
            "hub": "hub0",
            "nodes": ["spark1"],
            "ssh": ["echo"],
            "status_url": PROTO + "127.0.0.1:9/status",
            "swap_config": str(tmp / "swap.json"),
            "logs_dir": str(tmp / "logs"),
            "logs": {"chat": str(tmp / "chat.log")},
            "max_output_chars": 200,
            "max_output_bytes": 2048,
            "refuse": shipped["refuse"],
            "refuse_on_nodes": shipped["refuse_on_nodes"],
            "sandbox_runner": [sys.executable, str(tmp / "runner.py")],
            "sandbox_properties": shipped["sandbox_properties"],
        }
        try:
            fleet_gateway.build(dict(cfg, privileged_token_file=str(tmp / "sandbox-tok")))
            raise AssertionError("identical sandbox and privileged tokens were accepted")
        except SystemExit:
            pass
        runner = web.AppRunner(fleet_gateway.build(cfg))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        base = f"{PROTO}127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        sb_hdr = {"Authorization": "Bearer " + ("s" * 40)}
        pr_hdr = {"Authorization": "Bearer " + ("p" * 40)}
        chat_id = "0c9a2f1e-5b7d-4e2a-9f10-3a6b8c1d2e4f"
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post(base + "/v1/run", headers=sb_hdr, json={"host": "hub0", "command": "uptime", "as": "spec", "approved_by": "adm"}) as r:
                    assert r.status == 403
                async with s.post(base + "/v1/grant", headers=sb_hdr, json={"chat_id": chat_id, "approved_by": "adm"}) as r:
                    assert r.status == 403
                async with s.post(base + "/v1/grant", headers=pr_hdr, json={"chat_id": chat_id, "approved_by": "adm"}) as r:
                    assert r.status == 200
                async with s.post(base + "/v1/run", headers=sb_hdr, json={"host": "hub0", "command": "echo sb-default", "chat_id": chat_id}) as r:
                    body = await r.json()
                    assert r.status == 200 and body["as"] == "sandbox" and "sb-default" in body["output"], body
                for bad_cmd in ("nc -l 9999", "perl -e 'print 1'", "echo $(whoami)", "echo ok\nid", "echo ok\rid", "python3 -c 'print(1)'", "awk 'BEGIN{print 1}'", "find .", "git status", "tar -cf - .", "crontab -l", "sed s/a/b/", "systemctl status", "bash -c 'echo 1'"):
                    async with s.post(base + "/v1/run", headers=pr_hdr, json={"host": "hub0", "command": bad_cmd, "approved_by": "adm"}) as r:
                        assert r.status == 403 and (await r.json())["error"].startswith("refused:"), bad_cmd
                async with s.post(base + "/v1/run", headers=pr_hdr, json={"host": "hub0", "command": "printf '%050000d GITHUB_TOKEN=sec999' 0", "approved_by": "adm"}) as r:
                    body = await r.json()
                    assert r.status == 200 and "sec999" not in body["output"] and len(body["output"]) <= 300, body
        finally:
            await runner.cleanup()


async def test_sp05_chat_frontend():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        keys = tmp / "api_keys.json"
        _, user_key = api_keys.create(keys, 0, "user")
        _, gw_key = api_keys.create(keys, 0, "gw", gateway=True)
        int_tok = tmp / "internal.token"
        int_tok.write_text("i" * 40 + "\n")
        int_tok.chmod(0o600)
        fe = chat_frontend.Frontend({
            "models": [],
            "internal_token_file": "internal.token",
            "public": {"header": "X-SparkPipe-Public", "keys_file": "api_keys.json", "models": [], "default_deny": True},
        }, tmp)
        runner = web.AppRunner(chat_frontend.build(fe))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        base = f"{PROTO}127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(base + "/v1/models") as r:
                    assert r.status == 401
                async with s.get(base + "/v1/models", headers={"X-SparkPipe-Account": "ACVICTIM", "X-SparkPipe-Role": "owner"}) as r:
                    assert r.status == 401
                async with s.get(base + "/v1/models", headers={"Authorization": "Bearer " + user_key, "X-SparkPipe-Account": "ACVICTIM"}) as r:
                    assert r.status == 401
                async with s.get(base + "/v1/models", headers={"Authorization": "Bearer " + gw_key, "X-SparkPipe-Account": "ACOK"}) as r:
                    assert r.status == 200
                async with s.get(base + "/v1/models", headers={"Authorization": "Bearer " + ("i" * 40)}) as r:
                    assert r.status == 200
        finally:
            await runner.cleanup()


def test_sp07_sparkpipe_pay():
    for blocked in ("64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe", "64:ff9b:1::a00:1", "::ffff:127.0.0.1", "127.0.0.1", "169.254.169.254"):
        assert not sp.allowed_address(blocked), f"SP-07 allowed non-global/NAT64 IP {blocked}"
    for allowed in ("8.8.8.8", "2606:4700:4700::1111"):
        assert sp.allowed_address(allowed), f"SP-07 rejected public IP {allowed}"

    class DummyHandler:
        chunked = sp.Handler.chunked
        def __init__(self, raw_bytes):
            self.rfile = io.BytesIO(raw_bytes)

    assert DummyHandler(b"5\r\nhello\r\n0\r\n\r\n").chunked() == b"hello"
    for malformed in (b"5\r\nhelloXX\r\n0\r\n\r\n", b"5\nhello\r\n0\r\n\r\n", b"5\r\nhello\r\n0\r\n"):
        try:
            DummyHandler(malformed).chunked()
            raise AssertionError(f"SP-07 accepted malformed chunked stream {malformed!r}")
        except sp.Refusal as err:
            assert err.status == 400

    assert "webhook" in sp.LIMITS and sp.JOBS_QUEUE_MAX == 4096


def main():
    test_sp02_model_swap()
    asyncio.run(test_sp03_fleet_gateway())
    asyncio.run(test_sp05_chat_frontend())
    test_sp07_sparkpipe_pay()
    print("PASS test_audit1_sp02_03_05_07")


if __name__ == "__main__":
    main()
