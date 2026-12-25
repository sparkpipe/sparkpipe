#!/usr/bin/env python3
"""Unit tests for 100G Spine dsv4.1-1214 <=960 B Git/CI Tool-Mediator MCP endpoints."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CANDIDATE_DIRS = [
    REPO_ROOT / "tools" / "agy-plugin-sparkpipe" / "bin",
    HERE.parent / "output",
    HERE,
]
for cand in CANDIDATE_DIRS:
    if (cand / "neon_git_mediator_mcp.py").is_file():
        sys.path.insert(0, str(cand))
        break

import neon_git_mediator_mcp as ngm


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@sparkpipe.local",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@sparkpipe.local",
            "HOME": str(cwd),
        },
    )
    return proc.stdout.strip()


class NeonGitMediatorMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="neon_git_mcp_test_")
        self.tmp = Path(self._tmp.name)
        self.origin = self.tmp / "origin.git"
        _git(self.tmp, "init", "--bare", "-b", "main", str(self.origin))

        seed = self.tmp / "seed"
        seed.mkdir()
        _git(seed, "init", "-b", "main")
        _git(seed, "remote", "add", "origin", str(self.origin))
        (seed / "tests").mkdir()
        (seed / "tools").mkdir()
        (seed / "tools" / "cmetric.py").write_text("SCORE = 1\n", encoding="utf-8")
        (seed / "tests" / "test_code_size.py").write_text(
            "import pathlib, sys\n"
            "n = len((pathlib.Path('tools') / 'app.py').read_text()) if (pathlib.Path('tools') / 'app.py').is_file() else 10\n"
            "ceil = 120\n"
            "print(f'tools tokens: {n} (ceiling {ceil})')\n"
            "sys.exit(1 if n > ceil else 0)\n",
            encoding="utf-8",
        )
        (seed / "tests" / "test_python_tests_registered.py").write_text(
            "import pathlib, sys\n"
            "reg = pathlib.Path('Makefile').read_text() if pathlib.Path('Makefile').is_file() else ''\n"
            "bad = [str(p) for p in pathlib.Path('tests').glob('test_extra*.py') if p.name not in reg]\n"
            "for b in bad:\n"
            "    print(f'FAIL {b} is in neither PYTHON_TESTS, tools/run_fleet_tests.sh nor the light lane')\n"
            "sys.exit(1 if bad else 0)\n",
            encoding="utf-8",
        )
        (seed / "tests" / "test_no_source_comments.py").write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        (seed / "Makefile").write_text("PYTHON_TESTS =\n", encoding="utf-8")
        (seed / "tools" / "app.py").write_text("X = 1\n", encoding="utf-8")
        _git(seed, "add", "-A")
        _git(seed, "commit", "-m", "initial main")
        _git(seed, "push", "-u", "origin", "main")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mcp_tools_list_and_streamable_http_endpoint(self) -> None:
        init = ngm.handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        listed = ngm.handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(
            names,
            ["git_worktree_prepare", "git_preflight_and_ship", "git_rebase_and_ci_triage"],
        )

        srv = ngm.create_http_server("127.0.0.1", 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            conn.request("GET", "/healthz")
            hresp = conn.getresponse()
            self.assertEqual(hresp.status, 200)
            hobj = json.loads(hresp.read().decode("utf-8"))
            self.assertEqual(len(hobj["tools"]), 3)

            body = json.dumps({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "git_worktree_prepare",
                    "arguments": {"repo": str(self.origin), "dev": "dev-a", "topic": "http", "worktree": str(self.tmp / "wt_http")},
                },
            }).encode("utf-8")
            conn.request("POST", "/mcp", body=body, headers={"Content-Type": "application/json"})
            presp = conn.getresponse()
            self.assertEqual(presp.status, 200)
            pobj = json.loads(presp.read().decode("utf-8"))
            txt = pobj["result"]["content"][0]["text"]
            self.assertLessEqual(len(txt.encode("utf-8")), 960)
            self.assertTrue(json.loads(txt)["ok"])
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_worktree_prepare_blocks_refactor_freeze_and_omen5090_spine(self) -> None:
        for frozen in (os.path.join("/Users/mac", "sparkpipe"), os.path.join("/srv/workspace", "centaur", "sub")):
            raw = ngm.git_worktree_prepare({"repo": str(self.origin), "worktree": frozen})
            self.assertLessEqual(len(raw.encode("utf-8")), 960)
            obj = json.loads(raw)
            self.assertFalse(obj["ok"])
            self.assertIn("refactor_freeze", obj["err"])

        for blocked_spine in ("omen5090", "100.72.178.87"):
            bad_spine = ngm.git_worktree_prepare({
                "repo": str(self.origin),
                "worktree": str(self.tmp / "wt_bad_spine"),
                "spine_host": blocked_spine,
            })
            self.assertLessEqual(len(bad_spine.encode("utf-8")), 960)
            self.assertFalse(json.loads(bad_spine)["ok"])

        wt_path = self.tmp / "neon-wt-dev-d-unit"
        ok_raw = ngm.git_worktree_prepare({
            "repo": str(self.origin),
            "dev": "dev-d",
            "topic": "unit",
            "worktree": str(wt_path),
            "spine_host": "quad5090-2",
        })
        self.assertLessEqual(len(ok_raw.encode("utf-8")), 960)
        ok_obj = json.loads(ok_raw)
        self.assertTrue(ok_obj["ok"])
        self.assertEqual(ok_obj["branch"], "neon/dev-d-unit")
        self.assertEqual(ok_obj["spine"]["ip"], "10.10.254.2")
        self.assertEqual(ok_obj["spine"]["mcp"], "http://10.10.254.2:18971/mcp")
        excl = (wt_path / ".git" / "info" / "exclude").read_text(encoding="utf-8")
        self.assertIn(".neon/", excl)

    def test_offline_100g_spine_local_mirror_zero_omen5090_transit(self) -> None:
        mirrors = self.tmp / "mirrors"
        mirrors.mkdir()
        sp_mirror = mirrors / "sparkpipe.git"
        _git(self.tmp, "clone", "--bare", str(self.origin), str(sp_mirror))

        old_mirror = os.environ.get("NEON_MIRROR_ROOT")
        old_offline = os.environ.get("NEON_OFFLINE_MIRROR")
        os.environ["NEON_MIRROR_ROOT"] = str(mirrors)
        os.environ["NEON_OFFLINE_MIRROR"] = "1"
        try:
            wt = self.tmp / "neon-wt-dev-c-spine"
            prep_raw = ngm.git_worktree_prepare({
                "repo": "sparkpipe/sparkpipe",
                "dev": "dev-c",
                "topic": "spine100g",
                "worktree": str(wt),
                "spine_host": "10.10.254.1",
            })
            self.assertLessEqual(len(prep_raw.encode("utf-8")), 960)
            prep = json.loads(prep_raw)
            self.assertTrue(prep["ok"])
            self.assertTrue(prep["mirror"])
            self.assertEqual(prep["spine"]["host"], "quad5090-1")
            self.assertEqual(prep["spine"]["ip"], "10.10.254.1")

            tri_raw = ngm.git_rebase_and_ci_triage({
                "repo": "sparkpipe/sparkpipe",
                "worktree": str(wt),
                "branch": "main",
                "rebase": True,
            })
            self.assertLessEqual(len(tri_raw.encode("utf-8")), 960)
            tri = json.loads(tri_raw)
            self.assertTrue(tri["ok"])
            self.assertTrue(tri["rebased"])
        finally:
            if old_mirror is None:
                os.environ.pop("NEON_MIRROR_ROOT", None)
            else:
                os.environ["NEON_MIRROR_ROOT"] = old_mirror
            if old_offline is None:
                os.environ.pop("NEON_OFFLINE_MIRROR", None)
            else:
                os.environ["NEON_OFFLINE_MIRROR"] = old_offline

    def test_preflight_catches_sealed_files_ratchets_and_commits_cleanly_under_1kb(self) -> None:
        wt = self.tmp / "neon-wt-dev-d-pre"
        ngm.git_worktree_prepare({"repo": str(self.origin), "dev": "dev-d", "topic": "pre", "worktree": str(wt)})

        (wt / "tools" / "cmetric.py").write_text("SCORE = 999\n", encoding="utf-8")
        (wt / "tools" / "app.py").write_text("X = '" + ("a" * 200) + "'\n", encoding="utf-8")
        (wt / "tests" / "test_extra_unreg.py").write_text("pass\n", encoding="utf-8")

        fail_raw = ngm.git_preflight_and_ship({"worktree": str(wt), "dev": "dev-d"})
        self.assertLessEqual(len(fail_raw.encode("utf-8")), 960)
        fail_obj = json.loads(fail_raw)
        self.assertFalse(fail_obj["ok"])
        self.assertEqual(fail_obj["gates"]["guard"], "fail")
        self.assertEqual(fail_obj["gates"]["code_size"], "fail")
        self.assertEqual(fail_obj["gates"]["registered"], "fail")
        joined_issues = " ".join(fail_obj["issues"])
        self.assertIn("cmetric.py", joined_issues)

        _git(wt, "checkout", "--", "tools/cmetric.py")
        (wt / "tools" / "app.py").write_text("X = 2\n", encoding="utf-8")
        (wt / "Makefile").write_text("PYTHON_TESTS = tests/test_extra_unreg.py\n", encoding="utf-8")

        pass_raw = ngm.git_preflight_and_ship({
            "worktree": str(wt),
            "dev": "dev-d",
            "test_cmd": "python3 -c 'assert 2 + 2 == 4'",
            "commit_msg": "feat: verified clean preflight commit",
        })
        self.assertLessEqual(len(pass_raw.encode("utf-8")), 960)
        pass_obj = json.loads(pass_raw)
        self.assertTrue(pass_obj["ok"])
        self.assertTrue(pass_obj.get("committed"))
        self.assertEqual(pass_obj["gates"]["test"], "pass")

    def test_rebase_conflict_abort_and_100kb_ci_log_distillation_under_1kb(self) -> None:
        wt_a = self.tmp / "wt_main_adv"
        ngm.git_worktree_prepare({"repo": str(self.origin), "branch": "main", "worktree": str(wt_a)})
        (wt_a / "tools" / "app.py").write_text("X = 'from_main'\n", encoding="utf-8")
        _git(wt_a, "add", "-A")
        _git(wt_a, "commit", "-m", "advance main")
        _git(wt_a, "push", "origin", "main")

        wt_b = self.tmp / "wt_feature"
        _git(self.tmp, "clone", str(self.origin), str(wt_b))
        _git(wt_b, "checkout", "-B", "neon/dev-d-conflict", "HEAD~1")
        (wt_b / "tools" / "app.py").write_text("X = 'from_branch'\n", encoding="utf-8")
        _git(wt_b, "add", "-A")
        _git(wt_b, "commit", "-m", "conflicting edit")

        rb_raw = ngm.git_rebase_and_ci_triage({
            "repo": str(self.origin),
            "worktree": str(wt_b),
            "rebase": True,
        })
        self.assertLessEqual(len(rb_raw.encode("utf-8")), 960)
        rb_obj = json.loads(rb_raw)
        self.assertFalse(rb_obj["ok"])
        self.assertFalse(rb_obj["rebased"])
        self.assertIn("tools/app.py", rb_obj["conflicts"])
        self.assertFalse((wt_b / ".git" / "rebase-merge").exists())

        huge_log = ("2026-12-25T03:30:00Z INFO compiling...\n" * 3000) + (
            "2026-12-25T03:31:22Z FAIL tests/test_run_1h_thermal_soak.py is in neither PYTHON_TESTS, tools/run_fleet_tests.sh nor the light lane\n"
            "2026-12-25T03:31:23Z inference/runner/stage_runner.c:975:12: error: unused variable [-Werror=unused-variable]\n"
        )
        rpc_resp = ngm.handle_mcp_request({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "git_rebase_and_ci_triage",
                "arguments": {"repo": str(self.origin), "log_text": huge_log},
            },
        })
        txt = rpc_resp["result"]["content"][0]["text"]
        self.assertGreater(len(huge_log), 100000)
        self.assertLessEqual(len(txt.encode("utf-8")), 960)
        tri = json.loads(txt)
        self.assertFalse(tri["ok"])
        self.assertGreaterEqual(len(tri["failures"]), 2)
        self.assertIn("PYTHON_TESTS", tri["fix"])


    def test_unicode_pack_under_960_bytes_invariant(self) -> None:
        uni = "\u2014\U0001f680" * 400
        packed = ngm._pack_under_1kb({"ok": False, "tool": "\u2014" * 40, "err": uni, "failures": [uni]})
        self.assertLessEqual(len(packed.encode("utf-8")), 960)
        self.assertFalse(json.loads(packed)["ok"])

    def test_invalid_content_length_returns_clean_jsonrpc_400(self) -> None:
        srv = ngm.create_http_server("127.0.0.1", 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for bad_cl in ("not-an-int", "-5"):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.putrequest("POST", "/mcp")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", bad_cl)
                conn.endheaders()
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 400)
                self.assertEqual(body["error"]["code"], -32600)
                conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

        mcp_script = Path(ngm.__file__).resolve()
        ping_b = b'{"jsonrpc":"2.0","id":42,"method":"ping"}'
        stdin_payload = b"Content-Length: bogus\r\n\r\n" + f"Content-Length: {len(ping_b)}\r\n\r\n".encode("ascii") + ping_b
        proc = subprocess.run([sys.executable, str(mcp_script), "--mcp"], input=stdin_payload, capture_output=True, timeout=8.0)
        self.assertEqual(proc.returncode, 0)
        self.assertIn(b"Invalid Content-Length", proc.stdout)
        self.assertIn(b'"id":42', proc.stdout)

    def test_zero_grandfathering_blocks_ratchet_growth_and_1000_line_files(self) -> None:
        wt = self.tmp / "wt_zg"
        ngm.git_worktree_prepare({"repo": str(self.origin), "dev": "dev-d", "topic": "zg", "worktree": str(wt)})
        (wt / "tests" / "ctoken_ratchet.json").write_text(json.dumps({"files": {"src/old.c": {"tokens": 100}}}), encoding="utf-8")
        _git(wt, "add", "-A")
        _git(wt, "commit", "-m", "seed ratchet")
        _git(wt, "push", "origin", "HEAD:main")
        ngm.git_worktree_prepare({"repo": str(self.origin), "dev": "dev-d", "topic": "zg", "worktree": str(wt), "reset_to_base": True})

        (wt / "tests" / "ctoken_ratchet.json").write_text(
            json.dumps({"files": {"src/old.c": {"tokens": 200}, "src/new.c": {"tokens": 50}}}),
            encoding="utf-8",
        )
        (wt / "src").mkdir(exist_ok=True)
        (wt / "src" / "bloated.c").write_text("int32_t x = 1;\n" * 1005, encoding="utf-8")
        res = json.loads(ngm.git_preflight_and_ship({"worktree": str(wt), "dev": "dev-d"}))
        self.assertFalse(res["ok"])
        joined = " ".join(res.get("issues") or [])
        self.assertIn("ratchet_", joined)
        self.assertIn("zero_debt_lines_gt_1000", joined)

    def test_full_spectrum_dry_rejects_dup_structs_skl2_and_tables(self) -> None:
        wt = self.tmp / "wt_dry"
        ngm.git_worktree_prepare({"repo": str(self.origin), "dev": "dev-d", "topic": "dry", "worktree": str(wt)})
        (wt / "include").mkdir(exist_ok=True)
        struct_body = "typedef struct sp_cfg_a { uint32_t alpha; uint32_t beta; uint64_t gamma; } sp_cfg_a_t;\n"
        (wt / "include" / "a.h").write_text(struct_body, encoding="utf-8")
        (wt / "include" / "b.h").write_text(struct_body.replace("sp_cfg_a", "sp_cfg_b"), encoding="utf-8")
        (wt / "skl2").mkdir(exist_ok=True)
        kbody = "kernel k1(uint32_t n) { uint32_t idx = thread_idx(); uint32_t acc = idx * 4u + n; store_out(idx, acc); }\n"
        (wt / "skl2" / "k_a.skl2").write_text(kbody, encoding="utf-8")
        (wt / "skl2" / "k_b.skl2").write_text(kbody.replace("k1", "k2"), encoding="utf-8")
        res = json.loads(ngm.git_preflight_and_ship({"worktree": str(wt), "dev": "dev-d"}))
        self.assertFalse(res["ok"])
        joined = " ".join(res.get("issues") or [])
        self.assertIn("dry_dup_struct_or_enum", joined)
        self.assertIn("dry_dup_skl2_kernel_or_macro", joined)

if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
