#!/usr/bin/env python3
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Optional
import unittest


def find_runner() -> Path:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "tools" / "neon_dc_dev_runner.sh",
        Path(__file__).resolve().parent.parent / "output" / "neon_dc_dev_runner.sh",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("neon_dc_dev_runner.sh not found")


class NeonDcDevRunnerTests(unittest.TestCase):
    def run_bash(self, code: str, env: Optional[dict] = None) -> subprocess.CompletedProcess:
        merged = dict(os.environ)
        if env:
            merged.update(env)
        return subprocess.run(
            ["bash", "-c", code],
            env=merged,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_selftest_passes(self) -> None:
        runner = find_runner()
        proc = subprocess.run(
            ["bash", str(runner), "selftest"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("SELFTEST_PASS", proc.stdout)

    def test_macstudio_rejected_with_exit_66(self) -> None:
        runner = find_runner()
        code = f'source <(sed "/^main /d" "{runner}"); resolve_target_host macstudio'
        proc = self.run_bash(code)
        self.assertEqual(proc.returncode, 66)
        self.assertIn("macstudio is prohibited", proc.stderr)

    def test_architecture_and_silicon_routing(self) -> None:
        runner = find_runner()
        code = (
            f'source <(sed "/^main /d" "{runner}"); '
            'printf "%s,%s,%s,%s,%s,%s,%s" '
            '"$(resolve_target_host sm120)" '
            '"$(resolve_target_host sm121)" '
            '"$(resolve_target_host fleet0)" '
            '"$(resolve_target_host arm64)" '
            '"$(resolve_target_host lean4)" '
            '"$(ssh_route quad5090-1)" '
            '"$(ssh_route quad5090-2)"'
        )
        proc = self.run_bash(code)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        parts = proc.stdout.strip().split(",")
        self.assertEqual(parts[:5], ["quad5090-1", "spark2", "spark2", "m5u2", "m5u2"])
        self.assertTrue(parts[5].endswith("|user@172.30.0.36"))
        self.assertTrue(parts[6].endswith("|user@172.30.3.235"))

    def test_refactor_freeze_guard_blocks_protected_checkouts(self) -> None:
        runner = find_runner()
        for protected in ("/srv/workspace/sparkpipe", "/srv/workspace/centaur"):
            code = f'source <(sed "/^main /d" "{runner}"); assert_not_protected "{protected}"'
            proc = self.run_bash(code)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("REFACTOR_FREEZE_VIOLATION", proc.stderr)

    def test_end_to_end_local_worktree_compile_and_json_receipt(self) -> None:
        runner = find_runner()
        with tempfile.TemporaryDirectory(prefix="neon_dc_test_") as tmp:
            tmp_path = Path(tmp)
            wt_root = tmp_path / "wt"
            wt_dir = wt_root / "neon-wt-dev-test-sparkpipe_sparkpipe-neon-test-branch"
            wt_dir.mkdir(parents=True)
            subprocess.run(["git", "-C", str(wt_dir), "init", "-b", "main"], check=True, capture_output=True)
            (wt_dir / "sample.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(wt_dir), "add", "sample.c"], check=True, capture_output=True)
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@sparkpipe.local",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@sparkpipe.local",
            }
            subprocess.run(["git", "-C", str(wt_dir), "commit", "-m", "init"], check=True, env=git_env, capture_output=True)
            subprocess.run(
                ["git", "-C", str(wt_dir), "update-ref", "refs/remotes/origin/main", "HEAD"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(wt_dir), "remote", "add", "origin", str(wt_dir)],
                check=True,
                capture_output=True,
            )

            receipt = tmp_path / "receipt.json"
            proc = subprocess.run(
                [
                    "bash",
                    str(runner),
                    "sparkpipe",
                    "neon/test-branch",
                    "local",
                    "./sample_bin",
                    "--dev",
                    "dev-test",
                    "--build-cmd",
                    "${CC:-cc} -std=c11 -O2 -Werror sample.c -o sample_bin",
                    "--json-out",
                    str(receipt),
                ],
                env={
                    **os.environ,
                    "NEON_WT_ROOT": str(wt_root),
                    "NEON_SKIP_GUARD": "1",
                    "HOME": str(tmp_path),
                },
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + "\n" + proc.stdout)
            self.assertIn("NEON_DC_RUNNER_PASS", proc.stdout)
            data = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "PASS")
            self.assertEqual(data["repo"], "sparkpipe/sparkpipe")
            self.assertEqual(data["target_host"], "local")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
