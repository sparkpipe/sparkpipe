#!/usr/bin/env python3
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "r20261004a"


class LaneRunLog(unittest.TestCase):
    def prelude(self, directory, run_id):
        script = f'LANE_TOOL=t; . "{ROOT}/tools/lane_run_log.sh"; cd "{directory}" && eval "$(lane_log_prelude host {run_id})" && echo started > "$(lane_log_file {run_id})"'
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)

    def test_a_run_log_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "residentd.log").write_text("older launcher\n")
            first = self.prelude(directory, RUN_ID)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertFalse(os.path.lexists(Path(directory) / "residentd.log"))
            self.assertEqual((Path(directory) / f"logs/residentd-before-{RUN_ID}.log").read_text(), "older launcher\n")
            (Path(directory) / f"logs/residentd-{RUN_ID}.log").write_text("first run\n")
            again = self.prelude(directory, RUN_ID)
            self.assertEqual(again.returncode, 2)
            self.assertIn("refusing to overwrite", again.stderr)
            self.assertEqual((Path(directory) / f"logs/residentd-{RUN_ID}.log").read_text(), "first run\n")
            (Path(directory) / "residentd.log").symlink_to(f"logs/residentd-{RUN_ID}.log")
            second = self.prelude(directory, "r20261004b")
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertFalse(os.path.lexists(Path(directory) / "residentd.log"))
            self.assertEqual((Path(directory) / f"logs/residentd-{RUN_ID}.log").read_text(), "first run\n")
            self.assertEqual(sorted(path.name for path in Path(directory).rglob("*") if path.is_symlink()), [])
            os.utime(Path(directory) / f"logs/residentd-{RUN_ID}.log", (1, 1))
            latest = subprocess.run(["bash", "-c", f'. "{ROOT}/tools/lane_run_log.sh"; eval "tail -1 $(lane_latest_log "{directory}")"'], capture_output=True, text=True)
            self.assertEqual(latest.stdout, "started\n", latest.stderr)

    def test_run_id_validation_rejects_unsafe_characters(self):
        good = subprocess.run(["bash", "-c", f'LANE_TOOL=t; . "{ROOT}/tools/lane_run_log.sh"; lane_run_id "{RUN_ID}"'], capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(good.stdout.strip(), RUN_ID)
        for bad in ("a/b", "x y", "../up"):
            result = subprocess.run(["bash", "-c", f'LANE_TOOL=t; . "{ROOT}/tools/lane_run_log.sh"; lane_run_id "$1"', "_", bad], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, bad)
            self.assertEqual(result.stdout, "", bad)

    def test_lane_archive_copies_and_removes_rank_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            log = work / "calls.log"
            dest = work / "archive"
            script = (
                f'LANE_TOOL=t; LANE_RANKS=16; SSH=fake_ssh; . "{ROOT}/tools/lane_run_log.sh"\n'
                f'host_of() {{ printf "spark%x\\n" "$1"; }}\n'
                f'root_of() {{ printf "/home/%s/lane/root\\n" "$1"; }}\n'
                f'scp() {{ echo "scp $*" >> "{log}"; }}\n'
                f'fake_ssh() {{ echo "ssh $*" >> "{log}"; }}\n'
                f'lane_archive "{RUN_ID}" "{dest}"\n'
            )
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = log.read_text().splitlines()
            copies = [c for c in calls if c.startswith("scp ") and f"logs/residentd-{RUN_ID}.log" in c]
            removals = [c for c in calls if c.startswith("ssh ") and "rm -f" in c and f"logs/residentd-{RUN_ID}.log" in c]
            self.assertEqual((len(copies), len(removals)), (16, 16))
            self.assertTrue(any("rank15.log" in c for c in copies))


if __name__ == "__main__":
    unittest.main()
