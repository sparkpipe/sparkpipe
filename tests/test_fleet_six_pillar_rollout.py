#!/usr/bin/env python3
"""Earned Six-Pillar (BH_V_EXT/SPEC/INV/PROOF/TEST/CODE) verification & differential mutant-kill suite for Family F (F1..F10) and Deployment Ledger (E4, E31..E34, T6, M12)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "fleet"))
sys.path.insert(0, str(ROOT / "tools" / "devcycle"))

import ops_hardware_policy as ohp  # noqa: E402
import fleet_pillar_policy as fpp  # noqa: E402

EXPECTED_IDS = (
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10",
    "E4", "E31", "E32", "E33", "E34", "T6", "M12",
)

INV_HEAD_RE = re.compile(r"^- \*\*([A-Z][0-9]{1,2})\.\*\*", re.M)
CODE_TAG_RE = re.compile(r"\[(?:[^\]]*?)code:\s*([^\]]*)\]")
ID_RE = re.compile(r"\b([FEGTM][0-9]{1,2})\b")
COQ_COMMENT_RE = re.compile(r"\(\*([\s\S]*?)\*\)")
COQ_THM_RE = re.compile(r"\b(?:Theorem|Lemma|Corollary|Record)\s+([A-Za-z0-9_']+)")
LEAN_DOC_RE = re.compile(r"/--([\s\S]*?)-/\s*(?:theorem|lemma|def)\s+([A-Za-z0-9_']+)")
C_TEST_FN_RE = re.compile(r"\bstatic\s+void\s+(test_[a-z0-9_]+)\s*\([^)]*\)\s*\{([\s\S]*?)\n\}", re.M)


class FleetSixPillarRolloutTest(unittest.TestCase):
    def test_six_pillar_artifacts_present_and_nonempty(self) -> None:
        required = (
            ROOT / "deployment" / "EXTERNAL_CONTRACTS.md",
            ROOT / "deployment" / "SPEC.md",
            ROOT / "deployment" / "INVARIANTS.md",
            ROOT / "deployment" / "proofs" / "FleetSysadminInvariants.v",
            ROOT / "deployment" / "proofs" / "FleetSysadminInvariants.lean",
            ROOT / "docs" / "NODE_BASELINE.md",
            ROOT / "docs" / "FLEET_SIX_PILLAR_SPECS.md",
            ROOT / "tools" / "devcycle" / "spark_fleet_pillars.h",
            ROOT / "tools" / "devcycle" / "spark_fleet_pillars.c",
            ROOT / "tools" / "devcycle" / "fleet_pillar_policy.py",
            ROOT / "tools" / "fleet" / "ops_hardware_policy.json",
            ROOT / "tools" / "fleet" / "ops_hardware_policy.py",
            ROOT / "tests" / "proofs" / "proof_fleet_sysadmin_pillars.c",
            ROOT / "tests" / "unit" / "test_fleet_sysadmin_pillars.c",
        )
        for path in required:
            self.assertTrue(path.is_file(), f"missing Six-Pillar artifact: {path}")
            self.assertGreater(path.stat().st_size, 256, f"artifact unexpectedly tiny: {path}")

    def test_invariant_link_audit_bare_id_conventions_and_zero_holes(self) -> None:
        inv_text = (ROOT / "deployment" / "INVARIANTS.md").read_text(encoding="utf-8")
        coq_text = (ROOT / "deployment" / "proofs" / "FleetSysadminInvariants.v").read_text(encoding="utf-8")
        lean_text = (ROOT / "deployment" / "proofs" / "FleetSysadminInvariants.lean").read_text(encoding="utf-8")
        c_impl = (ROOT / "tools" / "devcycle" / "spark_fleet_pillars.c").read_text(encoding="utf-8")
        c_test = (ROOT / "tests" / "unit" / "test_fleet_sysadmin_pillars.c").read_text(encoding="utf-8")

        self.assertNotIn("Admitted", coq_text)
        self.assertNotIn("Axiom ", coq_text)
        self.assertNotRegex(lean_text, r"\bsorry\b")
        self.assertNotRegex(lean_text, r"\baxiom\b")

        parsed_ids: dict[str, list[str]] = {}
        for line in inv_text.splitlines():
            m = INV_HEAD_RE.match(line)
            if not m:
                continue
            iid = m.group(1)
            cm = CODE_TAG_RE.search(line)
            self.assertIsNotNone(cm, f"{iid} missing [code: ...] tag")
            fns = [fn for fn in re.findall(r"[a-z][a-z0-9_]+", cm.group(1)) if "_" in fn]
            self.assertTrue(fns, f"{iid} has empty [code: ...] anchor list")
            parsed_ids[iid] = fns

        self.assertEqual(set(parsed_ids.keys()), set(EXPECTED_IDS))

        coq_linked: dict[str, list[str]] = {k: [] for k in EXPECTED_IDS}
        for cm in COQ_COMMENT_RE.finditer(coq_text):
            after = coq_text[cm.end(): cm.end() + 240]
            tm = COQ_THM_RE.search(after)
            if not tm:
                continue
            gap = after[: tm.start()]
            if gap.count("\n") <= 2 and "Qed." not in gap:
                for iid in ID_RE.findall(cm.group(1)):
                    if iid in coq_linked:
                        coq_linked[iid].append(tm.group(1))

        lean_linked: dict[str, list[str]] = {k: [] for k in EXPECTED_IDS}
        for doc, thm_name in LEAN_DOC_RE.findall(lean_text):
            for iid in ID_RE.findall(doc):
                if iid in lean_linked:
                    lean_linked[iid].append(thm_name)

        test_bodies = dict(C_TEST_FN_RE.findall(c_test))
        self.assertGreaterEqual(len(test_bodies), 9)

        for iid, fns in parsed_ids.items():
            self.assertTrue(coq_linked[iid], f"{iid} unlinked in Rocq 9 FleetSysadminInvariants.v")
            self.assertTrue(lean_linked[iid], f"{iid} unlinked in Lean 4 FleetSysadminInvariants.lean")
            for fn in fns:
                self.assertRegex(c_impl, rf"\b{re.escape(fn)}\s*\(", f"missing C11 definition for {fn} ({iid})")
            called = any(
                any(re.search(rf"\b{re.escape(fn)}\s*\(", body) for fn in fns)
                for body in test_bodies.values()
            )
            self.assertTrue(called, f"{iid} has no C11 test_* calling {fns}")

    def test_ops_policy_undocumented_threshold_elimination(self) -> None:
        self.assertEqual(ohp.SPARK_GPU_CLOCK_CAP_MHZ, 2000)
        self.assertEqual(ohp.GB10_HYSTERESIS_RECOVER_C, 88.0)
        self.assertEqual(ohp.GB10_PREEMPT_SHED_C, 91.0)
        self.assertEqual(ohp.THERMAL_CUTOFF_C, 93.0)
        self.assertEqual(ohp.GB10_VBIOS_MAX_OPERATING_C, 95.0)
        self.assertEqual(ohp.NVME_COMPOSITE_CUTOFF_C, 70.0)
        self.assertEqual(ohp.NVME_WCTEMP_EMERGENCY_STOP_C, 83.0)
        self.assertEqual(ohp.SPARK_BREAKER_CEILING_KW, 120.0)
        self.assertEqual(ohp.FACILITY_BREAKER_CEILING_KW, 150.0)
        self.assertEqual(ohp.STATIC_HUGEPAGES_1G_COUNT, 104)
        self.assertEqual(ohp.DISK_UTILIZATION_CEILING_PCT, 85.0)
        self.assertEqual(ohp.DUAL_SLOT_WEIGHT_FLIP_MAX_MS, 1800)
        self.assertEqual(ohp.MCP_MAX_DIGEST_BYTES, 960)
        self.assertEqual(ohp.M5U_SKL2_METAL_NODES, frozenset({"m5u0", "m5u1"}))
        self.assertEqual(ohp.M5U_PLANEC_FORMAL_NODES, frozenset({"m5u2", "m5u3", "m5u4", "m5u5", "m5u6", "m5u7"}))
        self.assertTrue(ohp.M5U_SKL2_METAL_NODES.isdisjoint(ohp.M5U_PLANEC_FORMAL_NODES))

        spec_md = (ROOT / "docs" / "FLEET_SIX_PILLAR_SPECS.md").read_text(encoding="utf-8")
        baseline_md = (ROOT / "docs" / "NODE_BASELINE.md").read_text(encoding="utf-8")
        for token in ("2,000 MHz", "88.0", "91.0", "93.0", "1,800 ms", "omen5090", "dcraid5", "m5u2"):
            self.assertIn(token, spec_md)
        for token in ("Zero-CUDA", "Zero-RAID", "multi-user.target", "2222", "104"):
            self.assertIn(token, baseline_md)

    def test_c11_executable_proof_and_20_mutant_kill_binary(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc, "C11 compiler required")
        inc = str(ROOT / "tools" / "devcycle")
        hdr_src = (ROOT / "tools" / "devcycle" / "spark_fleet_pillars.h").read_text(encoding="utf-8")
        impl_src = (ROOT / "tools" / "devcycle" / "spark_fleet_pillars.c").read_text(encoding="utf-8")
        unit_src = (ROOT / "tests" / "unit" / "test_fleet_sysadmin_pillars.c").read_text(encoding="utf-8")
        proof_c = str(ROOT / "tests" / "proofs" / "proof_fleet_sysadmin_pillars.c")
        unit_c = str(ROOT / "tests" / "unit" / "test_fleet_sysadmin_pillars.c")
        flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-Wshadow", f"-I{inc}"]

        c_mutations = (
            ("chk->cuda_lib_count != 0u", "chk->cuda_lib_count > 1u"),
            ("chk->raid_mount_count != 0u", "chk->raid_mount_count > 1u"),
            ("chk->hugepages_1g < SP_SPARK_MIN_HUGEPAGES_1G", "chk->hugepages_1g < 64u"),
            ("chk->hardlink_nlink != 1u", "chk->hardlink_nlink > 2u"),
            ("chk->inside_data_or_release_root == 0u", "chk->inside_data_or_release_root <= 1u"),
            ("req->ttl_sec > SP_SPARK_MAX_TASK_TTL_SEC", "req->ttl_sec > 1800u"),
            ("total_after > (uint64_t)SP_SPARK_RESERVABLE_MIB", "total_after > 122880ULL"),
            ("ev->active_device_ops != 0u", "ev->active_device_ops > 1u"),
            ("in->touches_refactor_freeze != 0u", "in->touches_refactor_freeze > 1u"),
            ("budget->disk_used_bp > SP_DISK_CEILING_BP", "budget->disk_used_bp > 9500u"),
            ("budget->gpu_clock_cap_mhz != SP_SPARK_GPU_CLOCK_CAP_MHZ", "budget->gpu_clock_cap_mhz == 0u"),
            ("s->gpu_temp_dc >= SP_THERM_HARD_CUTOFF_DC", "s->gpu_temp_dc > SP_THERM_HARD_CUTOFF_DC"),
            ("s->nvme_composite_dc >= SP_NVME_GUARD_CUTOFF_DC", "s->nvme_composite_dc > SP_NVME_GUARD_CUTOFF_DC"),
            ("sample->gpu_temp_dc >= SP_THERM_PREEMPT_SHED_DC", "sample->gpu_temp_dc > SP_THERM_PREEMPT_SHED_DC"),
            ("audit->hot_serving_listeners != 0u", "audit->hot_serving_listeners > 1u"),
            ("req->seq_id <= state->last_seq_id", "req->seq_id < state->last_seq_id"),
            ("m5u_index <= 1u", "m5u_index <= 2u"),
            ("out->replayed = 1u;", "out->replayed = 0u;"),
            ("copy_len > (size_t)SP_MCP_MAX_DIGEST_BYTES", "copy_len > 2048u"),
            ("req->flip_elapsed_ms > SP_DUAL_SLOT_MAX_FLIP_MS", "req->flip_elapsed_ms > 2500u"),
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            proof_bin = str(td_path / "proof_fleet_sysadmin_pillars")
            unit_bin = str(td_path / "test_fleet_sysadmin_pillars")
            subprocess.run([cc, *flags, proof_c, "-o", proof_bin], check=True)
            subprocess.run([cc, *flags, unit_c, "-o", unit_bin], check=True)

            p_res = subprocess.run([proof_bin], capture_output=True, text=True, check=True)
            u_res = subprocess.run([unit_bin], capture_output=True, text=True, check=True)
            self.assertIn("PROVED_INVARIANTS=F1,F2,F3,F4,F5,F6,F7,F8,F9,F10,E4,E31,E32,E33,E34,T6,M12", p_res.stdout)
            self.assertIn("LATTICE_CHECKS=1220", p_res.stdout)
            self.assertIn("PASS test_fleet_sysadmin_pillars", u_res.stdout)

            (td_path / "spark_fleet_pillars.h").write_text(hdr_src, encoding="utf-8")
            harness_src = re.sub(
                r'#include\s+"[^"]*spark_fleet_pillars\.[ch]"',
                "",
                unit_src,
            )
            harness_file = td_path / "harness_mut.c"
            harness_file.write_text('#include "spark_fleet_pillars.h"\n' + harness_src, encoding="utf-8")

            import concurrent.futures
            for idx, (needle, _) in enumerate(c_mutations):
                self.assertIn(needle, impl_src, f"missing C11 mutation site #{idx}: {needle}")

            def _eval_mut(item: tuple[int, tuple[str, str]]) -> int:
                idx, (needle, repl) = item
                mut_c = td_path / f"mut_{idx}.c"
                mut_bin = td_path / f"mut_{idx}"
                mut_c.write_text(impl_src.replace(needle, repl, 1), encoding="utf-8")
                subprocess.run(
                    [cc, "-std=c11", "-O0", f"-I{td}", str(harness_file), str(mut_c), "-o", str(mut_bin)],
                    check=True,
                )
                return int(subprocess.run([str(mut_bin)], capture_output=True).returncode != 0)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                killed = sum(pool.map(_eval_mut, enumerate(c_mutations)))
            self.assertEqual(killed, len(c_mutations), f"surviving C11 mutants: {len(c_mutations) - killed}")
            self.assertGreaterEqual(killed / len(c_mutations), 0.80)

    def test_python_differential_mutant_kill_exceeds_80_pct(self) -> None:
        def oracle(mod: object) -> None:
            assert mod.check_m5u_partition("m5u0", "skl2_metal") is True
            assert mod.check_m5u_partition("m5u1", "plane_c_formal") is False
            assert mod.check_m5u_partition("m5u2", "plane_c_formal") is True
            assert mod.check_m5u_partition("m5u3", "skl2_metal") is False
            assert mod.check_m5u_partition("spark10", "plane_c_formal") is False

            assert mod.thermal_governor_step("NORMAL", 87.9) == "NORMAL"
            assert mod.thermal_governor_step("NORMAL", 91.0) == "PREEMPT_SHED"
            assert mod.thermal_governor_step("PREEMPT_SHED", 89.5) == "PREEMPT_SHED"
            assert mod.thermal_governor_step("PREEMPT_SHED", 87.9) == "NORMAL"
            assert mod.thermal_governor_step("NORMAL", 93.0) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("NORMAL", 84.0, tlimit_margin_c=0.0) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("NORMAL", 84.0, nvme_c=70.0) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("NORMAL", 84.0, dc_spark_kw=120.0) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("HARD_CUTOFF", 75.0, explicit_reset=False) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("HARD_CUTOFF", 88.5, explicit_reset=True) == "HARD_CUTOFF"
            assert mod.thermal_governor_step("HARD_CUTOFF", 87.5, explicit_reset=True) == "NORMAL"

            ok, slot, hsh, gen = mod.validate_dual_slot_flip(0, "h_old", 7, 53, 53, True, True, 1800, "h_new")
            assert (ok, slot, hsh, gen) == (True, 1, "h_new", 8)
            assert mod.validate_dual_slot_flip(0, "h_old", 7, 53, 52, True, True, 1200, "h_new") == (False, 0, "h_old", 7)
            assert mod.validate_dual_slot_flip(1, "h_old", 7, 53, 53, False, True, 1200, "h_new") == (False, 1, "h_old", 7)
            assert mod.validate_dual_slot_flip(1, "h_old", 7, 53, 53, True, False, 1200, "h_new") == (False, 1, "h_old", 7)
            assert mod.validate_dual_slot_flip(1, "h_old", 7, 53, 53, True, True, 1801, "h_new") == (False, 1, "h_old", 7)

            assert mod.verify_omen5090_cold_archive(0, 0, True, 0, True, True, 10, 11) is True
            assert mod.verify_omen5090_cold_archive(1, 0, True, 0, True, True, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 1, True, 0, True, True, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 0, False, 0, True, True, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 0, True, 1, True, True, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 0, True, 0, False, True, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 0, True, 0, True, False, 10, 11) is False
            assert mod.verify_omen5090_cold_archive(0, 0, True, 0, True, True, 10, 10) is False

        oracle(fpp)

        src = (ROOT / "tools" / "devcycle" / "fleet_pillar_policy.py").read_text(encoding="utf-8")
        mutations = (
            ('workload_kind == "skl2_metal"', 'workload_kind != "skl2_metal"'),
            ('workload_kind == "plane_c_formal"', 'workload_kind == "skl2_metal"'),
            ("not explicit_reset or temp_c >= GB10_HYSTERESIS_RECOVER_C", "not explicit_reset and temp_c >= GB10_HYSTERESIS_RECOVER_C"),
            ("temp_c >= THERMAL_CUTOFF_C", "temp_c > THERMAL_CUTOFF_C"),
            ("tlimit_margin_c <= 0.0", "tlimit_margin_c < 0.0"),
            ("nvme_c >= NVME_COMPOSITE_CUTOFF_C", "nvme_c > NVME_COMPOSITE_CUTOFF_C"),
            ("dc_spark_kw >= SPARK_BREAKER_CEILING_KW", "dc_spark_kw > SPARK_BREAKER_CEILING_KW"),
            ("temp_c >= GB10_PREEMPT_SHED_C", "temp_c > GB10_PREEMPT_SHED_C"),
            ('prev_state == "PREEMPT_SHED" and temp_c >= GB10_HYSTERESIS_RECOVER_C', 'prev_state == "PREEMPT_SHED" and temp_c > 90.0'),
            ("staged_shards != expected_shards", "staged_shards > expected_shards"),
            ("flip_elapsed_ms > DUAL_SLOT_WEIGHT_FLIP_MAX_MS", "flip_elapsed_ms >= DUAL_SLOT_WEIGHT_FLIP_MAX_MS"),
            ("1 - active_slot", "active_slot"),
            ("hot_tcp_listeners == 0", "hot_tcp_listeners <= 1"),
            ("spine_100g_routes == 0", "spine_100g_routes <= 1"),
            ("next_seq > prev_seq", "next_seq >= prev_seq"),
        )
        os.environ["SPARKPIPE_OPS_POLICY_JSON"] = str(ROOT / "tools" / "fleet" / "ops_hardware_policy.json")
        killed = 0
        with tempfile.TemporaryDirectory() as td:
            for idx, (needle, repl) in enumerate(mutations):
                self.assertIn(needle, src, f"missing mutation site #{idx}: {needle}")
                mut_path = Path(td) / f"mut_{idx}.py"
                mut_path.write_text(src.replace(needle, repl, 1), encoding="utf-8")
                spec = importlib.util.spec_from_file_location(f"mut_{idx}", mut_path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                try:
                    oracle(mod)
                except (AssertionError, ValueError):
                    killed += 1
        ratio = killed / len(mutations)
        self.assertEqual(killed, len(mutations), f"surviving mutants: {len(mutations) - killed}")
        self.assertGreaterEqual(ratio, 0.80)


if __name__ == "__main__":
    unittest.main()
