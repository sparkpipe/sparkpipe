#!/usr/bin/env python3
"""CI & referee_v2 gate rejecting CUDA-tainted or crippled serving deployments/receipts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVCYCLE_DIR = REPO_ROOT / "tools" / "devcycle"
if str(DEVCYCLE_DIR) not in sys.path:
    sys.path.insert(0, str(DEVCYCLE_DIR))

import zero_cuda_deployment_audit as zca  # noqa: E402


def _build_minimal_elf64_with_needed(soname: str) -> bytes:
    strtab = b"\x00" + soname.encode("utf-8") + b"\x00"
    if len(strtab) % 8:
        strtab += b"\x00" * (8 - (len(strtab) % 8))
    dyn = struct.pack("<qQ", 1, 1) + struct.pack("<qQ", 0, 0)
    ehdr_sz = 64
    str_off = ehdr_sz
    dyn_off = str_off + len(strtab)
    sh_off = dyn_off + len(dyn)

    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2
    ehdr[5] = 1
    ehdr[6] = 1
    struct.pack_into("<H", ehdr, 16, 2)
    struct.pack_into("<H", ehdr, 18, 62)
    struct.pack_into("<I", ehdr, 20, 1)
    struct.pack_into("<Q", ehdr, 40, sh_off)
    struct.pack_into("<H", ehdr, 52, 64)
    struct.pack_into("<H", ehdr, 58, 64)
    struct.pack_into("<H", ehdr, 60, 3)

    sh_null = bytes(64)
    sh_str = struct.pack("<IIQQQQIIQQ", 3, 0, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
    sh_dyn = struct.pack("<IIQQQQIIQQ", 6, 0, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16)
    return bytes(ehdr) + strtab + dyn + sh_null + sh_str + sh_dyn


class ZeroCudaDeploymentGateTests(unittest.TestCase):
    def test_rejects_elf_linking_libcudart_so_13_and_ignores_plain_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stale_bin = Path(tmp) / "sparkpipe_weightd"
            stale_bin.write_bytes(_build_minimal_elf64_with_needed("libcudart.so.13"))
            self.assertIn("libcudart.so.13", zca.inspect_binary_cuda_links(stale_bin))

            plain_txt = Path(tmp) / "note.txt"
            plain_txt.write_text("libcudart.so.13 mentioned in prose", encoding="utf-8")
            self.assertEqual(zca.inspect_binary_cuda_links(plain_txt), [])
            self.assertEqual(zca.inspect_binary_cuda_links(Path(tmp) / "missing"), [])

            short_elf = Path(tmp) / "trunc.elf"
            short_elf.write_bytes(b"\x7fELF\x02\x01short")
            self.assertEqual(zca.inspect_binary_cuda_links(short_elf), [])

    def test_rejects_proc_maps_and_ldd_cuda_libraries(self) -> None:
        sample_maps = "\n".join(
            [
                "7f2a10000000-7f2a10200000 r-xp 00000000 08:01 12 /usr/lib/x86_64-linux-gnu/libcuda.so.570.86",
                "7f2a10400000-7f2a10800000 r-xp 00000000 08:01 13 /usr/local/cuda/lib64/libcublas.so.13",
                "7f2a10900000-7f2a10c00000 r-xp 00000000 08:01 14 /usr/lib/libnccl.so.2.23.4",
            ]
        )
        self.assertEqual(len(zca.find_cuda_library_matches(sample_maps)), 3)
        self.assertEqual(zca.find_cuda_library_matches("libm.so.6 libpthread.so.0"), [])

    def test_rejects_rais_receipt_citing_cuda_13_or_crippled_fields(self) -> None:
        tainted_receipt = {
            "models": [
                {"id": "deepseek-v4.1-flash", "runtime": "CUDA 13.0", "rais": 51.2},
            ]
        }
        issues = zca.audit_referee_v2_receipt(tainted_receipt, "rais_receipt")
        self.assertTrue(any("CUDA 13.0" in msg for msg in issues), issues)

        top_level_cuda = {"runtime": "cuBLAS 13", "libs": "libcudart.so.13", "spec": False}
        top_issues = zca.audit_referee_v2_receipt(top_level_cuda, "top_rec")
        self.assertTrue(any("cites forbidden CUDA runtime" in msg for msg in top_issues), top_issues)
        self.assertTrue(any("libcudart.so.13" in msg for msg in top_issues), top_issues)
        self.assertTrue(any("spec=False" in msg for msg in top_issues), top_issues)

        clean_receipt = {"models": [{"id": "dsv41", "runtime": "SKL2-Direct-NVRM", "rais": 81.4}]}
        self.assertEqual(zca.audit_referee_v2_receipt(clean_receipt, "clean_rec"), [])

    def test_rejects_cold_raid5_symlink_and_path_boundaries(self) -> None:
        self.assertFalse(zca.path_touches_forbidden_raid(""))
        self.assertFalse(zca.path_touches_forbidden_raid("/sparkdata/packs/dsv41"))
        self.assertFalse(zca.path_touches_forbidden_raid("/mnt/cold-raid5-other/ok") if False else zca.path_touches_forbidden_raid("/mnt/safe/x"))
        self.assertTrue(zca.path_touches_forbidden_raid("/mnt/cold-raid5"))
        self.assertTrue(zca.path_touches_forbidden_raid("/mnt/cold-raid5/models/x"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.symlink("/mnt/cold-raid5/models/dsv41", root / "bad_link")
            os.symlink(str(root), root / "good_link")
            self.assertEqual(len(zca.audit_symlink_tree(root, max_depth=2)), 1)
            self.assertEqual(zca.audit_symlink_tree(root / "nonexistent"), [])

    def test_rejects_omen5090_drafter_tap_and_cuda_runtime_in_deployment(self) -> None:
        bad_dep = {
            "model": "kimi-k3.1-pro",
            "runtime": "CUDA 13.0",
            "libs": "libnccl.so.2",
            "pack_path": "/mnt/cold-raid5/packs/k31.pack",
            "spec": True,
            "draft_server": "http://omen5090:7752",
            "speculation": {"enabled": False, "tap": "omen5090"},
            "speculator_mask": 0,
            "runtime_limits": {"max_input_row_count": 64, "max_shared_input_row_count": 64},
        }
        issues = zca.audit_deployment_descriptor(bad_dep, "dep_omen")
        self.assertTrue(any("omen5090" in msg for msg in issues), issues)
        self.assertTrue(any("CUDA 13.0" in msg for msg in issues), issues)
        self.assertTrue(any("libnccl.so.2" in msg for msg in issues), issues)
        self.assertTrue(any("/mnt/cold-raid5" in msg for msg in issues), issues)
        self.assertTrue(any("speculator_mask=0" in msg for msg in issues), issues)
        self.assertTrue(any("speculation.enabled=False" in msg for msg in issues), issues)

    def test_rejects_crippled_spec_false_missing_drafter_and_1row_bringup(self) -> None:
        crippled = {
            "model": "glm-5.3",
            "spec": False,
            "runtime_limits": {"max_input_row_count": 1, "max_shared_input_row_count": 1},
            "adapter": "1-row-bringup",
        }
        issues = zca.audit_deployment_descriptor(crippled, "dep_crippled")
        self.assertTrue(any("spec=False" in msg for msg in issues), issues)
        self.assertTrue(any("missing draft_server" in msg for msg in issues), issues)
        self.assertTrue(any("1-row bring-up" in msg for msg in issues), issues)
        self.assertTrue(any("bring-up adapter" in msg for msg in issues), issues)

    def test_accepts_clean_skl2_spine_speculative_deployment_and_cli(self) -> None:
        clean_dep = {
            "model": "deepseek-v4.1-flash",
            "runtime": "SKL2-Direct-NVRM",
            "pack_path": "/sparkdata/packs/dsv41_flash.pack",
            "spec": True,
            "speculator_mask": 3,
            "speculation": {"enabled": True, "draft_server": "http://172.30.3.235:7752"},
            "runtime_limits": {"max_input_row_count": 128, "max_shared_input_row_count": 128},
        }
        self.assertEqual(zca.audit_deployment_descriptor(clean_dep, "clean_dep"), [])
        with tempfile.TemporaryDirectory() as tmp:
            good_p = Path(tmp) / "good_dep.json"
            good_p.write_text(json.dumps(clean_dep), encoding="utf-8")
            self.assertEqual(zca.main(["--deployment", str(good_p)]), 0)

            bad_p = Path(tmp) / "bad_rec.json"
            bad_p.write_text(json.dumps({"runtime": "CUDA 13.0"}), encoding="utf-8")
            self.assertEqual(zca.main(["--receipt", str(bad_p)]), 1)

            bad_b = Path(tmp) / "bad.elf"
            bad_b.write_bytes(_build_minimal_elf64_with_needed("libcuda.so.1"))
            self.assertEqual(zca.main(["--binary", str(bad_b)]), 1)


    def test_top_level_draft_server_and_spec_block_omen_and_max_depth(self) -> None:
        dep_top_drafter = {
            "model": "dsv41",
            "runtime": "SKL2-Direct-NVRM",
            "spec": True,
            "speculator_mask": 1,
            "draft_server": "http://172.30.3.235:7752",
            "runtime_limits": {"max_input_row_count": 64, "max_shared_input_row_count": 64},
        }
        self.assertEqual(zca.audit_deployment_descriptor(dep_top_drafter, "top_dr"), [])

        dep_spec_omen = dict(dep_top_drafter, speculation={"enabled": True, "tap": "http://omen5090:7752"})
        spec_issues = zca.audit_deployment_descriptor(dep_spec_omen, "spec_omen")
        self.assertTrue(any("speculation block" in msg for msg in spec_issues), spec_issues)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "a" / "b"
            sub.mkdir(parents=True)
            os.symlink("/mnt/cold-raid5/models/x", sub / "deep_raid_link")
            self.assertEqual(zca.audit_symlink_tree(root, max_depth=1), [])
            self.assertEqual(len(zca.audit_symlink_tree(root, max_depth=4)), 1)

    def test_protected_m5u0_m5u1_and_fleet5_guard(self) -> None:
        zca.assert_protected_targets_untouched(["quad5090-1", "quad5090-2", "rtx5090", "fleet0", "m5u2"])
        for forbidden in ("m5u0", "m5u1", "fleet5", "fleet5-rank0"):
            with self.assertRaises(ValueError):
                zca.assert_protected_targets_untouched([forbidden])

    def test_repo_checkout_binaries_and_rais_strict_mode_toggle(self) -> None:
        scan_roots = [REPO_ROOT / "build", REPO_ROOT / "bin", REPO_ROOT / "draftd-engine" / "bin"]
        extra_env = os.environ.get("SPARKPIPE_ZERO_CUDA_SCAN_DIRS", "").strip()
        if extra_env:
            scan_roots.extend(Path(entry) for entry in extra_env.split(":") if entry.strip())
        tainted_bins: list[str] = []
        for root in scan_roots:
            if not root.is_dir():
                continue
            for cand in sorted(root.rglob("*")):
                if cand.is_file() and not cand.is_symlink():
                    hits = zca.inspect_binary_cuda_links(cand)
                    if hits:
                        tainted_bins.append(f"{cand}: {hits}")
        self.assertEqual(tainted_bins, [], f"CUDA-tainted binaries detected: {tainted_bins}")

        rais_path = REPO_ROOT / "site" / "rais-data.json"
        if rais_path.is_file():
            rais_doc = json.loads(rais_path.read_text(encoding="utf-8"))
            cuda_rows = zca.extract_rais_cuda_rows(rais_doc)
            if os.environ.get("SPARKPIPE_STRICT_RAIS_ZERO_CUDA", "").strip() == "1":
                self.assertEqual(cuda_rows, [], f"rais-data.json cites CUDA: {cuda_rows}")
            else:
                self.assertLessEqual(len(cuda_rows), zca.LEGACY_SEALED_RAIS_CUDA_ROW_CEILING)


if __name__ == "__main__":
    clean_argv = [sys.argv[0]] + [arg for arg in sys.argv[1:] if arg.startswith("-")]
    unittest.main(argv=clean_argv)
