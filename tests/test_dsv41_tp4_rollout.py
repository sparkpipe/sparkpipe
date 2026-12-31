#!/usr/bin/env python3
"""Unit tests for generation-matched DeepSeek-V4.1-Flash-1214 TP4 rollout engine."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "serving"))

import dsv41_tp4_rollout as dtr  # noqa: E402


def _populate_mock_runtime(root: Path, include_weightd: bool = True) -> None:
    rels = [
        "bin/sparkpipe_model_residentd",
        "bin/sparkpipe_model_api",
        "bin/sparkpipe_tokenize_prompt",
        "lib/hidden_transport.so",
        "lib/libdsv41_flash_tp4_serving_adapter.so",
        "lib/runtime_libs/libsparkpipe_device_nvrm.so",
        "lib/runtime_libs/sparkpipe_device_kernels/tensor_map_build.cubin",
        "lib/runtime_libs/sparkpipe_device_kernels/program_ops.cubin",
    ]
    if include_weightd:
        rels.extend(["bin/sparkpipe_weightd", "bin/weightd_warm"])
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ELF")


class Dsv41Tp4RolloutTests(unittest.TestCase):
    def test_validate_runtime_bundle_catches_missing_weightd(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            root = Path(tmpd)
            _populate_mock_runtime(root, include_weightd=False)

            with self.assertRaises(dtr.RuntimeBundleError) as ctx:
                dtr.validate_runtime_bundle(root)
            self.assertIn("bin/sparkpipe_weightd", str(ctx.exception))

            for rel in ("bin/sparkpipe_weightd", "bin/weightd_warm"):
                (root / rel).write_bytes(b"ELF")
            (root / "SOURCE_COMMIT").write_text("14efeefba025\n", encoding="utf-8")

            ok = dtr.validate_runtime_bundle(root, expected_commit="14efeefba025")
            self.assertEqual(ok["source_commit"], "14efeefba025")
            self.assertEqual(ok["verified_files"], 10)

            with self.assertRaises(dtr.RuntimeBundleError):
                dtr.validate_runtime_bundle(root, expected_commit="deadbeef0000")

    def test_100g_proxyjump_routing_for_rj45_down_nodes(self) -> None:
        spec_a = dtr.replica_a_100g_mgmt_spec()
        rank0 = spec_a.ranks[0]  # spark78 (pod head)
        rank2 = spec_a.ranks[2]  # spark7a
        rank3 = spec_a.ranks[3]  # spark7b (force_100g_mgmt=True, 10.10.205.31)

        # spark7b has force_100g_mgmt=True -> always routes via spark78 ProxyJump onto 10.10.205.31
        opts_7b, target_7b = dtr.build_rank_ssh_args(
            spec_a, rank3, reachability_fn=lambda ip: ip != "100.105.179.40"
        )
        self.assertEqual(target_7b, "spark7b@10.10.205.31")
        self.assertIn("ProxyJump=spark78@100.106.87.106", opts_7b)

        # Dynamic fallback: if spark7a's RJ45 drops mid-rollout, routes onto 10.10.205.30 via spark78
        opts_7a, target_7a = dtr.build_rank_ssh_args(
            spec_a, rank2, reachability_fn=lambda ip: ip == "100.106.87.106"
        )
        self.assertEqual(target_7a, "spark7a@10.10.205.30")
        self.assertIn("ProxyJump=spark78@100.106.87.106", opts_7a)

        # Healthy RJ45 node connects directly without ProxyJump
        opts_78, target_78 = dtr.build_rank_ssh_args(
            spec_a, rank0, reachability_fn=lambda ip: True
        )
        self.assertEqual(target_78, "spark78@100.106.87.106")
        self.assertFalse(any("ProxyJump=" in o for o in opts_78))

    def test_systemd_units_pin_weightd_and_residentd_to_same_runtime(self) -> None:
        wd_unit = dtr.render_weightd_systemd_unit("spark3a", rank_index=0)
        res_unit = dtr.render_residentd_systemd_unit("spark3a", "dsv41_flash_b", rank_index=0)
        api_unit = dtr.render_api_systemd_unit("spark3a", "dsv41_flash_b", api_port=8619)

        self.assertIn(
            "ExecStart=/home/spark3a/sparkpipe-runtime-1214/bin/sparkpipe_weightd",
            wd_unit,
        )
        self.assertIn(
            "Environment=LD_LIBRARY_PATH=/home/spark3a/sparkpipe-runtime-1214/lib:/home/spark3a/sparkpipe-runtime-1214/lib/runtime_libs",
            wd_unit,
        )
        self.assertIn(
            "Environment=LD_LIBRARY_PATH=/home/spark3a/tp4-lanes/dsv41_flash_b/root/lib:/home/spark3a/tp4-lanes/dsv41_flash_b/root/lib/runtime_libs",
            res_unit,
        )
        self.assertIn(
            "Environment=LD_LIBRARY_PATH=/home/spark3a/tp4-lanes/dsv41_flash_b/root/lib:/home/spark3a/tp4-lanes/dsv41_flash_b/root/lib/runtime_libs",
            api_unit,
        )
        self.assertIn("--port 8619", api_unit)

    def test_zero_raid_pack_path_fails_closed_with_exit_67(self) -> None:
        for bad in (
            "/mnt/cold-raid5/sparkdata/dsv41flash-1214.mxfp4.tp4/spark0/packs/rank0.spstage",
            "/mnt/dcraid5/dsv41/rank0.spstage",
            "/mnt/model-warm/dsv41/rank0.spstage",
            "/home/spark3a/sparkdata/../mnt/cold-raid5/rank0.spstage",
        ):
            with self.subTest(path=bad):
                with self.assertRaises(dtr.RaidPathError) as ctx:
                    dtr.validate_local_nvme_pack_path(bad)
                self.assertEqual(ctx.exception.exit_code, 67)

    def test_materialize_lane_root_preserves_existing_lane_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            home = Path(tmpd) / "spark3a"
            rt = home / "sparkpipe-runtime-1214"
            _populate_mock_runtime(rt, include_weightd=True)
            (rt / "SOURCE_COMMIT").write_text("abc123456\n", encoding="utf-8")

            pack_dir = home / "sparkdata" / "dsv41flash-1214.mxfp4.tp4"
            (pack_dir / "packs").mkdir(parents=True, exist_ok=True)
            (pack_dir / "packs" / "rank0.spstage").write_bytes(b"PACK")

            # Simulate existing real tokenizer.compiled in lane_root/tokenizer before materialization
            existing_tok_dir = home / "tp4-lanes" / "dsv41_flash_b" / "root" / "tokenizer"
            existing_tok_dir.mkdir(parents=True, exist_ok=True)
            (existing_tok_dir / "tokenizer.compiled").write_bytes(b"TOK_BYTES")

            spec = dtr.canonical_four_replica_specs()[0]
            info = dtr.materialize_lane_root(home, spec, rank_index=0, expected_commit="abc123456")
            lane_root = Path(info["lane_root"])
            self.assertTrue((pack_dir / "tokenizer" / "tokenizer.compiled").is_file())
            self.assertEqual((lane_root / "tokenizer" / "tokenizer.compiled").read_bytes(), b"TOK_BYTES")
            written_acfg = json.loads((lane_root / "config" / "adapter.json").read_text(encoding="utf-8"))
            self.assertEqual(written_acfg["taps"], {"entries": "o36,o37,o38", "stream": "10.10.201.201:7711", "rank": 0})

    def test_canonical_four_replicas_and_fleet2_router_update(self) -> None:
        specs_a = dtr.canonical_four_replica_specs(include_replica_a=True)
        self.assertEqual([s.lane_name for s in specs_a], [
            "dsv41_flash_a", "dsv41_flash_b", "dsv41_flash_c", "dsv41_flash_d"
        ])
        sample_fleet2 = {
            "fleet": "fleet2",
            "default_model": "deepseek-v4.1-flash",
            "models": [
                {
                    "id": "deepseek-v4.1-flash",
                    "aliases": ["dsv41-flash"],
                    "upstreams": ["http://127.0.0.1:18912", "http://127.0.0.1:18919"],
                },
                {"id": "ling-3.2-air", "upstreams": ["http://127.0.0.1:18910"]},
                {"id": "ling-3.0-flash-fin", "upstreams": ["http://127.0.0.1:18911"]},
                {"id": "ling-3.0-flash", "upstreams": ["http://127.0.0.1:18913"]},
            ],
        }
        updated = dtr.update_fleet2_router_config(sample_fleet2, specs_a)
        ds_entry = next(m for m in updated["models"] if m["id"] == "deepseek-v4.1-flash")
        self.assertEqual(
            ds_entry["upstreams"],
            [
                "http://127.0.0.1:18912",
                "http://127.0.0.1:18919",
                "http://127.0.0.1:18910",
                "http://127.0.0.1:18911",
            ],
        )
        # Port 18913 was NOT claimed when include_replica_a=True, so ling-3.0-flash remains intact
        model_ids = [m["id"] for m in updated["models"]]
        self.assertIn("ling-3.0-flash", model_ids)
        self.assertNotIn("ling-3.2-air", model_ids)


    def test_tcp_reachability_and_copy_runtime_entry_mutants(self) -> None:
        import socket
        self.assertFalse(dtr.is_tcp_reachable(""))
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            self.assertTrue(dtr.is_tcp_reachable("127.0.0.1", port=port, timeout_sec=0.5))
        finally:
            srv.close()
        self.assertFalse(dtr.is_tcp_reachable("127.0.0.1", port=port, timeout_sec=0.2))

        with tempfile.TemporaryDirectory() as tmpd:
            base = Path(tmpd)
            dtr._copy_runtime_entry(base / "missing_entry", base / "out_missing")
            self.assertFalse((base / "out_missing").exists())
            sdir = base / "srcdir"
            sdir.mkdir()
            (sdir / "k.cubin").write_bytes(b"CUBIN")
            dtr._copy_runtime_entry(sdir, base / "dstdir")
            self.assertEqual((base / "dstdir" / "k.cubin").read_bytes(), b"CUBIN")

        dep = dtr.render_tp4_deployment(dtr.replica_a_100g_mgmt_spec())
        self.assertEqual(dep["draft_server"]["host"], "172.30.0.36")
        self.assertEqual(dep["draft_server"]["port"], 7712)
        acfg = dtr.render_rank_adapter_config("spark78", 0, tap_stream="10.10.201.201:7711")
        self.assertEqual(acfg["taps"], {"entries": "o36,o37,o38", "stream": "10.10.201.201:7711", "rank": 0})


    def test_md09_ssh_host_key_pinning_and_atomic_lane_swap(self) -> None:
        spec_a = dtr.replica_a_100g_mgmt_spec()
        opts_direct, _ = dtr.build_rank_ssh_args(
            spec_a,
            spec_a.ranks[0],
            reachability_fn=lambda ip: True,
            known_hosts_file="/etc/ssh/sparkpipe_known_hosts",
        )
        self.assertIn("StrictHostKeyChecking=yes", opts_direct)
        self.assertNotIn("StrictHostKeyChecking=no", opts_direct)
        self.assertIn("UserKnownHostsFile=/etc/ssh/sparkpipe_known_hosts", opts_direct)

        opts_jump, _ = dtr.build_rank_ssh_args(
            spec_a,
            spec_a.ranks[3],
            reachability_fn=lambda ip: ip == "100.106.87.106",
            known_hosts_file="/etc/ssh/sparkpipe_known_hosts",
        )
        self.assertIn("StrictHostKeyChecking=yes", opts_jump)
        self.assertNotIn("StrictHostKeyChecking=no", opts_jump)
        self.assertIn("UserKnownHostsFile=/etc/ssh/sparkpipe_known_hosts", opts_jump)

        with self.assertRaises(dtr.RuntimeBundleError):
            dtr.build_rank_ssh_args(spec_a, spec_a.ranks[0], known_hosts_file="/dev/null")

        with tempfile.TemporaryDirectory() as tmpd:
            home = Path(tmpd) / "spark3a"
            rt = home / "sparkpipe-runtime-1214"
            _populate_mock_runtime(rt, include_weightd=True)
            kdir = rt / "lib" / "libdsv41_flash_tp4_serving_adapter.so.kernels"
            kdir.mkdir(parents=True, exist_ok=True)
            (kdir / "gen1.cubin").write_bytes(b"GEN1")
            (rt / "SOURCE_COMMIT").write_text("gen111\n", encoding="utf-8")

            pack_dir = home / "sparkdata" / "dsv41flash-1214.mxfp4.tp4"
            (pack_dir / "packs").mkdir(parents=True, exist_ok=True)
            (pack_dir / "packs" / "rank0.spstage").write_bytes(b"PACK")
            (pack_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
            (pack_dir / "tokenizer" / "tokenizer.compiled").write_bytes(b"TOK")

            spec = dtr.canonical_four_replica_specs()[0]
            info1 = dtr.materialize_lane_root(home, spec, rank_index=0, expected_commit="gen111")
            lane_root = Path(info1["lane_root"])
            self.assertTrue(lane_root.is_dir() and not lane_root.is_symlink())
            (lane_root / "kvsnapshot" / "snap0.bin").write_bytes(b"SNAP0")

            old_so_fd = (lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so").open("rb")
            old_cubin_fd = (lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so.kernels" / "gen1.cubin").open("rb")
            try:
                (rt / "lib" / "libdsv41_flash_tp4_serving_adapter.so").write_bytes(b"ELF_GEN2")
                (kdir / "gen1.cubin").unlink()
                (kdir / "gen2.cubin").write_bytes(b"GEN2")
                (rt / "SOURCE_COMMIT").write_text("gen222\n", encoding="utf-8")

                # Failed mid-rollout commit check leaves live lane_root completely untouched
                with self.assertRaises(dtr.RuntimeBundleError):
                    dtr.materialize_lane_root(home, spec, rank_index=0, expected_commit="wrong_sha")
                self.assertEqual((lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so").read_bytes(), b"ELF")

                # Atomic swap replaces directory tree without mutating open inodes in place and removes stale files
                dtr.materialize_lane_root(home, spec, rank_index=0, expected_commit="gen222")
                self.assertTrue(lane_root.is_dir() and not lane_root.is_symlink())
                self.assertEqual(old_so_fd.read(), b"ELF")
                self.assertEqual(old_cubin_fd.read(), b"GEN1")
                self.assertEqual((lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so").read_bytes(), b"ELF_GEN2")
                self.assertFalse((lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so.kernels" / "gen1.cubin").exists())
                self.assertEqual((lane_root / "lib" / "libdsv41_flash_tp4_serving_adapter.so.kernels" / "gen2.cubin").read_bytes(), b"GEN2")
                self.assertEqual((lane_root / "kvsnapshot" / "snap0.bin").read_bytes(), b"SNAP0")
                leftovers = [p.name for p in lane_root.parent.iterdir() if p.name != "root"]
                self.assertEqual(leftovers, [])
            finally:
                old_so_fd.close()
                old_cubin_fd.close()


if __name__ == "__main__":
    unittest.main()
