#!/usr/bin/env python3
"""Unit and integration tests for Dynamic MCP Model Registry, Fleet Partition & RAIS 80."""
from __future__ import annotations

import http.client
import http.server
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_BIN = REPO_ROOT / "tools" / "agy-plugin-sparkpipe" / "bin"
sys.path.insert(0, str(PLUGIN_BIN))

import dynamic_mcp_registry as dmr  # noqa: E402
import sparkpipe_mcp as smcp  # noqa: E402


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class DynamicMcpFleetRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(1000.0)
        self.flap = dmr.LinkFlapMonitor(clock=self.clock, rejoin_cooldown_s=30.0)
        self.reg = dmr.DynamicMcpRegistry(
            repo_root=REPO_ROOT,
            flap_monitor=self.flap,
            clock=self.clock,
        )
        smcp.set_dynamic_registry(self.reg)

    def tearDown(self) -> None:
        smcp.set_dynamic_registry(None)

    def test_physical_telemetry_purges_legacy_constants(self) -> None:
        summary = self.reg.physical_telemetry_summary()
        self.assertEqual(summary["raw_spark_usd_per_hr"], 0.75)
        self.assertEqual(summary["spark_breaker_ceiling_watts"], 120_000)
        self.assertEqual(summary["facility_breaker_ceiling_watts"], 150_000)
        self.assertEqual(summary["max_electrical_sparks"], 512)
        self.assertEqual(summary["thermal_soak_cutoff_c"], 93.0)
        self.assertEqual(summary["mcp_preempt_sla_s"], 15.0)
        self.assertEqual(summary["nvme_swap_sla_s"], 30.0)
        self.assertTrue(summary["within_breaker_ceiling"])
        self.assertTrue(summary["within_thermal_cutoff"])
        self.assertEqual(summary["governing_spec"], "CENTAUR-KLLM-SPEC-6.0")

    def test_banned_kllm_v2_procrustes_rejected(self) -> None:
        with self.assertRaises(dmr.FleetPolicyError) as ctx:
            self.reg.reserve_fleets_for_job(
                job_id="bad-v2",
                owner="dev-a",
                architecture_tag="kllm_v2_procrustes_ridge_stitching",
            )
        self.assertIn("DEAD-END", str(ctx.exception))

    def test_zero_raid_in_inference_fails_closed_with_exit_67(self) -> None:
        for raid_path in (
            "/mnt/dcraid5/models/k31",
            "/mnt/dc-raid5/pack",
            "/mnt/cold-raid5/checkpoint",
            "/mnt/cold-raid6/archive",
            "/mnt/sneakerraid/stage",
            "/mnt/flychess/weights",
            "/mnt/model-warm/packs",
            "/sparkdata/../mnt/dcraid5/weights",
            "/var/tmp/non_sparkdata_weights",
        ):
            with self.subTest(path=raid_path):
                with self.assertRaises(dmr.RaidStorageViolationError) as ctx:
                    dmr.validate_inference_storage_path(raid_path)
                self.assertEqual(ctx.exception.exit_code, 67)
        self.assertEqual(
            dmr.validate_inference_storage_path("/sparkdata/packs/k31_pro.cells.tp16"),
            "/sparkdata/packs/k31_pro.cells.tp16",
        )

    def test_fleet0_dedicated_models_dev_and_quad5090_memcore_affinity(self) -> None:
        catalog = self.reg.list_live_models()
        part = catalog["partition_summary"]
        self.assertEqual(part["dedicated_models_dev_fleets"], 1)
        self.assertEqual(part["dedicated_models_dev_fleet_id"], "fleet0")
        self.assertEqual(part["quad5090_primary_dev_affinity"], "native_memcore")
        self.assertIn("hy4.1-flash-int4", part["quad5090_mcp_exposed_models"])

        fleet0_row = next(f for f in catalog["fleets"] if f["fleet_id"] == "fleet0")
        self.assertEqual(fleet0_row["primary_dev_affinity"], "dev-a")
        self.assertEqual(len(fleet0_row["nodes"]), 16)
        self.assertEqual(fleet0_row["nodes"][0], "spark0")
        self.assertEqual(fleet0_row["nodes"][-1], "sparkf")
        self.assertTrue(fleet0_row["models_dev_reservable"])
        self.assertFalse(fleet0_row["reservable"])

        # Non-models dev cannot steal fleet0
        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.reserve_fleets_for_job(
                job_id="steal-fleet0",
                owner="dev-b",
                preferred_fleets=["fleet0"],
            )

        # Dev A (models) CAN reserve and invoke fleet0 for onboarding & RAIS benchmarking
        res0 = self.reg.reserve_fleets_for_job(
            job_id="deva-mistral4-rais-bench",
            owner="dev-a",
            count=1,
            preferred_fleets=["fleet0"],
        )
        self.assertEqual(res0["fleets"], ["fleet0"])
        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.select_fleet_for_invocation(model="mistral-large-4", preferred_fleet="fleet0", owner="dev-b")
        route0 = self.reg.select_fleet_for_invocation(
            model="mistral-large-4",
            preferred_fleet="fleet0",
            owner="dev-a",
        )
        self.assertEqual(route0["selected_fleet"], "fleet0")
        self.assertEqual(route0["primary_dev_affinity"], "dev-a")
        self.reg.release_fleets("deva-mistral4-rais-bench")

        # Hy4.1-Flash-INT4 routes to quad5090_spine with native_memcore primary affinity
        hy_route = self.reg.select_fleet_for_invocation(model="hy4.1-flash-int4")
        self.assertEqual(hy_route["selected_fleet"], "quad5090_spine")
        self.assertEqual(hy_route["primary_dev_affinity"], "native_memcore")
        self.assertEqual(hy_route["endpoint_name"], "quad5090-hy41")

    def test_partition_protects_pinned_dsv41_bughunter_and_trainer_fleets(self) -> None:
        catalog = self.reg.list_live_models()
        part = catalog["partition_summary"]
        self.assertEqual(part["pinned_dsv41_assistant_fleets"], 1)
        self.assertEqual(part["pinned_bughunter_fleets"], 4)
        self.assertGreaterEqual(part["dynamic_reservable_fleets_available"], 7)

        for protected_id in (
            "fleet_dsv41_assist",
            "fleet_bughunter_1",
            "fleet_bughunter_4",
            "fleet5",
        ):
            with self.subTest(fleet=protected_id):
                with self.assertRaises(dmr.FleetPolicyError):
                    self.reg.reserve_fleets_for_job(
                        job_id=f"try-{protected_id}",
                        owner="dev-a",
                        count=1,
                        preferred_fleets=[protected_id],
                    )

        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.release_fleets("kllm-5.4-fleet5")

    def test_dynamic_reservation_and_sub_15s_serving_preemption(self) -> None:
        res = self.reg.reserve_fleets_for_job(
            job_id="kllm6-rollout-wave1",
            owner="dev-b",
            count=2,
            job_kind="kllm6_rollout",
            duration_s=1800.0,
            preferred_fleets=["fleet6", "fleet7"],
        )
        self.assertTrue(res["reserved"])
        self.assertEqual(res["fleets"], ["fleet6", "fleet7"])
        self.assertEqual(res["sparks_reserved"], 32)
        self.assertEqual(res["cost_floor_usd_hr"], 24.0)
        self.assertTrue(res["preemptible_for_serving"])

        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.release_fleets(
                "kllm6-rollout-wave1",
                preempt_for_serving=True,
                simulated_preempt_s=16.5,
            )

        rel = self.reg.release_fleets(
            "kllm6-rollout-wave1",
            preempt_for_serving=True,
            simulated_preempt_s=3.2,
        )
        self.assertTrue(rel["released"])
        self.assertTrue(rel["within_preempt_sla"])
        self.assertEqual(rel["fleets"], ["fleet6", "fleet7"])

        self.reg.reserve_fleets_for_job(
            job_id="kllm6-learner-pod1",
            owner="dev-c",
            count=1,
            job_kind="kllm6_learner",
            preferred_fleets=["fleet6"],
        )
        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.release_fleets("kllm6-learner-pod1", preempt_for_serving=True)

        with self.assertRaises(dmr.FleetPolicyError):
            self.reg.reserve_fleets_for_job(
                job_id="short-soak",
                owner="dev-e",
                job_kind="thermal_soak",
                duration_s=900.0,
            )

    def test_fleet_b_lenovo9_excludes_high_intensity_prefill(self) -> None:
        rerouted = self.reg.select_fleet_for_invocation(
            model="qwen3.8-27b-fp8",
            workload_class="long_context_prefill",
            prompt_tokens=131_072,
            preferred_fleet="fleet_b",
        )
        self.assertNotEqual(rerouted["selected_fleet"], "fleet_b")
        self.assertEqual(rerouted["rerouted_from"], "fleet_b")
        self.assertFalse(rerouted["lenovo_bridge"])

        decode_ok = self.reg.select_fleet_for_invocation(
            model="qwen3.8-27b-fp8",
            workload_class="decode_heavy",
            prompt_tokens=8192,
            preferred_fleet="fleet_b",
        )
        self.assertEqual(decode_ok["selected_fleet"], "fleet_b")
        self.assertIsNone(decode_ok["rerouted_from"])

        spec_ok = self.reg.select_fleet_for_invocation(
            model="qwen3.8-27b-fp8",
            workload_class="long_context_prefill",
            prompt_tokens=65_536,
            preferred_fleet="fleet_b",
            speculative_verify=True,
        )
        self.assertEqual(spec_ok["selected_fleet"], "fleet_b")

    def test_hourly_100g_link_flap_subsecond_drain_and_ring_rejoin(self) -> None:
        evt = self.flap.record_link_drop("spark28", "fleet1", simulated_drain_s=0.14)
        self.assertTrue(evt["drained"])
        self.assertTrue(evt["within_subsecond_sla"])
        self.assertEqual(evt["flaps_last_hour"], 1)

        failover = self.reg.select_fleet_for_invocation(
            model="kimi-k3.1-pro",
            preferred_fleet="fleet1",
        )
        self.assertNotEqual(failover["selected_fleet"], "fleet1")
        self.assertEqual(failover["rerouted_from"], "fleet1")

        self.clock.advance(10.0)
        early = self.flap.attempt_ring_rejoin("spark28")
        self.assertFalse(early["rejoined"])
        self.assertEqual(early["status"], "cooldown_active")

        self.clock.advance(25.0)
        rejoined = self.flap.attempt_ring_rejoin("spark28", storage_path="/sparkdata/packs")
        self.assertTrue(rejoined["rejoined"])
        restored = self.reg.select_fleet_for_invocation(
            model="kimi-k3.1-pro",
            preferred_fleet="fleet1",
        )
        self.assertEqual(restored["selected_fleet"], "fleet1")

    def test_dual_plane_200g_staging_and_rais_leverage_plan(self) -> None:
        fabric = self.reg.load_fabric_profile()
        self.assertEqual(fabric["intra_pod_per_spark_gbps"], 200)
        self.assertEqual(fabric["inter_pod_spine_gbps"], 400)
        self.assertEqual(fabric["extra_100g_spine_ports"]["omen5090"], 0)
        self.assertIn("TP16_DUAL_200G", fabric["staged_collective_modes"])
        self.assertIn("EP32_400G_SPINE", fabric["staged_collective_modes"])

        self.assertEqual(
            dmr.compute_advisory_rais_core_v2(50.0, ("novel_prose", "code", "rewrite")),
            50.0,
        )
        self.assertEqual(
            dmr.compute_advisory_rais_core_v2(50.0, ("novel_prose", "code")),
            44.0,
        )

        plan = self.reg.get_rais_leverage_plan()
        self.assertEqual(plan["targets"]["fleet_average_rais_target"], 80.0)
        self.assertEqual(plan["models_dev_bench_fleet"]["fleet_id"], "fleet0")
        self.assertEqual(len(plan["highest_leverage_actions"]), 3)
        if (REPO_ROOT / "model_contracts").is_dir():
            self.assertGreaterEqual(
                plan["current_advisory"]["total_authoritative_contracts"], 47
            )

    def test_mcp_jsonrpc_stdio_and_streamable_http_end_to_end(self) -> None:
        list_reply = smcp.handle_mcp_request(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/list"}
        )
        self.assertIsNotNone(list_reply)
        tool_names = {t["name"] for t in list_reply["result"]["tools"]}
        for expected in (
            "sparkpipe_status",
            "sparkpipe_ask",
            "list_live_models",
            "invoke_fleet_model",
            "reserve_fleets_for_job",
            "release_fleets",
            "get_rais_leverage_plan",
            "memcore_batch_check_and_upsert",
        ):
            self.assertIn(expected, tool_names)

        srv = smcp.create_mcp_http_server("127.0.0.1", 0)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            conn.request("GET", "/health")
            h_resp = conn.getresponse()
            h_body = json.loads(h_resp.read().decode("utf-8"))
            self.assertEqual(h_resp.status, 200)
            self.assertEqual(h_body["tools"], 16)

            rpc_req = {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "invoke_fleet_model",
                    "arguments": {
                        "prompt": "Audit prefill splice",
                        "model": "qwen3.8-27b-fp8",
                        "workload_class": "long_context_prefill",
                        "prompt_tokens": 90000,
                        "preferred_fleet": "fleet_b",
                        "dry_run": True,
                    },
                },
            }
            conn.request(
                "POST",
                "/mcp",
                body=json.dumps(rpc_req).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r_resp = conn.getresponse()
            r_body = json.loads(r_resp.read().decode("utf-8"))
            self.assertEqual(r_resp.status, 200)
            self.assertFalse(r_body["result"]["isError"])
            decision = json.loads(r_body["result"]["content"][0]["text"])
            self.assertEqual(decision["rerouted_from"], "fleet_b")
            self.assertNotEqual(decision["selected_fleet"], "fleet_b")
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_scheduler_http_lease_sync(self) -> None:
        seen: list[tuple[str, str, dict]] = []

        class MockSchedHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                raw = json.dumps({"resident": ["qwen3.8-max"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                seen.append(("POST", self.path, payload))
                raw = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_DELETE(self) -> None:
                seen.append(("DELETE", self.path, {}))
                raw = json.dumps({"released": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class ThreadedSrv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = ThreadedSrv(("127.0.0.1", 0), MockSchedHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                reg = dmr.DynamicMcpRegistry(
                    repo_root=Path(tmpd),
                    clock=self.clock,
                    scheduler_url=f"http://127.0.0.1:{port}",
                )
                live = reg.list_live_models(probe_scheduler=True)
                self.assertEqual(live["live_scheduler_status"]["http_status"], 200)
                res = reg.reserve_fleets_for_job(
                    job_id="sched-sync-1",
                    owner="dev-a",
                    count=1,
                    preferred_fleets=["fleet6"],
                    sync_scheduler=True,
                )
                self.assertEqual(res["scheduler_sync"][0]["http_status"], 200)
                rel = reg.release_fleets("sched-sync-1", sync_scheduler=True)
                self.assertEqual(rel["scheduler_sync"]["http_status"], 200)
                self.assertEqual(seen[0][0], "POST")
                self.assertEqual(seen[1][0], "DELETE")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
