import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "fleet" / "run_1h_thermal_soak.py"
SPEC = importlib.util.spec_from_file_location("run_1h_thermal_soak", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
SOAK = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SOAK
SPEC.loader.exec_module(SOAK)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


class ThermalSoakTest(unittest.TestCase):
    def sample_fleets(self) -> tuple[object, ...]:
        return (
            SOAK.FleetSpec("fleet0", ("spark0", "spark1"), zone_id=SOAK.OFFICE_ZONE_ID, datacenter_breaker_domain=False),
            SOAK.FleetSpec("fleet1", ("spark1e", "spark1c"), zone_id="pod_1_2", datacenter_breaker_domain=True),
            SOAK.FleetSpec("fleet5", ("spark52", "spark70"), protected_lease="kllm-5.4-fleet5", zone_id="pod_5_6"),
            SOAK.FleetSpec("fleet11", ("sparkb3", "lenovo9"), contains_lenovo_substitute=True, zone_id="pod_b_c"),
        )

    def test_vbios_nvme_and_thermal_review_wall_power_model(self) -> None:
        self.assertEqual(SOAK.MIN_CERTIFIED_SOAK_SECONDS, 3600.0)
        self.assertEqual(SOAK.GB10_VBIOS_MAX_OPERATING_C, 95.0)
        self.assertEqual(SOAK.VBIOS_DERIVED_CUTOFF_C, 93.0)
        self.assertEqual(SOAK.NVME_COMPOSITE_CUTOFF_C, 70.0)
        self.assertEqual(SOAK.SPARK_BREAKER_CEILING_KW, 120.0)
        self.assertEqual(SOAK.FACILITY_BREAKER_CEILING_KW, 150.0)

        full_soak_w = SOAK.estimate_node_wall_power_w(99.0, 100.0)
        self.assertGreaterEqual(full_soak_w, 200.0)
        self.assertLessEqual(full_soak_w, 220.0)
        gpu_only_w = SOAK.estimate_node_wall_power_w(100.0, 18.0)
        self.assertGreaterEqual(gpu_only_w, 145.0)
        self.assertLessEqual(gpu_only_w, 160.0)

        bad_72c = SOAK.SoakConfig(thermal_cutoff_c=72.0)
        self.assertTrue(any("72.0 C cutoff is retired" in item for item in SOAK.validate_soak_config(bad_72c)))

        bad_30kw = SOAK.SoakConfig(spark_breaker_ceiling_kw=30.0)
        self.assertTrue(any("retired" in item for item in SOAK.validate_soak_config(bad_30kw)))

        bad_46s = SOAK.SoakConfig(duration_sec=46.0)
        self.assertTrue(any("SOAK_DURATION_BELOW_1H_FLOOR" in item for item in SOAK.validate_soak_config(bad_46s)))

    def test_physical_switch_topology_places_swapped_sparks_and_lenovos_without_hex_prefixes(self) -> None:
        pol = SOAK._pol
        self.assertEqual(pol.PLACEMENT_AUTHORITY, "physical_switch_and_table_lldp")
        self.assertNotIn("hex_range", json.dumps(pol.OPS_POLICY))

        self.assertEqual(pol.classify_spark_node("spark78")["fleet"], "fleet12")
        self.assertEqual(pol.classify_spark_node("spark78")["pod_id"], "pod_b_c")
        self.assertEqual(pol.classify_spark_node("spark78")["leaf_switch"], "ciscoc")

        self.assertEqual(pol.classify_spark_node("spark9b")["fleet"], "fleet6")
        self.assertEqual(pol.classify_spark_node("spark9b")["pod_id"], "pod_5_6")
        self.assertEqual(pol.classify_spark_node("spark9b")["leaf_switch"], "ciscob")

        self.assertEqual(pol.classify_spark_node("spark9a")["fleet"], "fleet11")
        self.assertEqual(pol.classify_spark_node("spark9a")["pod_id"], "pod_b_c")

        self.assertEqual(pol.classify_spark_node("spark10")["fleet"], "fleet3")
        self.assertEqual(pol.classify_spark_node("spark10")["pod_id"], "pod_3_4")
        self.assertEqual(pol.classify_spark_node("spark50")["fleet"], "fleet3")
        self.assertEqual(pol.classify_spark_node("spark6d")["fleet"], "fleet4")
        self.assertEqual(pol.classify_spark_node("spark70")["fleet"], "fleet5")
        self.assertEqual(pol.classify_spark_node("cube-04fc")["host"], "sparkc0")
        self.assertEqual(pol.classify_spark_node("cube-04fc")["pod_id"], "pod_b_c")

        moved = pol.classify_spark_node("spark20", leaf_switch="ciscoc", leaf_port="Ethernet1/31")
        self.assertEqual((moved["fleet"], moved["pod_id"]), ("fleet12", "pod_b_c"))

        for l_host in ("lenovo7", "lenovo8", "lenovo9"):
            l_cls = pol.classify_spark_node(l_host, leaf_switch="ciscod", leaf_port="Ethernet1/31")
            self.assertEqual(l_cls["pod_id"], "pod_b_c")
            self.assertEqual(l_cls["zone_id"], "pod_b_c")

        with self.assertRaises(ValueError):
            pol.classify_spark_node("spark4d")
        with self.assertRaises(KeyError):
            pol.classify_spark_node("sparkff")

    def test_plan_models_single_hot_tunnel_6_pods_separates_office_fleet0_and_protects_physical_fleet5(self) -> None:
        fleets = SOAK.default_datacenter_fleets(include_office_fleet0=True)
        plan = SOAK.build_soak_execution_plan(fleets, SOAK.SoakConfig(rma_spark_restored=False))
        self.assertTrue(plan["fleet_b_high_intensity_prefill_excluded"])
        self.assertEqual(plan["datacenter_tunnel_id"], "single_hot_tunnel")
        self.assertIn("Fleet 1+2 | Fleet 3+4 || Fleet 5+6 | Fleet 7+8 || Fleet 9+A | Fleet B+C", plan["datacenter_tunnel_layout"])
        self.assertEqual(plan["nvrm_skl2_workload"]["dim"], 4096)
        self.assertEqual(plan["nvrm_skl2_workload"]["async_queues"], 2)
        self.assertEqual(plan["nvrm_skl2_workload"]["working_set_slots"], 4)
        self.assertEqual(plan["nvrm_skl2_workload"]["kernel"], "qwen_bf16_dense_mma_128x64")
        self.assertEqual(plan["active_burn_node_count"], 193)
        self.assertEqual(plan["protected_skipped_node_count"], 16)
        self.assertIn("spark70", plan["protected_skipped_nodes"])
        self.assertNotIn("spark50", plan["protected_skipped_nodes"])
        self.assertEqual(
            plan["pod_active_counts"],
            {
                "pod_1_2": 32,
                "pod_3_4": 32,
                "pod_5_6": 16,
                "pod_7_8": 31,
                "pod_9_a": 32,
                "pod_b_c": 34,
            },
        )
        self.assertEqual(
            plan["zone_active_counts"],
            {
                "office_fleet0_window_exhaust": 16,
                "pod_1_2": 32,
                "pod_3_4": 32,
                "pod_5_6": 16,
                "pod_7_8": 31,
                "pod_9_a": 32,
                "pod_b_c": 34,
            },
        )
        modes = {row["node_id"]: row for row in plan["active_nodes"]}
        self.assertFalse(modes["spark0"]["datacenter_breaker_domain"])
        self.assertIsNone(modes["spark0"]["tunnel_id"])
        self.assertTrue(modes["spark1e"]["datacenter_breaker_domain"])
        self.assertEqual(modes["spark1e"]["zone_id"], "pod_1_2")
        self.assertEqual(modes["spark10"]["zone_id"], "pod_3_4")
        self.assertEqual(modes["spark78"]["zone_id"], "pod_b_c")
        self.assertEqual(modes["spark9b"]["zone_id"], "pod_5_6")
        for l_host in ("lenovo7", "lenovo8", "lenovo9"):
            self.assertEqual(modes[l_host]["zone_id"], "pod_b_c")
        self.assertEqual(modes["lenovo9"]["mode"], "standard_gemm_no_high_intensity_prefill")

    def test_healthy_78c_gpu_never_falsely_sheds_and_office_fleet0_excluded_from_dc_breaker(self) -> None:
        clock = FakeClock()
        stopped: list[int] = []

        def warm_healthy_sampler(targets: list[dict[str, object]], gate: str) -> list[object]:
            cpu_pct = 98.0 if gate == "s2" else 18.0
            return [
                SOAK.NodeSample(
                    node_id=str(item["node_id"]),
                    fleet_id=str(item["fleet_id"]),
                    temp_c=78.5,
                    gpu_power_w=96.0,
                    achieved_tflops=40.8,
                    target_tflops=44.0,
                    cpu_util_pct=cpu_pct,
                    vbios_tlimit_margin_c=16.5,
                    nvme_temp_c=54.0,
                    zone_id=str(item["zone_id"]),
                    datacenter_breaker_domain=bool(item["datacenter_breaker_domain"]),
                )
                for item in targets
            ]

        receipt = SOAK.execute_soak_suite(
            SOAK.SoakConfig(gate="all", duration_sec=3600.0, poll_interval_sec=600.0),
            fleets=self.sample_fleets(),
            sampler=warm_healthy_sampler,
            clock=clock,
            sleeper=clock.sleep,
            stop_callback=lambda targets: stopped.append(len(targets)),
        )
        self.assertTrue(receipt["certified"], receipt)
        self.assertEqual(stopped, [])
        for gate_result in receipt["gates"]:
            self.assertGreaterEqual(gate_result["elapsed_sec"], 3600.0)
            self.assertEqual(gate_result["max_temp_c"], 78.5)
            self.assertEqual(gate_result["max_nvme_temp_c"], 54.0)
            self.assertGreater(gate_result["peak_office_fleet0_wall_kw"], 0.0)
            self.assertLess(gate_result["peak_est_wall_kw"], 120.0)

    def test_vbios_cutoff_or_nvme_70c_cutoff_aborts_and_stops_workloads(self) -> None:
        clock = FakeClock()
        stopped: list[int] = []

        def vbios_overheat_sampler(targets: list[dict[str, object]], _gate: str) -> list[object]:
            return [
                SOAK.NodeSample(
                    node_id=str(item["node_id"]),
                    fleet_id=str(item["fleet_id"]),
                    temp_c=(93.4 if (clock.now >= 45.0 and item["node_id"] == "spark1e") else 76.0),
                    gpu_power_w=95.0,
                    achieved_tflops=41.0,
                    target_tflops=44.0,
                    cpu_util_pct=25.0,
                    vbios_tlimit_margin_c=(1.6 if (clock.now >= 45.0 and item["node_id"] == "spark1e") else 19.0),
                    nvme_temp_c=55.0,
                    zone_id=str(item["zone_id"]),
                    datacenter_breaker_domain=bool(item["datacenter_breaker_domain"]),
                )
                for item in targets
            ]

        receipt = SOAK.execute_soak_suite(
            SOAK.SoakConfig(gate="s1", duration_sec=3600.0, poll_interval_sec=45.0),
            fleets=self.sample_fleets(),
            sampler=vbios_overheat_sampler,
            clock=clock,
            sleeper=clock.sleep,
            stop_callback=lambda targets: stopped.append(len(targets)),
        )
        self.assertFalse(receipt["certified"])
        self.assertEqual(stopped, [6])
        self.assertEqual(receipt["gates"][0]["thermal_trips"], 1)
        self.assertIn("THERMAL_CUTOFF_TRIP", receipt["gates"][0]["abort_reason"])

        clock2 = FakeClock()
        nvme_receipt = SOAK.execute_soak_suite(
            SOAK.SoakConfig(gate="s1", duration_sec=3600.0, poll_interval_sec=45.0),
            fleets=self.sample_fleets(),
            sampler=lambda targets, _g: [
                SOAK.NodeSample(
                    str(t["node_id"]), str(t["fleet_id"]), 74.0, 92.0, 41.0, 44.0, 20.0,
                    nvme_temp_c=71.2, zone_id=str(t["zone_id"]), datacenter_breaker_domain=bool(t["datacenter_breaker_domain"]),
                )
                for t in targets
            ],
            clock=clock2,
            sleeper=clock2.sleep,
            stop_callback=lambda _t: None,
        )
        self.assertFalse(nvme_receipt["certified"])
        self.assertEqual(nvme_receipt["gates"][0]["nvme_trips"], 1)
        self.assertIn("NVME_THERMAL_CUTOFF_TRIP", nvme_receipt["gates"][0]["abort_reason"])

    def test_goodhart_underclocking_and_gate_s2_low_cpu_and_link_flaps_are_rejected(self) -> None:
        clock = FakeClock()
        receipt = SOAK.execute_soak_suite(
            SOAK.SoakConfig(gate="s1", duration_sec=3600.0, poll_interval_sec=600.0),
            fleets=self.sample_fleets(),
            sampler=lambda targets, _g: [
                SOAK.NodeSample(str(t["node_id"]), str(t["fleet_id"]), 52.0, 35.0, 22.0, 44.0, 85.0)
                for t in targets
            ],
            clock=clock,
            sleeper=clock.sleep,
            stop_callback=lambda _t: None,
        )
        self.assertFalse(receipt["certified"])
        self.assertIn("GOODHART_THROUGHPUT_REJECT", receipt["gates"][0]["abort_reason"])

        clock2 = FakeClock()
        step = {"n": 0}

        def flapping_s2_sampler(targets: list[dict[str, object]], _gate: str) -> list[object]:
            step["n"] += 1
            return [
                SOAK.NodeSample(
                    node_id=str(item["node_id"]),
                    fleet_id=str(item["fleet_id"]),
                    temp_c=75.0,
                    gpu_power_w=95.0,
                    achieved_tflops=40.0,
                    target_tflops=44.0,
                    cpu_util_pct=80.0,
                    carrier_down_count=(1 if (step["n"] > 2 and item["node_id"] == "spark1e") else 0),
                )
                for item in targets
            ]

        receipt2 = SOAK.execute_soak_suite(
            SOAK.SoakConfig(gate="s2", duration_sec=3600.0, poll_interval_sec=1200.0),
            fleets=self.sample_fleets(),
            sampler=flapping_s2_sampler,
            clock=clock2,
            sleeper=clock2.sleep,
            stop_callback=lambda _t: None,
        )
        self.assertFalse(receipt2["certified"])
        self.assertEqual(receipt2["gates"][0]["link_flap_events"], 1)
        self.assertTrue(any("LINK_FLAP_DURING_GATE_S2" in r for r in receipt2["gates"][0]["rejection_reasons"]))

    def test_cli_dry_run_writes_valid_single_tunnel_6pod_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "dry_run_receipt.json"
            rc = SOAK.main(["--gate", "all", "--duration-sec", "3600", "--dry-run", "--receipt-out", str(out_file)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry_run")
            self.assertTrue(payload["valid_config"])
            self.assertEqual(payload["plan"]["datacenter_tunnel_id"], "single_hot_tunnel")
            self.assertEqual(payload["plan"]["thermal_cutoff_c"], 93.0)
            self.assertEqual(payload["plan"]["nvme_cutoff_c"], 70.0)
            self.assertEqual(payload["plan"]["spark_breaker_ceiling_kw"], 120.0)
            self.assertEqual(payload["plan"]["active_burn_node_count"], 193)
            self.assertEqual(payload["plan"]["protected_skipped_node_count"], 16)


    def test_axiom001_ops_hardware_policy_single_source(self) -> None:
        raw = json.loads((ROOT / "tools" / "fleet" / "ops_hardware_policy.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["schema"], "sparkpipe.ops_hardware_policy.v3")
        retired = ("tunnel_A_fleets_1_4", "tunnel_B_fleets_5_8", "tunnel_C_fleets_9_12")
        for rel in ("tools/fleet/ops_hardware_policy.json", "tools/fleet/ops_hardware_policy.py", "tools/fleet/run_1h_thermal_soak.py"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            for bad in retired:
                self.assertNotIn(bad, txt)
        forbidden = {93.0, 72.0, 83.0, 2200, 120.0, 120}
        import ast as _ast
        for rel in ("tools/fleet/run_1h_thermal_soak.py", "tools/devcycle/ds4_spark_brickproof.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            mod = _ast.parse(src, filename=rel)
            hits = [
                n.value for n in _ast.walk(mod)
                if isinstance(n, _ast.Constant) and (
                    (isinstance(n.value, (int, float)) and not isinstance(n.value, bool) and n.value in forbidden)
                    or (isinstance(n.value, str) and n.value == "lenovo9")
                )
            ]
            self.assertEqual(hits, [], f"Duplicate literal(s) in {rel}: {hits}")


if __name__ == "__main__":
    unittest.main()
