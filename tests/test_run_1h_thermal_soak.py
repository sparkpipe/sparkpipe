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
            SOAK.FleetSpec("fleet1", ("spark10", "spark11"), zone_id="tunnel_A_fleets_1_4", datacenter_breaker_domain=True),
            SOAK.FleetSpec("fleet5", ("spark50", "spark51"), protected_lease="kllm-5.4-fleet5", zone_id="tunnel_B_fleets_5_8"),
            SOAK.FleetSpec("fleet11", ("sparkb0", "lenovo9"), contains_lenovo_substitute=True, zone_id="tunnel_C_fleets_9_12"),
        )

    def test_vbios_and_nvme_limits_retire_bogus_72c_and_30kw_constants(self) -> None:
        self.assertEqual(SOAK.MIN_CERTIFIED_SOAK_SECONDS, 3600.0)
        self.assertEqual(SOAK.GB10_VBIOS_MAX_OPERATING_C, 95.0)
        self.assertEqual(SOAK.VBIOS_DERIVED_CUTOFF_C, 93.0)
        self.assertEqual(SOAK.NVME_COMPOSITE_CUTOFF_C, 70.0)
        self.assertEqual(SOAK.SPARK_BREAKER_CEILING_KW, 120.0)
        self.assertEqual(SOAK.FACILITY_BREAKER_CEILING_KW, 150.0)

        bad_72c = SOAK.SoakConfig(thermal_cutoff_c=72.0)
        self.assertTrue(any("72.0 C cutoff is retired" in item for item in SOAK.validate_soak_config(bad_72c)))

        bad_30kw = SOAK.SoakConfig(spark_breaker_ceiling_kw=30.0)
        self.assertTrue(any("retired" in item for item in SOAK.validate_soak_config(bad_30kw)))

        bad_46s = SOAK.SoakConfig(duration_sec=46.0)
        self.assertTrue(any("SOAK_DURATION_BELOW_1H_FLOOR" in item for item in SOAK.validate_soak_config(bad_46s)))

    def test_plan_includes_4_zones_separates_office_fleet0_and_protects_fleet5(self) -> None:
        fleets = SOAK.default_datacenter_fleets(include_office_fleet0=True)
        plan = SOAK.build_soak_execution_plan(fleets, SOAK.SoakConfig(rma_spark_restored=False))
        self.assertTrue(plan["fleet_b_high_intensity_prefill_excluded"])
        self.assertEqual(plan["active_burn_node_count"], 192)
        self.assertEqual(plan["protected_skipped_node_count"], 16)
        self.assertEqual(
            plan["zone_active_counts"],
            {
                "office_fleet0_window_exhaust": 16,
                "tunnel_A_fleets_1_4": 64,
                "tunnel_B_fleets_5_8": 48,
                "tunnel_C_fleets_9_12": 64,
            },
        )
        modes = {row["node_id"]: row for row in plan["active_nodes"]}
        self.assertFalse(modes["spark0"]["datacenter_breaker_domain"])
        self.assertTrue(modes["spark10"]["datacenter_breaker_domain"])
        self.assertEqual(modes["lenovo9"]["mode"], "standard_gemm_no_high_intensity_prefill")

    def test_healthy_78c_gpu_never_falsely_sheds_and_office_fleet0_excluded_from_dc_breaker(self) -> None:
        clock = FakeClock()
        stopped: list[int] = []

        def warm_healthy_sampler(targets: list[dict[str, object]], gate: str) -> list[object]:
            cpu_pct = 82.0 if gate == "s2" else 18.0
            return [
                SOAK.NodeSample(
                    node_id=str(item["node_id"]),
                    fleet_id=str(item["fleet_id"]),
                    temp_c=78.5,  # Above bogus 72 C, comfortably 16.5 C below 95 C VBIOS limit
                    gpu_power_w=76.0,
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
                    temp_c=(93.4 if (clock.now >= 45.0 and item["node_id"] == "spark10") else 76.0),
                    gpu_power_w=78.0,
                    achieved_tflops=41.0,
                    target_tflops=44.0,
                    cpu_util_pct=25.0,
                    vbios_tlimit_margin_c=(1.6 if (clock.now >= 45.0 and item["node_id"] == "spark10") else 19.0),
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
                    str(t["node_id"]), str(t["fleet_id"]), 74.0, 75.0, 41.0, 44.0, 20.0,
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
                    gpu_power_w=75.0,
                    achieved_tflops=40.0,
                    target_tflops=44.0,
                    cpu_util_pct=80.0,
                    carrier_down_count=(1 if (step["n"] > 2 and item["node_id"] == "spark10") else 0),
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

    def test_cli_dry_run_writes_valid_4zone_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "dry_run_receipt.json"
            rc = SOAK.main(["--gate", "all", "--duration-sec", "3600", "--dry-run", "--receipt-out", str(out_file)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry_run")
            self.assertTrue(payload["valid_config"])
            self.assertEqual(payload["plan"]["thermal_cutoff_c"], 93.0)
            self.assertEqual(payload["plan"]["nvme_cutoff_c"], 70.0)
            self.assertEqual(payload["plan"]["spark_breaker_ceiling_kw"], 120.0)
            self.assertEqual(payload["plan"]["active_burn_node_count"], 192)
            self.assertEqual(payload["plan"]["protected_skipped_node_count"], 16)


if __name__ == "__main__":
    unittest.main()
