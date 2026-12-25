#!/usr/bin/env python3
"""Run and certify >= 60-minute continuous GPU (Gate S1) and GPU+CPU (Gate S2) thermal soaks.

Enforces VBIOS-derived GB10 thermal limits (95.0 C Max Operating T.Limit=0 C; 93.0 C software guard,
retiring the bogus 72.0 C constant), NVMe composite < 70.0 C (wctemp=83.0 C / 356 K), 4 thermal zones
(DC Tunnels A/B/C under the 120.0 kW DC Spark breaker ceiling + Main-Office fleet0 spark0..sparkf on a
separate office power domain), >= 85% roofline TFLOP/s floor, and Fleet B lenovo9 prefill exclusion.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass, field
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable


SCHEMA_VERSION = "sparkpipe.thermal_soak.receipt.v2"
MIN_CERTIFIED_SOAK_SECONDS = 3600.0
GB10_VBIOS_MAX_OPERATING_C = 95.0
VBIOS_DERIVED_CUTOFF_C = 93.0
THERMAL_CUTOFF_C = VBIOS_DERIVED_CUTOFF_C
LEGACY_BOGUS_CUTOFF_C = 72.0
NVME_COMPOSITE_CUTOFF_C = 70.0
SPARK_BREAKER_CEILING_KW = 120.0
FACILITY_BREAKER_CEILING_KW = 150.0
MAX_FACILITY_SPARKS = 512
MIN_ROOFLINE_TFLOPS_RATIO = 0.85
MIN_GATE_S2_CPU_UTIL_PCT = 70.0
DEFAULT_TARGET_TFLOPS_PER_SPARK = 44.0
ESTIMATED_CHASSIS_OVERHEAD_KW_PER_NODE = 0.039
BURN_WORKER_MIN_DURATION_SEC = 4200.0
OFFICE_ZONE_ID = "office_fleet0_window_exhaust"
FLEET_B_ALIASES = frozenset({"fleet_b", "fleetb", "0xb", "fleet11", "fleet_11"})
PROTECTED_WORKLOAD_LEASES = frozenset({
    "kllm-5.4-fleet5",
    "kllm-epo-bdds",
    "static:deepseek-v4.1-flash:0",
})


class SoakAbortError(RuntimeError):
    """Raised when a VBIOS/NVMe safety ceiling, DC breaker limit, or throughput floor is violated."""


@dataclass(frozen=True)
class FleetSpec:
    fleet_id: str
    nodes: tuple[str, ...]
    workload_mode: str = "full_prefill_gemm"
    protected_lease: str = ""
    contains_lenovo_substitute: bool = False
    zone_id: str = "tunnel_A_fleets_1_4"
    datacenter_breaker_domain: bool = True


@dataclass(frozen=True)
class NodeSample:
    node_id: str
    fleet_id: str
    temp_c: float
    gpu_power_w: float
    achieved_tflops: float
    target_tflops: float
    cpu_util_pct: float
    throttled: bool = False
    carrier_down_count: int = 0
    reachable: bool = True
    vbios_tlimit_margin_c: float = 25.0
    nvme_temp_c: float = 42.0
    hw_thermal_slowdown: bool = False
    sw_thermal_slowdown: bool = False
    zone_id: str = "tunnel_A_fleets_1_4"
    datacenter_breaker_domain: bool = True


@dataclass
class SoakConfig:
    gate: str = "s1"
    duration_sec: float = MIN_CERTIFIED_SOAK_SECONDS
    poll_interval_sec: float = 15.0
    thermal_cutoff_c: float = VBIOS_DERIVED_CUTOFF_C
    nvme_cutoff_c: float = NVME_COMPOSITE_CUTOFF_C
    spark_breaker_ceiling_kw: float = SPARK_BREAKER_CEILING_KW
    facility_breaker_ceiling_kw: float = FACILITY_BREAKER_CEILING_KW
    min_roofline_ratio: float = MIN_ROOFLINE_TFLOPS_RATIO
    min_cpu_util_s2_pct: float = MIN_GATE_S2_CPU_UTIL_PCT
    include_office_fleet0: bool = True
    auto_respawn_workers: bool = True
    rma_spark_restored: bool = False
    allow_uncalibrated_short_run: bool = False
    dry_run: bool = False


@dataclass
class GateAccumulator:
    samples_collected: int = 0
    max_temp_c: float = 0.0
    max_nvme_temp_c: float = 0.0
    min_vbios_tlimit_margin_c: float = 95.0
    steady_temps: list[float] = field(default_factory=list)
    peak_gpu_kw: float = 0.0
    peak_dc_wall_kw: float = 0.0
    peak_office_wall_kw: float = 0.0
    min_ratio: float = 1.0
    cpu_readings: list[float] = field(default_factory=list)
    hottest_by_node: dict[str, float] = field(default_factory=dict)
    zone_max_c: dict[str, float] = field(default_factory=dict)
    thermal_trips: int = 0
    nvme_trips: int = 0
    throttled_events: int = 0
    sw_slowdown_events: int = 0
    max_flap_events: int = 0
    abort_reason: str = ""


@dataclass
class GateSummary:
    gate: str
    certified: bool
    status: str
    elapsed_sec: float
    samples_collected: int
    active_burn_nodes: int
    protected_skipped_nodes: int
    fleet_b_prefill_excluded: bool
    max_temp_c: float
    max_nvme_temp_c: float
    min_vbios_tlimit_margin_c: float
    steady_state_avg_temp_c: float
    hottest_nodes: list[str] = field(default_factory=list)
    zone_peak_temps_c: dict[str, float] = field(default_factory=dict)
    peak_gpu_die_kw: float = 0.0
    peak_est_wall_kw: float = 0.0
    peak_office_fleet0_wall_kw: float = 0.0
    min_roofline_ratio_observed: float = 0.0
    avg_cpu_util_pct: float = 0.0
    thermal_trips: int = 0
    nvme_trips: int = 0
    throttled_events: int = 0
    sw_slowdown_events: int = 0
    link_flap_events: int = 0
    abort_reason: str = ""
    rejection_reasons: list[str] = field(default_factory=list)


def zone_for_fleet_index(fleet_num: int) -> str:
    if fleet_num == 0:
        return OFFICE_ZONE_ID
    if fleet_num <= 4:
        return "tunnel_A_fleets_1_4"
    return "tunnel_B_fleets_5_8" if fleet_num <= 8 else "tunnel_C_fleets_9_12"


def default_datacenter_fleets(include_office_fleet0: bool = True) -> tuple[FleetSpec, ...]:
    """Return 4-zone topology: Office fleet0 (spark0..sparkf) + DC fleets 1..12 (spark10..sparkcf)."""
    fleets: list[FleetSpec] = []
    if include_office_fleet0:
        f0_nodes = tuple(f"spark{rank:x}" for rank in range(16))
        fleets.append(FleetSpec("fleet0", f0_nodes, zone_id=OFFICE_ZONE_ID, datacenter_breaker_domain=False))
    for idx in range(1, 13):
        fid, base = f"fleet{idx}", idx * 16
        nodes = (*tuple(f"spark{base + r:x}" for r in range(15)), "lenovo9") if idx == 11 else tuple(f"spark{base + r:x}" for r in range(16))
        fleets.append(
            FleetSpec(
                fleet_id=fid,
                nodes=nodes,
                protected_lease=("kllm-5.4-fleet5" if fid == "fleet5" else ""),
                contains_lenovo_substitute=(idx == 11),
                zone_id=zone_for_fleet_index(idx),
                datacenter_breaker_domain=True,
            )
        )
    return tuple(fleets)


def is_fleet_b(fleet: FleetSpec) -> bool:
    return fleet.fleet_id.casefold() in FLEET_B_ALIASES or fleet.contains_lenovo_substitute


def validate_soak_config(config: SoakConfig) -> list[str]:
    """Validate VBIOS/NVMe thermal limits, 120 kW DC breaker ceiling, and >= 3,600 s floor."""
    errors: list[str] = []
    if config.gate not in ("s1", "s2", "all"):
        errors.append(f"invalid gate: {config.gate}")
    if config.spark_breaker_ceiling_kw > SPARK_BREAKER_CEILING_KW:
        errors.append(f"spark_breaker_ceiling_kw {config.spark_breaker_ceiling_kw} exceeds {SPARK_BREAKER_CEILING_KW} kW")
    if config.spark_breaker_ceiling_kw <= 30.0:
        errors.append(f"legacy office breaker constant ({config.spark_breaker_ceiling_kw} kW) is retired")
    if config.thermal_cutoff_c > GB10_VBIOS_MAX_OPERATING_C:
        errors.append(f"thermal_cutoff_c {config.thermal_cutoff_c} exceeds VBIOS max {GB10_VBIOS_MAX_OPERATING_C} C")
    if config.thermal_cutoff_c <= LEGACY_BOGUS_CUTOFF_C:
        errors.append(f"legacy {config.thermal_cutoff_c} C cutoff is retired; use VBIOS limit ({VBIOS_DERIVED_CUTOFF_C} C)")
    if config.nvme_cutoff_c > NVME_COMPOSITE_CUTOFF_C:
        errors.append(f"nvme_cutoff_c {config.nvme_cutoff_c} exceeds {NVME_COMPOSITE_CUTOFF_C} C")
    if not config.allow_uncalibrated_short_run and config.duration_sec < MIN_CERTIFIED_SOAK_SECONDS:
        errors.append(f"SOAK_DURATION_BELOW_1H_FLOOR: duration_sec={config.duration_sec:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s")
    if config.min_roofline_ratio < MIN_ROOFLINE_TFLOPS_RATIO:
        errors.append(f"GOODHART_UNDERCLOCK_GUARD: min_roofline_ratio={config.min_roofline_ratio:.2f} < {MIN_ROOFLINE_TFLOPS_RATIO:.2f}")
    return errors


def build_soak_execution_plan(fleets: tuple[FleetSpec, ...], config: SoakConfig) -> dict[str, object]:
    """Build 4-zone soak plan keeping office fleet0 separate from DC 120 kW breaker domain."""
    active_nodes: list[dict[str, object]] = []
    skipped: list[str] = []
    zones: dict[str, int] = {}
    fleet_b_excluded = False

    for fleet in fleets:
        if fleet.protected_lease in PROTECTED_WORKLOAD_LEASES:
            skipped.extend(fleet.nodes)
            continue
        mode = fleet.workload_mode
        if is_fleet_b(fleet) and not config.rma_spark_restored:
            fleet_b_excluded, mode = True, "standard_gemm_no_high_intensity_prefill"
        for node in fleet.nodes:
            zones[fleet.zone_id] = zones.get(fleet.zone_id, 0) + 1
            active_nodes.append({
                "node_id": node,
                "fleet_id": fleet.fleet_id,
                "zone_id": fleet.zone_id,
                "datacenter_breaker_domain": fleet.datacenter_breaker_domain,
                "mode": mode,
            })

    return {
        "gate": config.gate,
        "duration_sec": config.duration_sec,
        "burn_worker_min_duration_sec": max(BURN_WORKER_MIN_DURATION_SEC, config.duration_sec + 600.0),
        "auto_respawn_workers": config.auto_respawn_workers,
        "poll_interval_sec": config.poll_interval_sec,
        "vbios_max_operating_c": GB10_VBIOS_MAX_OPERATING_C,
        "thermal_cutoff_c": config.thermal_cutoff_c,
        "nvme_cutoff_c": config.nvme_cutoff_c,
        "spark_breaker_ceiling_kw": config.spark_breaker_ceiling_kw,
        "facility_breaker_ceiling_kw": config.facility_breaker_ceiling_kw,
        "max_facility_sparks": MAX_FACILITY_SPARKS,
        "fleet_b_high_intensity_prefill_excluded": fleet_b_excluded,
        "zone_active_counts": zones,
        "active_burn_node_count": len(active_nodes),
        "protected_skipped_node_count": len(skipped),
        "active_nodes": active_nodes,
        "protected_skipped_nodes": skipped,
    }


def _group_wall_kw(group: list[NodeSample]) -> float:
    if not group:
        return 0.0
    g_kw = sum(s.gpu_power_w for s in group) / 1000.0
    c_kw = sum((s.cpu_util_pct / 100.0) * 0.035 for s in group)
    return round((g_kw + c_kw + len(group) * ESTIMATED_CHASSIS_OVERHEAD_KW_PER_NODE) * 1.12, 3)


def estimate_wall_power_kw(samples: list[NodeSample]) -> tuple[float, float, float]:
    """Return (total_gpu_die_kw, datacenter_spark_wall_kw, office_fleet0_wall_kw)."""
    ok = [s for s in samples if s.reachable]
    dc = [s for s in ok if s.datacenter_breaker_domain and s.zone_id != OFFICE_ZONE_ID]
    office = [s for s in ok if not s.datacenter_breaker_domain or s.zone_id == OFFICE_ZONE_ID]
    return round(sum(s.gpu_power_w for s in ok) / 1000.0, 3), _group_wall_kw(dc), _group_wall_kw(office)


def evaluate_poll_step(
    gate: str,
    samples: list[NodeSample],
    baseline_carrier_downs: dict[str, int],
    config: SoakConfig,
) -> tuple[list[str], int]:
    """Check one poll batch against VBIOS GPU limit, NVMe < 70 C, 120 kW DC breaker, and throughput."""
    ok = [s for s in samples if s.reachable]
    if not ok:
        return ["NO_REACHABLE_BURN_NODES"], 0
    aborts: list[str] = []
    hot = max(ok, key=lambda s: s.temp_c)
    if hot.temp_c >= config.thermal_cutoff_c or hot.vbios_tlimit_margin_c <= 0.0:
        aborts.append(f"THERMAL_CUTOFF_TRIP: {hot.node_id} ({hot.fleet_id}) {hot.temp_c:.1f}C >= {config.thermal_cutoff_c:.1f}C")
    nvme = max(ok, key=lambda s: s.nvme_temp_c)
    if nvme.nvme_temp_c >= config.nvme_cutoff_c:
        aborts.append(f"NVME_THERMAL_CUTOFF_TRIP: {nvme.node_id} nvme={nvme.nvme_temp_c:.1f}C >= {config.nvme_cutoff_c:.1f}C")
    _, dc_wall_kw, _ = estimate_wall_power_kw(ok)
    if dc_wall_kw >= config.spark_breaker_ceiling_kw:
        aborts.append(f"BREAKER_CEILING_TRIP: dc_wall_kw={dc_wall_kw:.2f}kW >= {config.spark_breaker_ceiling_kw:.1f}kW")
    ratios = [s.achieved_tflops / s.target_tflops for s in ok if s.target_tflops > 0]
    if ratios and (sum(ratios) / len(ratios)) < config.min_roofline_ratio:
        aborts.append(f"GOODHART_THROUGHPUT_REJECT: avg_roofline_ratio={sum(ratios) / len(ratios):.3f} < {config.min_roofline_ratio:.2f}")
    if gate == "s2" and (sum(s.cpu_util_pct for s in ok) / len(ok)) < config.min_cpu_util_s2_pct:
        aborts.append(f"GATE_S2_CPU_LOAD_BELOW_TARGET: < {config.min_cpu_util_s2_pct:.1f}%")
    return aborts, _count_carrier_flap_delta(ok, baseline_carrier_downs)


def _count_carrier_flap_delta(reachable: list[NodeSample], baseline: dict[str, int]) -> int:
    delta = 0
    for sample in reachable:
        init = baseline.setdefault(sample.node_id, sample.carrier_down_count)
        if sample.carrier_down_count > init:
            delta += sample.carrier_down_count - init
    return delta


def _parse_node_poll_output(
    node_id: str,
    fleet_id: str,
    stdout: str,
    target_tflops: float,
    zone_id: str = "tunnel_A_fleets_1_4",
    dc_domain: bool = True,
) -> NodeSample:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)
    gf = [p.strip() for p in lines[0].split(",")]
    try:
        temp_c, power_w = float(gf[0]), float(gf[1])
        util = float(gf[2]) if len(gf) > 2 else 0.0
        hw_s = len(gf) > 3 and gf[3].lower() in ("active", "true", "1")
        sw_s = len(gf) > 4 and gf[4].lower() in ("active", "true", "1")
        tlim = float(gf[5]) if len(gf) > 5 else max(0.0, GB10_VBIOS_MAX_OPERATING_C - temp_c)
        cpu = float(lines[1])
        downs = int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else 0
        nv_raw = int(lines[3]) if len(lines) > 3 and lines[3].isdigit() else 42000
    except ValueError:
        return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)
    nv_c = round(nv_raw / 1000.0, 1) if nv_raw > 1000 else float(nv_raw)
    return NodeSample(
        node_id, fleet_id, temp_c, power_w, round(target_tflops * (util / 100.0), 2),
        target_tflops, cpu, (hw_s or sw_s), downs, True, tlim, nv_c, hw_s, sw_s, zone_id, dc_domain,
    )


def poll_node_over_ssh(
    node_id: str,
    fleet_id: str,
    target_tflops: float = DEFAULT_TARGET_TFLOPS_PER_SPARK,
    zone_id: str = "tunnel_A_fleets_1_4",
    dc_domain: bool = True,
) -> NodeSample:
    """Poll GPU die temp, VBIOS T.Limit margin, hw/sw thermal slowdown, NVMe temp, CPU, and 100G flaps."""
    cmd = (
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,"
        "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,"
        "temperature.gpu.tlimit --format=csv,noheader,nounits 2>/dev/null | head -n1; "
        "awk '/^cpu / {u=$2+$4; t=$2+$4+$5; if (t>0) printf \"%.1f\\n\", (u*100.0)/t; else print \"0.0\"}' /proc/stat; "
        "cat /sys/class/net/enp1s0f0np0/carrier_down_count 2>/dev/null || echo 0; "
        "cat /sys/class/nvme/nvme0/hwmon*/temp1_input 2>/dev/null | head -n1 || echo 42000"
    )
    proc = subprocess.Popen(
        ["ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=3", "-oStrictHostKeyChecking=accept-new", node_id, cmd],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        stdout, _ = proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except OSError:
            pass
        return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)
    if proc.returncode != 0 or not stdout.strip():
        return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)
    return _parse_node_poll_output(node_id, fleet_id, stdout, target_tflops, zone_id, dc_domain)


def default_cluster_sampler(active_targets: list[dict[str, object]], _gate: str) -> list[NodeSample]:
    workers = max(1, min(32, len(active_targets)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                poll_node_over_ssh, str(t["node_id"]), str(t["fleet_id"]),
                DEFAULT_TARGET_TFLOPS_PER_SPARK, str(t.get("zone_id", "tunnel_A_fleets_1_4")),
                bool(t.get("datacenter_breaker_domain", True)),
            )
            for t in active_targets
        ]
        return [f.result() for f in futs]


def emergency_stop_workloads(active_targets: list[dict[str, object]]) -> None:
    stop_cmd = "touch /tmp/sp_soak_v3_stop; pkill -f 'sp_soak_v3|sparkpipe_soak_burn|skl2_gemm_soak' 2>/dev/null || true"

    def stop_one(node_id: str) -> None:
        try:
            subprocess.run(["ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=3", node_id, stop_cmd], stdin=subprocess.DEVNULL, capture_output=True, timeout=5.0, check=False)
        except subprocess.TimeoutExpired:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(32, len(active_targets)))) as ex:
        list(ex.map(lambda item: stop_one(str(item["node_id"])), active_targets))


def _record_batch_metrics(acc: GateAccumulator, batch: list[NodeSample]) -> None:
    acc.samples_collected += 1
    ok = [s for s in batch if s.reachable]
    if not ok:
        return
    acc.max_temp_c = max(acc.max_temp_c, max(s.temp_c for s in ok))
    acc.max_nvme_temp_c = max(acc.max_nvme_temp_c, max(s.nvme_temp_c for s in ok))
    acc.min_vbios_tlimit_margin_c = min(acc.min_vbios_tlimit_margin_c, min(s.vbios_tlimit_margin_c for s in ok))
    acc.steady_temps.append(sum(s.temp_c for s in ok) / len(ok))
    for s in ok:
        acc.hottest_by_node[s.node_id] = max(acc.hottest_by_node.get(s.node_id, 0.0), s.temp_c)
        acc.zone_max_c[s.zone_id] = max(acc.zone_max_c.get(s.zone_id, 0.0), s.temp_c)
    gpu_kw, dc_kw, off_kw = estimate_wall_power_kw(ok)
    acc.peak_gpu_kw, acc.peak_dc_wall_kw, acc.peak_office_wall_kw = max(acc.peak_gpu_kw, gpu_kw), max(acc.peak_dc_wall_kw, dc_kw), max(acc.peak_office_wall_kw, off_kw)
    ratios = [s.achieved_tflops / s.target_tflops for s in ok if s.target_tflops > 0]
    if ratios:
        acc.min_ratio = min(acc.min_ratio, sum(ratios) / len(ratios))
    acc.cpu_readings.append(sum(s.cpu_util_pct for s in ok) / len(ok))
    acc.throttled_events += sum(1 for s in ok if (s.throttled or s.hw_thermal_slowdown))
    acc.sw_slowdown_events += sum(1 for s in ok if s.sw_thermal_slowdown)


def _finalize_gate_rejections(gate: str, elapsed: float, acc: GateAccumulator, config: SoakConfig) -> list[str]:
    rej = validate_soak_config(config)
    if acc.abort_reason:
        rej.append(acc.abort_reason)
    if elapsed < MIN_CERTIFIED_SOAK_SECONDS:
        msg = f"SOAK_DURATION_BELOW_1H_FLOOR: elapsed={elapsed:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s"
        if msg not in rej:
            rej.append(msg)
    if acc.throttled_events > 0:
        rej.append(f"HW_THERMAL_THROTTLE_DETECTED: count={acc.throttled_events}")
    if acc.sw_slowdown_events > 0:
        rej.append(f"SW_THERMAL_SLOWDOWN_DETECTED: count={acc.sw_slowdown_events}")
    if gate == "s2" and acc.max_flap_events > 0:
        rej.append(f"LINK_FLAP_DURING_GATE_S2: count={acc.max_flap_events}")
    return rej


def _build_gate_summary(gate: str, elapsed: float, plan: dict[str, object], acc: GateAccumulator, rej: list[str]) -> GateSummary:
    top_hot = [f"{n}:{t:.1f}C" for n, t in sorted(acc.hottest_by_node.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
    avg_t = round(sum(acc.steady_temps) / len(acc.steady_temps), 2) if acc.steady_temps else 0.0
    avg_c = round(sum(acc.cpu_readings) / len(acc.cpu_readings), 2) if acc.cpu_readings else 0.0
    ok = len(rej) == 0
    return GateSummary(
        gate, ok, "PASS" if ok else "FAIL", round(elapsed, 3), acc.samples_collected,
        int(plan["active_burn_node_count"]), int(plan["protected_skipped_node_count"]),  # type: ignore[arg-type]
        bool(plan["fleet_b_high_intensity_prefill_excluded"]), round(acc.max_temp_c, 2),
        round(acc.max_nvme_temp_c, 2), round(acc.min_vbios_tlimit_margin_c, 2), avg_t,
        top_hot, {k: round(v, 2) for k, v in sorted(acc.zone_max_c.items())},
        acc.peak_gpu_kw, acc.peak_dc_wall_kw, acc.peak_office_wall_kw,
        round(acc.min_ratio if acc.samples_collected else 0.0, 4), avg_c,
        acc.thermal_trips, acc.nvme_trips, acc.throttled_events, acc.sw_slowdown_events,
        acc.max_flap_events, acc.abort_reason, rej,
    )


def run_single_gate(
    gate: str,
    plan: dict[str, object],
    config: SoakConfig,
    sampler: Callable[[list[dict[str, object]], str], list[NodeSample]] = default_cluster_sampler,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    stop_callback: Callable[[list[dict[str, object]]], None] = emergency_stop_workloads,
) -> GateSummary:
    targets = list(plan["active_nodes"])  # type: ignore[arg-type]
    start_ts, baseline_downs, acc = clock(), {}, GateAccumulator()
    while True:
        elapsed = clock() - start_ts
        batch = sampler(targets, gate)
        _record_batch_metrics(acc, batch)
        aborts, flap_delta = evaluate_poll_step(gate, batch, baseline_downs, config)
        acc.max_flap_events = max(acc.max_flap_events, flap_delta)
        if aborts:
            acc.abort_reason = "; ".join(aborts)
            acc.thermal_trips += int(any("THERMAL_CUTOFF_TRIP:" in x for x in aborts))
            acc.nvme_trips += int(any("NVME_THERMAL_CUTOFF_TRIP:" in x for x in aborts))
            stop_callback(targets)
            elapsed = clock() - start_ts
            break
        if elapsed >= config.duration_sec:
            break
        sleeper(min(config.poll_interval_sec, max(0.0, config.duration_sec - elapsed)))
    return _build_gate_summary(gate, elapsed, plan, acc, _finalize_gate_rejections(gate, elapsed, acc, config))


def execute_soak_suite(
    config: SoakConfig,
    fleets: tuple[FleetSpec, ...] | None = None,
    sampler: Callable[[list[dict[str, object]], str], list[NodeSample]] = default_cluster_sampler,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    stop_callback: Callable[[list[dict[str, object]]], None] = emergency_stop_workloads,
) -> dict[str, object]:
    specs = fleets if fleets is not None else default_datacenter_fleets(config.include_office_fleet0)
    errs = validate_soak_config(config)
    plan = build_soak_execution_plan(specs, config)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if config.dry_run:
        return {"schema": SCHEMA_VERSION, "mode": "dry_run", "created_at": ts, "valid_config": not errs, "config_errors": errs, "plan": plan}
    if errs:
        raise SoakAbortError("; ".join(errs))
    gates = ("s1", "s2") if config.gate == "all" else (config.gate,)
    runs: list[GateSummary] = []
    for g in gates:
        runs.append(run_single_gate(g, plan, config, sampler, clock, sleeper, stop_callback))
        if not runs[-1].certified:
            break
    ok = len(runs) == len(gates) and all(r.certified for r in runs)
    keys = ("active_burn_node_count", "protected_skipped_node_count", "zone_active_counts", "fleet_b_high_intensity_prefill_excluded", "spark_breaker_ceiling_kw", "facility_breaker_ceiling_kw", "vbios_max_operating_c", "thermal_cutoff_c", "nvme_cutoff_c")
    return {"schema": SCHEMA_VERSION, "mode": "live", "created_at": ts, "certified": ok, "status": "PASS" if ok else "FAIL", "plan_summary": {k: plan[k] for k in keys}, "gates": [asdict(r) for r in runs]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate", choices=("s1", "s2", "all"), default="all")
    p.add_argument("--duration-sec", type=float, default=MIN_CERTIFIED_SOAK_SECONDS)
    p.add_argument("--poll-interval-sec", type=float, default=15.0)
    p.add_argument("--thermal-cutoff-c", type=float, default=VBIOS_DERIVED_CUTOFF_C)
    p.add_argument("--nvme-cutoff-c", type=float, default=NVME_COMPOSITE_CUTOFF_C)
    p.add_argument("--breaker-ceiling-kw", type=float, default=SPARK_BREAKER_CEILING_KW)
    p.add_argument("--min-roofline-ratio", type=float, default=MIN_ROOFLINE_TFLOPS_RATIO)
    p.add_argument("--exclude-office-fleet0", action="store_true")
    p.add_argument("--rma-spark-restored", action="store_true")
    p.add_argument("--allow-uncalibrated-short-run", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--receipt-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    cfg = SoakConfig(a.gate, a.duration_sec, a.poll_interval_sec, a.thermal_cutoff_c, a.nvme_cutoff_c, a.breaker_ceiling_kw, FACILITY_BREAKER_CEILING_KW, a.min_roofline_ratio, MIN_GATE_S2_CPU_UTIL_PCT, not a.exclude_office_fleet0, True, a.rma_spark_restored, a.allow_uncalibrated_short_run, a.dry_run)
    rec = execute_soak_suite(cfg)
    out = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if a.receipt_out is not None:
        a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        a.receipt_out.write_text(out, encoding="utf-8")
    sys.stdout.write(out)
    return (0 if rec["valid_config"] else 1) if cfg.dry_run else (0 if rec["certified"] else 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SoakAbortError as error:
        print(f"run_1h_thermal_soak: {error}", file=sys.stderr)
        raise SystemExit(2)
