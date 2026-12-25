#!/usr/bin/env python3
import argparse, concurrent.futures, datetime, json, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops_hardware_policy as _pol
from ops_hardware_policy import (
    FACILITY_BREAKER_CEILING_KW, GB10_VBIOS_MAX_OPERATING_C, MIN_CERTIFIED_SOAK_SECONDS,
    MIN_GATE_S2_CPU_UTIL_PCT, MIN_ROOFLINE_TFLOPS_RATIO, NVME_COMPOSITE_CUTOFF_C,
    OFFICE_ZONE_ID, PODS_ORDER, SPARK_BREAKER_CEILING_KW, VBIOS_DERIVED_CUTOFF_C,
    estimate_node_wall_power_w,
)

SCHEMA_VERSION = "sparkpipe.thermal_soak.receipt.v2"
_DC_POD0 = PODS_ORDER[0]
_SSH_BASE = ("ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=3")


class SoakAbortError(RuntimeError):
    pass


@dataclass(frozen=True)
class FleetSpec:
    fleet_id: str
    nodes: tuple
    workload_mode: str = "full_prefill_gemm"
    protected_lease: str = ""
    contains_lenovo_substitute: bool = False
    zone_id: str = _DC_POD0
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
    zone_id: str = _DC_POD0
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


def default_datacenter_fleets(include_office_fleet0=True):
    res = []
    for idx in range(0 if include_office_fleet0 else 1, 13):
        fid = f"fleet{idx}"
        fm = _pol.PHYSICAL_FLEETS[fid]
        zid = fm["zone"]
        sparks = [sp for sp in fm["sparks"].split() if sp not in _pol.PENDING_OOBE_KEY_DROP_NODES]
        hlps = [h for h, hm in sorted(_pol.DC_LENOVO_TABLE_HELPERS.items()) if hm["fleet"] == fid]
        res.append(FleetSpec(fid, tuple(sparks + hlps), protected_lease=fm.get("protected_lease", ""), contains_lenovo_substitute=any(h in _pol.EXCLUDED_HIGH_INTENSITY_PREFILL_NODES for h in hlps), zone_id=zid, datacenter_breaker_domain=(zid != OFFICE_ZONE_ID)))
    return tuple(res)


def is_fleet_b(fleet):
    return fleet.fleet_id.casefold() in _pol.FLEET_B_ALIASES or fleet.contains_lenovo_substitute


def validate_soak_config(config):
    retired_kw = _pol.OPS_POLICY["electrical"]["retired_office_breaker_kw"]
    return [
        msg for bad, msg in (
            (config.gate not in ("s1", "s2", "all"), f"invalid gate: {config.gate}"),
            (config.spark_breaker_ceiling_kw > SPARK_BREAKER_CEILING_KW, f"spark_breaker_ceiling_kw {config.spark_breaker_ceiling_kw} exceeds {SPARK_BREAKER_CEILING_KW} kW"),
            (config.spark_breaker_ceiling_kw <= retired_kw, f"legacy office breaker constant ({config.spark_breaker_ceiling_kw} kW) is retired"),
            (config.thermal_cutoff_c > GB10_VBIOS_MAX_OPERATING_C, f"thermal_cutoff_c {config.thermal_cutoff_c} exceeds VBIOS max {GB10_VBIOS_MAX_OPERATING_C} C"),
            (config.thermal_cutoff_c <= _pol.LEGACY_BOGUS_CUTOFF_C, f"legacy {config.thermal_cutoff_c} C cutoff is retired; use VBIOS limit ({VBIOS_DERIVED_CUTOFF_C} C)"),
            (config.nvme_cutoff_c > NVME_COMPOSITE_CUTOFF_C, f"nvme_cutoff_c {config.nvme_cutoff_c} exceeds {NVME_COMPOSITE_CUTOFF_C} C"),
            (not config.allow_uncalibrated_short_run and config.duration_sec < MIN_CERTIFIED_SOAK_SECONDS, f"SOAK_DURATION_BELOW_1H_FLOOR: duration_sec={config.duration_sec:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s"),
            (config.min_roofline_ratio < MIN_ROOFLINE_TFLOPS_RATIO, f"GOODHART_UNDERCLOCK_GUARD: min_roofline_ratio={config.min_roofline_ratio:.2f} < {MIN_ROOFLINE_TFLOPS_RATIO:.2f}"),
        ) if bad
    ]


def build_soak_execution_plan(fleets, config):
    active, skipped, zones, pods, fb_excl = [], [], {}, {}, False
    for fleet in fleets:
        if fleet.protected_lease in _pol.PROTECTED_WORKLOAD_LEASES:
            skipped.extend(fleet.nodes)
            continue
        mode = fleet.workload_mode
        if is_fleet_b(fleet) and not config.rma_spark_restored:
            fb_excl, mode = True, "standard_gemm_no_high_intensity_prefill"
        dc = fleet.datacenter_breaker_domain and fleet.zone_id != OFFICE_ZONE_ID
        for node in fleet.nodes:
            zones[fleet.zone_id] = zones.get(fleet.zone_id, 0) + 1
            if dc:
                pods[fleet.zone_id] = pods.get(fleet.zone_id, 0) + 1
            active.append({"node_id": node, "fleet_id": fleet.fleet_id, "zone_id": fleet.zone_id, "tunnel_id": _pol.DATACENTER_TUNNEL_ID if dc else None, "datacenter_breaker_domain": fleet.datacenter_breaker_domain, "mode": mode})
    base = {k: getattr(config, k) for k in ("gate", "duration_sec", "auto_respawn_workers", "poll_interval_sec", "thermal_cutoff_c", "nvme_cutoff_c", "spark_breaker_ceiling_kw", "facility_breaker_ceiling_kw")}
    return {
        **base, "burn_worker_min_duration_sec": max(_pol.BURN_WORKER_MIN_DURATION_SEC, config.duration_sec + 600.0),
        "vbios_max_operating_c": GB10_VBIOS_MAX_OPERATING_C, "max_facility_sparks": _pol.MAX_FACILITY_SPARKS,
        "datacenter_tunnel_id": _pol.DATACENTER_TUNNEL_ID, "datacenter_tunnel_layout": _pol.DATACENTER_TUNNEL_LAYOUT,
        "nvrm_skl2_workload": dict(_pol.NVRM_SKL2_WORKLOAD), "fleet_b_high_intensity_prefill_excluded": fb_excl,
        "pod_active_counts": pods, "zone_active_counts": zones, "active_burn_node_count": len(active),
        "protected_skipped_node_count": len(skipped), "active_nodes": active, "protected_skipped_nodes": skipped,
    }


def _group_wall_kw(group):
    return round(sum(estimate_node_wall_power_w(smp.gpu_power_w, smp.cpu_util_pct) for smp in group) / 1000.0, 3)


def estimate_wall_power_kw(samples):
    ok = [smp for smp in samples if smp.reachable]
    dc = [smp for smp in ok if smp.datacenter_breaker_domain and smp.zone_id != OFFICE_ZONE_ID]
    off = [smp for smp in ok if not smp.datacenter_breaker_domain or smp.zone_id == OFFICE_ZONE_ID]
    return round(sum(smp.gpu_power_w for smp in ok) / 1000.0, 3), _group_wall_kw(dc), _group_wall_kw(off)


def evaluate_poll_step(gate, samples, baseline_carrier_downs, config):
    ok = [smp for smp in samples if smp.reachable]
    if not ok:
        return ["NO_REACHABLE_BURN_NODES"], 0
    hot, nvme = max(ok, key=lambda smp: smp.temp_c), max(ok, key=lambda smp: smp.nvme_temp_c)
    _, dc_kw, _ = estimate_wall_power_kw(ok)
    ratios = [smp.achieved_tflops / smp.target_tflops for smp in ok if smp.target_tflops > 0]
    avg_r = (sum(ratios) / len(ratios)) if ratios else 1.0
    aborts = [
        msg for bad, msg in (
            (hot.temp_c >= config.thermal_cutoff_c or hot.vbios_tlimit_margin_c <= 0.0, f"THERMAL_CUTOFF_TRIP: {hot.node_id} ({hot.fleet_id}) {hot.temp_c:.1f}C >= {config.thermal_cutoff_c:.1f}C"),
            (nvme.nvme_temp_c >= config.nvme_cutoff_c, f"NVME_THERMAL_CUTOFF_TRIP: {nvme.node_id} nvme={nvme.nvme_temp_c:.1f}C >= {config.nvme_cutoff_c:.1f}C"),
            (dc_kw >= config.spark_breaker_ceiling_kw, f"BREAKER_CEILING_TRIP: dc_wall_kw={dc_kw:.2f}kW >= {config.spark_breaker_ceiling_kw:.1f}kW"),
            (bool(ratios) and avg_r < config.min_roofline_ratio, f"GOODHART_THROUGHPUT_REJECT: avg_roofline_ratio={avg_r:.3f} < {config.min_roofline_ratio:.2f}"),
            (gate == "s2" and (sum(smp.cpu_util_pct for smp in ok) / len(ok)) < config.min_cpu_util_s2_pct, f"GATE_S2_CPU_LOAD_BELOW_TARGET: < {config.min_cpu_util_s2_pct:.1f}%"),
        ) if bad
    ]
    return aborts, sum(max(0, smp.carrier_down_count - baseline_carrier_downs.setdefault(smp.node_id, smp.carrier_down_count)) for smp in ok)


def _dead_sample(node_id, fleet_id, target_tflops, zone_id, dc_domain):
    return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)


def _parse_node_poll_output(node_id, fleet_id, stdout, target_tflops, zone_id=_DC_POD0, dc_domain=True):
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        return _dead_sample(node_id, fleet_id, target_tflops, zone_id, dc_domain)
    cols = [part.strip() for part in lines[0].split(",")]
    try:
        temp_c, power_w = float(cols[0]), float(cols[1])
        util = float(cols[2]) if len(cols) > 2 else 0.0
        hw_s = len(cols) > 3 and cols[3].lower() in ("active", "true", "1")
        sw_s = len(cols) > 4 and cols[4].lower() in ("active", "true", "1")
        tlim = float(cols[5]) if len(cols) > 5 else max(0.0, GB10_VBIOS_MAX_OPERATING_C - temp_c)
        cpu = float(lines[1])
        downs = int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else 0
        nv_raw = int(lines[3]) if len(lines) > 3 and lines[3].isdigit() else 42000
    except ValueError:
        return _dead_sample(node_id, fleet_id, target_tflops, zone_id, dc_domain)
    nv_c = round(nv_raw / 1000.0, 1) if nv_raw > 1000 else float(nv_raw)
    return NodeSample(node_id, fleet_id, temp_c, power_w, round(target_tflops * (util / 100.0), 2), target_tflops, cpu, (hw_s or sw_s), downs, True, tlim, nv_c, hw_s, sw_s, zone_id, dc_domain)


def poll_node_over_ssh(node_id, fleet_id, target_tflops=_pol.DEFAULT_TARGET_TFLOPS_PER_SPARK, zone_id=_DC_POD0, dc_domain=True):
    cmd = (
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks_event_reasons.hw_thermal_slowdown,"
        "clocks_event_reasons.sw_thermal_slowdown,temperature.gpu.tlimit --format=csv,noheader,nounits 2>/dev/null | head -n1; "
        "awk '/^cpu / {u=$2+$4; t=$2+$4+$5; if (t>0) printf \"%.1f\\n\", (u*100.0)/t; else print \"0.0\"}' /proc/stat; "
        "cat /sys/class/net/enp1s0f0np0/carrier_down_count 2>/dev/null || echo 0; "
        "cat /sys/class/nvme/nvme0/hwmon*/temp1_input 2>/dev/null | head -n1 || echo 42000"
    )
    try:
        res = subprocess.run([*_SSH_BASE, "-oStrictHostKeyChecking=accept-new", node_id, cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5.0)
    except subprocess.TimeoutExpired:
        return _dead_sample(node_id, fleet_id, target_tflops, zone_id, dc_domain)
    return _dead_sample(node_id, fleet_id, target_tflops, zone_id, dc_domain) if (res.returncode != 0 or not res.stdout.strip()) else _parse_node_poll_output(node_id, fleet_id, res.stdout, target_tflops, zone_id, dc_domain)


def default_cluster_sampler(active_targets, _gate):
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, len(active_targets) or 1)) as pool:
        return list(pool.map(lambda tgt: poll_node_over_ssh(tgt["node_id"], tgt["fleet_id"], _pol.DEFAULT_TARGET_TFLOPS_PER_SPARK, tgt["zone_id"], tgt["datacenter_breaker_domain"]), active_targets))


def emergency_stop_workloads(active_targets):
    stop_cmd = "touch /tmp/sp_soak_v3_stop; pkill -f '/tmp/sp_nvrm_soak_|sp_soak_v3|sparkpipe_soak_burn|skl2_gemm_soak' 2>/dev/null || true"

    def stop_one(item):
        try:
            subprocess.run([*_SSH_BASE, item["node_id"], stop_cmd], stdin=subprocess.DEVNULL, capture_output=True, timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, len(active_targets) or 1)) as pool:
        list(pool.map(stop_one, active_targets))


def _record_batch_metrics(acc, batch):
    acc.samples_collected += 1
    ok = [smp for smp in batch if smp.reachable]
    if not ok:
        return
    acc.max_temp_c, acc.max_nvme_temp_c = max(acc.max_temp_c, max(smp.temp_c for smp in ok)), max(acc.max_nvme_temp_c, max(smp.nvme_temp_c for smp in ok))
    acc.min_vbios_tlimit_margin_c = min(acc.min_vbios_tlimit_margin_c, min(smp.vbios_tlimit_margin_c for smp in ok))
    acc.steady_temps.append(sum(smp.temp_c for smp in ok) / len(ok))
    for smp in ok:
        acc.hottest_by_node[smp.node_id] = max(acc.hottest_by_node.get(smp.node_id, 0.0), smp.temp_c)
        acc.zone_max_c[smp.zone_id] = max(acc.zone_max_c.get(smp.zone_id, 0.0), smp.temp_c)
    gpu_kw, dc_kw, off_kw = estimate_wall_power_kw(ok)
    acc.peak_gpu_kw, acc.peak_dc_wall_kw, acc.peak_office_wall_kw = max(acc.peak_gpu_kw, gpu_kw), max(acc.peak_dc_wall_kw, dc_kw), max(acc.peak_office_wall_kw, off_kw)
    ratios = [smp.achieved_tflops / smp.target_tflops for smp in ok if smp.target_tflops > 0]
    if ratios:
        acc.min_ratio = min(acc.min_ratio, sum(ratios) / len(ratios))
    acc.cpu_readings.append(sum(smp.cpu_util_pct for smp in ok) / len(ok))
    acc.throttled_events += sum(1 for smp in ok if (smp.throttled or smp.hw_thermal_slowdown))
    acc.sw_slowdown_events += sum(1 for smp in ok if smp.sw_thermal_slowdown)


def _finalize_gate_rejections(gate, elapsed, acc, config):
    rej = validate_soak_config(config)
    if acc.abort_reason:
        rej.append(acc.abort_reason)
    if elapsed < MIN_CERTIFIED_SOAK_SECONDS:
        msg = f"SOAK_DURATION_BELOW_1H_FLOOR: elapsed={elapsed:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s"
        if msg not in rej:
            rej.append(msg)
    for bad, msg in ((acc.throttled_events > 0, f"HW_THERMAL_THROTTLE_DETECTED: count={acc.throttled_events}"), (acc.sw_slowdown_events > 0, f"SW_THERMAL_SLOWDOWN_DETECTED: count={acc.sw_slowdown_events}"), (gate == "s2" and acc.max_flap_events > 0, f"LINK_FLAP_DURING_GATE_S2: count={acc.max_flap_events}")):
        if bad:
            rej.append(msg)
    return rej


def _new_acc():
    return SimpleNamespace(samples_collected=0, max_temp_c=0.0, max_nvme_temp_c=0.0, min_vbios_tlimit_margin_c=GB10_VBIOS_MAX_OPERATING_C, steady_temps=[], peak_gpu_kw=0.0, peak_dc_wall_kw=0.0, peak_office_wall_kw=0.0, min_ratio=1.0, cpu_readings=[], hottest_by_node={}, zone_max_c={}, thermal_trips=0, nvme_trips=0, throttled_events=0, sw_slowdown_events=0, max_flap_events=0, abort_reason="")


def _build_gate_summary(gate, elapsed, plan, acc, rej):
    top_hot = [f"{nd}:{tp:.1f}C" for nd, tp in sorted(acc.hottest_by_node.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
    ok = not rej
    return {
        "gate": gate, "certified": ok, "status": "PASS" if ok else "FAIL", "elapsed_sec": round(elapsed, 3),
        "samples_collected": acc.samples_collected, "active_burn_nodes": plan["active_burn_node_count"],
        "protected_skipped_nodes": plan["protected_skipped_node_count"],
        "fleet_b_prefill_excluded": plan["fleet_b_high_intensity_prefill_excluded"],
        "max_temp_c": round(acc.max_temp_c, 2), "max_nvme_temp_c": round(acc.max_nvme_temp_c, 2),
        "min_vbios_tlimit_margin_c": round(acc.min_vbios_tlimit_margin_c, 2),
        "steady_state_avg_temp_c": round(sum(acc.steady_temps) / len(acc.steady_temps), 2) if acc.steady_temps else 0.0,
        "hottest_nodes": top_hot, "zone_peak_temps_c": {zn: round(vl, 2) for zn, vl in sorted(acc.zone_max_c.items())},
        "peak_gpu_die_kw": acc.peak_gpu_kw, "peak_est_wall_kw": acc.peak_dc_wall_kw,
        "peak_office_fleet0_wall_kw": acc.peak_office_wall_kw,
        "min_roofline_ratio_observed": round(acc.min_ratio if acc.samples_collected else 0.0, 4),
        "avg_cpu_util_pct": round(sum(acc.cpu_readings) / len(acc.cpu_readings), 2) if acc.cpu_readings else 0.0,
        "thermal_trips": acc.thermal_trips, "nvme_trips": acc.nvme_trips,
        "throttled_events": acc.throttled_events, "sw_slowdown_events": acc.sw_slowdown_events,
        "link_flap_events": acc.max_flap_events, "abort_reason": acc.abort_reason, "rejection_reasons": rej,
    }


def run_single_gate(gate, plan, config, sampler=default_cluster_sampler, clock=time.monotonic, sleeper=time.sleep, stop_callback=emergency_stop_workloads):
    targets, start_ts, base_downs, acc = list(plan["active_nodes"]), clock(), {}, _new_acc()
    while True:
        elapsed = clock() - start_ts
        batch = sampler(targets, gate)
        _record_batch_metrics(acc, batch)
        aborts, flap_delta = evaluate_poll_step(gate, batch, base_downs, config)
        acc.max_flap_events = max(acc.max_flap_events, flap_delta)
        if aborts:
            acc.abort_reason = "; ".join(aborts)
            acc.thermal_trips += int(any("THERMAL_CUTOFF_TRIP:" in item for item in aborts))
            acc.nvme_trips += int(any("NVME_THERMAL_CUTOFF_TRIP:" in item for item in aborts))
            stop_callback(targets)
            elapsed = clock() - start_ts
            break
        if elapsed >= config.duration_sec:
            break
        sleeper(min(config.poll_interval_sec, max(0.0, config.duration_sec - elapsed)))
    return _build_gate_summary(gate, elapsed, plan, acc, _finalize_gate_rejections(gate, elapsed, acc, config))


def execute_soak_suite(config, fleets=None, sampler=default_cluster_sampler, clock=time.monotonic, sleeper=time.sleep, stop_callback=emergency_stop_workloads):
    specs = fleets if fleets is not None else default_datacenter_fleets(config.include_office_fleet0)
    errs, plan = validate_soak_config(config), build_soak_execution_plan(specs, config)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if config.dry_run:
        return {"schema": SCHEMA_VERSION, "mode": "dry_run", "created_at": ts, "valid_config": not errs, "config_errors": errs, "plan": plan}
    if errs:
        raise SoakAbortError("; ".join(errs))
    gates = ("s1", "s2") if config.gate == "all" else (config.gate,)
    runs = []
    for gid in gates:
        runs.append(run_single_gate(gid, plan, config, sampler, clock, sleeper, stop_callback))
        if not runs[-1]["certified"]:
            break
    ok = len(runs) == len(gates) and all(run["certified"] for run in runs)
    keys = ("active_burn_node_count", "protected_skipped_node_count", "datacenter_tunnel_id", "pod_active_counts", "zone_active_counts", "nvrm_skl2_workload", "fleet_b_high_intensity_prefill_excluded", "spark_breaker_ceiling_kw", "facility_breaker_ceiling_kw", "vbios_max_operating_c", "thermal_cutoff_c", "nvme_cutoff_c")
    return {"schema": SCHEMA_VERSION, "mode": "live", "created_at": ts, "certified": ok, "status": "PASS" if ok else "FAIL", "plan_summary": {key: plan[key] for key in keys}, "gates": runs}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", choices=("s1", "s2", "all"), default="all")
    for flag, dflt in (("--duration-sec", MIN_CERTIFIED_SOAK_SECONDS), ("--poll-interval-sec", 15.0), ("--thermal-cutoff-c", VBIOS_DERIVED_CUTOFF_C), ("--nvme-cutoff-c", NVME_COMPOSITE_CUTOFF_C), ("--breaker-ceiling-kw", SPARK_BREAKER_CEILING_KW), ("--min-roofline-ratio", MIN_ROOFLINE_TFLOPS_RATIO)):
        parser.add_argument(flag, type=float, default=dflt)
    for flag in ("--exclude-office-fleet0", "--rma-spark-restored", "--allow-uncalibrated-short-run", "--dry-run"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--receipt-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = SoakConfig(args.gate, args.duration_sec, args.poll_interval_sec, args.thermal_cutoff_c, args.nvme_cutoff_c, args.breaker_ceiling_kw, FACILITY_BREAKER_CEILING_KW, args.min_roofline_ratio, MIN_GATE_S2_CPU_UTIL_PCT, not args.exclude_office_fleet0, True, args.rma_spark_restored, args.allow_uncalibrated_short_run, args.dry_run)
    rec = execute_soak_suite(cfg)
    out = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if args.receipt_out is not None:
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(out, encoding="utf-8")
    sys.stdout.write(out)
    return (0 if rec["valid_config"] else 1) if cfg.dry_run else (0 if rec["certified"] else 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SoakAbortError as error:
        print(f"run_1h_thermal_soak: {error}", file=sys.stderr)
        raise SystemExit(2)
