#!/usr/bin/env python3
import argparse, concurrent.futures, json, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path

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
_ACTIVE_FLAGS = ("active", "true", "1")


class SoakAbortError(RuntimeError):
    pass


def _mean(vals, fallback=0.0):
    return sum(vals) / len(vals) if vals else fallback


def _ratios(ok):
    return [s.achieved_tflops / s.target_tflops for s in ok if s.target_tflops > 0]


def _pmap(fn, items):
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, len(items) or 1)) as pool:
        return list(pool.map(fn, items))


def _ssh_run(args):
    try:
        return subprocess.run([*_SSH_BASE, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5.0)
    except subprocess.TimeoutExpired:
        return None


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


def default_datacenter_fleets(include_office_fleet0=True, lldp_by_host=None):
    by_fid = {f"fleet{i}": [] for i in range(13)}
    for fid, fm in _pol.PHYSICAL_FLEETS.items():
        for sp in fm["sparks"].split():
            if sp not in _pol.PENDING_OOBE_KEY_DROP_NODES:
                by_fid[_pol.classify_spark_node(sp, lldp_neighbors=lldp_by_host.get(sp))["fleet"] if lldp_by_host else fid].append(sp)
    res = []
    for idx in range(0 if include_office_fleet0 else 1, 13):
        fid = f"fleet{idx}"
        fm, zid = _pol.PHYSICAL_FLEETS[fid], _pol.PHYSICAL_FLEETS[fid]["zone"]
        hlps = [h for h, hm in sorted(_pol.DC_LENOVO_TABLE_HELPERS.items()) if hm["fleet"] == fid]
        res.append(FleetSpec(fid, tuple(by_fid[fid] + hlps), protected_lease=fm.get("protected_lease", ""), contains_lenovo_substitute=any(h in _pol.EXCLUDED_HIGH_INTENSITY_PREFILL_NODES for h in hlps), zone_id=zid, datacenter_breaker_domain=zid != OFFICE_ZONE_ID))
    return tuple(res)


def is_fleet_b(fleet):
    return fleet.fleet_id.casefold() in _pol.FLEET_B_ALIASES or fleet.contains_lenovo_substitute


def validate_soak_config(c):
    rkw = _pol.OPS_POLICY["electrical"]["retired_office_breaker_kw"]
    return [
        m for bad, m in (
            (c.gate not in ("s1", "s2", "all"), f"invalid gate: {c.gate}"),
            (c.spark_breaker_ceiling_kw > SPARK_BREAKER_CEILING_KW, f"spark_breaker_ceiling_kw {c.spark_breaker_ceiling_kw} exceeds {SPARK_BREAKER_CEILING_KW} kW"),
            (c.spark_breaker_ceiling_kw <= rkw, f"legacy office breaker constant ({c.spark_breaker_ceiling_kw} kW) is retired"),
            (c.thermal_cutoff_c > GB10_VBIOS_MAX_OPERATING_C, f"thermal_cutoff_c {c.thermal_cutoff_c} exceeds VBIOS max {GB10_VBIOS_MAX_OPERATING_C} C"),
            (c.thermal_cutoff_c <= _pol.LEGACY_BOGUS_CUTOFF_C, f"legacy {c.thermal_cutoff_c} C cutoff is retired; use VBIOS limit ({VBIOS_DERIVED_CUTOFF_C} C)"),
            (c.nvme_cutoff_c > NVME_COMPOSITE_CUTOFF_C, f"nvme_cutoff_c {c.nvme_cutoff_c} exceeds {NVME_COMPOSITE_CUTOFF_C} C"),
            (not c.allow_uncalibrated_short_run and c.duration_sec < MIN_CERTIFIED_SOAK_SECONDS, f"SOAK_DURATION_BELOW_1H_FLOOR: duration_sec={c.duration_sec:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s"),
            (c.min_roofline_ratio < MIN_ROOFLINE_TFLOPS_RATIO, f"GOODHART_UNDERCLOCK_GUARD: min_roofline_ratio={c.min_roofline_ratio:.2f} < {MIN_ROOFLINE_TFLOPS_RATIO:.2f}"),
        ) if bad
    ]


def build_soak_execution_plan(fleets, config):
    active, skipped, zones, pods, fb_excl = [], [], {}, {}, False
    for f in fleets:
        if f.protected_lease in _pol.PROTECTED_WORKLOAD_LEASES:
            skipped.extend(f.nodes)
            continue
        mode = f.workload_mode
        if is_fleet_b(f) and not config.rma_spark_restored:
            fb_excl, mode = True, "standard_gemm_no_high_intensity_prefill"
        dc, n = f.datacenter_breaker_domain and f.zone_id != OFFICE_ZONE_ID, len(f.nodes)
        zones[f.zone_id] = zones.get(f.zone_id, 0) + n
        if dc:
            pods[f.zone_id] = pods.get(f.zone_id, 0) + n
        tid = _pol.DATACENTER_TUNNEL_ID if dc else None
        active.extend({"node_id": nd, "fleet_id": f.fleet_id, "zone_id": f.zone_id, "tunnel_id": tid, "datacenter_breaker_domain": f.datacenter_breaker_domain, "mode": mode} for nd in f.nodes)
    return {
        **{k: getattr(config, k) for k in "gate duration_sec auto_respawn_workers poll_interval_sec thermal_cutoff_c nvme_cutoff_c spark_breaker_ceiling_kw facility_breaker_ceiling_kw".split()},
        "burn_worker_min_duration_sec": max(_pol.BURN_WORKER_MIN_DURATION_SEC, config.duration_sec + 600.0),
        "vbios_max_operating_c": GB10_VBIOS_MAX_OPERATING_C,
        **{k: getattr(_pol, k.upper()) for k in "max_facility_sparks datacenter_tunnel_id datacenter_tunnel_layout".split()},
        "nvrm_skl2_workload": dict(_pol.NVRM_SKL2_WORKLOAD), "fleet_b_high_intensity_prefill_excluded": fb_excl,
        "pod_active_counts": pods, "zone_active_counts": zones, "active_burn_node_count": len(active),
        "protected_skipped_node_count": len(skipped), "active_nodes": active, "protected_skipped_nodes": skipped,
    }


def estimate_wall_power_kw(samples):
    ok, dc, off = [s for s in samples if s.reachable], [], []
    for s in ok:
        (dc if s.datacenter_breaker_domain and s.zone_id != OFFICE_ZONE_ID else off).append(s)
    return (round(sum(s.gpu_power_w for s in ok) / 1000.0, 3), *(round(sum(estimate_node_wall_power_w(s.gpu_power_w, s.cpu_util_pct) for s in g) / 1000.0, 3) for g in (dc, off)))


def evaluate_poll_step(gate, samples, baseline_carrier_downs, c):
    ok = [s for s in samples if s.reachable]
    if not ok:
        return ["NO_REACHABLE_BURN_NODES"], 0
    hot, nvme, ratios = max(ok, key=lambda s: s.temp_c), max(ok, key=lambda s: s.nvme_temp_c), _ratios(ok)
    _, dc_kw, _ = estimate_wall_power_kw(ok)
    avg_r = _mean(ratios, 1.0)
    aborts = [
        m for bad, m in (
            (hot.temp_c >= c.thermal_cutoff_c or hot.vbios_tlimit_margin_c <= 0.0, f"THERMAL_CUTOFF_TRIP: {hot.node_id} ({hot.fleet_id}) {hot.temp_c:.1f}C >= {c.thermal_cutoff_c:.1f}C"),
            (nvme.nvme_temp_c >= c.nvme_cutoff_c, f"NVME_THERMAL_CUTOFF_TRIP: {nvme.node_id} nvme={nvme.nvme_temp_c:.1f}C >= {c.nvme_cutoff_c:.1f}C"),
            (dc_kw >= c.spark_breaker_ceiling_kw, f"BREAKER_CEILING_TRIP: dc_wall_kw={dc_kw:.2f}kW >= {c.spark_breaker_ceiling_kw:.1f}kW"),
            (bool(ratios) and avg_r < c.min_roofline_ratio, f"GOODHART_THROUGHPUT_REJECT: avg_roofline_ratio={avg_r:.3f} < {c.min_roofline_ratio:.2f}"),
            (gate == "s2" and _mean([s.cpu_util_pct for s in ok]) < c.min_cpu_util_s2_pct, f"GATE_S2_CPU_LOAD_BELOW_TARGET: < {c.min_cpu_util_s2_pct:.1f}%"),
        ) if bad
    ]
    return aborts, sum(max(0, s.carrier_down_count - baseline_carrier_downs.setdefault(s.node_id, s.carrier_down_count)) for s in ok)


def _parse_node_poll_output(node_id, fleet_id, stdout, target_tflops, zone_id=_DC_POD0, dc_domain=True):
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    cols = [p.strip() for p in lines[0].split(",")] if len(lines) >= 2 else []
    try:
        temp_c, power_w, cpu = float(cols[0]), float(cols[1]), float(lines[1])
        util = float(cols[2]) if len(cols) > 2 else 0.0
        tlim = float(cols[5]) if len(cols) > 5 else max(0.0, GB10_VBIOS_MAX_OPERATING_C - temp_c)
    except (IndexError, ValueError):
        return NodeSample(node_id, fleet_id, 0.0, 0.0, 0.0, target_tflops, 0.0, reachable=False, zone_id=zone_id, datacenter_breaker_domain=dc_domain)
    hw_s, sw_s = (len(cols) > i and cols[i].lower() in _ACTIVE_FLAGS for i in (3, 4))
    downs, nv_raw = (int(lines[i]) if len(lines) > i and lines[i].isdigit() else d for i, d in ((2, 0), (3, 42000)))
    nv_c = round(nv_raw / 1000.0, 1) if nv_raw > 1000 else float(nv_raw)
    return NodeSample(node_id, fleet_id, temp_c, power_w, round(target_tflops * util / 100.0, 2), target_tflops, cpu, hw_s or sw_s, downs, True, tlim, nv_c, hw_s, sw_s, zone_id, dc_domain)


def poll_node_over_ssh(node_id, fleet_id, target_tflops=_pol.DEFAULT_TARGET_TFLOPS_PER_SPARK, zone_id=_DC_POD0, dc_domain=True):
    rail0 = _pol.PRIMARY_POD_RAIL_INTERFACES[0]
    cmd = (
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks_event_reasons.hw_thermal_slowdown,"
        "clocks_event_reasons.sw_thermal_slowdown,temperature.gpu.tlimit --format=csv,noheader,nounits 2>/dev/null | head -n1; "
        "awk '/^cpu / {u=$2+$4; t=$2+$4+$5; if (t>0) printf \"%.1f\\n\", (u*100.0)/t; else print \"0.0\"}' /proc/stat; "
        + f"cat /sys/class/net/{rail0}/carrier_down_count 2>/dev/null || echo 0; "
        "cat /sys/class/nvme/nvme0/hwmon*/temp1_input 2>/dev/null | head -n1 || echo 42000"
    )
    res = _ssh_run(("-oStrictHostKeyChecking=accept-new", node_id, cmd))
    return _parse_node_poll_output(node_id, fleet_id, res.stdout if res and res.returncode == 0 else "", target_tflops, zone_id, dc_domain)


def default_cluster_sampler(active_targets, _gate):
    return _pmap(lambda t: poll_node_over_ssh(t["node_id"], t["fleet_id"], _pol.DEFAULT_TARGET_TFLOPS_PER_SPARK, t["zone_id"], t["datacenter_breaker_domain"]), active_targets)


def emergency_stop_workloads(active_targets):
    stop_cmd = "touch /tmp/sp_soak_v3_stop; pkill -f '/tmp/sp_nvrm_soak_|sp_soak_v3|sparkpipe_soak_burn|skl2_gemm_soak' 2>/dev/null || true"
    _pmap(lambda item: _ssh_run((item["node_id"], stop_cmd)), active_targets)


def run_single_gate(gate, plan, config, sampler=default_cluster_sampler, clock=time.monotonic, sleeper=time.sleep, stop_callback=emergency_stop_workloads):
    targets, start_ts, base_downs = list(plan["active_nodes"]), clock(), {}
    samples_n = t_trips = n_trips = throt = sw_sl = max_flaps = 0
    max_t = max_nv = p_gpu = p_dc = p_off = 0.0
    min_tlim, min_r, abort = GB10_VBIOS_MAX_OPERATING_C, 1.0, ""
    steady, cpus, hot_nd, z_max = [], [], {}, {}
    while True:
        elapsed = clock() - start_ts
        batch = sampler(targets, gate)
        samples_n += 1
        ok = [s for s in batch if s.reachable]
        if ok:
            for s in ok:
                hot_nd[s.node_id] = max(hot_nd.get(s.node_id, 0.0), s.temp_c)
                z_max[s.zone_id] = max(z_max.get(s.zone_id, 0.0), s.temp_c)
            max_t, max_nv = max(max_t, *z_max.values()), max(max_nv, *(s.nvme_temp_c for s in ok))
            min_tlim = min(min_tlim, *(s.vbios_tlimit_margin_c for s in ok))
            steady.append(_mean([s.temp_c for s in ok]))
            g_kw, d_kw, o_kw = estimate_wall_power_kw(ok)
            p_gpu, p_dc, p_off = max(p_gpu, g_kw), max(p_dc, d_kw), max(p_off, o_kw)
            rs = _ratios(ok)
            if rs:
                min_r = min(min_r, _mean(rs, 1.0))
            cpus.append(_mean([s.cpu_util_pct for s in ok]))
            throt += sum(s.throttled or s.hw_thermal_slowdown for s in ok)
            sw_sl += sum(s.sw_thermal_slowdown for s in ok)
        aborts, flap_delta = evaluate_poll_step(gate, batch, base_downs, config)
        max_flaps = max(max_flaps, flap_delta)
        if aborts:
            abort = "; ".join(aborts)
            t_trips += any("THERMAL_CUTOFF_TRIP:" in i for i in aborts)
            n_trips += any("NVME_THERMAL_CUTOFF_TRIP:" in i for i in aborts)
            stop_callback(targets)
            elapsed = clock() - start_ts
            break
        if elapsed >= config.duration_sec:
            break
        sleeper(min(config.poll_interval_sec, max(0.0, config.duration_sec - elapsed)))
    rej = validate_soak_config(config) + ([abort] if abort else [])
    if elapsed < MIN_CERTIFIED_SOAK_SECONDS:
        msg = f"SOAK_DURATION_BELOW_1H_FLOOR: elapsed={elapsed:.1f}s < {MIN_CERTIFIED_SOAK_SECONDS:.1f}s"
        if msg not in rej:
            rej.append(msg)
    rej += [m for b, m in ((throt > 0, f"HW_THERMAL_THROTTLE_DETECTED: count={throt}"), (sw_sl > 0, f"SW_THERMAL_SLOWDOWN_DETECTED: count={sw_sl}"), (gate == "s2" and max_flaps > 0, f"LINK_FLAP_DURING_GATE_S2: count={max_flaps}")) if b]
    ok_g = not rej
    return {
        "gate": gate, "certified": ok_g, "status": "PASS" if ok_g else "FAIL", "elapsed_sec": round(elapsed, 3),
        "samples_collected": samples_n, "active_burn_nodes": plan["active_burn_node_count"],
        "protected_skipped_nodes": plan["protected_skipped_node_count"],
        "fleet_b_prefill_excluded": plan["fleet_b_high_intensity_prefill_excluded"],
        "max_temp_c": round(max_t, 2), "max_nvme_temp_c": round(max_nv, 2), "min_vbios_tlimit_margin_c": round(min_tlim, 2),
        "steady_state_avg_temp_c": round(_mean(steady), 2),
        "hottest_nodes": [f"{nd}:{tp:.1f}C" for nd, tp in sorted(hot_nd.items(), key=lambda kv: (-kv[1], kv[0]))[:5]],
        "zone_peak_temps_c": {zn: round(vl, 2) for zn, vl in sorted(z_max.items())},
        "peak_gpu_die_kw": p_gpu, "peak_est_wall_kw": p_dc, "peak_office_fleet0_wall_kw": p_off,
        "min_roofline_ratio_observed": round(min_r if samples_n else 0.0, 4), "avg_cpu_util_pct": round(_mean(cpus), 2),
        "thermal_trips": t_trips, "nvme_trips": n_trips, "throttled_events": throt, "sw_slowdown_events": sw_sl,
        "link_flap_events": max_flaps, "abort_reason": abort, "rejection_reasons": rej,
    }


def execute_soak_suite(config, fleets=None, sampler=default_cluster_sampler, clock=time.monotonic, sleeper=time.sleep, stop_callback=emergency_stop_workloads):
    specs = fleets if fleets is not None else default_datacenter_fleets(config.include_office_fleet0)
    errs, plan = validate_soak_config(config), build_soak_execution_plan(specs, config)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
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
    ok = len(runs) == len(gates) and all(r["certified"] for r in runs)
    keys = "active_burn_node_count protected_skipped_node_count datacenter_tunnel_id pod_active_counts zone_active_counts nvrm_skl2_workload fleet_b_high_intensity_prefill_excluded spark_breaker_ceiling_kw facility_breaker_ceiling_kw vbios_max_operating_c thermal_cutoff_c nvme_cutoff_c".split()
    return {"schema": SCHEMA_VERSION, "mode": "live", "created_at": ts, "certified": ok, "status": "PASS" if ok else "FAIL", "plan_summary": {k: plan[k] for k in keys}, "gates": runs}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gate", choices=("s1", "s2", "all"), default="all")
    for flag, dflt in (("--duration-sec", MIN_CERTIFIED_SOAK_SECONDS), ("--poll-interval-sec", 15.0), ("--thermal-cutoff-c", VBIOS_DERIVED_CUTOFF_C), ("--nvme-cutoff-c", NVME_COMPOSITE_CUTOFF_C), ("--min-roofline-ratio", MIN_ROOFLINE_TFLOPS_RATIO)):
        p.add_argument(flag, type=float, default=dflt)
    p.add_argument("--breaker-ceiling-kw", dest="spark_breaker_ceiling_kw", type=float, default=SPARK_BREAKER_CEILING_KW)
    p.add_argument("--exclude-office-fleet0", dest="include_office_fleet0", action="store_false")
    for flag in "--rma-spark-restored --allow-uncalibrated-short-run --dry-run".split():
        p.add_argument(flag, action="store_true")
    p.add_argument("--receipt-out", type=Path)
    return p.parse_args(argv)


def main(argv=None):
    kw = vars(parse_args(argv))
    out_p = kw.pop("receipt_out")
    cfg = SoakConfig(**kw)
    rec = execute_soak_suite(cfg)
    out = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if out_p:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out)
    sys.stdout.write(out)
    return int(not (rec["valid_config"] if cfg.dry_run else rec["certified"]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SoakAbortError as error:
        print(f"run_1h_thermal_soak: {error}", file=sys.stderr)
        raise SystemExit(2)
