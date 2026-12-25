#!/usr/bin/env python3
from collections import Counter
import json, re
from pathlib import Path

POLICY_PATH = next(c for c in (Path(__file__).resolve().with_name("ops_hardware_policy.json"), Path("/opt/sparkpipe/datacenter/config/ops_hardware_policy.json")) if c.is_file())
OPS_POLICY = json.loads(POLICY_PATH.read_text())
_TH, _CR, _EL, _SK, _WG, _TP, _TM = (OPS_POLICY[k] for k in "thermal clocks_and_resources electrical soak_certification workload_and_roster_guards topology timeouts".split())

GB10_VBIOS_MAX_OPERATING_C, THERMAL_CUTOFF_C, NVME_COMPOSITE_CUTOFF_C, NVME_WCTEMP_EMERGENCY_STOP_C = (_TH[k] for k in "gb10_vbios_max_operating_c gb10_thermal_cutoff_c nvme_composite_guard_c nvme_wctemp_emergency_stop_c".split())
VBIOS_DERIVED_CUTOFF_C, LEGACY_BOGUS_CUTOFF_C = THERMAL_CUTOFF_C, _TH["retired_forbidden_cutoffs_c"][0]
SPARK_GPU_CLOCK_CAP_MHZ, STATIC_HUGEPAGES_1G_COUNT, DISK_UTILIZATION_CEILING_PCT, GRACE_ARM_CPU_CORES = (_CR[k] for k in "spark_gpu_clock_cap_mhz static_hugepages_1g_count disk_utilization_ceiling_pct grace_arm_cpu_cores".split())
SPARK_BREAKER_CEILING_KW, FACILITY_BREAKER_CEILING_KW, MAX_FACILITY_SPARKS, AC_DC_PSU_EFFICIENCY, NON_GPU_IDLE_SOC_W, NON_GPU_CPU_FULL_DELTA_W = (_EL[k] for k in "dc_spark_breaker_ceiling_kw facility_breaker_ceiling_kw max_facility_sparks ac_dc_psu_efficiency non_gpu_idle_soc_w non_gpu_cpu_full_delta_w".split())
MIN_CERTIFIED_SOAK_SECONDS, BURN_WORKER_MIN_DURATION_SEC, MIN_ROOFLINE_TFLOPS_RATIO, MIN_GATE_S2_CPU_UTIL_PCT, DEFAULT_TARGET_TFLOPS_PER_SPARK = (_SK[k] for k in "min_certified_soak_seconds burn_worker_min_duration_sec min_roofline_tflops_ratio min_gate_s2_cpu_util_pct default_target_tflops_per_spark".split())
NVRM_SKL2_WORKLOAD = dict(OPS_POLICY["nvrm_skl2_workload"])
SOAK_GEMM_DIM, SOAK_ASYNC_QUEUES = NVRM_SKL2_WORKLOAD["dim"], NVRM_SKL2_WORKLOAD["async_queues"]

EXCLUDED_HIGH_INTENSITY_PREFILL_NODES, CONFIRMED_H3C_RMA_NODES, PENDING_OOBE_KEY_DROP_NODES, PROTECTED_WORKLOAD_LEASES, FLEET_B_ALIASES = (frozenset(_WG[k]) for k in "excluded_high_intensity_prefill_nodes confirmed_h3c_rma_nodes pending_oobe_key_drop_nodes protected_workload_leases fleet_b_aliases".split())
NODE_HOSTNAME_ALIASES, DC_LENOVO_TABLE_HELPERS = dict(_WG["node_hostname_aliases"]), _WG["dc_lenovo_table_helpers"]

PLACEMENT_AUTHORITY, DATACENTER_TUNNEL_ID, DATACENTER_TUNNEL_LAYOUT, OFFICE_ZONE_ID = (_TP[k] for k in "placement_authority datacenter_tunnel_id datacenter_tunnel_layout office_zone_id".split())
PODS_ORDER, ZONES_ORDER, PRIMARY_POD_RAIL_INTERFACES, SECONDARY_SPINE_UPLINK_INTERFACES = (tuple(_TP[k]) for k in "pods_order zones_order primary_pod_rail_interfaces secondary_spine_uplink_interfaces".split())
LLDP_POD_PROBE_INTERFACES = PRIMARY_POD_RAIL_INTERFACES + SECONDARY_SPINE_UPLINK_INTERFACES
LEAF_SWITCHES, PHYSICAL_FLEETS, DEFAULT_COMMAND_TIMEOUT_SEC = _TP["leaf_switches"], _TP["physical_fleets"], _TM["default_command_timeout_sec"]
DC_POD_LEAF_SWITCHES = frozenset(sw for sw, fm in LEAF_SWITCHES.items() if fm["zone"] != OFFICE_ZONE_ID)
_LLDP_KV_RE = re.compile(r"^lldp\.([^.]+)\.(chassis\.name|port\.(?:descr|id))=(.+)$", re.M)


def _node_record(host, fid, meta, lsw=None):
    zid = meta["zone"]
    dc = zid != OFFICE_ZONE_ID
    return {"host": host, "fleet": fid, "table": meta["table"], "pod_id": zid if dc else None, "zone_id": zid, "tunnel_id": DATACENTER_TUNNEL_ID if dc else None, "leaf_switch": lsw or meta["leaf_switch"], "datacenter_breaker_domain": dc, "high_intensity_prefill_allowed": host not in EXCLUDED_HIGH_INTENSITY_PREFILL_NODES}


PHYSICAL_NODE_INDEX = {sp: _node_record(sp, fid, fm) for fid, fm in PHYSICAL_FLEETS.items() for sp in fm["sparks"].split()}


def zone_for_fleet_index(fleet_num):
    return PHYSICAL_FLEETS[f"fleet{fleet_num}"]["zone"]


def estimate_node_wall_power_w(gpu_power_w, cpu_util_pct):
    return (gpu_power_w + NON_GPU_IDLE_SOC_W + NON_GPU_CPU_FULL_DELTA_W * max(0.0, min(1.0, cpu_util_pct / 100.0))) / AC_DC_PSU_EFFICIENCY


def select_lldp_leaf(lldp):
    hits, cur = {}, None
    if isinstance(lldp, str):
        for ifn, fld, val in _LLDP_KV_RE.findall(lldp):
            v = val.strip()
            if fld == "chassis.name":
                sw = v.split(".")[0].lower()
                cur = (ifn, sw) if sw in LEAF_SWITCHES else None
            elif cur and cur[0] == ifn:
                if ifn not in hits or (cur[1] in DC_POD_LEAF_SWITCHES and hits[ifn][0] not in DC_POD_LEAF_SWITCHES):
                    hits[ifn] = (cur[1], v)
                if "/" in v:
                    cur = None
    elif lldp:
        for ifn, v in lldp.items():
            sw, pt = (v["sw"], v.get("port", "")) if isinstance(v, dict) else v
            sw = str(sw).strip().lower().split(".")[0]
            if sw in LEAF_SWITCHES:
                hits[ifn] = (sw, str(pt).strip())
    order = (*LLDP_POD_PROBE_INTERFACES, *hits)
    return next((hits[i] for dc in (True, False) for i in order if i in hits and (hits[i][0] in DC_POD_LEAF_SWITCHES) == dc), (None, None))


def classify_spark_node(hostname, leaf_switch=None, leaf_port=None, lldp_neighbors=None):
    raw = hostname.strip().lower().split(".")[0]
    host = NODE_HOSTNAME_ALIASES.get(raw, raw)
    if host in DC_LENOVO_TABLE_HELPERS:
        inf = DC_LENOVO_TABLE_HELPERS[host]
        return _node_record(host, inf["fleet"], inf)
    if host in CONFIRMED_H3C_RMA_NODES:
        raise ValueError(f"Confirmed H3C RMA node {host}")
    if not leaf_switch and lldp_neighbors:
        leaf_switch, leaf_port = select_lldp_leaf(lldp_neighbors)
    sw = leaf_switch.strip().lower().split(".")[0] if leaf_switch else ""
    if sw in LEAF_SWITCHES:
        hit = re.search(r"/(\d+)(?:/\d+)?$", str(leaf_port or ""))
        fid = LEAF_SWITCHES[sw]["even_fleet" if hit and int(hit[1]) % 2 == 0 else "odd_fleet"]
        return _node_record(host, fid, PHYSICAL_FLEETS[fid], sw)
    return dict(PHYSICAL_NODE_INDEX[host])


def classify_lldp_zone_buckets(lldp_by_host):
    recs = {r["host"]: r for h, raw in lldp_by_host.items() for r in (classify_spark_node(h, lldp_neighbors=raw),)}
    return recs, dict(Counter(r["zone_id"] for r in recs.values()))
