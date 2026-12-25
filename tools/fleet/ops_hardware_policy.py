#!/usr/bin/env python3
import json
import re
from pathlib import Path

POLICY_PATH = next(
    c for c in (
        Path(__file__).resolve().with_name("ops_hardware_policy.json"),
        Path("/opt/sparkpipe/datacenter/config/ops_hardware_policy.json"),
    ) if c.is_file()
)
OPS_POLICY = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
_TH, _CR, _EL = OPS_POLICY["thermal"], OPS_POLICY["clocks_and_resources"], OPS_POLICY["electrical"]
_SK, _WG, _TP, _TM = OPS_POLICY["soak_certification"], OPS_POLICY["workload_and_roster_guards"], OPS_POLICY["topology"], OPS_POLICY["timeouts"]

GB10_VBIOS_MAX_OPERATING_C = _TH["gb10_vbios_max_operating_c"]
VBIOS_DERIVED_CUTOFF_C = THERMAL_CUTOFF_C = _TH["gb10_thermal_cutoff_c"]
LEGACY_BOGUS_CUTOFF_C = _TH["retired_forbidden_cutoffs_c"][0]
NVME_COMPOSITE_CUTOFF_C, NVME_WCTEMP_EMERGENCY_STOP_C = _TH["nvme_composite_guard_c"], _TH["nvme_wctemp_emergency_stop_c"]
SPARK_GPU_CLOCK_CAP_MHZ, STATIC_HUGEPAGES_1G_COUNT = _CR["spark_gpu_clock_cap_mhz"], _CR["static_hugepages_1g_count"]
DISK_UTILIZATION_CEILING_PCT, GRACE_ARM_CPU_CORES = _CR["disk_utilization_ceiling_pct"], _CR["grace_arm_cpu_cores"]

SPARK_BREAKER_CEILING_KW, FACILITY_BREAKER_CEILING_KW = _EL["dc_spark_breaker_ceiling_kw"], _EL["facility_breaker_ceiling_kw"]
MAX_FACILITY_SPARKS, AC_DC_PSU_EFFICIENCY = _EL["max_facility_sparks"], _EL["ac_dc_psu_efficiency"]
NON_GPU_IDLE_SOC_W, NON_GPU_CPU_FULL_DELTA_W = _EL["non_gpu_idle_soc_w"], _EL["non_gpu_cpu_full_delta_w"]

MIN_CERTIFIED_SOAK_SECONDS, BURN_WORKER_MIN_DURATION_SEC = _SK["min_certified_soak_seconds"], _SK["burn_worker_min_duration_sec"]
MIN_ROOFLINE_TFLOPS_RATIO, MIN_GATE_S2_CPU_UTIL_PCT = _SK["min_roofline_tflops_ratio"], _SK["min_gate_s2_cpu_util_pct"]
DEFAULT_TARGET_TFLOPS_PER_SPARK = _SK["default_target_tflops_per_spark"]
NVRM_SKL2_WORKLOAD = dict(OPS_POLICY["nvrm_skl2_workload"])
SOAK_GEMM_DIM, SOAK_ASYNC_QUEUES = NVRM_SKL2_WORKLOAD["dim"], NVRM_SKL2_WORKLOAD["async_queues"]

EXCLUDED_HIGH_INTENSITY_PREFILL_NODES, CONFIRMED_H3C_RMA_NODES, PENDING_OOBE_KEY_DROP_NODES, PROTECTED_WORKLOAD_LEASES, FLEET_B_ALIASES = (
    frozenset(_WG[k]) for k in (
        "excluded_high_intensity_prefill_nodes", "confirmed_h3c_rma_nodes",
        "pending_oobe_key_drop_nodes", "protected_workload_leases", "fleet_b_aliases",
    )
)
NODE_HOSTNAME_ALIASES, DC_LENOVO_TABLE_HELPERS = dict(_WG["node_hostname_aliases"]), _WG["dc_lenovo_table_helpers"]

PLACEMENT_AUTHORITY, DATACENTER_TUNNEL_ID, DATACENTER_TUNNEL_LAYOUT = _TP["placement_authority"], _TP["datacenter_tunnel_id"], _TP["datacenter_tunnel_layout"]
OFFICE_ZONE_ID, PODS_ORDER, ZONES_ORDER = _TP["office_zone_id"], tuple(_TP["pods_order"]), tuple(_TP["zones_order"])
LEAF_SWITCHES, PHYSICAL_FLEETS, DEFAULT_COMMAND_TIMEOUT_SEC = _TP["leaf_switches"], _TP["physical_fleets"], _TM["default_command_timeout_sec"]


def _node_record(host, fid, tbl, zid, lsw):
    dc = zid != OFFICE_ZONE_ID
    return {
        "host": host, "fleet": fid, "table": tbl, "pod_id": zid if dc else None, "zone_id": zid,
        "tunnel_id": DATACENTER_TUNNEL_ID if dc else None, "leaf_switch": lsw,
        "datacenter_breaker_domain": dc, "high_intensity_prefill_allowed": host not in EXCLUDED_HIGH_INTENSITY_PREFILL_NODES,
    }


PHYSICAL_NODE_INDEX = {sp: _node_record(sp, fid, fm["table"], fm["zone"], fm["leaf_switch"]) for fid, fm in PHYSICAL_FLEETS.items() for sp in fm["sparks"].split()}


def zone_for_fleet_index(fleet_num):
    return PHYSICAL_FLEETS[f"fleet{fleet_num}"]["zone"]


def estimate_node_wall_power_w(gpu_power_w, cpu_util_pct):
    return (gpu_power_w + NON_GPU_IDLE_SOC_W + NON_GPU_CPU_FULL_DELTA_W * max(0.0, min(1.0, cpu_util_pct / 100.0))) / AC_DC_PSU_EFFICIENCY


def classify_spark_node(hostname, leaf_switch=None, leaf_port=None):
    raw = hostname.strip().lower().split(".")[0]
    host = NODE_HOSTNAME_ALIASES.get(raw, raw)
    if host in DC_LENOVO_TABLE_HELPERS:
        inf = DC_LENOVO_TABLE_HELPERS[host]
        return _node_record(host, inf["fleet"], inf["table"], inf["zone"], inf["leaf_switch"])
    if host in CONFIRMED_H3C_RMA_NODES:
        raise ValueError(f"Confirmed H3C RMA node {host}")
    sw = leaf_switch.strip().lower().split(".")[0] if leaf_switch else ""
    if sw in LEAF_SWITCHES:
        hit = re.search(r"/(\d+)(?:/\d+)?$", str(leaf_port or "").strip())
        fid = LEAF_SWITCHES[sw]["even_fleet" if (hit and int(hit.group(1)) % 2 == 0) else "odd_fleet"]
        fm = PHYSICAL_FLEETS[fid]
        return _node_record(host, fid, fm["table"], fm["zone"], sw)
    return dict(PHYSICAL_NODE_INDEX[host])
