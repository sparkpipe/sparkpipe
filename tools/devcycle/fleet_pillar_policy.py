#!/usr/bin/env python3
"""Six-Pillar Family F & Deployment Ledger policy constants and helpers (F1..F10, E4, E31..E34, T6, M12)."""
import json
import os
from pathlib import Path

POLICY_PATH = next(
    c for c in (
        Path(os.environ["SPARKPIPE_OPS_POLICY_JSON"]) if "SPARKPIPE_OPS_POLICY_JSON" in os.environ else Path("/nonexistent"),
        Path(__file__).resolve().parents[1] / "fleet" / "ops_hardware_policy.json",
        Path("/opt/sparkpipe/datacenter/config/ops_hardware_policy.json"),
    )
    if c.is_file()
)
OPS_POLICY = json.loads(POLICY_PATH.read_text())
_TH, _CR, _EL, _SK, _WG, _TP, _TM = (
    OPS_POLICY[k]
    for k in (
        "thermal",
        "clocks_and_resources",
        "electrical",
        "soak_certification",
        "workload_and_roster_guards",
        "topology",
        "timeouts",
    )
)

GB10_VBIOS_MAX_OPERATING_C = float(_TH["gb10_vbios_max_operating_c"])
THERMAL_CUTOFF_C = float(_TH["gb10_thermal_cutoff_c"])
VBIOS_DERIVED_CUTOFF_C = THERMAL_CUTOFF_C
LEGACY_BOGUS_CUTOFF_C = float(_TH["retired_forbidden_cutoffs_c"][0])
GB10_PREEMPT_SHED_C = float(_TH["gb10_preempt_shed_c"])
GB10_HYSTERESIS_RECOVER_C = float(_TH["gb10_hysteresis_recover_c"])
NVME_COMPOSITE_CUTOFF_C = float(_TH["nvme_composite_guard_c"])
NVME_WCTEMP_EMERGENCY_STOP_C = float(_TH["nvme_wctemp_emergency_stop_c"])

SPARK_GPU_CLOCK_CAP_MHZ = int(_CR["spark_gpu_clock_cap_mhz"])
STATIC_HUGEPAGES_1G_COUNT = int(_CR["static_hugepages_1g_count"])
DISK_UTILIZATION_CEILING_PCT = float(_CR["disk_utilization_ceiling_pct"])
GRACE_ARM_CPU_CORES = int(_CR["grace_arm_cpu_cores"])
DUAL_SLOT_WEIGHT_FLIP_MAX_MS = int(_CR["dual_slot_weight_flip_max_ms"])
MCP_MAX_DIGEST_BYTES = int(_CR["mcp_max_digest_bytes"])

SPARK_BREAKER_CEILING_KW = float(_EL["dc_spark_breaker_ceiling_kw"])
FACILITY_BREAKER_CEILING_KW = float(_EL["facility_breaker_ceiling_kw"])
MAX_FACILITY_SPARKS = int(_EL["max_facility_sparks"])
AC_DC_PSU_EFFICIENCY = float(_EL["ac_dc_psu_efficiency"])
NON_GPU_IDLE_SOC_W = float(_EL["non_gpu_idle_soc_w"])
NON_GPU_CPU_FULL_DELTA_W = float(_EL["non_gpu_cpu_full_delta_w"])

MIN_CERTIFIED_SOAK_SECONDS = float(_SK["min_certified_soak_seconds"])
BURN_WORKER_MIN_DURATION_SEC = int(_SK["burn_worker_min_duration_sec"])
MIN_ROOFLINE_TFLOPS_RATIO = float(_SK["min_roofline_tflops_ratio"])
MIN_GATE_S2_CPU_UTIL_PCT = float(_SK["min_gate_s2_cpu_util_pct"])
DEFAULT_TARGET_TFLOPS_PER_SPARK = float(_SK["default_target_tflops_per_spark"])

NVRM_SKL2_WORKLOAD = dict(OPS_POLICY["nvrm_skl2_workload"])
SOAK_GEMM_DIM = int(NVRM_SKL2_WORKLOAD["dim"])
SOAK_ASYNC_QUEUES = int(NVRM_SKL2_WORKLOAD["async_queues"])

EXCLUDED_HIGH_INTENSITY_PREFILL_NODES = frozenset(_WG["excluded_high_intensity_prefill_nodes"])
CONFIRMED_H3C_RMA_NODES = frozenset(_WG["confirmed_h3c_rma_nodes"])
PENDING_OOBE_KEY_DROP_NODES = frozenset(_WG["pending_oobe_key_drop_nodes"])
PROTECTED_WORKLOAD_LEASES = frozenset(_WG["protected_workload_leases"])
FLEET_B_ALIASES = frozenset(_WG["fleet_b_aliases"])
M5U_SKL2_METAL_NODES = frozenset(_WG["m5_ultra_partition"]["skl2_metal_only_nodes"])
M5U_PLANEC_FORMAL_NODES = frozenset(_WG["m5_ultra_partition"]["plane_c_formal_only_nodes"])
NODE_HOSTNAME_ALIASES = dict(_WG["node_hostname_aliases"])
DC_LENOVO_TABLE_HELPERS = _WG["dc_lenovo_table_helpers"]

PLACEMENT_AUTHORITY = _TP["placement_authority"]
DATACENTER_TUNNEL_ID = _TP["datacenter_tunnel_id"]
DATACENTER_TUNNEL_LAYOUT = _TP["datacenter_tunnel_layout"]
OFFICE_ZONE_ID = _TP["office_zone_id"]
PODS_ORDER = tuple(_TP["pods_order"])
ZONES_ORDER = tuple(_TP["zones_order"])
PRIMARY_POD_RAIL_INTERFACES = tuple(_TP["primary_pod_rail_interfaces"])
SECONDARY_SPINE_UPLINK_INTERFACES = tuple(_TP["secondary_spine_uplink_interfaces"])
LLDP_POD_PROBE_INTERFACES = PRIMARY_POD_RAIL_INTERFACES + SECONDARY_SPINE_UPLINK_INTERFACES
LEAF_SWITCHES = _TP["leaf_switches"]
PHYSICAL_FLEETS = _TP["physical_fleets"]
DEFAULT_COMMAND_TIMEOUT_SEC = float(_TM["default_command_timeout_sec"])
DC_POD_LEAF_SWITCHES = frozenset(sw for sw, fm in LEAF_SWITCHES.items() if fm["zone"] != OFFICE_ZONE_ID)


def check_m5u_partition(host: str, workload_kind: str) -> bool:
    """Enforce F8: m5u0..m5u1 reserved exclusively for SKL2 Metal; m5u2..m5u7 for Plane-C formal/sanitizers."""
    h = host.strip().lower().split(".")[0]
    if h in M5U_SKL2_METAL_NODES:
        return workload_kind == "skl2_metal"
    if h in M5U_PLANEC_FORMAL_NODES:
        return workload_kind == "plane_c_formal"
    return False


def thermal_governor_step(
    prev_state: str,
    temp_c: float,
    tlimit_margin_c: float = 25.0,
    nvme_c: float = 42.0,
    dc_spark_kw: float = 0.0,
    explicit_reset: bool = False,
) -> str:
    """Enforce F5 & E4: monotonic 2,000 MHz thermal/NVMe/breaker governor with 88 C hysteresis and latched cutoff."""
    if prev_state not in ("NORMAL", "PREEMPT_SHED", "HARD_CUTOFF"):
        raise ValueError(f"invalid governor state: {prev_state}")
    if prev_state == "HARD_CUTOFF" and (not explicit_reset or temp_c >= GB10_HYSTERESIS_RECOVER_C):
        return "HARD_CUTOFF"
    if (
        temp_c >= THERMAL_CUTOFF_C
        or tlimit_margin_c <= 0.0
        or nvme_c >= NVME_COMPOSITE_CUTOFF_C
        or dc_spark_kw >= SPARK_BREAKER_CEILING_KW
    ):
        return "HARD_CUTOFF"
    if temp_c >= GB10_PREEMPT_SHED_C:
        return "PREEMPT_SHED"
    if prev_state == "PREEMPT_SHED" and temp_c >= GB10_HYSTERESIS_RECOVER_C:
        return "PREEMPT_SHED"
    return "NORMAL"


def validate_dual_slot_flip(
    active_slot: int,
    active_hash: str,
    active_gen: int,
    expected_shards: int,
    staged_shards: int,
    checksum_ok: bool,
    lane_quiesced: bool,
    flip_elapsed_ms: int,
    target_hash: str,
) -> tuple[bool, int, str, int]:
    """Enforce T6: atomic <= 1,800 ms dual-slot weight-pointer flip with clean rollback on any fault."""
    if active_slot not in (0, 1) or expected_shards <= 0 or not target_hash:
        return (False, active_slot, active_hash, active_gen)
    if (
        staged_shards != expected_shards
        or not checksum_ok
        or not lane_quiesced
        or flip_elapsed_ms < 0
        or flip_elapsed_ms > DUAL_SLOT_WEIGHT_FLIP_MAX_MS
    ):
        return (False, active_slot, active_hash, active_gen)
    return (True, 1 - active_slot, target_hash, active_gen + 1)


def verify_omen5090_cold_archive(
    hot_tcp_listeners: int,
    spine_100g_routes: int,
    flock_exclusive: bool,
    active_writers: int,
    zst_sha256_ok: bool,
    append_only: bool,
    prev_seq: int,
    next_seq: int,
) -> bool:
    """Enforce F6 & M12: 0-listener cold isolation and flock-serialized append-only dcraid5 CAS archival."""
    return (
        hot_tcp_listeners == 0
        and spine_100g_routes == 0
        and flock_exclusive
        and active_writers == 0
        and zst_sha256_ok
        and append_only
        and next_seq > prev_seq
    )
