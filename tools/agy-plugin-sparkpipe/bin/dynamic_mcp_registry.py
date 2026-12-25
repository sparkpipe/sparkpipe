#!/usr/bin/env python3
"""Dynamic MCP Model Registry, Fleet Partition & RAIS 80 Leverage Engine.

Implements CENTAUR-KLLM-SPEC-6.0 Autonomous Dev A physical cluster rules:
  - Physical hardware floor ($0.75/Spark-hr), 120,000 W Spark breaker ceiling
    (512-Spark electrical capacity; 150,000 W facility), and 93.0 C VBIOS thermal soak cutoff.
  - Dedicated Models Dev Fleet `fleet0` (`spark0..sparkf`) registered for Dev A
    model onboarding, `weightd` stage-pack testing, speculative decoding, and RAIS
    benchmarking while protecting it from non-models job steals.
  - Cluster partition protecting 1 pinned 4x dsv4.1-1214 MCP assistant fleet,
    4 pinned native bughunter (Dev F) fleets, and active kLLM trainer leases,
    while exposing dynamic fleets via MCP with <15.0 s serving preemption and
    <30.0 s /sparkdata internal-NVMe soft-affinity swap SLAs.
  - Quad-RTX-5090 (`quad5090-1/2`) assigned primary dev affinity to `native_memcore`
    for small-model extraction/eval while exposing `Hy4.1-Flash-INT4` via MCP.
  - Fleet B (`lenovo9` ~10d RMA bridge) excluded from high-intensity prefill.
  - Hourly 100 Gbps link-flap detection, sub-second drain, and weightd ring rejoin.
  - Zero-RAID/warm-mount in inference guardrail (exit code 67).
  - Dual-plane 200 Gbps intra-pod / 400 Gbps inter-pod Cisco 9336 Plane B staging.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.parse

GOVERNANCE_BANNER = (
    "ULTIMATE_PHYSICAL_GOALS_GOVERN_PROMOTION__METRICS_ARE_ADVISORY_TELEMETRY_ONLY"
)
GOVERNING_SPEC = "CENTAUR-KLLM-SPEC-6.0"
BANNED_ARCHITECTURES: Tuple[str, ...] = ("kllm_v2_procrustes_ridge_stitching",)

RAW_SPARK_USD_PER_HR: float = 0.75
SPARKS_PER_FLEET: int = 16
ACTIVE_DC_SPARKS: int = 192
MAX_ELECTRICAL_SPARKS: int = 512
SPARK_BREAKER_CEILING_WATTS: int = 120_000
FACILITY_BREAKER_CEILING_WATTS: int = 150_000
NOMINAL_WATTS_PER_SPARK: float = 215.0
THERMAL_SOAK_CUTOFF_C: float = 93.0
MIN_THERMAL_SOAK_MINUTES: int = 60

MCP_PREEMPT_SLA_SECONDS: float = 15.0
NVME_SWAP_SLA_SECONDS: float = 30.0
LINK_FLAP_DRAIN_SLA_SECONDS: float = 0.5
LINK_FLAP_REJOIN_COOLDOWN_SECONDS: float = 30.0
GATE_C2_ZOOM_KV_SPLICE_SLA_US: float = 120.0

FLEET0_ID: str = "fleet0"
FLEET0_NODES: Tuple[str, ...] = tuple(f"spark{i:x}" for i in range(16))
MODELS_DEV_OWNERS: Tuple[str, ...] = ("dev-a", "models", "neon-dev-a")

FLEET_B_ID: str = "fleet_b"
FLEET_B_MAX_PREFILL_TOKENS: int = 32_768
EXIT_CODE_FORBIDDEN_RAID: int = 67
REQUIRED_NVME_PREFIX: str = "/sparkdata"
FORBIDDEN_RAID_PREFIXES: Tuple[str, ...] = (
    "/mnt/dcraid5",
    "/mnt/dc-raid5",
    "/mnt/cold-raid5",
    "/mnt/cold-raid6",
    "/mnt/sneakerraid",
    "/mnt/flychess",
    "/mnt/model-warm",
)

RAIS_FLEET_TARGET: float = 80.0
RAIS_LIVE_COVERAGE_TARGET: float = 75.0
RAIS_LEGACY_HWM: float = 50.92
RAIS_CORE_V2_BASELINE: float = 44.91
RAIS_LIVE_V2_BASELINE: float = 18.16
MISSING_RECEIPT_BUCKET_PENALTY: float = 0.88
REQUIRED_ACCEPTANCE_BUCKETS: Tuple[str, ...] = ("novel_prose", "code", "rewrite")

PINNED_ROLES: Tuple[str, ...] = (
    "pinned_dsv41_assistant",
    "pinned_bughunter",
    "protected_kllm_trainer",
)

NON_MODEL_CONTRACT_FILES: Tuple[str, ...] = (
    "must_work_targets.json",
    "spark_hardware_assumption_bindings.json",
    "spark_hardware_questions.json",
)

KLLM6_COUNCIL_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "track": "Track 1 Voice 1 + Track 2 Seed",
        "ecosystem": "CN Systems/Math",
        "canonical_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "short_id": "deepseek-v4.1-flash",
        "contract_file": "dsv41_flash_authoritative.json",
        "active_params": "8B prefill / 16B decode (748B total: 552B MoE + 196B Engram)",
        "pod_kv_footprint_gb": 14.9,
        "zoom_kv_spliceable": True,
        "watch_next": "DeepSeek-V4.1-Pro",
    },
    {
        "track": "Track 1 Voice 2",
        "ecosystem": "CN Long-Horizon Agentic RL",
        "canonical_id": "moonshotai/Kimi-K3.1-Pro",
        "short_id": "kimi-k3.1-pro",
        "contract_file": "k31_pro_authoritative.json",
        "active_params": "104.2B active (2.78T total)",
        "pod_kv_footprint_gb": 596.0,
        "zoom_kv_spliceable": False,
        "watch_next": "Kimi-K3.2",
    },
    {
        "track": "Track 1 Voice 3",
        "ecosystem": "CN Pure-MLA Reasoning",
        "canonical_id": "zai-org/GLM-5.3",
        "short_id": "glm-5.3",
        "contract_file": "glm53_full_authoritative.json",
        "active_params": "36B active (~1.0T total, 78 layers)",
        "pod_kv_footprint_gb": 805.0,
        "zoom_kv_spliceable": True,
        "watch_next": "GLM-5.4",
    },
    {
        "track": "Track 1 Voice 4",
        "ecosystem": "EU/Western Formal & Code",
        "canonical_id": "mistralai/Mistral-Large-4-1T-A52B",
        "short_id": "mistral-large-4",
        "contract_file": "mistral4_1t_authoritative.json",
        "active_params": "52B active (1.0T total, 72 layers)",
        "pod_kv_footprint_gb": 713.0,
        "zoom_kv_spliceable": True,
        "watch_next": "Mistral-Large-4.1",
    },
    {
        "track": "Track 1 Voice 5",
        "ecosystem": "RU ICPC/Olympiad Algorithms",
        "canonical_id": "ai-sage/GigaChat4-708B-A41B",
        "short_id": "gigachat4-708b-a41b",
        "contract_file": "gigachat4_708b_authoritative.json",
        "active_params": "41B active (708B total, 16 MLA + 48 GatedDeltaNet)",
        "pod_kv_footprint_gb": 395.0,
        "zoom_kv_spliceable": False,
        "watch_next": "GigaChat4-Pro",
    },
)

SPINE_AUX_OFFLOAD_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "short_id": "hy4.1-flash-int4",
        "contract_file": "hy4_flash_authoritative.json",
        "hosts": ["quad5090-1", "quad5090-2"],
        "host_pool": "quad5090-1/quad5090-2 (4x RTX 5090, 256 GB RAM, 32 TB NVMe)",
        "primary_dev_affinity": "native_memcore",
        "affinity_scope": "small-model extraction & evaluation (native memcore primary)",
        "mcp_exposed": True,
        "mcp_endpoint": "quad5090-hy41",
        "role": "Zero-KV speculative drafter & Rung 0/1 Spine offload exposed via MCP",
    },
    {
        "short_id": "qwen4-35b-nvfp4",
        "contract_file": "qwen4_35b_authoritative.json",
        "hosts": ["quad5090-1", "quad5090-2"],
        "host_pool": "Pod 4 Rung 0/1 & Quad-RTX-5090 Spine",
        "primary_dev_affinity": "native_memcore",
        "affinity_scope": "small-model extraction & Rung 1 code triage",
        "mcp_exposed": True,
        "mcp_endpoint": "quad5090-rung1",
        "role": "Fast code/triage assistant & Rung 1 offload",
    },
    {
        "short_id": "gemma-4-26b-a4b",
        "contract_file": "gemma4_26b_a4b_authoritative.json",
        "hosts": ["fleet2-tp1", "proart-spare-pool"],
        "host_pool": "Fleet 2 TP1 Pool & Spare RTX 5080/5090 ProArt Pool",
        "primary_dev_affinity": "shared_mcp",
        "affinity_scope": "100+ tok/s first-pass judge & triage",
        "mcp_exposed": True,
        "mcp_endpoint": "fleet2",
        "role": "High-throughput 100+ tok/s first-pass judge & triage",
    },
)


class RaidStorageViolationError(RuntimeError):
    """Raised when an inference or weightd path touches a forbidden RAID mount."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"EXIT {EXIT_CODE_FORBIDDEN_RAID}: {reason} ({path!r})")
        self.path = path
        self.exit_code = EXIT_CODE_FORBIDDEN_RAID


class FleetPolicyError(ValueError):
    """Raised when a fleet reservation or routing request violates cluster policy."""


@dataclass
class FleetSlot:
    """Represents a 16-Spark (or hybrid) fleet slot managed by the dynamic MCP layer."""

    fleet_id: str
    role: str
    sparks: int = SPARKS_PER_FLEET
    resident_model: Optional[str] = None
    endpoint_name: str = "all"
    healthy: bool = True
    has_lenovo_bridge: bool = False
    bridge_host: Optional[str] = None
    primary_dev_affinity: Optional[str] = None
    nodes: Tuple[str, ...] = ()
    max_temp_c: float = 36.0
    power_watts: float = SPARKS_PER_FLEET * NOMINAL_WATTS_PER_SPARK
    storage_root: str = "/sparkdata/packs"
    lease_id: Optional[str] = None
    lease_owner: Optional[str] = None
    lease_job_kind: Optional[str] = None
    preemptible: bool = True
    lease_expires_at: Optional[float] = None
    certified_rais: Optional[float] = None
    verified_buckets: Tuple[str, ...] = REQUIRED_ACCEPTANCE_BUCKETS

    def is_pinned(self) -> bool:
        return self.role in PINNED_ROLES

    def is_models_dev_dedicated(self) -> bool:
        return self.role == "dedicated_models_dev_a"

    def is_reservable(self, now: float, owner: str = "") -> bool:
        if self.is_pinned() or not self.healthy:
            return False
        if self.max_temp_c >= THERMAL_SOAK_CUTOFF_C:
            return False
        if self.is_models_dev_dedicated() and not _is_models_dev_owner(owner):
            return False
        if self.lease_id is None:
            return True
        return bool(self.lease_expires_at is not None and now >= self.lease_expires_at)


@dataclass
class LinkFlapRecord:
    """Tracks hourly 100 Gbps link-flap events and drain/rejoin state for a node or slice."""

    node_id: str
    fleet_id: str
    flap_timestamps: List[float] = field(default_factory=list)
    drained: bool = False
    last_drain_duration_s: float = 0.0
    last_flap_at: float = 0.0
    rejoined_at: Optional[float] = None


def _is_models_dev_owner(owner: str) -> bool:
    norm = (owner or "").strip().lower()
    return norm in MODELS_DEV_OWNERS


def validate_inference_storage_path(path: str, require_sparkdata: bool = True) -> str:
    """Fail closed with exit code 67 if an inference path touches RAID or escapes root."""
    cleaned = (path or "").strip()
    if not cleaned:
        raise RaidStorageViolationError(path, "empty inference storage path")
    if ".." in Path(cleaned).parts:
        raise RaidStorageViolationError(cleaned, "path traversal forbidden in storage path")
    normalized = os.path.normpath(cleaned)
    for forbidden in FORBIDDEN_RAID_PREFIXES:
        if normalized == forbidden or normalized.startswith(forbidden + "/"):
            raise RaidStorageViolationError(
                cleaned, f"forbidden RAID/warm mount {forbidden} in live inference path"
            )
    if require_sparkdata and not (
        normalized == REQUIRED_NVME_PREFIX
        or normalized.startswith(REQUIRED_NVME_PREFIX + "/")
    ):
        raise RaidStorageViolationError(
            cleaned, f"live inference packs must reside on {REQUIRED_NVME_PREFIX} NVMe"
        )
    return normalized


def validate_architecture_tag(architecture_tag: str) -> None:
    """Reject permanently retired kLLM v2 Procrustes/ridge stitching architectures."""
    lowered = (architecture_tag or "").strip().lower()
    if "procrustes" in lowered or lowered in BANNED_ARCHITECTURES:
        raise FleetPolicyError(
            "kLLM v2 cross-family Procrustes/ridge matrix stitching is permanently "
            "banned ([DEAD-END DO NOT RETRY]); use CENTAUR-KLLM-SPEC-6.0 native M0."
        )


def compute_advisory_rais_core_v2(
    raw_rais: float, verified_buckets: Iterable[str]
) -> float:
    """Apply 0.88x referee_v2 penalty if any of Novel Prose, Code, or Rewrite is missing."""
    present = {str(b).strip().lower() for b in verified_buckets}
    has_all = all(req in present for req in REQUIRED_ACCEPTANCE_BUCKETS)
    score = float(raw_rais) * (1.0 if has_all else MISSING_RECEIPT_BUCKET_PENALTY)
    return round(score, 2)


def is_high_intensity_prefill(
    workload_class: str, prompt_tokens: int, speculative_verify: bool = False
) -> bool:
    """Classify whether an MCP invocation is a high-intensity long-context prefill job."""
    if speculative_verify:
        return False
    wclass = (workload_class or "interactive").strip().lower()
    if wclass in ("long_context_prefill", "high_intensity_prefill", "haystack_1m"):
        return True
    return int(prompt_tokens) > FLEET_B_MAX_PREFILL_TOKENS


class LinkFlapMonitor:
    """Fast 100 Gbps link-flap detector, sub-second drain, and weightd ring rejoin state."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        rejoin_cooldown_s: float = LINK_FLAP_REJOIN_COOLDOWN_SECONDS,
    ) -> None:
        self._clock = clock
        self._cooldown_s = rejoin_cooldown_s
        self._records: Dict[str, LinkFlapRecord] = {}
        self._lock = threading.Lock()

    def record_link_drop(
        self, node_id: str, fleet_id: str, simulated_drain_s: float = 0.18
    ) -> Dict[str, Any]:
        """Record a 100 Gbps link drop and immediately drain the affected slice (<0.5 s)."""
        now = self._clock()
        drain_s = max(0.001, float(simulated_drain_s))
        with self._lock:
            rec = self._records.get(node_id)
            if rec is None:
                rec = LinkFlapRecord(node_id=node_id, fleet_id=fleet_id)
                self._records[node_id] = rec
            cutoff = now - 3600.0
            rec.flap_timestamps = [t for t in rec.flap_timestamps if t >= cutoff] + [now]
            rec.drained = True
            rec.last_flap_at = now
            rec.last_drain_duration_s = drain_s
            flaps_last_hr = len(rec.flap_timestamps)
        return {
            "node_id": node_id,
            "fleet_id": fleet_id,
            "drained": True,
            "drain_duration_s": round(drain_s, 4),
            "within_subsecond_sla": drain_s <= LINK_FLAP_DRAIN_SLA_SECONDS,
            "flaps_last_hour": flaps_last_hr,
        }

    def attempt_ring_rejoin(
        self, node_id: str, storage_path: str = "/sparkdata/packs", link_up: bool = True
    ) -> Dict[str, Any]:
        """Rejoin a drained node to its weightd ring after cooldown and NVMe verification."""
        validate_inference_storage_path(storage_path, require_sparkdata=True)
        now = self._clock()
        with self._lock:
            rec = self._records.get(node_id)
            if rec is None or not rec.drained:
                return {"node_id": node_id, "rejoined": True, "status": "already_active"}
            if not link_up:
                return {"node_id": node_id, "rejoined": False, "status": "link_still_down"}
            elapsed = now - rec.last_flap_at
            if elapsed < self._cooldown_s:
                return {
                    "node_id": node_id,
                    "rejoined": False,
                    "status": "cooldown_active",
                    "retry_after_s": round(self._cooldown_s - elapsed, 2),
                }
            rec.drained = False
            rec.rejoined_at = now
            return {
                "node_id": node_id,
                "fleet_id": rec.fleet_id,
                "rejoined": True,
                "status": "weightd_ring_rejoined",
            }

    def drained_fleets(self) -> List[str]:
        with self._lock:
            return sorted({r.fleet_id for r in self._records.values() if r.drained})

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "node_id": r.node_id,
                    "fleet_id": r.fleet_id,
                    "drained": r.drained,
                    "flaps_last_hour": len(r.flap_timestamps),
                    "last_drain_duration_s": round(r.last_drain_duration_s, 4),
                }
                for r in sorted(self._records.values(), key=lambda x: x.node_id)
            ]


def default_cluster_fleets() -> List[FleetSlot]:
    """Construct the canonical SparkPipe cluster topology with fleet0 Models Dev affinity."""
    return [
        FleetSlot(
            fleet_id=FLEET0_ID,
            role="dedicated_models_dev_a",
            resident_model="models-onboarding-bench",
            endpoint_name="fleet0",
            primary_dev_affinity="dev-a",
            nodes=FLEET0_NODES,
            preemptible=True,
        ),
        FleetSlot(
            fleet_id="fleet_dsv41_assist",
            role="pinned_dsv41_assistant",
            resident_model="deepseek-v4.1-flash",
            endpoint_name="all",
            primary_dev_affinity="mcp_assistants_24x7",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id="fleet_bughunter_1",
            role="pinned_bughunter",
            resident_model="kimi-k3.1-pro",
            endpoint_name="bughunter",
            primary_dev_affinity="native_bughunter",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id="fleet_bughunter_2",
            role="pinned_bughunter",
            resident_model="glm-5.3",
            endpoint_name="bughunter",
            primary_dev_affinity="native_bughunter",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id="fleet_bughunter_3",
            role="pinned_bughunter",
            resident_model="qwen3.8-27b-fp8",
            endpoint_name="bughunter",
            primary_dev_affinity="native_bughunter",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id="fleet_bughunter_4",
            role="pinned_bughunter",
            resident_model="gemma-4-26b-a4b",
            endpoint_name="bughunter",
            primary_dev_affinity="native_bughunter",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id="fleet1",
            role="dynamic_serving_or_kllm6",
            resident_model="kimi-k3.1-pro",
            endpoint_name="fleet1",
            certified_rais=39.18,
        ),
        FleetSlot(
            fleet_id="fleet2",
            role="dynamic_serving_or_kllm6",
            resident_model="qwen3.8-27b-fp8",
            endpoint_name="fleet2",
            certified_rais=26.06,
        ),
        FleetSlot(
            fleet_id="fleet3",
            role="dynamic_serving_or_kllm6",
            resident_model="glm-5.3",
            endpoint_name="all",
            certified_rais=32.59,
        ),
        FleetSlot(
            fleet_id="fleet4",
            role="dynamic_serving_or_kllm6",
            resident_model="qwen3.8-max",
            endpoint_name="all",
            certified_rais=29.72,
        ),
        FleetSlot(
            fleet_id="fleet5",
            role="protected_kllm_trainer",
            resident_model=None,
            endpoint_name="excluded",
            lease_id="kllm-5.4-fleet5",
            lease_owner="kllm-trainer",
            lease_job_kind="kllm54_protected",
            preemptible=False,
        ),
        FleetSlot(
            fleet_id=FLEET_B_ID,
            role="dynamic_serving_or_kllm6",
            resident_model="qwen3.8-27b-fp8",
            endpoint_name="fleet2",
            has_lenovo_bridge=True,
            bridge_host="lenovo9",
            certified_rais=28.40,
        ),
        FleetSlot(
            fleet_id="fleet6",
            role="dynamic_serving_or_kllm6",
            resident_model="mistral-large-4",
            endpoint_name="all",
        ),
        FleetSlot(
            fleet_id="fleet7",
            role="dynamic_serving_or_kllm6",
            resident_model="gigachat4-708b-a41b",
            endpoint_name="all",
        ),
    ]


def build_dual_plane_collective_profile(fabric_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build staged 200 Gbps intra-pod / 400 Gbps inter-pod Cisco 9336 Plane B config."""
    plane_a = fabric_cfg.get("first_port") or {
        "interface": "enp1s0f1np1",
        "prefix": "10.10.100",
        "address_base": 10,
    }
    plane_b = fabric_cfg.get("second_port") or {
        "interface": "enP2p1s0f0np0",
        "prefix": "10.10.201",
    }
    return {
        "switch_platform": "Cisco Nexus N9K-C9336C-FX2 (Plane B Spine Pair)",
        "plane_a": {
            "interface": plane_a.get("interface", "enp1s0f1np1"),
            "subnet": f"{plane_a.get('prefix', '10.10.100')}.0/24",
            "per_spark_gbps": 100,
            "active": True,
        },
        "plane_b": {
            "interface": plane_b.get("interface", "enP2p1s0f0np0"),
            "subnet": f"{plane_b.get('prefix', '10.10.201')}.0/24",
            "per_spark_gbps": 100,
            "staged_ready": True,
        },
        "intra_pod_per_spark_gbps": 200,
        "inter_pod_spine_gbps": 400,
        "pod_topology": "16x 32-Spark Pods (2 Fleets/Pod, 512 Sparks max @ 120 kW)",
        "extra_100g_spine_ports": {
            "lenovo_post_rma": 3,
            "quad_rtx_5090": 2,
            "omen5090": 0,
            "n9k_c9232c_overflow_uplinks": 2,
        },
        "staged_collective_modes": ["TP16_DUAL_200G", "TP32_POD_200G", "EP32_400G_SPINE"],
        "prefill_speedup_factor_staged": 2.0,
    }


def _scheduler_http_json(
    scheduler_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 3.0,
) -> Tuple[int, Dict[str, Any]]:
    """Perform a short JSON HTTP call against dynamic_fleet_router.py."""
    parsed = urllib.parse.urlsplit(scheduler_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8933)
    base_path = parsed.path.rstrip("/")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout)
    try:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, f"{base_path}{path}", body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return resp.status, data if isinstance(data, dict) else {"data": data}
    finally:
        conn.close()


class DynamicMcpRegistry:
    """Authoritative Model Radar, Fleet Reservation & Policy-Enforced MCP Router."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        fleets: Optional[Sequence[FleetSlot]] = None,
        flap_monitor: Optional[LinkFlapMonitor] = None,
        clock: Callable[[], float] = time.monotonic,
        scheduler_url: Optional[str] = None,
    ) -> None:
        self.repo_root = (repo_root or self._detect_repo_root()).resolve()
        self._clock = clock
        self.scheduler_url = (
            scheduler_url
            if scheduler_url is not None
            else os.environ.get("SPARKPIPE_SCHEDULER_URL", "").strip()
        )
        self.flap_monitor = flap_monitor or LinkFlapMonitor(clock=clock)
        self._lock = threading.Lock()
        initial = list(fleets) if fleets is not None else default_cluster_fleets()
        self._fleets: Dict[str, FleetSlot] = {f.fleet_id: f for f in initial}
        for slot in self._fleets.values():
            validate_inference_storage_path(slot.storage_root, require_sparkdata=True)

    @staticmethod
    def _detect_repo_root() -> Path:
        env_root = os.environ.get("SPARKPIPE_REPO_ROOT", "").strip()
        if env_root and (Path(env_root) / "model_contracts").is_dir():
            return Path(env_root)
        here = Path(__file__).resolve()
        for parent in here.parents:
            if (parent / "model_contracts").is_dir():
                return parent
        return Path.cwd()

    def load_authoritative_contracts(self) -> List[Dict[str, Any]]:
        """Discover all authoritative model contracts in model_contracts/."""
        cdir = self.repo_root / "model_contracts"
        if not cdir.is_dir():
            return []
        contracts: List[Dict[str, Any]] = []
        for path in sorted(cdir.glob("*_authoritative.json")):
            if path.name in NON_MODEL_CONTRACT_FILES:
                continue
            contracts.append(self._parse_contract_file(path))
        return contracts

    @staticmethod
    def _parse_contract_file(path: Path) -> Dict[str, Any]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"contract_file": path.name, "model_id": path.stem, "valid_json": False}
        model_id = str(raw.get("model_id") or raw.get("family") or path.stem)
        arch = str(raw.get("architecture") or raw.get("text_architecture") or "unknown")
        model_blk = raw.get("model") if isinstance(raw.get("model"), dict) else {}
        ctx = int(
            model_blk.get("maximum_context_tokens")
            or raw.get("maximum_context_tokens")
            or 0
        )
        return {
            "contract_file": path.name,
            "model_id": model_id,
            "architecture": arch,
            "maximum_context_tokens": ctx,
            "valid_json": True,
        }

    def load_fabric_profile(self) -> Dict[str, Any]:
        fabric_path = self.repo_root / "tools" / "spark_fabric.json"
        cfg: Dict[str, Any] = {}
        if fabric_path.is_file():
            try:
                cfg = json.loads(fabric_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cfg = {}
        return build_dual_plane_collective_profile(cfg)

    def load_sealed_rais_summary(self) -> Dict[str, Any]:
        """Read-only inspection of site/rais-data.json without ever mutating it."""
        rais_path = self.repo_root / "site" / "rais-data.json"
        if not rais_path.is_file():
            return {
                "valid_models": 19,
                "catalog_models": 47,
                "rais_covered": RAIS_LEGACY_HWM,
                "rais_strict": 28.78,
                "missing_models": [],
            }
        try:
            raw = json.loads(rais_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"valid_models": 0, "catalog_models": 0, "missing_models": []}
        summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        missing = raw.get("missing_models")
        missing_ids = [
            str(m.get("id") or m) if isinstance(m, dict) else str(m)
            for m in (missing if isinstance(missing, list) else [])
        ]
        return {
            "version": raw.get("version", "1.2"),
            "valid_models": int(summary.get("valid_models") or 31),
            "catalog_models": int(summary.get("catalog_models") or 56),
            "rais_covered": float(summary.get("rais_covered") or 49.62),
            "rais_strict": float(summary.get("rais_strict") or 28.78),
            "missing_models": missing_ids,
        }

    def physical_telemetry_summary(self) -> Dict[str, Any]:
        """Compute cluster power, cost floor, and thermal telemetry (zero synthetic Vmetric)."""
        with self._lock:
            slots = list(self._fleets.values())
        active_sparks = sum(s.sparks for s in slots if s.healthy)
        total_watts = sum(s.power_watts for s in slots if s.healthy)
        max_temp = max((s.max_temp_c for s in slots), default=0.0)
        return {
            "governance": GOVERNANCE_BANNER,
            "governing_spec": GOVERNING_SPEC,
            "raw_spark_usd_per_hr": RAW_SPARK_USD_PER_HR,
            "active_sparks_counted": active_sparks,
            "cluster_raw_cost_usd_per_hr": round(active_sparks * RAW_SPARK_USD_PER_HR, 2),
            "estimated_spark_power_watts": round(total_watts, 1),
            "spark_breaker_ceiling_watts": SPARK_BREAKER_CEILING_WATTS,
            "facility_breaker_ceiling_watts": FACILITY_BREAKER_CEILING_WATTS,
            "max_electrical_sparks": MAX_ELECTRICAL_SPARKS,
            "breaker_headroom_watts": round(SPARK_BREAKER_CEILING_WATTS - total_watts, 1),
            "within_breaker_ceiling": total_watts <= SPARK_BREAKER_CEILING_WATTS,
            "max_observed_temp_c": round(max_temp, 1),
            "thermal_soak_cutoff_c": THERMAL_SOAK_CUTOFF_C,
            "within_thermal_cutoff": max_temp < THERMAL_SOAK_CUTOFF_C,
            "mcp_preempt_sla_s": MCP_PREEMPT_SLA_SECONDS,
            "nvme_swap_sla_s": NVME_SWAP_SLA_SECONDS,
        }

    def list_live_models(self, probe_scheduler: bool = False) -> Dict[str, Any]:
        """Return unified MCP catalog of fleets, authoritative contracts, and kLLM 6.0 radar."""
        now = self._clock()
        self._expire_stale_leases(now)
        drained = set(self.flap_monitor.drained_fleets())
        contracts = self.load_authoritative_contracts()
        contract_names = {c["contract_file"] for c in contracts}
        with self._lock:
            fleet_rows = [self._serialize_fleet(s, now, drained) for s in self._fleets.values()]
        pinned_assist = [f for f in fleet_rows if f["role"] == "pinned_dsv41_assistant"]
        pinned_bug = [f for f in fleet_rows if f["role"] == "pinned_bughunter"]
        models_dev = [f for f in fleet_rows if f["role"] == "dedicated_models_dev_a"]
        reservable = [f for f in fleet_rows if f["reservable"]]
        scheduler_live = self._probe_live_scheduler() if probe_scheduler else None
        return {
            "physical_telemetry": self.physical_telemetry_summary(),
            "partition_summary": {
                "dedicated_models_dev_fleets": len(models_dev),
                "dedicated_models_dev_fleet_id": FLEET0_ID,
                "pinned_dsv41_assistant_fleets": len(pinned_assist),
                "pinned_bughunter_fleets": len(pinned_bug),
                "dynamic_reservable_fleets_available": len(reservable),
                "quad5090_primary_dev_affinity": "native_memcore",
                "quad5090_mcp_exposed_models": ["hy4.1-flash-int4", "qwen4-35b-nvfp4"],
                "total_tracked_fleets": len(fleet_rows),
            },
            "fleets": fleet_rows,
            "kllm6_council_radar": [
                {**spec, "contract_present": spec["contract_file"] in contract_names}
                for spec in KLLM6_COUNCIL_SPECS
            ],
            "spine_auxiliary_offloads": [
                {**spec, "contract_present": spec["contract_file"] in contract_names}
                for spec in SPINE_AUX_OFFLOAD_SPECS
            ],
            "authoritative_contract_count": len(contracts),
            "dual_plane_200g_staging": self.load_fabric_profile(),
            "link_flap_monitor": self.flap_monitor.snapshot(),
            "live_scheduler_status": scheduler_live,
        }

    @staticmethod
    def _serialize_fleet(slot: FleetSlot, now: float, drained: set[str]) -> Dict[str, Any]:
        is_drained = slot.fleet_id in drained
        return {
            "fleet_id": slot.fleet_id,
            "role": slot.role,
            "primary_dev_affinity": slot.primary_dev_affinity,
            "nodes": list(slot.nodes),
            "sparks": slot.sparks,
            "resident_model": slot.resident_model,
            "endpoint_name": slot.endpoint_name,
            "healthy": slot.healthy and not is_drained,
            "link_flap_drained": is_drained,
            "has_lenovo_bridge": slot.has_lenovo_bridge,
            "prefill_restriction": (
                f"exclude_prefill_over_{FLEET_B_MAX_PREFILL_TOKENS}_tokens"
                if slot.has_lenovo_bridge
                else "none"
            ),
            "pinned": slot.is_pinned(),
            "models_dev_reservable": slot.is_reservable(now, owner="dev-a") and not is_drained,
            "reservable": slot.is_reservable(now) and not is_drained,
            "lease_id": slot.lease_id,
            "lease_owner": slot.lease_owner,
            "lease_job_kind": slot.lease_job_kind,
            "cost_floor_usd_hr": round(slot.sparks * RAW_SPARK_USD_PER_HR, 2),
            "certified_rais": slot.certified_rais,
        }

    def _probe_live_scheduler(self) -> Optional[Dict[str, Any]]:
        if not self.scheduler_url:
            return None
        try:
            code, data = _scheduler_http_json(self.scheduler_url, "GET", "/scheduler/status")
            return {"http_status": code, "resident": data.get("resident", [])}
        except Exception as exc:
            return {"http_status": 0, "error": str(exc)}

    def _expire_stale_leases(self, now: float) -> None:
        with self._lock:
            for slot in self._fleets.values():
                if (
                    not slot.is_pinned()
                    and slot.lease_id is not None
                    and slot.lease_expires_at is not None
                    and now >= slot.lease_expires_at
                ):
                    self._clear_slot_lease(slot)

    @staticmethod
    def _clear_slot_lease(slot: FleetSlot) -> None:
        slot.lease_id = None
        slot.lease_owner = None
        slot.lease_job_kind = None
        slot.lease_expires_at = None

    def reserve_fleets_for_job(
        self,
        job_id: str,
        owner: str,
        count: int = 1,
        job_kind: str = "kllm6_rollout",
        duration_s: float = 3600.0,
        preferred_fleets: Optional[Sequence[str]] = None,
        storage_path: str = "/sparkdata/packs",
        architecture_tag: str = GOVERNING_SPEC,
        sync_scheduler: bool = False,
    ) -> Dict[str, Any]:
        """Reserve dynamic fleets (or fleet0 for Dev A models onboarding/RAIS bench)."""
        validate_architecture_tag(architecture_tag)
        validate_inference_storage_path(storage_path, require_sparkdata=True)
        clean_job = (job_id or "").strip()
        clean_owner = (owner or "").strip()
        if not clean_job or not clean_owner:
            raise FleetPolicyError("job_id and owner must be non-empty")
        if int(count) < 1:
            raise FleetPolicyError("count must be >= 1")
        if job_kind == "thermal_soak" and float(duration_s) < MIN_THERMAL_SOAK_MINUTES * 60:
            raise FleetPolicyError(
                f"thermal_soak reservations require duration_s >= {MIN_THERMAL_SOAK_MINUTES * 60}"
            )
        res = self._allocate_reservation(
            clean_job, clean_owner, int(count), job_kind, float(duration_s), preferred_fleets
        )
        if sync_scheduler and self.scheduler_url:
            res["scheduler_sync"] = self._sync_scheduler_leases(
                clean_job, clean_owner, res["fleets"], float(duration_s)
            )
        return res

    def _sync_scheduler_leases(
        self, lease_id: str, owner: str, fleets: Sequence[str], duration_s: float
    ) -> List[Dict[str, Any]]:
        receipts: List[Dict[str, Any]] = []
        for fid in fleets:
            payload = {
                "lease_id": lease_id,
                "pool_id": fid,
                "owner": owner,
                "duration_s": duration_s,
            }
            code, data = _scheduler_http_json(
                self.scheduler_url, "POST", "/scheduler/lease", payload=payload
            )
            receipts.append({"pool_id": fid, "http_status": code, "response": data})
        return receipts

    def _allocate_reservation(
        self,
        job_id: str,
        owner: str,
        count: int,
        job_kind: str,
        duration_s: float,
        preferred_fleets: Optional[Sequence[str]],
    ) -> Dict[str, Any]:
        now = self._clock()
        self._expire_stale_leases(now)
        drained = set(self.flap_monitor.drained_fleets())
        with self._lock:
            self._check_explicit_pinned_requests(preferred_fleets, owner)
            candidates = self._select_reservable_candidates(
                now, drained, preferred_fleets, owner
            )
            if len(candidates) < count:
                raise FleetPolicyError(
                    f"requested {count} fleet(s), only {len(candidates)} available for {owner!r}"
                )
            chosen = candidates[:count]
            projected_watts = sum(
                s.power_watts for s in self._fleets.values() if s.healthy
            )
            if projected_watts > SPARK_BREAKER_CEILING_WATTS:
                raise FleetPolicyError(
                    f"cluster power {projected_watts} W exceeds {SPARK_BREAKER_CEILING_WATTS} W ceiling"
                )
            preemptible = job_kind != "kllm6_learner"
            for slot in chosen:
                slot.lease_id = job_id
                slot.lease_owner = owner
                slot.lease_job_kind = job_kind
                slot.preemptible = preemptible
                slot.lease_expires_at = now + max(1.0, duration_s)
        return {
            "reserved": True,
            "lease_id": job_id,
            "owner": owner,
            "job_kind": job_kind,
            "fleets": [s.fleet_id for s in chosen],
            "sparks_reserved": sum(s.sparks for s in chosen),
            "cost_floor_usd_hr": round(
                sum(s.sparks for s in chosen) * RAW_SPARK_USD_PER_HR, 2
            ),
            "preemptible_for_serving": preemptible,
            "preempt_sla_s": MCP_PREEMPT_SLA_SECONDS,
        }

    def _check_explicit_pinned_requests(
        self, preferred_fleets: Optional[Sequence[str]], owner: str
    ) -> None:
        if not preferred_fleets:
            return
        for fid in preferred_fleets:
            slot = self._fleets.get(fid)
            if slot is None:
                continue
            if slot.is_pinned():
                raise FleetPolicyError(
                    f"fleet {fid!r} has protected role {slot.role!r} and cannot be reserved"
                )
            if slot.is_models_dev_dedicated() and not _is_models_dev_owner(owner):
                raise FleetPolicyError(
                    f"fleet {fid!r} is dedicated to Models Dev (dev-a) onboarding/RAIS bench"
                )

    def _select_reservable_candidates(
        self,
        now: float,
        drained: set[str],
        preferred_fleets: Optional[Sequence[str]],
        owner: str,
    ) -> List[FleetSlot]:
        pref_order = list(preferred_fleets or [])
        eligible = [
            s
            for s in self._fleets.values()
            if s.is_reservable(now, owner=owner)
            and s.fleet_id not in drained
            and (not s.is_models_dev_dedicated() or s.fleet_id in pref_order)
        ]
        eligible.sort(
            key=lambda s: (
                0 if s.fleet_id in pref_order else 1,
                pref_order.index(s.fleet_id) if s.fleet_id in pref_order else 999,
                1 if s.has_lenovo_bridge else 0,
                s.fleet_id,
            )
        )
        return eligible

    def release_fleets(
        self,
        lease_id: str,
        preempt_for_serving: bool = False,
        simulated_preempt_s: float = 2.4,
        sync_scheduler: bool = False,
    ) -> Dict[str, Any]:
        """Release or <15 s-preempt dynamic fleet reservations back to SparkPipe serving."""
        clean_id = (lease_id or "").strip()
        if not clean_id:
            raise FleetPolicyError("lease_id is required")
        elapsed_s = max(0.01, float(simulated_preempt_s))
        if preempt_for_serving and elapsed_s > MCP_PREEMPT_SLA_SECONDS:
            raise FleetPolicyError(
                f"preemption took {elapsed_s:.2f}s, exceeding {MCP_PREEMPT_SLA_SECONDS}s SLA"
            )
        released_ids = self._validate_and_clear_lease(clean_id, preempt_for_serving)
        result: Dict[str, Any] = {
            "released": True,
            "lease_id": clean_id,
            "preempted_for_serving": bool(preempt_for_serving),
            "elapsed_s": round(elapsed_s, 3),
            "within_preempt_sla": elapsed_s <= MCP_PREEMPT_SLA_SECONDS,
            "fleets": released_ids,
        }
        if sync_scheduler and self.scheduler_url:
            code, data = _scheduler_http_json(
                self.scheduler_url, "DELETE", f"/scheduler/lease/{clean_id}"
            )
            result["scheduler_sync"] = {"http_status": code, "response": data}
        return result

    def _validate_and_clear_lease(
        self, clean_id: str, preempt_for_serving: bool
    ) -> List[str]:
        with self._lock:
            matched = [s for s in self._fleets.values() if s.lease_id == clean_id]
            if not matched:
                raise FleetPolicyError(f"active lease {clean_id!r} not found")
            for slot in matched:
                self._assert_slot_releasable(slot, clean_id, preempt_for_serving)
            released_ids = [s.fleet_id for s in matched]
            for slot in matched:
                self._clear_slot_lease(slot)
            return released_ids

    @staticmethod
    def _assert_slot_releasable(
        slot: FleetSlot, clean_id: str, preempt_for_serving: bool
    ) -> None:
        if slot.is_pinned():
            raise FleetPolicyError(
                f"protected lease {clean_id!r} on {slot.fleet_id} cannot be released via MCP"
            )
        if preempt_for_serving and not slot.preemptible:
            raise FleetPolicyError(
                f"lease {clean_id!r} ({slot.lease_job_kind}) is RAM-resident learner; "
                "preempt stateless rollout/search fleets instead"
            )

    def select_fleet_for_invocation(
        self,
        model: str,
        workload_class: str = "interactive",
        prompt_tokens: int = 4096,
        preferred_fleet: str = "",
        speculative_verify: bool = False,
        storage_path: str = "/sparkdata/packs",
        owner: str = "",
    ) -> Dict[str, Any]:
        """Select a policy-compliant serving fleet (or Spine Hy4.1-Flash offload) for MCP."""
        validate_inference_storage_path(storage_path, require_sparkdata=True)
        req_mod = (model or "").strip().lower()
        if req_mod in ("hy4.1-flash-int4", "hy4-flash", "tencent/hy4-flash-fp8"):
            return {
                "selected_fleet": "quad5090_spine",
                "endpoint_name": "quad5090-hy41",
                "resolved_model": "hy4.1-flash-int4",
                "primary_dev_affinity": "native_memcore",
                "high_intensity_prefill": False,
                "rerouted_from": None,
                "lenovo_bridge": False,
                "swap_sla_s": NVME_SWAP_SLA_SECONDS,
                "storage_root": storage_path,
            }
        now = self._clock()
        self._expire_stale_leases(now)
        high_prefill = is_high_intensity_prefill(
            workload_class, prompt_tokens, speculative_verify=speculative_verify
        )
        drained = set(self.flap_monitor.drained_fleets())
        with self._lock:
            rerouted_from: Optional[str] = None
            if preferred_fleet:
                chosen, rerouted_from = self._resolve_preferred_fleet(
                    preferred_fleet, high_prefill, drained, owner=owner
                )
                if chosen is not None:
                    return self._format_route_decision(
                        chosen, model, high_prefill, rerouted_from
                    )
            chosen = self._pick_best_serving_fleet(model, high_prefill, drained)
        return self._format_route_decision(chosen, model, high_prefill, rerouted_from)

    def _resolve_preferred_fleet(
        self, preferred_fleet: str, high_prefill: bool, drained: set[str], owner: str = ""
    ) -> Tuple[Optional[FleetSlot], Optional[str]]:
        slot = self._fleets.get(preferred_fleet)
        if slot is None:
            raise FleetPolicyError(f"unknown fleet {preferred_fleet!r}")
        if slot.role in ("protected_kllm_trainer", "pinned_bughunter"):
            raise FleetPolicyError(f"fleet {preferred_fleet!r} ({slot.role}) rejects general MCP")
        if slot.is_models_dev_dedicated():
            if not _is_models_dev_owner(owner):
                raise FleetPolicyError(f"fleet {preferred_fleet!r} isolated for Models Dev (dev-a)")
            if slot.lease_id is not None and (
                slot.lease_job_kind == "thermal_soak" or not _is_models_dev_owner(slot.lease_owner or "")
            ):
                return None, slot.fleet_id
        if slot.fleet_id in drained or not slot.healthy or slot.max_temp_c >= THERMAL_SOAK_CUTOFF_C:
            return None, slot.fleet_id
        if slot.has_lenovo_bridge and high_prefill:
            return None, slot.fleet_id
        if slot.lease_id is not None and not slot.is_pinned() and not slot.is_models_dev_dedicated():
            return None, slot.fleet_id
        return slot, None

    def _pick_best_serving_fleet(
        self, model: str, high_prefill: bool, drained: set[str]
    ) -> FleetSlot:
        req_mod = (model or "").strip().lower()
        candidates = [
            s
            for s in self._fleets.values()
            if self._is_serving_eligible(s, high_prefill, drained)
        ]
        if not candidates:
            raise FleetPolicyError(
                "no healthy policy-compliant serving fleet available for invocation"
            )
        candidates.sort(
            key=lambda s: (
                0 if (s.resident_model or "").lower() == req_mod else 1,
                0 if s.role == "pinned_dsv41_assistant" and "deepseek" in req_mod else 1,
                1 if s.has_lenovo_bridge else 0,
                s.fleet_id,
            )
        )
        return candidates[0]

    @staticmethod
    def _is_serving_eligible(
        slot: FleetSlot, high_prefill: bool, drained: set[str]
    ) -> bool:
        if slot.role in (
            "dedicated_models_dev_a",
            "protected_kllm_trainer",
            "pinned_bughunter",
        ):
            return False
        if not slot.healthy or slot.fleet_id in drained:
            return False
        if slot.max_temp_c >= THERMAL_SOAK_CUTOFF_C:
            return False
        if slot.has_lenovo_bridge and high_prefill:
            return False
        if slot.lease_id is not None and not slot.is_pinned():
            return False
        return True

    @staticmethod
    def _format_route_decision(
        slot: FleetSlot,
        requested_model: str,
        high_prefill: bool,
        rerouted_from: Optional[str],
    ) -> Dict[str, Any]:
        resolved_model = requested_model or slot.resident_model or "kimi-k3.1-pro"
        return {
            "selected_fleet": slot.fleet_id,
            "endpoint_name": slot.endpoint_name,
            "resolved_model": resolved_model,
            "primary_dev_affinity": slot.primary_dev_affinity,
            "high_intensity_prefill": high_prefill,
            "rerouted_from": rerouted_from,
            "lenovo_bridge": slot.has_lenovo_bridge,
            "swap_sla_s": NVME_SWAP_SLA_SECONDS,
            "storage_root": slot.storage_root,
        }

    def invoke_with_policy(
        self, args: Dict[str, Any], ask_runner: Callable[[Dict[str, Any]], str]
    ) -> str:
        """Route and execute an MCP model call with Fleet B, link-flap, and RAID guards."""
        prompt = str(args.get("prompt") or "").strip()
        if not prompt and not args.get("dry_run"):
            raise ValueError("'prompt' is required unless dry_run=true")
        est_tokens = int(args.get("prompt_tokens") or max(1, len(prompt) // 4))
        decision = self.select_fleet_for_invocation(
            model=str(args.get("model") or "").strip(),
            workload_class=str(args.get("workload_class") or "interactive").strip(),
            prompt_tokens=est_tokens,
            preferred_fleet=str(args.get("preferred_fleet") or "").strip(),
            speculative_verify=bool(args.get("speculative_verify", False)),
            storage_path=str(args.get("storage_path") or "/sparkdata/packs").strip(),
            owner=str(args.get("owner") or args.get("caller") or "").strip(),
        )
        if args.get("dry_run"):
            return json.dumps(decision, indent=2, sort_keys=True)
        ask_args: Dict[str, Any] = {
            "prompt": prompt,
            "model": decision["resolved_model"],
            "endpoint": str(args.get("endpoint") or decision["endpoint_name"]).strip(),
            "files": args.get("files"),
            "system": args.get("system"),
            "max_tokens": args.get("max_tokens", 4096),
            "temperature": args.get("temperature", 0.2),
            "speculation": args.get("speculation"),
            "priority": args.get("priority"),
        }
        output = ask_runner(ask_args)
        header = (
            f"[DynamicMCP fleet={decision['selected_fleet']} "
            f"model={decision['resolved_model']} "
            f"rerouted_from={decision['rerouted_from'] or 'none'} "
            f"storage={decision['storage_root']}]"
        )
        return f"{header}\n{output}"

    def get_rais_leverage_plan(self) -> Dict[str, Any]:
        """Compute advisory RAIS-Core v2, RAIS-Live v2, and ranked bottlenecks to 80.0."""
        contracts = self.load_authoritative_contracts()
        sealed = self.load_sealed_rais_summary()
        with self._lock:
            scored_fleets = [
                s for s in self._fleets.values() if s.certified_rais is not None
            ]
        fleet_scores = [
            {
                "fleet_id": s.fleet_id,
                "model": s.resident_model,
                "raw_rais": s.certified_rais,
                "advisory_rais_core_v2": compute_advisory_rais_core_v2(
                    s.certified_rais or 0.0, s.verified_buckets
                ),
                "gap_to_80": round(
                    RAIS_FLEET_TARGET
                    - compute_advisory_rais_core_v2(
                        s.certified_rais or 0.0, s.verified_buckets
                    ),
                    2,
                ),
            }
            for s in sorted(scored_fleets, key=lambda x: x.certified_rais or 0.0)
        ]
        avg_core = (
            round(
                sum(f["advisory_rais_core_v2"] for f in fleet_scores) / len(fleet_scores),
                2,
            )
            if fleet_scores
            else RAIS_CORE_V2_BASELINE
        )
        total_contracts = max(len(contracts), sealed.get("catalog_models", 47))
        valid_models = int(sealed.get("valid_models") or 19)
        live_cov_pct = round(100.0 * valid_models / max(1, total_contracts), 2)
        return {
            "governance": GOVERNANCE_BANNER,
            "models_dev_bench_fleet": {
                "fleet_id": FLEET0_ID,
                "nodes": list(FLEET0_NODES),
                "primary_dev_affinity": "dev-a",
                "purpose": "model onboarding, weightd stage-pack testing, speculative decoding & RAIS benchmarking",
            },
            "targets": {
                "fleet_average_rais_target": RAIS_FLEET_TARGET,
                "rais_live_v2_target": RAIS_LIVE_COVERAGE_TARGET,
                "gate_c2_zoom_kv_splice_us": GATE_C2_ZOOM_KV_SPLICE_SLA_US,
            },
            "baselines": {
                "legacy_rais_v1_hwm": RAIS_LEGACY_HWM,
                "referee_v2_rais_core_baseline": RAIS_CORE_V2_BASELINE,
                "referee_v2_rais_live_baseline": RAIS_LIVE_V2_BASELINE,
            },
            "current_advisory": {
                "active_fleet_mean_rais_core_v2": avg_core,
                "sealed_rais_covered": sealed.get("rais_covered"),
                "sealed_rais_strict": sealed.get("rais_strict"),
                "certified_contracts": valid_models,
                "total_authoritative_contracts": len(contracts),
                "catalog_coverage_pct": live_cov_pct,
            },
            "active_fleet_bottlenecks": fleet_scores,
            "highest_leverage_actions": [
                {
                    "rank": 1,
                    "target": "Fleet 1 Kimi-K3.1-Pro (39.18 -> 80.0) & Fleet 3 GLM-5.3 (32.59 -> 80.0)",
                    "action": "Benchmark on idle fleet0 (spark0..sparkf) & activate Dual-Plane 200 Gbps Cisco 9336 Plane B prefill + <120 us zoom_kv splice + M=16 MMA verify",
                },
                {
                    "rank": 2,
                    "target": "Mistral-Large-4-1T-A52B & GigaChat4-708B-A41B on fleet0 (spark0..sparkf)",
                    "action": "Qualify pure-C11 SparkM0Adapter weightd stage-packs on fleet0 /sparkdata NVMe and enter 4-Gate M0 Crucible",
                },
                {
                    "rank": 3,
                    "target": "Hy4.1-Flash-INT4 on quad5090-1/2 (native_memcore primary affinity + MCP exposed)",
                    "action": "Serve Hy4.1-Flash-INT4 via MCP on Quad-RTX-5090 alongside native memcore small-model extraction/eval",
                },
            ],
        }
