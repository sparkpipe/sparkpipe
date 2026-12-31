#!/usr/bin/env python3
"""Phase-2 fleet-agnostic :8933 scheduler, direct-100GbE tap manifest, and dynamic router builder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "tools" / "serving") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools" / "serving"))

import pinned_fleet_router as pfr  # noqa: E402

SPINE_100G_TAP_IP = "10.10.201.201"
SPINE_MGMT_DRAFT_IP = "172.30.0.36"
BREAKER_CEILING_KW = 120.0
ACTIVE_SERVING_POOLS = ("fleet1", "fleet2")
EXCLUDED_POOLS = ("fleet0",) + tuple(f"fleet{i}" for i in range(3, 13))


def _local_url(port: int) -> str:
    return "http:" + f"//127.0.0.1:{port}"


def build_phase2_tap_manifest(
    tap_host: str = SPINE_100G_TAP_IP,
    draft_host: str = SPINE_MGMT_DRAFT_IP,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "spine_host": "quad5090-1",
        "tap_transport": "direct_100gbe_vlan201_nonblocking",
        "tap_host": tap_host,
        "draft_host": draft_host,
        "lanes": {
            "deepseek-v4.1-flash": {
                "draftd_lane": "deepseek-v4.1-flash",
                "model_tag": "dsv41_flash_tp4_stage",
                "draft_server": {"host": draft_host, "port": 7712, "depth": 15, "wait_ms": 12},
                "adapter_taps": {"entries": "o36,o37,o38", "stream": f"{tap_host}:7711", "rank": 0},
            },
            "qwen3.8-max": {
                "draftd_lane": "qwen3.8-max",
                "model_tag": "qwen38_max_stage",
                "draft_server": {"host": draft_host, "port": 7752, "depth": 8, "wait_ms": 9},
                "adapter_taps": {"entries": "o4,o20,o36,o56,o72,o88", "stream": f"{tap_host}:7751", "rank": 0},
            },
            "glm-5.3": {
                "draftd_lane": "glm-5.3-fp8",
                "model_tag": "glm53_full_tp16_stage",
                "draft_server": {"host": draft_host, "port": 7792, "depth": 8, "wait_ms": 12},
                "adapter_taps": {"entries": "o2,o20,o39,o58,o75", "stream": f"{tap_host}:17795", "rank": 0},
            },
            "glm-5.4": {
                "draftd_lane": "glm-5.4",
                "model_tag": "glm54_tp16_stage",
                "draft_server": {"host": draft_host, "port": 7822, "depth": 8, "wait_ms": 12},
                "adapter_taps": {"entries": "o3,o27,o53,o79,o102", "stream": f"{tap_host}:7821", "rank": 0},
            },
            "kimi-k3.1-pro": {
                "draftd_lane": "kimi-k3.1-pro",
                "model_tag": "k31_stage",
                "draft_server": {"host": draft_host, "port": 7722, "depth": 8, "wait_ms": 9},
                "adapter_taps": {"entries": "o75,o79,o83,o87,o91", "stream": f"{tap_host}:7721", "rank": 0},
            },
        },
    }


def build_phase2_scheduler_config(base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(base_cfg))
    excluded = list(EXCLUDED_POOLS)
    sched = dict(out.get("scheduler") or {})
    sched["static_excluded_pools"] = excluded
    sched["breaker_ceiling_kw"] = BREAKER_CEILING_KW
    sched["routing_mode"] = "fleet_agnostic_dynamic_pools"
    sched["compact_kv_max_bytes_per_token"] = pfr.COMPACT_KV_MAX_BYTES_PER_TOKEN
    out["scheduler"] = sched
    out["static_excluded_pools"] = excluded

    tap_manifest = build_phase2_tap_manifest()["lanes"]
    active_pools = list(ACTIVE_SERVING_POOLS)
    catalog: List[Dict[str, Any]] = []
    seen = set()

    for raw_entry in out.get("catalog") or []:
        entry = dict(raw_entry)
        mid = str(entry["id"]).strip()
        seen.add(mid)
        # Remove all hardcoded static upstream pins in Phase 2
        entry["upstreams"] = []
        compact = pfr.is_compact_global_kv_model(mid, entry)
        entry["global_kv_enabled"] = compact
        entry["kv_policy"] = "global_compact_mla" if compact else "local_soft_fleet_affinity"

        if mid == "deepseek-v4.1-flash":
            entry["quant"] = "fp8+mxfp4"
            entry["tp"] = 4
            entry["min_resident"] = 4
            entry["max_replicas"] = len(active_pools) * 4
            entry["draftd_lane"] = "deepseek-v4.1-flash"
            entry["nvme_pools"] = list(active_pools)
        elif mid == "qwen3.8-max":
            entry["draftd_lane"] = "qwen3.8-max"
            entry["nvme_pools"] = list(active_pools)
        elif mid == "glm-5.3":
            entry["draftd_lane"] = "glm-5.3-fp8"
            entry["nvme_pools"] = list(active_pools)
        elif entry.get("tp", 16) >= 16:
            entry["nvme_pools"] = list(active_pools)

        if mid in tap_manifest:
            entry["tap_stream"] = tap_manifest[mid]["adapter_taps"]["stream"]
            entry["tap_entries"] = tap_manifest[mid]["adapter_taps"]["entries"]
        catalog.append(entry)

    extra_models = [
        {
            "id": "glm-5.4",
            "aliases": ["glm54", "glm-5.4-nvfp4", "zai-org/GLM-5.4"],
            "upstream_model": "glm-5.4",
            "quant": "nvfp4",
            "tp": 16,
            "context_window": 1048576,
            "max_output_tokens": 131072,
            "min_resident": 0,
            "max_replicas": 2,
            "draftd_lane": "glm-5.4",
            "pack_subdir": "glm54.nvfp4.tp16",
            "estimated_swap_s": 38,
            "nvme_pools": list(active_pools),
            "upstreams": [],
            "global_kv_enabled": False,
            "kv_policy": "local_soft_fleet_affinity",
            "tap_stream": tap_manifest["glm-5.4"]["adapter_taps"]["stream"],
            "tap_entries": tap_manifest["glm-5.4"]["adapter_taps"]["entries"],
        },
        {
            "id": "glm-5.4-fp8",
            "aliases": ["glm54-fp8", "zai-org/GLM-5.4-FP8"],
            "upstream_model": "glm-5.4-fp8",
            "quant": "fp8",
            "tp": 16,
            "context_window": 1048576,
            "max_output_tokens": 131072,
            "min_resident": 0,
            "max_replicas": 1,
            "draftd_lane": "glm-5.4",
            "pack_subdir": "glm54.fp8.tp16",
            "estimated_swap_s": 48,
            "nvme_pools": list(active_pools),
            "upstreams": [],
            "global_kv_enabled": False,
            "kv_policy": "local_soft_fleet_affinity",
            "tap_stream": tap_manifest["glm-5.4"]["adapter_taps"]["stream"],
            "tap_entries": tap_manifest["glm-5.4"]["adapter_taps"]["entries"],
        },
        {
            "id": "glm-5.4-l12p1",
            "aliases": ["glm54-l12p1"],
            "upstream_model": "glm-5.4-l12p1",
            "quant": "l12p1",
            "tp": 16,
            "context_window": 1048576,
            "max_output_tokens": 131072,
            "min_resident": 0,
            "max_replicas": 1,
            "draftd_lane": "glm-5.4",
            "pack_subdir": "glm54.l12p1.tp16",
            "estimated_swap_s": 54,
            "nvme_pools": list(active_pools),
            "upstreams": [],
            "global_kv_enabled": False,
            "kv_policy": "local_soft_fleet_affinity",
            "tap_stream": tap_manifest["glm-5.4"]["adapter_taps"]["stream"],
            "tap_entries": tap_manifest["glm-5.4"]["adapter_taps"]["entries"],
        },
        {
            "id": "ling-3.3-flash",
            "aliases": ["ling33-flash", "ling33_flash", "inclusionAI/Ling-3.3-flash"],
            "upstream_model": "ling-3.3-flash",
            "quant": "fp8",
            "tp": 16,
            "context_window": 262144,
            "max_output_tokens": 65536,
            "min_resident": 0,
            "max_replicas": 2,
            "draftd_lane": "ling-3.3-flash",
            "pack_subdir": "ling33_flash.fp8.tp16",
            "estimated_swap_s": 42,
            "nvme_pools": list(active_pools),
            "upstreams": [],
            "global_kv_enabled": False,
            "kv_policy": "local_soft_fleet_affinity",
        },
    ]
    for em in extra_models:
        if em["id"] not in seen:
            catalog.append(em)
            seen.add(em["id"])
    out["catalog"] = catalog

    pool_swappers = {"fleet1": 8541, "fleet2": 8542}
    pool_port_bases = {"fleet1": 18800, "fleet2": 8580}
    nvme_all = [m["id"] for m in catalog if m.get("nvme_pools")]
    pools_out: List[Dict[str, Any]] = []
    for pid in active_pools:
        pbase = pool_port_bases[pid]
        if pid == "fleet2":
            mups = {
                "kimi-k3.1-pro": _local_url(8582),
                "glm-5.3": _local_url(8682),
                "qwen3.8-max": _local_url(8792),
                "step-5-preview": _local_url(8830),
                "deepseek-v4.1-flash": _local_url(18631),
                "glm-5.4": _local_url(8684),
                "glm-5.4-fp8": _local_url(8685),
                "glm-5.4-l12p1": _local_url(8686),
                "ling-3.3-flash": _local_url(8892),
            }
        else:
            mups = {m["id"]: _local_url(pbase + idx) for idx, m in enumerate(catalog)}
        pools_out.append({
            "id": pid,
            "sparks": 16,
            "allow_split": True,
            "swapper_url": _local_url(pool_swappers[pid]),
            "swapper_token_file": "/opt/sparkpipe/datacenter/router-state/swap_token",
            "model_upstreams": mups,
            "nvme_models": list(nvme_all),
        })
    out["pools"] = pools_out
    return out


def upgrade_dynamic_router_source(router_src: str) -> str:
    """Inject compact-KV global MLA policy, soft fleet reload affinity, and excluded-pool guard."""
    if "last_resident_pool" in router_src and "global_compact_mla" in router_src:
        return router_src

    out = router_src
    cat_field = "    nvme_pools: List[str] = field(default_factory=list)  # pool IDs where pack is pre-staged on NVMe"
    cat_repl = (
        cat_field
        + "\n    global_kv_enabled: bool = False\n    kv_policy: str = \"local_soft_fleet_affinity\""
    )
    assert cat_field in out, "CatalogModel nvme_pools field not found"
    out = out.replace(cat_field, cat_repl, 1)

    state_init = "        self.total_requests_served: int = 0"
    state_repl = (
        state_init
        + "\n        self.last_resident_pool: Dict[str, str] = {}\n        self.excluded_pools: set = set()"
    )
    assert state_init in out, "SchedulerState init marker not found"
    out = out.replace(state_init, state_repl, 1)

    cm_build = "                nvme_pools=[str(p) for p in (entry.get(\"nvme_pools\") or [])],"
    cm_repl = (
        cm_build
        + "\n                global_kv_enabled=bool(entry.get(\"global_kv_enabled\", mid.startswith((\"deepseek-v4.1\", \"kimi-k3\")))),"
        + "\n                kv_policy=str(entry.get(\"kv_policy\") or (\"global_compact_mla\" if entry.get(\"global_kv_enabled\", mid.startswith((\"deepseek-v4.1\", \"kimi-k3\"))) else \"local_soft_fleet_affinity\")),"
    )
    assert cm_build in out, "CatalogModel constructor marker not found"
    out = out.replace(cm_build, cm_repl, 1)

    excl_anchor = "        pools: Dict[str, PoolSpec] = {}"
    excl_repl = (
        "        excl_set = set(str(x) for x in (raw.get(\"static_excluded_pools\") or sched_cfg.get(\"static_excluded_pools\") or []))\n"
        + excl_anchor
    )
    assert excl_anchor in out, "pools dict marker not found"
    out = out.replace(excl_anchor, excl_repl, 1)

    pool_loop = "            pid = str(p[\"id\"]).strip()"
    pool_loop_repl = pool_loop + "\n            if pid in excl_set:\n                continue"
    assert pool_loop in out, "pool loop marker not found"
    out = out.replace(pool_loop, pool_loop_repl, 1)

    lock_assign = "            self.pools = pools"
    lock_assign_repl = lock_assign + "\n            self.excluded_pools = excl_set"
    assert lock_assign in out, "self.pools assignment not found"
    out = out.replace(lock_assign, lock_assign_repl, 1)

    sup_anchor = "    def _pool_supports_model(self, pool_id: str, model: CatalogModel) -> bool:"
    sup_repl = (
        "    def _soft_affinity_rank(self, pool_id: str, model: CatalogModel) -> int:\n"
        "        if model.global_kv_enabled:\n"
        "            return 0\n"
        "        pref = self.last_resident_pool.get(model.id)\n"
        "        return 0 if (pref and pref == pool_id) else 1\n\n"
        + sup_anchor
    )
    assert sup_anchor in out, "_pool_supports_model not found"
    out = out.replace(sup_anchor, sup_repl, 1)

    pool_guard = "        pspec = self.pools.get(pool_id)"
    pool_guard_repl = "        if pool_id in self.excluded_pools:\n            return False\n" + pool_guard
    assert pool_guard in out, "pool_guard not found"
    out = out.replace(pool_guard, pool_guard_repl, 1)

    for old_sort, new_sort in (
        (
            "exact.sort(key=lambda s: (0 if s.pool_id in model.nvme_pools else 1, s.pool_id, s.rank_start))",
            "exact.sort(key=lambda s: (self._soft_affinity_rank(s.pool_id, model), 0 if s.pool_id in model.nvme_pools else 1, s.pool_id, s.rank_start))",
        ),
        (
            "larger.sort(key=lambda s: (s.tp, 0 if s.pool_id in model.nvme_pools else 1, s.pool_id, s.rank_start))",
            "larger.sort(key=lambda s: (s.tp, self._soft_affinity_rank(s.pool_id, model), 0 if s.pool_id in model.nvme_pools else 1, s.pool_id, s.rank_start))",
        ),
        (
            "idle_cands.sort(key=lambda s: (0 if s.pool_id in model.nvme_pools else 1, s.tp, s.rank_start))",
            "idle_cands.sort(key=lambda s: (self._soft_affinity_rank(s.pool_id, model), 0 if s.pool_id in model.nvme_pools else 1, s.tp, s.rank_start))",
        ),
        (
            "cands.sort(key=lambda s: (self.eviction_cost(s, now), 0 if s.pool_id in model.nvme_pools else 1, s.last_active_ts))",
            "cands.sort(key=lambda s: (self.eviction_cost(s, now), self._soft_affinity_rank(s.pool_id, model), 0 if s.pool_id in model.nvme_pools else 1, s.last_active_ts))",
        ),
    ):
        assert old_sort in out, f"sort line not found: {old_sort}"
        out = out.replace(old_sort, new_sort, 1)

    act_ok = "                sl.state = \"ACTIVE\"\n                sl.model_id = target_model"
    act_ok_repl = act_ok + "\n                self.last_resident_pool[target_model] = sl.pool_id"
    assert act_ok in out, "activation success block not found"
    out = out.replace(act_ok, act_ok_repl, 1)

    mlist_pin = "                    \"pinned\": bool(cm.static_upstreams),"
    mlist_repl = (
        mlist_pin
        + "\n                    \"global_kv_enabled\": cm.global_kv_enabled,"
        + "\n                    \"kv_policy\": cm.kv_policy,"
        + "\n                    \"preferred_reload_pool\": None if cm.global_kv_enabled else self.last_resident_pool.get(cm.id),"
    )
    assert mlist_pin in out, "models_list pinned key not found"
    out = out.replace(mlist_pin, mlist_repl, 1)
    return out


def stage_datacenter_files(dc_root: Path) -> Dict[str, str]:
    base_sched = json.loads((dc_root / "config" / "spine_all_scheduler.json").read_text(encoding="utf-8"))
    phase2_sched = build_phase2_scheduler_config(base_sched)
    tap_manifest = build_phase2_tap_manifest()
    base_router = (dc_root / "tools" / "dynamic_fleet_router.py").read_text(encoding="utf-8")
    phase2_router = upgrade_dynamic_router_source(base_router)

    p_sched = dc_root / "config" / "spine_all_scheduler.phase2.json"
    p_taps = dc_root / "config" / "phase2_tap_patch_manifest.json"
    p_router = dc_root / "tools" / "dynamic_fleet_router.phase2.py"
    p_sched.write_text(json.dumps(phase2_sched, indent=2) + "\n", encoding="utf-8")
    p_taps.write_text(json.dumps(tap_manifest, indent=2) + "\n", encoding="utf-8")
    p_router.write_text(phase2_router, encoding="utf-8")
    p_router.chmod(0o755)
    return {"scheduler": str(p_sched), "tap_manifest": str(p_taps), "router": str(p_router)}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage Phase-2 fleet-agnostic :8933 scheduler, tap manifest, and router")
    ap.add_argument("--dc-root", default="/opt/sparkpipe/datacenter")
    ap.add_argument("--stage", action="store_true")
    ns = ap.parse_args(argv)
    if ns.stage:
        res = stage_datacenter_files(Path(ns.dc_root))
        print(json.dumps(res, indent=2))
        return 0
    print(json.dumps(build_phase2_tap_manifest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
