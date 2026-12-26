#!/usr/bin/env python3
from collections import Counter
from pathlib import Path
import re, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devcycle"))
from fleet_pillar_policy import *  # noqa: E402,F403

_LLDP_KV_RE = re.compile(r"^lldp\.([^.]+)\.(chassis\.name|port\.(?:descr|id))=(.+)$", re.M)
_REC_KEYS = "host fleet table pod_id zone_id tunnel_id leaf_switch datacenter_breaker_domain high_intensity_prefill_allowed".split()


def _node_record(host, fid, meta, lsw=None):
    zid, dc = meta["zone"], meta["zone"] != OFFICE_ZONE_ID
    return dict(zip(_REC_KEYS, (host, fid, meta["table"], zid if dc else None, zid, DATACENTER_TUNNEL_ID if dc else None, lsw or meta["leaf_switch"], dc, host not in EXCLUDED_HIGH_INTENSITY_PREFILL_NODES)))


PHYSICAL_NODE_INDEX = {sp: _node_record(sp, fid, fm) for fid, fm in PHYSICAL_FLEETS.items() for sp in fm["sparks"].split()}


def zone_for_fleet_index(n):
    return PHYSICAL_FLEETS[f"fleet{n}"]["zone"]


def estimate_node_wall_power_w(gpu_w, cpu_pct):
    return (gpu_w + NON_GPU_IDLE_SOC_W + NON_GPU_CPU_FULL_DELTA_W * max(0.0, min(1.0, cpu_pct / 100.0))) / AC_DC_PSU_EFFICIENCY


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
    return next((hits[i] for dc in (True, False) for i in (*LLDP_POD_PROBE_INTERFACES, *hits) if i in hits and (hits[i][0] in DC_POD_LEAF_SWITCHES) == dc), (None, None))


def classify_spark_node(hostname, leaf_switch=None, leaf_port=None, lldp_neighbors=None):
    raw = hostname.strip().lower().split(".")[0]
    host = NODE_HOSTNAME_ALIASES.get(raw, raw)
    if host in DC_LENOVO_TABLE_HELPERS:
        return _node_record(host, DC_LENOVO_TABLE_HELPERS[host]["fleet"], DC_LENOVO_TABLE_HELPERS[host])
    if host in CONFIRMED_H3C_RMA_NODES:
        raise ValueError(f"Confirmed H3C RMA node {host}")
    if not leaf_switch and lldp_neighbors:
        leaf_switch, leaf_port = select_lldp_leaf(lldp_neighbors)
    sw = (leaf_switch or "").strip().lower().split(".")[0]
    if sw in LEAF_SWITCHES:
        hit = re.search(r"/(\d+)(?:/\d+)?$", str(leaf_port or ""))
        fid = LEAF_SWITCHES[sw]["even_fleet" if hit and int(hit[1]) % 2 == 0 else "odd_fleet"]
        return _node_record(host, fid, PHYSICAL_FLEETS[fid], sw)
    return dict(PHYSICAL_NODE_INDEX[host])


def classify_lldp_zone_buckets(lldp_by_host):
    recs = {r["host"]: r for h, raw in lldp_by_host.items() for r in (classify_spark_node(h, lldp_neighbors=raw),)}
    return recs, dict(Counter(r["zone_id"] for r in recs.values()))
