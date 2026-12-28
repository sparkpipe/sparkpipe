#!/usr/bin/env python3
from __future__ import annotations
import argparse
import concurrent.futures as cf
import contextvars
import hashlib
import hmac
import stat
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sparkpipe_omni_bridge import BATCH_TOOL_SCHEMA, LocalMemcoreBatchStore

SERVER_NAME = "sparkpipe-shadow-manager-mcp"
SERVER_VERSION = "6.1.0"
MCP_PROTOCOL_VERSION = "2025-06-18"
_V5_UNIFIED_8933_ENDPOINTS = ["http://127.0.0.1:8933/v1", "http://100.123.97.61:8933/v1"]
_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_REQ_CTX = contextvars.ContextVar("_mcp_ctx", default={})
_LB_LOCK = threading.Lock()
_LB_CACHE = {"ts": 0.0, "snap": None}
_SESS_LOCK = threading.Lock()
_SESS_CFG = {}
_PRIORS = json.loads('{"Hy4.1-Flash-INT4":94.8,"hy4.1-flash-int4":94.8,"deepseek-v4.1-flash-1214":93.4,"deepseek-v4.1-flash":93.4,"dsv41-flash-1214":93.4,"dsv41-flash":93.4}')
DSV41_ASSISTANTS = json.loads('{"ops_telemetry":"Summarize SparkPipe fleet telemetry concisely.","code_anticheat":"Audit code invariants and anti-cheat rules concisely.","silicon_bench":"Analyze SM120/GB10 roofline metrics concisely.","shadow_manager":"Synthesize bitemporal Spine MemCore state concisely."}')


def sparkpipe_mcp_select_tp4_mediator(candidates):
    best_id, best_sc = "", -1.0
    for it in (candidates or ()):
        if not isinstance(it, dict):
            continue
        mid = str(it.get("model_id") or "").strip()
        sc = float(it.get("crucible_score", -1.0))
        if not mid or it.get("healthy") is not True or it.get("distilled_schema_ok") is not True or it.get("tp_degree", 0) != 4 or sc < 0.0:
            continue
        if sc > best_sc or (sc == best_sc and (not best_id or mid < best_id)):
            best_sc, best_id = sc, mid
    if not best_id:
        return {"ok": False, "reason": "no_qualified_tp4_mediator", "invariant": "T13"}
    return {"ok": True, "invariant": "T13", "selected_model": best_id, "crucible_score": round(best_sc, 4)}


def _valid_model(val):
    s = (val or "").strip()
    if not s:
        raise ValueError("empty tp4_mediator_model")
    if s.lower() == "auto":
        return "auto"
    if not _MODEL_RE.match(s):
        raise ValueError(f"invalid tp4_mediator_model: {s!r}")
    return s


class MemcoreShadowStore:
    def __init__(self, db_path, memoryd_url="http://127.0.0.1:18970", memoryd_token="", self_url="http://127.0.0.1:18971/"):
        self.db_path = db_path
        self.memoryd_url = memoryd_url.rstrip("/")
        self.memoryd_token = memoryd_token
        self.self_url = self_url
        self._greeted_proto1 = False
        self.batch_store = LocalMemcoreBatchStore(pathlib.Path(db_path) if db_path else None)
        self._init_db()

    def _init_db(self):
        if not self.db_path or self.db_path == ":memory:":
            return
        ap = os.path.abspath(self.db_path)
        parent = os.path.dirname(ap)
        if parent in ("/tmp", "/var/tmp", "/dev/shm") or os.path.islink(parent) or os.path.islink(ap):
            raise ValueError(f"refusing shared/symlinked shadow DB path: {self.db_path!r}")
        os.makedirs(parent, mode=0o700, exist_ok=True)
        os.chmod(parent, 0o700)
        if os.lstat(parent).st_uid != os.getuid() or stat.S_IMODE(os.lstat(parent).st_mode) != 0o700:
            raise ValueError(f"shadow DB directory must be mode 0700 owned by current uid: {parent!r}")
        fd = os.open(ap, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        os.chmod(ap, 0o600)
        with sqlite3.connect(ap, timeout=5.0) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS tenant_mediator_configs ("
                "tenant_id TEXT PRIMARY KEY, tp4_mediator_model TEXT NOT NULL DEFAULT 'auto', "
                "strict_model_pin INTEGER NOT NULL DEFAULT 0, share_opt_in INTEGER NOT NULL DEFAULT 0, "
                "min_commitment_epochs INTEGER NOT NULL DEFAULT 1, opt_in_epoch INTEGER NOT NULL DEFAULT 0, "
                "cooldown_until_epoch INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL)"
            )
            c.commit()

    def _mem_req(self, path, body=None, timeout=1.5):
        hdrs = {"Content-Type": "application/json"}
        if self.memoryd_token:
            hdrs["Authorization"] = f"Bearer {self.memoryd_token}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.memoryd_url}{path}", data=data, headers=hdrs, method="GET" if body is None else "POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))

    def probe_native_memoryd(self):
        try:
            h = self._mem_req("/health", None, 1.0)
            if not h.get("greeted") and not self._greeted_proto1:
                try:
                    hr = self._mem_req("/v1/hello", {"protocol": 1, "host_url": self.self_url}, 1.2)
                    self._greeted_proto1 = bool(hr.get("ok", True))
                except Exception:
                    pass
            else:
                self._greeted_proto1 = True
            return {"ok": True, "greeted_proto1": self._greeted_proto1, "health": h}
        except Exception as e:
            return {"ok": False, "greeted_proto1": False, "error": str(e)[:120]}

    def get_brief(self, compact = True):
        nm = self.probe_native_memoryd()
        claims = int((nm.get("health") or {}).get("active_claims") or (nm.get("health") or {}).get("claims") or 0)
        return {"spec_version": "CENTAUR-KLLM-SPEC-6.0", "compact": compact, "epistemic_store": {"active_slots": claims, "native_memoryd": nm}}

    def check_dead_end(self, proposal, scope = "global"):
        try:
            return self._mem_req("/v1/client.check_dead_end", {"proposal": proposal, "scope": scope}, 1.5)
        except Exception as exc:
            snap = self.batch_store.batch_check_and_upsert({"scope": scope, "query": proposal, "include_active_state": True})
            return {"ok": True, "fallback": "sqlite_shadow", "native_error": str(exc)[:120], "dead_ends": snap["dead_ends"]}


def _v6_discover_tp4_leaderboard(pool, force_refresh = False):
    now = time.monotonic()
    with _LB_LOCK:
        if not force_refresh and _LB_CACHE["snap"] and (now - float(_LB_CACHE["ts"])) < 15.0:
            return dict(_LB_CACHE["snap"])
    eps = list(getattr(pool, "endpoints", []) or _V5_UNIFIED_8933_ENDPOINTS)
    cands: List[Dict[str, Any]] = []
    src_ep = ""
    for ep in eps:
        root = ep[:-3] if ep.endswith("/v1") else ep.rstrip("/")
        v1 = f"{root}/v1"
        try:
            with urllib.request.urlopen(f"{v1}/models", timeout=2.0) as rm:
                md = json.loads(rm.read().decode("utf-8", errors="replace"))
        except Exception:
            md = {}
        try:
            with urllib.request.urlopen(f"{root}/health", timeout=2.0) as rh:
                hd = json.loads(rh.read().decode("utf-8", errors="replace"))
        except Exception:
            hd = {}
        rm_list = md.get("data") if isinstance(md.get("data"), list) else []
        hm_map = hd.get("models") if isinstance(hd.get("models"), dict) else {}
        if not rm_list and not hm_map:
            continue
        src_ep = v1
        for m in rm_list:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            mid = str(m["id"]).strip()
            tp = int(m.get("tp") or m.get("tp_degree") or (4 if mid in _PRIORS else 0))
            hm = hm_map.get(mid) if isinstance(hm_map.get(mid), dict) else {}
            rep = int(m["active_replicas"] if m.get("active_replicas") is not None else hm.get("healthy_replicas", 1))
            ok = bool(m.get("resident", True)) and rep > 0 and int(hm.get("status", 200)) == 200
            sc = float(m["crucible_score"] if m.get("crucible_score") is not None else _PRIORS.get(mid, 90.0 if tp == 4 else -1.0))
            cands.append({"model_id": mid, "tp_degree": tp, "healthy": ok, "distilled_schema_ok": bool(m.get("distilled_schema_ok", True)), "crucible_score": sc})
        if cands:
            break
    if not cands:
        dm = str(getattr(pool, "model_name", "") or "deepseek-v4.1-flash")
        cands = [{"model_id": dm, "tp_degree": 4, "healthy": True, "distilled_schema_ok": True, "crucible_score": _PRIORS.get(dm, 93.4)}]
        src_ep = eps[0] if eps else _V5_UNIFIED_8933_ENDPOINTS[0]
    sel = sparkpipe_mcp_select_tp4_mediator(cands)
    ord_tp4 = [c["model_id"] for c in sorted([x for x in cands if x["tp_degree"] == 4 and x["healthy"] and x["distilled_schema_ok"]], key=lambda z: (-z["crucible_score"], z["model_id"]))]
    snap = {
        "invariant": "T13",
        "source_endpoint": src_ep,
        "selection": sel,
        "selected_auto_model": sel.get("selected_model") or str(getattr(pool, "model_name", "deepseek-v4.1-flash")),
        "selected_crucible_score": sel.get("crucible_score", 93.4),
        "ordered_healthy_tp4": ord_tp4,
        "candidates": cands,
    }
    with _LB_LOCK:
        _LB_CACHE["ts"], _LB_CACHE["snap"] = now, dict(snap)
    return snap


def _load_tenant_row(store, tid):
    db_p = str(getattr(store, "db_path", "") or "")
    if not db_p or not os.path.isfile(db_p):
        return None
    with sqlite3.connect(db_p, timeout=5.0) as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM tenant_mediator_configs WHERE tenant_id = ?", (tid,)).fetchone()
        return dict(r) if r else None


def resolve_tp4_mediator_model(app_or_pool, args = None, req_ctx = None):
    ad = args if isinstance(args, dict) else {}
    ctx = {**(_REQ_CTX.get() or {}), **(req_ctx or {})}
    store = getattr(app_or_pool, "store", None) or getattr(app_or_pool, "_store_ref", None)
    pool = getattr(app_or_pool, "pool", app_or_pool)
    tid = str(ad.get("tenant_id") or ctx.get("tenant_id") or "default").strip() or "default"
    sid = str(ad.get("session_id") or ctx.get("session_id") or "").strip()
    saved = _load_tenant_row(store, tid)
    with _SESS_LOCK:
        srow = dict(_SESS_CFG.get(sid) or {}) if sid else {}
    for src, raw in (
        ("call_arg", ad.get("tp4_mediator_model")),
        ("http_header", ctx.get("tp4_mediator_model_header")),
        ("session_config", srow.get("tp4_mediator_model")),
        ("tenant_config", (saved or {}).get("tp4_mediator_model")),
        ("server_default", os.environ.get("SPARKPIPE_TP4_MEDIATOR_MODEL") or "auto"),
    ):
        if raw is not None and str(raw).strip():
            cfg_m, ov_src = _valid_model(str(raw)), src
            break
    strict = bool(
        ad["strict_model_pin"]
        if ad.get("strict_model_pin") is not None
        else (ctx["strict_model_pin_header"] if ctx.get("strict_model_pin_header") is not None else srow.get("strict_model_pin", (saved or {}).get("strict_model_pin", 0)))
    )
    lb = _v6_discover_tp4_leaderboard(pool, force_refresh=bool(ad.get("refresh_leaderboard", False)))
    top = str(lb["selected_auto_model"])
    chain: List[str] = []
    seeds = [top, *lb["ordered_healthy_tp4"], *(getattr(pool, "fallback_models", []) or [])] if cfg_m == "auto" else ([cfg_m] if strict else [cfg_m, top, *lb["ordered_healthy_tp4"]])
    for m in seeds:
        if m and m not in chain:
            chain.append(m)
    opt_in = int((saved or {}).get("share_opt_in", 0))
    return {
        "invariant": "T13",
        "tenant_id": tid,
        "session_id": sid,
        "tp4_mediator_model_config": cfg_m,
        "tp4_mediator_selection_mode": "auto_leaderboard" if cfg_m == "auto" else "pinned_model",
        "tp4_mediator_override_source": ov_src,
        "strict_model_pin": strict,
        "requested_model": top if cfg_m == "auto" else cfg_m,
        "model_chain": chain,
        "leaderboard_top_tp4": top,
        "leaderboard_crucible_score": lb["selected_crucible_score"],
        "leaderboard_source_endpoint": lb["source_endpoint"],
        "m13_isolation_tier": "RECIPROCAL_COMMONS" if opt_in == 1 else "PRIVATE_VAULT",
        "share_opt_in": opt_in,
    }


def _mk_receipt(plan, served, ep, ok, tool):
    req_m = str(plan["requested_model"])
    dsv_fam = {"deepseek-v4.1-flash", "deepseek-v4.1-flash-1214", "dsv41-flash", "dsv41-flash-1214"}
    failover = bool(served) and not (served == req_m or (req_m in dsv_fam and served in dsv_fam))
    dig = hashlib.sha256(json.dumps({"req": req_m, "srv": served, "ep": ep, "ok": ok, "src": plan["tp4_mediator_override_source"], "t": plan["tenant_id"], "tool": tool}, sort_keys=True).encode()).hexdigest()
    return {
        "invariant": "T13",
        "tenant_id": plan["tenant_id"],
        "session_id": plan["session_id"],
        "tp4_mediator_model_config": plan["tp4_mediator_model_config"],
        "tp4_mediator_selection_mode": plan["tp4_mediator_selection_mode"],
        "tp4_mediator_override_source": plan["tp4_mediator_override_source"],
        "strict_model_pin": plan["strict_model_pin"],
        "requested_model": req_m,
        "served_model": served,
        "endpoint": ep,
        "failover_used": failover,
        "m13_isolation_tier": plan["m13_isolation_tier"],
        "receipt_sha256": dig,
    }


class Dsv41AssistantPool:
    def __init__(self, endpoints, model_name = "deepseek-v4.1-flash", fallback_models = None):
        self.endpoints = list(endpoints or _V5_UNIFIED_8933_ENDPOINTS)
        self.model_name = model_name
        self.fallback_models = list(fallback_models or [])
        self._executor = cf.ThreadPoolExecutor(max_workers=16)
        self._store_ref: Any = None

    def call_lane(self, role, payload_text, lane_index = 0, max_tokens = 240, timeout_sec = 12.0, tp4_override_args = None):
        crole = "shadow_manager" if role == "placement_vmetric" else role
        if crole not in DSV41_ASSISTANTS:
            raise ValueError(f"Unknown role: {role}")
        eps = [ep for ep in [*(self.endpoints or []), *_V5_UNIFIED_8933_ENDPOINTS] if ep and ":8633" not in ep]
        self.endpoints = list(dict.fromkeys(eps))
        plan = resolve_tp4_mediator_model(self, tp4_override_args)
        ord_eps = [self.endpoints[(lane_index + i) % len(self.endpoints)] for i in range(len(self.endpoints))]
        lane_sid = f"{plan['session_id']}:lane{lane_index}" if plan["session_id"] else ""
        errs: List[str] = []
        t0 = time.monotonic()
        for m in plan["model_chain"]:
            for base in ord_eps:
                url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
                req_obj: Dict[str, Any] = {
                    "model": m,
                    "messages": [{"role": "system", "content": DSV41_ASSISTANTS[crole]}, {"role": "user", "content": payload_text[:7200]}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "tenant_id": plan["tenant_id"],
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                hdrs = {"Content-Type": "application/json", "X-SparkPipe-Tenant-Id": plan["tenant_id"]}
                if lane_sid:
                    req_obj["session_id"] = lane_sid
                    hdrs["X-SparkPipe-Session-Id"] = lane_sid
                try:
                    req = urllib.request.Request(url, data=json.dumps(req_obj).encode("utf-8"), headers=hdrs, method="POST")
                    with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                        jb = json.loads(r.read().decode("utf-8", errors="replace"))
                    msg = (((jb.get("choices") or [{}])[0]).get("message") or {})
                    txt = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
                    srv_m = str(jb.get("model") or m)
                    rec = _mk_receipt(plan, srv_m, base, bool(txt), crole)
                    return {
                        "ok": bool(txt),
                        "role": crole,
                        "endpoint": base,
                        "requested_model": plan["requested_model"],
                        "served_model": srv_m,
                        "tp4_mediator_model_config": plan["tp4_mediator_model_config"],
                        "tp4_mediator_selection_mode": plan["tp4_mediator_selection_mode"],
                        "tp4_mediator_override_source": plan["tp4_mediator_override_source"],
                        "tenant_id": plan["tenant_id"],
                        "failover_used": rec["failover_used"],
                        "tp4_mediator_receipt": rec,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        "assistant_output": txt,
                    }
                except Exception as exc:
                    errs.append(f"{base}[{m}]: {exc}")
        return {
            "ok": False,
            "role": crole,
            "requested_model": plan["requested_model"],
            "served_model": "",
            "tp4_mediator_model_config": plan["tp4_mediator_model_config"],
            "tp4_mediator_selection_mode": plan["tp4_mediator_selection_mode"],
            "tp4_mediator_override_source": plan["tp4_mediator_override_source"],
            "tenant_id": plan["tenant_id"],
            "tp4_mediator_receipt": _mk_receipt(plan, "", ord_eps[0] if ord_eps else "", False, crole),
            "errors": errs[:4],
        }

    def call_parallel_4x(self, tasks, max_tokens = 240, tp4_override_args = None):
        t0 = time.monotonic()
        norm = {("shadow_manager" if k == "placement_vmetric" else k): v for k, v in (tasks or {}).items() if v}
        futs = {}
        for idx, r in enumerate(("ops_telemetry", "code_anticheat", "silicon_bench", "shadow_manager")):
            if r in norm:
                c = contextvars.copy_context()
                futs[r] = self._executor.submit(c.run, self.call_lane, r, norm[r], idx, max_tokens, 12.0, tp4_override_args)
        res = {r: f.result() for r, f in futs.items()}
        ok = bool(res) and all(v.get("ok") for v in res.values())
        plan = resolve_tp4_mediator_model(self, tp4_override_args)
        srvs = [str(v.get("served_model") or "") for v in res.values() if v.get("served_model")]
        return {
            "par4x_ok": ok,
            "parallel_lanes_executed": len(res),
            "wall_elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "requested_model": plan["requested_model"],
            "served_models": srvs,
            "tp4_mediator_model_config": plan["tp4_mediator_model_config"],
            "tp4_mediator_selection_mode": plan["tp4_mediator_selection_mode"],
            "tp4_mediator_override_source": plan["tp4_mediator_override_source"],
            "tp4_mediator_receipt": _mk_receipt(plan, srvs[0] if srvs else "", self.endpoints[0] if self.endpoints else "", ok, "dsv41_parallel_4x"),
            "results": res,
        }


_TOOLS_A = json.loads('[{"name":"dsv41_offload_assistant","description":"T13 single-lane TP4 offload (accepts raw_text or payload_text)","inputSchema":{"type":"object","properties":{"role":{"type":"string"},"raw_text":{"type":"string"},"payload_text":{"type":"string"},"max_tokens":{"type":"integer"},"tp4_mediator_model":{"type":"string"},"tenant_id":{"type":"string"},"strict_model_pin":{"type":"boolean"}},"required":["role"]}},{"name":"dsv41_parallel_4x","description":"T13 4-lane parallel TP4 offload","inputSchema":{"type":"object","properties":{"ops_telemetry":{"type":"string"},"code_anticheat":{"type":"string"},"silicon_bench":{"type":"string"},"shadow_manager":{"type":"string"},"tp4_mediator_model":{"type":"string"},"tenant_id":{"type":"string"}}}},{"name":"memcore_check_dead_end","description":"Check proposal or query against [DEAD-END] graves in MemCore","inputSchema":{"type":"object","properties":{"proposal":{"type":"string"},"query":{"type":"string"},"scope":{"type":"string"}}}}]')
_TOOLS_B = json.loads('[{"name":"shadow_mgr_set_tenant_config","description":"T13/M13 tenant & session config","inputSchema":{"type":"object","properties":{"tenant_id":{"type":"string"},"tp4_mediator_model":{"type":"string"},"strict_model_pin":{"type":"boolean"},"share_opt_in":{"type":"integer"},"current_epoch":{"type":"integer"},"min_commitment_epochs":{"type":"integer"},"session_id":{"type":"string"},"session_only":{"type":"boolean"}}}},{"name":"shadow_mgr_get_tenant_config","description":"Inspect T13/M13 effective resolution & TP4 leaderboard","inputSchema":{"type":"object","properties":{"tenant_id":{"type":"string"},"tp4_mediator_model":{"type":"string"},"refresh_leaderboard":{"type":"boolean"}}}},{"name":"shadow_mgr_get_brief","description":"O(1) Spine MemCore brief","inputSchema":{"type":"object","properties":{"compact":{"type":"boolean"}}}}]')

class ShadowManagerMCPApplication:
    def __init__(self, store, pool):
        self.store = store
        self.pool = pool
        self.pool._store_ref = store

    def list_tools(self):
        return [*_TOOLS_A, BATCH_TOOL_SCHEMA, *_TOOLS_B]

    def _set_cfg(self, ad):
        ctx = _REQ_CTX.get() or {}
        tid = str(ad.get("tenant_id") or ctx.get("tenant_id") or "default").strip() or "default"
        sonly = bool(ad.get("session_only", False))
        sid = str(ad.get("session_id") or (ctx.get("session_id") if sonly else "") or "").strip()
        ex = _load_tenant_row(self.store, tid) or {"tp4_mediator_model": "auto", "strict_model_pin": 0, "share_opt_in": 0, "min_commitment_epochs": 1, "opt_in_epoch": 0, "cooldown_until_epoch": 0}
        nm = _valid_model(str(ad["tp4_mediator_model"])) if ad.get("tp4_mediator_model") is not None else str(ex["tp4_mediator_model"])
        ns = (1 if bool(ad["strict_model_pin"]) else 0) if ad.get("strict_model_pin") is not None else int(ex["strict_model_pin"])
        cur_sh, min_c = int(ex["share_opt_in"]), max(1, int(ad.get("min_commitment_epochs") or ex["min_commitment_epochs"] or 1))
        opt_ep, cd_ep = int(ex["opt_in_epoch"]), int(ex["cooldown_until_epoch"])
        cur_ep = max(0, int(ad.get("current_epoch", opt_ep)))
        new_sh = cur_sh
        if ad.get("share_opt_in") is not None:
            rq = 1 if bool(int(ad["share_opt_in"])) else 0
            if cur_sh == 1 and rq == 0:
                if cur_ep < opt_ep + min_c:
                    return {"ok": False, "invariant": "M13", "error": "M13_COMMITMENT_ACTIVE", "tenant_id": tid}
                new_sh, cd_ep = 0, cur_ep + min_c
            elif cur_sh == 0 and rq == 1:
                if cur_ep < cd_ep:
                    return {"ok": False, "invariant": "M13", "error": "M13_COOLDOWN_ACTIVE", "tenant_id": tid}
                new_sh, opt_ep = 1, cur_ep
        if sonly and sid:
            with _SESS_LOCK:
                _SESS_CFG[sid] = {"tp4_mediator_model": nm, "strict_model_pin": bool(ns)}
        elif self.store.db_path:
            with sqlite3.connect(self.store.db_path, timeout=5.0) as c:
                c.execute(
                    "INSERT INTO tenant_mediator_configs VALUES (?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(tenant_id) DO UPDATE SET tp4_mediator_model=excluded.tp4_mediator_model, "
                    "strict_model_pin=excluded.strict_model_pin, share_opt_in=excluded.share_opt_in, "
                    "min_commitment_epochs=excluded.min_commitment_epochs, opt_in_epoch=excluded.opt_in_epoch, "
                    "cooldown_until_epoch=excluded.cooldown_until_epoch, updated_at=excluded.updated_at",
                    (tid, nm, ns, new_sh, min_c, opt_ep, cd_ep, time.time()),
                )
                c.commit()
        eff = resolve_tp4_mediator_model(self, {"tenant_id": tid, "session_id": sid}, {"tp4_mediator_model_header": ""})
        return {"ok": True, "tenant_id": tid, "effective_resolution": eff, "tp4_mediator_receipt": _mk_receipt(eff, eff["requested_model"], eff["leaderboard_source_endpoint"], True, "shadow_mgr_set_tenant_config")}

    def call_tool(self, name, args):
        ad = dict(args or {})
        if name in ("shadow_mgr_set_tenant_config", "mcp_set_tp4_mediator_model"):
            return self._set_cfg(ad)
        if name in ("shadow_mgr_get_tenant_config", "mcp_get_tp4_mediator_model"):
            eff = resolve_tp4_mediator_model(self, ad)
            return {"ok": True, "tenant_id": eff["tenant_id"], "effective_resolution": eff, "tp4_leaderboard": _v6_discover_tp4_leaderboard(self.pool, bool(ad.get("refresh_leaderboard", False))), "tp4_mediator_receipt": _mk_receipt(eff, eff["requested_model"], eff["leaderboard_source_endpoint"], True, name)}
        if name == "shadow_mgr_get_brief":
            return self.store.get_brief(bool(ad.get("compact", True)))
        if name == "memcore_check_dead_end":
            prop = str(ad.get("proposal") if ad.get("proposal") is not None else ad.get("query") or "").strip()
            if not prop:
                raise ValueError("proposal or query is required")
            return self.store.check_dead_end(prop, str(ad.get("scope") or "global"))
        if name == "memcore_batch_check_and_upsert":
            return self.store.batch_store.batch_check_and_upsert(ad)
        if name == "dsv41_offload_assistant":
            txt = ad.get("raw_text") if ad.get("raw_text") is not None else ad.get("payload_text")
            if txt is None:
                raise ValueError("raw_text or payload_text is required")
            return self.pool.call_lane(str(ad["role"]), str(txt), 0, int(ad.get("max_tokens", 240)), 12.0, ad)
        if name == "dsv41_parallel_4x":
            return self.pool.call_parallel_4x({k: str(ad.get(k, "")) for k in ("ops_telemetry", "code_anticheat", "silicon_bench", "shadow_manager")}, int(ad.get("max_tokens", 240)), ad)
        raise ValueError(f"Unknown tool: {name}")

    def handle_jsonrpc(self, msg):
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": mid, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            try:
                out = self.call_tool(str(params.get("name") or ""), params.get("arguments") or {})
                return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(out)}], "isError": False}}
            except Exception as e:
                return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(e)})}], "isError": True}}
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _default_shadow_db_path():
    env_p = (os.environ.get("SHADOW_MCP_DB") or "").strip()
    if env_p: return env_p
    base = pathlib.Path(os.environ.get("XDG_STATE_HOME") or (pathlib.Path.home() / ".local" / "state")) / "sparkpipe"
    return str(base / "shadow_mcp.db")


def make_http_handler(app, bearer_token=None, tenant_tokens=None):
    tok = (bearer_token if bearer_token is not None else (os.environ.get("SHADOW_MCP_TOKEN") or os.environ.get("SPARKPIPE_MCP_BEARER_TOKEN") or "")).strip()
    tmap = dict(tenant_tokens or {})
    if not tok and not tmap:
        raise ValueError("non-empty bearer_token required for Shadow Manager HTTP MCP")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _ctx(self):
            rs = (self.headers.get("X-SparkPipe-TP4-Strict-Pin") or "").strip().lower()
            return {
                "tp4_mediator_model_header": (self.headers.get("X-SparkPipe-TP4-Mediator-Model") or self.headers.get("X-TP4-Mediator-Model") or "").strip(),
                "tenant_id": (self.headers.get("X-SparkPipe-Tenant-Id") or self.headers.get("X-Tenant-Id") or "default").strip() or "default",
                "session_id": (self.headers.get("Mcp-Session-Id") or "").strip(),
                "strict_model_pin_header": True if rs in ("1", "true", "yes") else (False if rs in ("0", "false", "no") else None),
            }

        def _send(self, code, obj, extra=None):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _auth_tenant(self):
            got = (self.headers.get("Authorization") or "").strip()
            if tok and hmac.compare_digest(got.encode("utf-8"), f"Bearer {tok}".encode("utf-8")):
                return (True, None)
            for t_secret, t_id in tmap.items():
                if t_secret and hmac.compare_digest(got.encode("utf-8"), f"Bearer {t_secret}".encode("utf-8")):
                    return (True, t_id)
            return (False, None)

        def do_GET(self):
            if self.path.startswith("/health"):
                tok = _REQ_CTX.set(self._ctx())
                try:
                    br = app.store.get_brief(True)
                    eff = resolve_tp4_mediator_model(app, {})
                    self._send(200, {"status": "ok", "server": SERVER_NAME, "version": SERVER_VERSION, "epistemic_store": br["epistemic_store"], "tp4_mediator": eff})
                finally:
                    _REQ_CTX.reset(tok)
                return
            self._send(404, {"error": "Not found"})

        def do_POST(self):
            if not self.path.startswith("/mcp"):
                return self._send(404, {"error": "Use POST /mcp"})
            ok_auth, bound_tenant = self._auth_tenant()
            if not ok_auth:
                return self._send(401, {"error": "Unauthorized"})
            ctx = self._ctx()
            if bound_tenant is not None and ctx["tenant_id"] not in ("default", bound_tenant):
                return self._send(403, {"error": "Tenant token mismatch"})
            if bound_tenant is not None:
                ctx["tenant_id"] = bound_tenant
            ln = int(self.headers.get("Content-Length", "0"))
            parsed = json.loads((self.rfile.read(ln) if ln > 0 else b"{}").decode("utf-8"))
            tok = _REQ_CTX.set(ctx)
            try:
                resp = [r for m in parsed if (r := app.handle_jsonrpc(m)) is not None] if isinstance(parsed, list) else app.handle_jsonrpc(parsed)
            finally:
                _REQ_CTX.reset(tok)
            sid = self.headers.get("Mcp-Session-Id") or "s0"
            if resp is None or resp == []:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send(200, resp, {"Mcp-Session-Id": sid})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("SHADOW_MCP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SHADOW_MCP_PORT", "18971")))
    ap.add_argument("--db-path", default=_default_shadow_db_path())
    ap.add_argument("--bearer-token", default=None)
    ap.add_argument("--memoryd-url", default=os.environ.get("SP_MEMORYD_URL", "http://127.0.0.1:18970"))
    ap.add_argument("--dsv41-endpoints", default=",".join(_V5_UNIFIED_8933_ENDPOINTS))
    ap.add_argument("--dsv41-model", default="deepseek-v4.1-flash")
    a = ap.parse_args()
    store = MemcoreShadowStore(a.db_path, a.memoryd_url, "", f"http://{a.host}:{a.port}/")
    pool = Dsv41AssistantPool([x.strip() for x in a.dsv41_endpoints.split(",") if x.strip()], a.dsv41_model)
    srv = ThreadingHTTPServer((a.host, a.port), make_http_handler(ShadowManagerMCPApplication(store, pool), a.bearer_token))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
