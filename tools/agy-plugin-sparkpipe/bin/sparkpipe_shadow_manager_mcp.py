#!/usr/bin/env python3
from argparse import ArgumentParser as _AP
from concurrent.futures import ThreadPoolExecutor as _TPE
from contextvars import ContextVar as _CV, copy_context as _cctx
from hashlib import sha256 as _sha256
from hmac import compare_digest as _hcmp
from stat import S_IMODE as _imode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from json import loads as _jl, dumps as _jd
from os import O_CREAT, O_NOFOLLOW, O_RDWR, chmod as _chm, close as _cls, getenv as _ge, getuid as _uid, lstat as _lst, makedirs as _mkd, open as _opn
from os.path import abspath as _absp, dirname as _dirn, expanduser as _expu, isfile as _isf, islink as _isl
from pathlib import Path
from re import compile as _rcmp
from sqlite3 import connect as _sqc, Row as _SqRow
import sys
from threading import Lock as _Lock
from time import monotonic as _mono, time as _now
from urllib.request import Request as _Req, urlopen as _uopen

def _isd(x):
    return _isd(x)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparkpipe_omni_bridge import BATCH_TOOL_SCHEMA, LocalMemcoreBatchStore, _gs, _isd
SERVER_NAME = 'sparkpipe-shadow-manager-mcp'
SERVER_VERSION = '6.1.0'
MCP_PROTOCOL_VERSION = '2025-06-18'
_V5_UNIFIED_8933_ENDPOINTS = ['http://127.0.0.1:8933/v1', 'http://100.123.97.61:8933/v1']
_MODEL_RE = _rcmp('^[A-Za-z0-9._:/-]{1,128}$')
_REQ_CTX = _CV('_mcp_ctx', default={})
_TP4_K = 'tp4_mediator_model_config tp4_mediator_selection_mode tp4_mediator_override_source'.split()

def _tp4_sub(p, *extra):
    return {k: p[k] for k in (*_TP4_K, *extra)}
_LB_LOCK = _Lock()
_LB_CACHE = {'ts': 0.0, 'snap': None}
_SESS_LOCK = _Lock()
_SESS_CFG = {}
_PRIORS = _jl('{"Hy4.1-Flash-INT4":94.8,"hy4.1-flash-int4":94.8,"deepseek-v4.1-flash-1214":93.4,"deepseek-v4.1-flash":93.4,"dsv41-flash-1214":93.4,"dsv41-flash":93.4}')
DSV41_ASSISTANTS = _jl('{"ops_telemetry":"Summarize SparkPipe fleet telemetry concisely.","code_anticheat":"Audit code invariants and anti-cheat rules concisely.","silicon_bench":"Analyze SM120/GB10 roofline metrics concisely.","shadow_manager":"Synthesize bitemporal Spine MemCore state concisely."}')

def _http_json(url, body=None, hdrs=None, timeout=2.0):
    raw = None if body is None else _jd(body).encode()
    req = _Req(url, data=raw, headers={'Content-Type': 'application/json', **(hdrs or {})}, method='GET' if body is None else 'POST')
    with _uopen(req, timeout=timeout) as r:
        return _jl(r.read().decode('utf-8', 'replace'))

def sparkpipe_mcp_select_tp4_mediator(candidates):
    best_id, best_sc = ('', -1.0)
    for it in candidates or ():
        if not _isd(it):
            continue
        mid = _gs(it, 'model_id')
        sc = float(it.get('crucible_score', -1.0))
        if not mid or it.get('healthy') is not True or it.get('distilled_schema_ok') is not True or (it.get('tp_degree', 0) != 4) or (sc < 0.0):
            continue
        if sc > best_sc or (sc == best_sc and (not best_id or mid < best_id)):
            best_sc, best_id = (sc, mid)
    if not best_id:
        return _jl('{"ok":false,"reason":"no_qualified_tp4_mediator","invariant":"T13"}')
    return dict(zip('ok invariant selected_model crucible_score'.split(), (True, 'T13', best_id, round(best_sc, 4))))

def _valid_model(val):
    s = (val or '').strip()
    if not s:
        raise ValueError('empty tp4_mediator_model')
    if s.lower() == 'auto':
        return 'auto'
    if not _MODEL_RE.match(s):
        raise ValueError(f'invalid tp4_mediator_model: {s!r}')
    return s

class MemcoreShadowStore:

    def __init__(self, db_path, memoryd_url='http://127.0.0.1:18970', memoryd_token='', self_url='http://127.0.0.1:18971/'):
        self.db_path = db_path
        self.memoryd_url = memoryd_url.rstrip('/')
        self.memoryd_token = memoryd_token
        self.self_url = self_url
        self._greeted_proto1 = False
        self.batch_store = LocalMemcoreBatchStore(Path(db_path) if db_path else None)
        self._init_db()

    def _init_db(self):
        if not self.db_path or self.db_path == ':memory:':
            return
        ap = _absp(self.db_path)
        parent = _dirn(ap)
        if parent in {'/tmp', '/var/tmp', '/dev/shm'} or _isl(parent) or _isl(ap):
            raise ValueError('bad shadow DB path')
        _mkd(parent, mode=448, exist_ok=True)
        _chm(parent, 448)
        st = _lst(parent)
        if st.st_uid != _uid() or _imode(st.st_mode) != 448:
            raise ValueError('bad shadow DB dir perms')
        _cls(_opn(ap, O_RDWR | O_CREAT | O_NOFOLLOW, 384))
        _chm(ap, 384)
        with _sqc(ap) as c:
            c.executescript("CREATE TABLE IF NOT EXISTS tenant_mediator_configs (tenant_id TEXT PRIMARY KEY, tp4_mediator_model TEXT NOT NULL DEFAULT 'auto', strict_model_pin INTEGER NOT NULL DEFAULT 0, share_opt_in INTEGER NOT NULL DEFAULT 0, min_commitment_epochs INTEGER NOT NULL DEFAULT 1, opt_in_epoch INTEGER NOT NULL DEFAULT 0, cooldown_until_epoch INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL);")

    def _mem_req(self, path, body=None, timeout=1.5):
        return _http_json(f'{self.memoryd_url}{path}', body, {'Authorization': f'Bearer {self.memoryd_token}'} if self.memoryd_token else None, timeout)

    def probe_native_memoryd(self):
        try:
            h = self._mem_req('/health', None, 1.0)
            if not h.get('greeted') and (not self._greeted_proto1):
                try:
                    self._greeted_proto1 = bool(self._mem_req('/v1/hello', {'protocol': 1, 'host_url': self.self_url}, 1.2).get('ok', True))
                except Exception:
                    pass
            else:
                self._greeted_proto1 = True
            return {'ok': True, 'greeted_proto1': self._greeted_proto1, 'health': h}
        except Exception as e:
            return {'ok': False, 'greeted_proto1': False, 'error': str(e)[:120]}

    def get_brief(self, compact=True):
        nm = self.probe_native_memoryd()
        claims = int((nm.get('health') or {}).get('active_claims') or (nm.get('health') or {}).get('claims') or 0)
        return {'spec_version': 'CENTAUR-KLLM-SPEC-6.0', 'compact': compact, 'epistemic_store': {'active_slots': claims, 'native_memoryd': nm}}

    def check_dead_end(self, proposal, scope='global'):
        try:
            return self._mem_req('/v1/client.check_dead_end', {'proposal': proposal, 'scope': scope}, 1.5)
        except Exception as exc:
            snap = self.batch_store.list_dead_ends(scope=scope, limit=24, query=proposal)
            return {'ok': True, 'fallback': 'sqlite_shadow', 'native_error': str(exc)[:120], 'dead_ends': snap['dead_ends']}

    def list_dead_ends(self, scope='global', limit=64, query='', tenant_id=''):
        sc, lim, q = (str(scope or 'global').strip() or 'global', max(1, min(256, int(limit or 64))), str(query or '').strip())
        loc = self.batch_store.list_dead_ends(sc, lim, q)
        body = {'limit': lim, **({'namespace': sc} if sc not in 'global * all ALL'.split() else {}), **({'tenant_id': tenant_id} if tenant_id and tenant_id != 'default' else {})}
        try:
            res = self._mem_req('/v1/dead_ends', body, 1.5)
            nat = [x for x in res.get('dead_ends') or () if not q or q.lower() in _jd(x).lower()]
            seen = {str(x.get('slot_key') or x.get('claim_id') or '') for x in nat if _isd(x)}
            nat.extend((x for x in loc['dead_ends'] if x['dead_end_key'] not in seen))
            return {'ok': True, 'scope': sc, 'count': len(nat[:lim]), 'dead_ends': nat[:lim]}
        except Exception as exc:
            return {**loc, 'fallback': 'sqlite_shadow', 'native_error': str(exc)[:120]}

def _v6_discover_tp4_leaderboard(pool, force_refresh=False):
    now = _mono()
    with _LB_LOCK:
        if not force_refresh and _LB_CACHE['snap'] and (now - float(_LB_CACHE['ts']) < 15.0):
            return dict(_LB_CACHE['snap'])
    eps = list(getattr(pool, 'endpoints', []) or _V5_UNIFIED_8933_ENDPOINTS)
    cands = []
    src_ep = ''
    for ep in eps:
        root = ep[:-3] if ep.endswith('/v1') else ep.rstrip('/')
        v1 = f'{root}/v1'

        def _try_get(u):
            try:
                return _http_json(u)
            except Exception:
                return {}
        md, hd = (_try_get(f'{v1}/models'), _try_get(f'{root}/health'))
        _mc = lambda i, t, o, d, s: dict(zip('model_id tp_degree healthy distilled_schema_ok crucible_score'.split(), (i, t, o, d, s)))
        rm_list, hm_map = (md.get('data') if isinstance(md.get('data'), list) else (), hd.get('models') if isinstance(hd.get('models'), dict) else {})
        if not rm_list and (not hm_map):
            continue
        src_ep = v1
        for m in rm_list:
            if not (_isd(m) and m.get('id')):
                continue
            mid = str(m['id']).strip()
            tp = int(m.get('tp') or m.get('tp_degree') or (4 if mid in _PRIORS else 0))
            hm = hm_map.get(mid) if isinstance(hm_map.get(mid), dict) else {}
            rep = int(m['active_replicas'] if m.get('active_replicas') is not None else hm.get('healthy_replicas', 1))
            cands.append(_mc(mid, tp, bool(m.get('resident', True)) and rep > 0 and (int(hm.get('status', 200)) == 200), bool(m.get('distilled_schema_ok', True)), float(m['crucible_score'] if m.get('crucible_score') is not None else _PRIORS.get(mid, 90.0 if tp == 4 else -1.0))))
        if cands:
            break
    if not cands:
        dm = getattr(pool, 'model_name', '') or 'deepseek-v4.1-flash'
        cands = [_mc(dm, 4, True, True, _PRIORS.get(dm, 93.4))]
        src_ep = eps[0] if eps else _V5_UNIFIED_8933_ENDPOINTS[0]
    sel = sparkpipe_mcp_select_tp4_mediator(cands)
    ord_tp4 = [c['model_id'] for c in sorted([x for x in cands if x['tp_degree'] == 4 and x['healthy'] and x['distilled_schema_ok']], key=lambda z: (-z['crucible_score'], z['model_id']))]
    snap = dict(zip('invariant source_endpoint selection selected_auto_model selected_crucible_score ordered_healthy_tp4 candidates'.split(), ('T13', src_ep, sel, sel.get('selected_model') or getattr(pool, 'model_name', '') or 'deepseek-v4.1-flash', sel.get('crucible_score', 93.4), ord_tp4, cands)))
    with _LB_LOCK:
        _LB_CACHE['ts'], _LB_CACHE['snap'] = (now, dict(snap))
    return snap

def _load_tenant_row(store, tid):
    db_p = str(getattr(store, 'db_path', '') or '')
    if not db_p or not _isf(db_p):
        return None
    with _sqc(db_p) as c:
        c.row_factory = _SqRow
        r = c.execute('SELECT * FROM tenant_mediator_configs WHERE tenant_id = ?', (tid,)).fetchone()
        return dict(r) if r else None

def resolve_tp4_mediator_model(app_or_pool, args=None, req_ctx=None):
    ad = args if _isd(args) else {}
    ctx = {**(_REQ_CTX.get() or {}), **(req_ctx or {})}
    store = getattr(app_or_pool, 'store', None) or getattr(app_or_pool, '_store_ref', None)
    pool = getattr(app_or_pool, 'pool', app_or_pool)
    tid = str(ad.get('tenant_id') or ctx.get('tenant_id') or 'default').strip() or 'default'
    sid = str(ad.get('session_id') or ctx.get('session_id') or '').strip()
    mk = 'tp4_mediator_model'
    saved = _load_tenant_row(store, tid) or {}
    with _SESS_LOCK:
        srow = dict(_SESS_CFG.get(sid) or {}) if sid else {}
    for src, raw in zip('call_arg http_header session_config tenant_config server_default'.split(), (ad.get(mk), ctx.get('tp4_mediator_model_header'), srow.get(mk), saved.get(mk), _ge('SPARKPIPE_TP4_MEDIATOR_MODEL') or 'auto')):
        if raw is not None and str(raw).strip():
            cfg_m, ov_src = (_valid_model(str(raw)), src)
            break
    strict = bool(ad['strict_model_pin'] if ad.get('strict_model_pin') is not None else ctx['strict_model_pin_header'] if ctx.get('strict_model_pin_header') is not None else srow.get('strict_model_pin', saved.get('strict_model_pin', 0)))
    lb = _v6_discover_tp4_leaderboard(pool, bool(ad.get('refresh_leaderboard')))
    top = str(lb['selected_auto_model'])
    seeds = [top, *lb['ordered_healthy_tp4'], *(getattr(pool, 'fallback_models', ()) or ())] if cfg_m == 'auto' else [cfg_m] if strict else [cfg_m, top, *lb['ordered_healthy_tp4']]
    chain, opt_in = (list(dict.fromkeys(filter(None, seeds))), int(saved.get('share_opt_in', 0)))
    return dict(zip('invariant tenant_id session_id tp4_mediator_model_config tp4_mediator_selection_mode tp4_mediator_override_source strict_model_pin requested_model model_chain leaderboard_top_tp4 leaderboard_crucible_score leaderboard_source_endpoint m13_isolation_tier share_opt_in'.split(), ('T13', tid, sid, cfg_m, 'auto_leaderboard' if cfg_m == 'auto' else 'pinned_model', ov_src, strict, top if cfg_m == 'auto' else cfg_m, chain, top, lb['selected_crucible_score'], lb['source_endpoint'], 'RECIPROCAL_COMMONS' if opt_in == 1 else 'PRIVATE_VAULT', opt_in)))

def _mk_receipt(plan, served, ep, ok, tool):
    req_m = str(plan['requested_model'])
    dsv_fam = set('deepseek-v4.1-flash deepseek-v4.1-flash-1214 dsv41-flash dsv41-flash-1214'.split())
    failover = bool(served) and (not (served == req_m or (req_m in dsv_fam and served in dsv_fam)))
    dig = _sha256(_jd({'req': req_m, 'srv': served, 'ep': ep, 'ok': ok, 'src': plan['tp4_mediator_override_source'], 't': plan['tenant_id'], 'tool': tool}, sort_keys=True).encode()).hexdigest()
    return {**_tp4_sub(plan, *'tenant_id session_id strict_model_pin m13_isolation_tier'.split()), **dict(zip('invariant requested_model served_model endpoint failover_used receipt_sha256'.split(), ('T13', req_m, served, ep, failover, dig)))}

class Dsv41AssistantPool:

    def __init__(self, endpoints, model_name='deepseek-v4.1-flash', fallback_models=None):
        self.endpoints = list(endpoints or _V5_UNIFIED_8933_ENDPOINTS)
        self.model_name = model_name
        self.fallback_models = list(fallback_models or [])
        self._executor = _TPE(max_workers=16)
        self._store_ref = None

    def call_lane(self, role, payload_text, lane_index=0, max_tokens=240, timeout_sec=12.0, tp4_override_args=None):
        crole = 'shadow_manager' if role == 'placement_vmetric' else role
        if crole not in DSV41_ASSISTANTS:
            raise ValueError(f'Unknown role: {role}')
        eps = [ep for ep in [*(self.endpoints or []), *_V5_UNIFIED_8933_ENDPOINTS] if ep and ':8633' not in ep]
        self.endpoints = list(dict.fromkeys(eps))
        plan = resolve_tp4_mediator_model(self, tp4_override_args)
        ord_eps = [self.endpoints[(lane_index + i) % len(self.endpoints)] for i in range(len(self.endpoints))]
        lane_sid = f'{plan['session_id']}:lane{lane_index}' if plan['session_id'] else ''
        errs = []
        t0 = _mono()
        for m in plan['model_chain']:
            for base in ord_eps:
                url = f'{base}/chat/completions' if base.endswith('/v1') else f'{base}/v1/chat/completions'
                req_obj = {'model': m, 'messages': [{'role': 'system', 'content': DSV41_ASSISTANTS[crole]}, {'role': 'user', 'content': payload_text[:7200]}], 'max_tokens': max_tokens, 'temperature': 0.0, 'tenant_id': plan['tenant_id'], 'chat_template_kwargs': {'enable_thinking': False}}
                hdrs = {'Content-Type': 'application/json', 'X-SparkPipe-Tenant-Id': plan['tenant_id']}
                if lane_sid:
                    req_obj['session_id'] = lane_sid
                    hdrs['X-SparkPipe-Session-Id'] = lane_sid
                try:
                    jb = _http_json(url, req_obj, hdrs, timeout_sec)
                    msg = (jb.get('choices') or [{}])[0].get('message') or {}
                    txt = str(msg.get('content') or msg.get('reasoning_content') or '').strip()
                    srv_m = str(jb.get('model') or m)
                    rec = _mk_receipt(plan, srv_m, base, bool(txt), crole)
                    return {**_tp4_sub(plan, 'requested_model', 'tenant_id'), **dict(zip('ok role endpoint served_model failover_used tp4_mediator_receipt elapsed_ms assistant_output'.split(), (bool(txt), crole, base, srv_m, rec['failover_used'], rec, round((_mono() - t0) * 1000.0, 1), txt)))}
                except Exception as exc:
                    errs.append(f'{m}@{base}:{str(exc)[:80]}')
        ep0 = ord_eps[0] if ord_eps else ''
        rec = _mk_receipt(plan, '', ep0, False, crole)
        return {**_tp4_sub(plan, 'requested_model', 'tenant_id'), **dict(zip('ok role endpoint served_model failover_used tp4_mediator_receipt elapsed_ms error'.split(), (False, crole, ep0, '', rec['failover_used'], rec, round((_mono() - t0) * 1000.0, 1), '; '.join(errs)[:240])))}

    def call_parallel_4x(self, tasks, max_tokens=240, tp4_override_args=None):
        t0 = _mono()
        norm = {'shadow_manager' if k == 'placement_vmetric' else k: v for k, v in (tasks or {}).items() if v}
        futs = {r: self._executor.submit(_cctx().run, self.call_lane, r, norm[r], i, max_tokens, 12.0, tp4_override_args) for i, r in enumerate('ops_telemetry code_anticheat silicon_bench shadow_manager'.split()) if r in norm}
        res = {r: f.result() for r, f in futs.items()}
        ok = bool(res) and all((v.get('ok') for v in res.values()))
        plan = resolve_tp4_mediator_model(self, tp4_override_args)
        srvs = [str(v.get('served_model') or '') for v in res.values() if v.get('served_model')]
        return {**_tp4_sub(plan, 'requested_model'), **dict(zip('par4x_ok parallel_lanes_executed wall_elapsed_ms served_models tp4_mediator_receipt results'.split(), (ok, len(res), round((_mono() - t0) * 1000.0, 1), srvs, _mk_receipt(plan, srvs[0] if srvs else '', self.endpoints[0] if self.endpoints else '', ok, 'dsv41_parallel_4x'), res)))}
_TOOLS = _jl('[{"name":"dsv41_offload_assistant","description":"T13 single-lane TP4 offload (accepts raw_text or payload_text)","inputSchema":{"type":"object","properties":{"role":{"type":"string"},"raw_text":{"type":"string"},"payload_text":{"type":"string"},"max_tokens":{"type":"integer"},"tp4_mediator_model":{"type":"string"},"tenant_id":{"type":"string"},"strict_model_pin":{"type":"boolean"}},"required":["role"]}},{"name":"dsv41_parallel_4x","description":"T13 4-lane parallel TP4 offload","inputSchema":{"type":"object","properties":{"ops_telemetry":{"type":"string"},"code_anticheat":{"type":"string"},"silicon_bench":{"type":"string"},"shadow_manager":{"type":"string"},"tp4_mediator_model":{"type":"string"},"tenant_id":{"type":"string"}}}},{"name":"memcore_check_dead_end","description":"Check proposal or query against [DEAD-END] graves in MemCore","inputSchema":{"type":"object","properties":{"proposal":{"type":"string"},"query":{"type":"string"},"scope":{"type":"string"}}}},{"name":"shadow_mgr_list_dead_ends","description":"List active [DEAD-END DO NOT RETRY] graves in <5ms from native C11 :18970 /v1/dead_ends + shadow store","inputSchema":{"type":"object","properties":{"scope":{"type":"string"},"namespace":{"type":"string"},"query":{"type":"string"},"limit":{"type":"integer"},"tenant_id":{"type":"string"}}}},{"name":"shadow_mgr_set_tenant_config","description":"T13/M13 tenant & session config","inputSchema":{"type":"object","properties":{"tenant_id":{"type":"string"},"tp4_mediator_model":{"type":"string"},"strict_model_pin":{"type":"boolean"},"share_opt_in":{"type":"integer"},"current_epoch":{"type":"integer"},"min_commitment_epochs":{"type":"integer"},"session_id":{"type":"string"},"session_only":{"type":"boolean"}}}},{"name":"shadow_mgr_get_tenant_config","description":"Inspect T13/M13 effective resolution & TP4 leaderboard","inputSchema":{"type":"object","properties":{"tenant_id":{"type":"string"},"tp4_mediator_model":{"type":"string"},"refresh_leaderboard":{"type":"boolean"}}}},{"name":"shadow_mgr_get_brief","description":"O(1) Spine MemCore brief","inputSchema":{"type":"object","properties":{"compact":{"type":"boolean"}}}}]')

class ShadowManagerMCPApplication:

    def __init__(self, store, pool):
        self.store = store
        self.pool = pool
        self.pool._store_ref = store

    def list_tools(self):
        return [*_TOOLS, BATCH_TOOL_SCHEMA]

    def _set_cfg(self, ad):
        ctx = _REQ_CTX.get() or {}
        tid = str(ad.get('tenant_id') or ctx.get('tenant_id') or 'default').strip() or 'default'
        sonly = bool(ad.get('session_only', False))
        sid = str(ad.get('session_id') or (ctx.get('session_id') if sonly else '') or '').strip()
        ex = _load_tenant_row(self.store, tid) or _jl('{"tp4_mediator_model":"auto","strict_model_pin":0,"share_opt_in":0,"min_commitment_epochs":1,"opt_in_epoch":0,"cooldown_until_epoch":0}')
        nm = _valid_model(str(ad['tp4_mediator_model'])) if ad.get('tp4_mediator_model') is not None else str(ex['tp4_mediator_model'])
        ns = (1 if bool(ad['strict_model_pin']) else 0) if ad.get('strict_model_pin') is not None else int(ex['strict_model_pin'])
        cur_sh, min_c = (int(ex['share_opt_in']), max(1, int(ad.get('min_commitment_epochs') or ex['min_commitment_epochs'] or 1)))
        opt_ep, cd_ep = (int(ex['opt_in_epoch']), int(ex['cooldown_until_epoch']))
        cur_ep = max(0, int(ad.get('current_epoch', opt_ep)))
        new_sh = cur_sh
        if ad.get('share_opt_in') is not None:
            rq = 1 if bool(int(ad['share_opt_in'])) else 0
            if cur_sh == 1 and rq == 0:
                if cur_ep < opt_ep + min_c:
                    return {'ok': False, 'invariant': 'M13', 'error': 'M13_COMMITMENT_ACTIVE', 'tenant_id': tid}
                new_sh, cd_ep = (0, cur_ep + min_c)
            elif cur_sh == 0 and rq == 1:
                if cur_ep < cd_ep:
                    return {'ok': False, 'invariant': 'M13', 'error': 'M13_COOLDOWN_ACTIVE', 'tenant_id': tid}
                new_sh, opt_ep = (1, cur_ep)
        if sonly and sid:
            with _SESS_LOCK:
                _SESS_CFG[sid] = {'tp4_mediator_model': nm, 'strict_model_pin': bool(ns)}
        elif self.store.db_path:
            with _sqc(self.store.db_path) as c:
                c.execute('INSERT OR REPLACE INTO tenant_mediator_configs VALUES (?,?,?,?,?,?,?,?)', (tid, nm, ns, new_sh, min_c, opt_ep, cd_ep, _now()))
                c.commit()
        eff = resolve_tp4_mediator_model(self, {'tenant_id': tid, 'session_id': sid}, {'tp4_mediator_model_header': ''})
        return {'ok': True, 'tenant_id': tid, 'effective_resolution': eff, 'tp4_mediator_receipt': _mk_receipt(eff, eff['requested_model'], eff['leaderboard_source_endpoint'], True, 'shadow_mgr_set_tenant_config')}

    def call_tool(self, name, args):
        ad = dict(args or {})
        if name in 'shadow_mgr_set_tenant_config mcp_set_tp4_mediator_model'.split():
            return self._set_cfg(ad)
        if name in 'shadow_mgr_get_tenant_config mcp_get_tp4_mediator_model'.split():
            eff = resolve_tp4_mediator_model(self, ad)
            return {'ok': True, 'tenant_id': eff['tenant_id'], 'effective_resolution': eff, 'tp4_leaderboard': _v6_discover_tp4_leaderboard(self.pool, bool(ad.get('refresh_leaderboard', False))), 'tp4_mediator_receipt': _mk_receipt(eff, eff['requested_model'], eff['leaderboard_source_endpoint'], True, name)}
        if name == 'shadow_mgr_get_brief':
            return self.store.get_brief(bool(ad.get('compact', True)))
        if name == 'memcore_check_dead_end':
            prop = str(ad.get('proposal') if ad.get('proposal') is not None else ad.get('query') or '').strip()
            if not prop:
                raise ValueError('proposal or query is required')
            return self.store.check_dead_end(prop, str(ad.get('scope') or 'global'))
        if name == 'shadow_mgr_list_dead_ends':
            ctx = _REQ_CTX.get() or {}
            tid = str(ad.get('tenant_id') or ctx.get('tenant_id') or '').strip()
            sc = str(ad.get('scope') or ad.get('namespace') or 'global').strip() or 'global'
            return self.store.list_dead_ends(sc, int(ad.get('limit') or 64), str(ad.get('query') or ''), tid)
        if name == 'memcore_batch_check_and_upsert':
            return self.store.batch_store.batch_check_and_upsert(ad)
        if name == 'dsv41_offload_assistant':
            txt = ad.get('raw_text') if ad.get('raw_text') is not None else ad.get('payload_text')
            if txt is None:
                raise ValueError('raw_text or payload_text is required')
            return self.pool.call_lane(str(ad['role']), str(txt), 0, int(ad.get('max_tokens', 240)), 12.0, ad)
        if name == 'dsv41_parallel_4x':
            return self.pool.call_parallel_4x({k: str(ad.get(k, '')) for k in 'ops_telemetry code_anticheat silicon_bench shadow_manager'.split()}, int(ad.get('max_tokens', 240)), ad)
        raise ValueError(f'Unknown tool: {name}')

    def handle_jsonrpc(self, msg):
        mid, method, params = (msg.get('id'), msg.get('method'), msg.get('params') or {})
        if method == 'notifications/initialized':
            return None
        if method == 'initialize':
            return {'jsonrpc': '2.0', 'id': mid, 'result': _jl('{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"sparkpipe-shadow-manager-mcp","version":"6.1.0"}}')}
        if method == 'tools/list':
            return {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': self.list_tools()}}
        if method == 'tools/call':
            try:
                out = self.call_tool(str(params.get('name') or ''), params.get('arguments') or {})
                return {'jsonrpc': '2.0', 'id': mid, 'result': {'content': [{'type': 'text', 'text': _jd(out)}], 'isError': False}}
            except Exception as e:
                err_p = {'ok': False, 'error': str(e), **({'status': 400, 'error_code': 'E_INVALID_REPO_SHA'} if 'E_INVALID_REPO_SHA' in str(e) else {})}
                return {'jsonrpc': '2.0', 'id': mid, 'result': {'content': [{'type': 'text', 'text': _jd(err_p)}], 'isError': True}}
        return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}

def _default_shadow_db_path():
    env_p = (_ge('SHADOW_MCP_DB') or '').strip()
    if env_p:
        return env_p
    base = Path(_ge('XDG_STATE_HOME') or Path.home() / '.local' / 'state') / 'sparkpipe'
    return str(base / 'shadow_mcp.db')

def make_http_handler(app, bearer_token=None, tenant_tokens=None):
    tok = (bearer_token if bearer_token is not None else _ge('SHADOW_MCP_TOKEN') or _ge('SPARKPIPE_MCP_BEARER_TOKEN') or '').strip()
    tmap = dict(tenant_tokens or {})
    if not tok and (not tmap):
        raise ValueError('non-empty bearer_token required for Shadow Manager HTTP MCP')

    class Handler(BaseHTTPRequestHandler):

        def log_message(self, fmt, *a):
            pass

        def _ctx(self):
            g = self.headers.get
            rs = (g('X-SparkPipe-TP4-Strict-Pin') or '').strip().lower()
            return dict(zip('tp4_mediator_model_header tenant_id session_id strict_model_pin_header'.split(), ((g('X-SparkPipe-TP4-Mediator-Model') or g('X-TP4-Mediator-Model') or '').strip(), (g('X-SparkPipe-Tenant-Id') or g('X-Tenant-Id') or 'default').strip() or 'default', (g('Mcp-Session-Id') or '').strip(), True if rs in '1 true yes'.split() else False if rs in '0 false no'.split() else None)))

        def _send(self, code, obj, extra=None):
            raw = _jd(obj).encode()
            self.send_response(code)
            for k, v in (('Content-Type', 'application/json'), ('Content-Length', str(len(raw))), *(extra or {}).items()):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _auth_tenant(self):
            got = (self.headers.get('Authorization') or '').strip().encode()
            return next(((True, tid) for ts, tid in (*([(tok, None)] if tok else ()), *tmap.items()) if ts and _hcmp(got, f'Bearer {ts}'.encode())), (False, None))

        def do_GET(self):
            if self.path.startswith('/health'):
                tok = _REQ_CTX.set(self._ctx())
                try:
                    br = app.store.get_brief(True)
                    eff = resolve_tp4_mediator_model(app, {})
                    self._send(200, {'status': 'ok', 'server': SERVER_NAME, 'version': SERVER_VERSION, 'epistemic_store': br['epistemic_store'], 'tp4_mediator': eff})
                finally:
                    _REQ_CTX.reset(tok)
                return
            self._send(404, {'error': 'Not found'})

        def do_POST(self):
            if not self.path.startswith('/mcp'):
                return self._send(404, {'error': 'Use POST /mcp'})
            ok_auth, bound_tenant = self._auth_tenant()
            if not ok_auth:
                return self._send(401, {'error': 'Unauthorized'})
            ctx = self._ctx()
            if bound_tenant is not None and ctx['tenant_id'] not in ('default', bound_tenant):
                return self._send(403, {'error': 'Tenant token mismatch'})
            if bound_tenant is not None:
                ctx['tenant_id'] = bound_tenant
            ln = int(self.headers.get('Content-Length', '0'))
            parsed = _jl((self.rfile.read(ln) if ln > 0 else b'{}').decode('utf-8'))
            tok = _REQ_CTX.set(ctx)
            try:
                resp = [r for m in parsed if (r := app.handle_jsonrpc(m)) is not None] if isinstance(parsed, list) else app.handle_jsonrpc(parsed)
            finally:
                _REQ_CTX.reset(tok)
            sid = self.headers.get('Mcp-Session-Id') or 's0'
            if resp is None or resp == []:
                self.send_response(202)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            self._send(200, resp, {'Mcp-Session-Id': sid})
    return Handler

def main():
    ap = _AP()
    for fl, df in (('--host', _ge('SHADOW_MCP_HOST', '127.0.0.1')), ('--db-path', _default_shadow_db_path()), ('--bearer-token', None), ('--memoryd-url', _ge('SP_MEMORYD_URL', 'http://127.0.0.1:18970')), ('--dsv41-endpoints', ','.join(_V5_UNIFIED_8933_ENDPOINTS)), ('--dsv41-model', 'deepseek-v4.1-flash')):
        ap.add_argument(fl, default=df)
    ap.add_argument('--port', type=int, default=int(_ge('SHADOW_MCP_PORT', '18971')))
    a = ap.parse_args()
    store = MemcoreShadowStore(a.db_path, a.memoryd_url, '', f'http://{a.host}:{a.port}/')
    pool = Dsv41AssistantPool([x.strip() for x in a.dsv41_endpoints.split(',') if x.strip()], a.dsv41_model)
    srv = ThreadingHTTPServer((a.host, a.port), make_http_handler(ShadowManagerMCPApplication(store, pool), a.bearer_token))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
