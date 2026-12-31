#!/usr/bin/env python3
def _isd(x):
    return isinstance(x, dict)

def _gs(d, k, df=''):
    return str(d.get(k) or df).strip() or df

def _jrpc(i, obj, err=False):
    return {'jsonrpc': '2.0', 'id': i, 'result': {'content': [{'type': 'text', 'text': _jd(obj, sort_keys=True)}], 'isError': err}}
from argparse import ArgumentParser as _AP
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as _sha256
from http.server import BaseHTTPRequestHandler as _BRH, HTTPServer as _HS
from json import loads as _jl, dumps as _jd
from os import getenv as _ge
from os.path import abspath as _absp, dirname as _dirn, expanduser as _expu, isfile as _isf, islink as _isl
from re import compile as _rcmp
from pathlib import Path
from socketserver import ThreadingMixIn as _TMI
from sqlite3 import connect as _sqc, Row as _SqRow
from ssl import create_default_context as _sctx
import sys
from threading import Lock as _Lock
from time import monotonic as _mono, time as _now
import urllib.error
from urllib.request import Request as _Req, urlopen as _uopen
SPINE_HOSTS = tuple('172.30.0.36 172.30.3.235 100.84.14.59 100.110.88.108'.split())

def _state_dir():
    return Path(_ge('SPARKPIPE_STATE_DIR', _expu('~/.sparkpipe')))

def _load_omni_token(state_dir=None):
    if (env_tok := _ge('SPARKPIPE_MCP_DEV_TOKEN', '').strip()):
        return env_tok
    kf = (state_dir or _state_dir()) / 'keys' / 'omni_dev.key'
    return kf.read_text(encoding='utf-8', errors='replace').strip() if kf.is_file() else ''

def resolve_omni_urls(state_dir=None):
    tok = _load_omni_token(state_dir)
    if (explicit := _ge('SPARKPIPE_OMNI_MCP_URL', '').strip()):
        return ([explicit], tok)
    if tok:
        return ([*(f'http://{h}:18972/mcp_dev_{tok}/v1' for h in SPINE_HOSTS), f'https://sparkpipe.ai/mcp_dev_{tok}/v1'], tok)
    return ([f'http://{h}:18971/mcp' for h in SPINE_HOSTS], '')

def normalize_spine_tool_args(tool_name, raw_args):
    ad = dict(raw_args or {})
    if tool_name == 'dsv41_offload_assistant' and (t := (ad.get('raw_text') if ad.get('raw_text') is not None else ad.get('payload_text'))) is not None:
        ad.setdefault('raw_text', str(t))
        ad.setdefault('payload_text', str(t))
    elif tool_name in ('cas_put_raw', 'shadow_mgr_cas_put') and (t := next((ad[k] for k in 'raw_text content payload_text'.split() if ad.get(k) is not None), None)) is not None:
        ad.setdefault('raw_text', str(t))
    elif tool_name == 'memcore_check_dead_end' and (p := (ad.get('proposal') or ad.get('query'))):
        ad.setdefault('proposal', str(p))
    elif tool_name == 'code_locate_and_slice' and (s := (ad.get('symbol_or_pattern') or ad.get('query'))):
        ad.setdefault('symbol_or_pattern', str(s))
    elif tool_name == 'memcore_get_lens' and (not ad.get('max_budget_bytes')):
        ad['max_budget_bytes'] = 16384
    return ad
_HEX40_RE = _rcmp('^[0-9a-fA-F]{40}$')
_HEX64_RE = _rcmp('^[0-9a-fA-F]{64}$')

def _rec_sha64(r):
    s = str(r.get('file_sha256') or r.get('sha256') or '' if _isd(r) else '').strip()
    return s.lower() if _HEX64_RE.match(s) else ''

def validate_canonical_repo_sha(args):
    s = _gs(args, 'repo_sha')
    if s:
        if _HEX40_RE.match(s):
            return s.lower()
        raise ValueError(f'HTTP 400 E_INVALID_REPO_SHA: {s!r}')
    items = [r for r in (*(args.get('upsert_completed') or ()), *(args.get('check_files') or ())) if _isd(r) and (r.get('path') or r.get('file_path'))]
    if _HEX64_RE.match(_gs(args, 'file_sha256')) or (items and all(map(_rec_sha64, items))):
        return ''
    raise ValueError('HTTP 400 E_INVALID_REPO_SHA')

def _file_cov_meta(rec, args, repo_sha, mver):
    fp = str(rec.get('path') or rec.get('file_path') or '').strip()
    fs = _rec_sha64(rec) or str(rec.get('file_sha256') or rec.get('sha256') or args.get('file_sha256') or '').strip()
    sh = sorted({str(s).strip() for s in rec.get('shapes') or () if str(s).strip()})
    return (fp, fs, f'sha256:{fs.lower()}:{mver}' if _HEX64_RE.match(fs) else repo_sha, sh)

class LocalMemcoreBatchStore:

    def __init__(self, db_path=None):
        self.db_path = db_path or _state_dir() / 'memcore_batch.sqlite3'
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with _sqc(str(self.db_path)) as conn:
            conn.executescript('CREATE TABLE IF NOT EXISTS file_coverage (scope TEXT NOT NULL, repo_sha TEXT NOT NULL, file_path TEXT NOT NULL, file_sha256 TEXT NOT NULL, shapes_json TEXT NOT NULL, notes TEXT NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (scope, repo_sha, file_path));CREATE TABLE IF NOT EXISTS epistemic_slots (slot_key TEXT PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL, value_json TEXT NOT NULL, updated_at REAL NOT NULL);CREATE TABLE IF NOT EXISTS dead_ends (dead_end_key TEXT PRIMARY KEY, scope TEXT NOT NULL, pattern TEXT NOT NULL, reason TEXT NOT NULL, updated_at REAL NOT NULL);')

    def list_dead_ends(self, scope='global', limit=64, query=''):
        sc, lim, q = (str(scope or 'global').strip() or 'global', max(1, min(256, int(limit or 64))), str(query or '').strip().lower())
        flt = sc not in '* all ALL global'.split()
        with _sqc(str(self.db_path)) as c:
            rows = [dict(zip('dead_end_key scope pattern reason'.split(), r)) for r in c.execute('SELECT dead_end_key,scope,pattern,reason FROM dead_ends' + (" WHERE scope IN (?,'global')" if flt else '') + ' ORDER BY updated_at DESC LIMIT ?', (*((sc,) if flt else ()), lim)) if not q or any((q in str(x).lower() for x in r))]
        return {'ok': True, 'scope': sc, 'count': len(rows), 'dead_ends': rows}

    def batch_check_and_upsert(self, args, spine_caller=None):
        scope = _gs(args, 'scope', 'default')
        repo_sha = validate_canonical_repo_sha(args)
        miner_ver = _gs(args, 'miner_version', 'v1')
        now, synced_spine, upserted_files, upserted_slots, upserted_graves = (_now(), 0, 0, 0, 0)
        with _sqc(str(self.db_path)) as conn:
            conn.row_factory = _SqRow
            q_cov = 'SELECT file_sha256, shapes_json FROM file_coverage WHERE scope=? AND repo_sha=? AND file_path=?'
            for rec in args.get('upsert_completed') or ():
                if not _isd(rec) or not (fpath := _file_cov_meta(rec, args, repo_sha, miner_ver)[0]):
                    continue
                fpath, fsha, cov_key, new_shapes = _file_cov_meta(rec, args, repo_sha, miner_ver)
                row = conn.execute(q_cov, (scope, cov_key, fpath)).fetchone()
                merged = sorted(set(_jl(row['shapes_json'])) | set(new_shapes)) if row and (not fsha or row['file_sha256'] == fsha) else new_shapes
                conn.execute('INSERT OR REPLACE INTO file_coverage VALUES (?,?,?,?,?,?,?)', (scope, cov_key, fpath, fsha, _jd(merged), str(rec.get('notes') or '')[:400], now))
                upserted_files += 1
            for sl in args.get('upsert_slots') or []:
                if not (_isd(sl) and sl.get('slot_key')):
                    continue
                skey, skind = (str(sl['slot_key']).strip(), str(sl.get('kind') or 'STATE').strip().upper())
                sval = sl['value'] if isinstance(sl.get('value'), dict) else {'value': sl.get('value')}
                conn.execute('INSERT OR REPLACE INTO epistemic_slots VALUES (?,?,?,?,?)', (skey, skind, scope, _jd(sval, sort_keys=True), now))
                upserted_slots += 1
                if spine_caller and (sr := spine_caller('shadow_mgr_supersede_slot', {'slot_key': skey, 'kind': skind, 'scope': scope, 'value': sval, 'source': scope})) and (not sr.get('isError')):
                    synced_spine += 1
            for gr in args.get('upsert_dead_ends') or []:
                if not (_isd(gr) and (dkey_raw := (gr.get('dead_end_key') or gr.get('signature') or gr.get('key')))):
                    continue
                dkey, pat, rsn = (str(dkey_raw).strip(), str(gr.get('pattern') or gr.get('file_path') or dkey_raw).strip(), _gs(gr, 'reason'))
                conn.execute('INSERT OR REPLACE INTO dead_ends VALUES (?,?,?,?,?)', (dkey, scope, pat, rsn, now))
                upserted_graves += 1
                if spine_caller and (sr := spine_caller('shadow_mgr_record_dead_end', {'dead_end_key': dkey, 'scope': scope, 'pattern': pat, 'reason': rsn})) and (not sr.get('isError')):
                    synced_spine += 1
            conn.commit()
            unvisited, already_covered = ([], 0)
            for chk in args.get('check_files') or ():
                if not _isd(chk) or not (fpath := _file_cov_meta(chk, args, repo_sha, miner_ver)[0]):
                    continue
                fpath, fsha, cov_key, req_shapes = _file_cov_meta(chk, args, repo_sha, miner_ver)
                row = conn.execute(q_cov, (scope, cov_key, fpath)).fetchone() or (conn.execute(q_cov, (scope, repo_sha, fpath)).fetchone() if cov_key != repo_sha and repo_sha else None)
                if not row or (fsha and row['file_sha256'] and (row['file_sha256'] != fsha)):
                    unvisited.append({'path': fpath, 'missing_shapes': req_shapes})
                elif (miss := [s for s in req_shapes if s not in set(_jl(row['shapes_json']))]):
                    unvisited.append({'path': fpath, 'missing_shapes': miss})
                else:
                    already_covered += 1
            q_str = _gs(args, 'query').lower()
            slots_out = []
            graves_out = []
            if args.get('include_active_state', True):
                for r in conn.execute('SELECT slot_key, kind, value_json FROM epistemic_slots WHERE scope=? ORDER BY updated_at DESC LIMIT 24', (scope,)):
                    if not q_str or q_str in r['slot_key'].lower() or q_str in r['value_json'].lower():
                        slots_out.append({'slot_key': r['slot_key'], 'kind': r['kind'], 'value': _jl(r['value_json'])})
                for r in conn.execute("SELECT dead_end_key, pattern, reason FROM dead_ends WHERE scope IN (?, 'global') ORDER BY updated_at DESC LIMIT 24", (scope,)):
                    if not q_str or q_str in r['dead_end_key'].lower() or q_str in r['pattern'].lower() or (q_str in r['reason'].lower()):
                        graves_out.append({'dead_end_key': r['dead_end_key'], 'pattern': r['pattern'], 'reason': r['reason']})
            tot_cov = conn.execute('SELECT COUNT(*) FROM file_coverage WHERE scope=?', (scope,)).fetchone()[0]
        return dict(zip('ok scope repo_sha upserted coverage active_slots dead_ends'.split(), (True, scope, repo_sha, dict(zip('files slots dead_ends spine_synced'.split(), (upserted_files, upserted_slots, upserted_graves, synced_spine))), dict(zip('total_recorded_files checked_already_covered unvisited_count unvisited'.split(), (tot_cov, already_covered, len(unvisited), unvisited[:64]))), slots_out[:16], graves_out[:16])))
BATCH_TOOL_SCHEMA = _jl('{"name":"memcore_batch_check_and_upsert","description":"Batch-check (repo_sha, file_path, sha256, shapes) coverage to skip already-audited pairs across compactions/waves, and atomically persist completed files, confirmed bug-shape slots, and [DEAD-END] graves with Spine MemCore sync.","inputSchema":{"type":"object","properties":{"scope":{"type":"string"},"repo_sha":{"type":"string"},"query":{"type":"string"},"include_active_state":{"type":"boolean"},"sync_spine":{"type":"boolean"},"check_files":{"type":"array","items":{"type":"object","properties":{"path":{"type":"string"},"file_path":{"type":"string"},"sha256":{"type":"string"},"notes":{"type":"string"},"worker":{"type":"string"},"shapes":{"type":"array","items":{"type":"string"}},"findings_count":{"type":"integer"}}}},"upsert_completed":{"type":"array","items":{"type":"object","properties":{"path":{"type":"string"},"file_path":{"type":"string"},"sha256":{"type":"string"},"notes":{"type":"string"},"worker":{"type":"string"},"shapes":{"type":"array","items":{"type":"string"}},"findings_count":{"type":"integer"}}}},"upsert_slots":{"type":"array","items":{"type":"object","properties":{"slot_key":{"type":"string"},"kind":{"type":"string"},"value":{"type":"string"}}}},"upsert_dead_ends":{"type":"array","items":{"type":"object","properties":{"dead_end_key":{"type":"string"},"signature":{"type":"string"},"pattern":{"type":"string"},"file_path":{"type":"string"},"reason":{"type":"string"}}}}}}}')

class OmniBridgeClient:

    def __init__(self, urls=None, token='', db_path=None, timeout=30.0):
        self._explicit = urls is not None
        resolved_urls, resolved_tok = resolve_omni_urls()
        self.urls = list(urls) if urls is not None else resolved_urls
        self.token = token if urls is not None else resolved_tok
        self.timeout = timeout
        self.session_id = None
        self.batch_store = LocalMemcoreBatchStore(db_path)

    def _post_raw(self, payload):
        if not self._explicit:
            self.urls, self.token = resolve_omni_urls()
        raw = _jd(payload).encode()
        last_err = 'no omni urls configured'
        for url in self.urls:
            headers = _jl('{"Content-Type":"application/json","Accept":"application/json, text/event-stream"}')
            if self.token:
                headers.update({'Authorization': f'Bearer {self.token}', 'X-SparkPipe-MCP-Key': self.token})
            if self.session_id:
                headers['Mcp-Session-Id'] = self.session_id
            try:
                ctx = _sctx() if url.startswith('https://') else None
                with _uopen(_Req(url, data=raw, headers=headers, method='POST'), timeout=self.timeout, context=ctx) as resp:
                    if (sid := (resp.headers.get('Mcp-Session-Id') or resp.headers.get('mcp-session-id'))):
                        self.session_id = sid
                    body = resp.read().decode('utf-8', 'replace').strip()
                    if resp.status == 202 or not body:
                        return (202, url, None)
                    if 'text/event-stream' in (resp.headers.get('Content-Type') or '').lower():
                        evs = [_jl(s[5:].strip()) for ln in body.splitlines() if (s := ln.strip()).startswith('data:') and s[5:].strip() not in ('', '[DONE]')]
                        return (200, url, evs[-1] if evs else None)
                    return (resp.status, url, _jl(body))
            except urllib.error.HTTPError as exc:
                err_snip = exc.read().decode('utf-8', 'replace')[:400]
                last_err = f'HTTP {exc.code} on {url}: {err_snip}'
                if exc.code in {401, 403, 404, 502, 503, 504} and len(self.urls) > 1:
                    continue
            except Exception as exc:
                last_err = f'{url}: {exc}'
        return (502, '', {'error': {'code': -32000, 'message': last_err}})

    def _call_remote_tool_best_effort(self, name, arguments):
        st, _, obj = self._post_raw({'jsonrpc': '2.0', 'id': 'sync_' + _sha256(name.encode()).hexdigest()[:8], 'method': 'tools/call', 'params': {'name': name, 'arguments': normalize_spine_tool_args(name, arguments)}})
        return (obj or {}).get('result') if st == 200 and _isd(obj) else None

    def handle_request(self, msg):
        req_id = msg.get('id')
        method = str(msg.get('method') or '')
        params = msg.get('params') or {}
        if req_id is None or method.startswith('notifications/'):
            self._post_raw(msg)
            return None
        if method == 'tools/call':
            tname = str(params.get('name') or '')
            targs = params.get('arguments') if isinstance(params.get('arguments'), dict) else {}
            if tname == 'memcore_batch_check_and_upsert':
                try:
                    out = self.batch_store.batch_check_and_upsert(targs, spine_caller=self._call_remote_tool_best_effort if bool(targs.get('sync_spine', True)) else None)
                    return _jrpc(req_id, out)
                except ValueError as exc:
                    code = 'E_INVALID_REPO_SHA' if 'E_INVALID_REPO_SHA' in str(exc) else 'E_INVALID_ARGUMENT'
                    err_obj = {'ok': False, 'status': 400, 'error_code': code, 'error': str(exc)}
                    return _jrpc(req_id, err_obj, True)
            if tname == 'shadow_mgr_list_dead_ends':
                rem = self._call_remote_tool_best_effort(tname, targs)
                if rem is not None:
                    return {'jsonrpc': '2.0', 'id': req_id, 'result': rem}
                out = self.batch_store.list_dead_ends(str(targs.get('scope') or targs.get('namespace') or 'global'), int(targs.get('limit') or 64), str(targs.get('query') or ''))
                return _jrpc(req_id, out)
            st, _, obj = self._post_raw(dict(msg, params=dict(params, arguments=normalize_spine_tool_args(tname, targs))))
            return dict(obj, id=req_id) if st == 200 and _isd(obj) else {'jsonrpc': '2.0', 'id': req_id, 'error': (obj or {}).get('error') or {'code': -32000, 'message': 'Omni upstream error'}}
        st, _, obj = self._post_raw(msg)
        if method == 'tools/list' and st == 200 and _isd(obj) and isinstance((res := obj.get('result')), dict):
            tools = list(res.get('tools') or [])
            if not any((_isd(t) and t.get('name') == BATCH_TOOL_SCHEMA['name'] for t in tools)):
                tools.append(BATCH_TOOL_SCHEMA)
            res['tools'], obj['id'] = (tools, req_id)
            return obj
        if method == 'initialize' and st != 200:
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {**_jl('{"capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"sparkpipe-omni-bridge","version":"1.2.0"}}'), 'protocolVersion': str(params.get('protocolVersion') or '2024-11-05')}}
        if method == 'tools/list' and st != 200:
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': [BATCH_TOOL_SCHEMA]}}
        return dict(obj, id=req_id) if _isd(obj) else {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32000, 'message': 'Empty omni response'}}

def serve_jsonrpc_stdio(handler_fn):
    stdin, stdout, sys.stdout = (sys.stdin.buffer, sys.stdout.buffer, sys.stderr)
    use_cl, write_lock, pool = (None, _Lock(), ThreadPoolExecutor(max_workers=16))

    def _dispatch(m, framed):
        if (reply := handler_fn(m)) is not None:
            raw = _jd(reply, separators=(',', ':')).encode()
            with write_lock:
                stdout.write(f'Content-Length: {len(raw)}\r\n\r\n'.encode('ascii') + raw if framed else raw + b'\n')
                stdout.flush()
    try:
        while (first := stdin.readline()):
            if not (stripped := first.strip()):
                continue
            is_cl = stripped.lower().startswith(b'content-length:')
            if use_cl is None:
                use_cl = is_cl
            if is_cl:
                n = int(stripped.split(b':', 1)[1])
                while stdin.readline().strip():
                    pass
                if not (raw_b := stdin.read(n)):
                    return 0
            else:
                raw_b = stripped
            raw_json = raw_b.decode('utf-8', 'replace')
            try:
                if isinstance((msg := _jl(raw_json)), dict):
                    pool.submit(_dispatch, msg, bool(use_cl))
            except json.JSONDecodeError:
                continue
        return 0
    finally:
        pool.shutdown(wait=True)

def create_jsonrpc_http_server(host, port, handler_fn, version, tool_count_fn):

    class ThreadedMcpHTTPServer(_TMI, _HS):
        daemon_threads, allow_reuse_address = (True, True)

    class McpHTTPHandler(_BRH):

        def log_message(self, fmt, *args):
            pass

        def _write_json(self, status, obj):
            raw = _jd(obj, separators=(',', ':')).encode()
            self.send_response(status)
            for hk, hv in (('Content-Type', 'application/json'), ('Content-Length', str(len(raw)))):
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._write_json(200, {'status': 'ok', 'version': version, 'tools': tool_count_fn()}) if self.path in ('/health', '/mcp/health') else self._write_json(404, {'error': 'not_found'})

        def do_POST(self):
            if self.path not in ('/mcp', '/'):
                return self._write_json(404, {'error': 'not_found'})
            raw = self.rfile.read(int(self.headers.get('Content-Length', '0'))).decode('utf-8', 'replace')
            try:
                msg = _jl(raw)
            except json.JSONDecodeError:
                return self._write_json(400, _jl('{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}'))
            if (reply := handler_fn(msg if _isd(msg) else {})) is None:
                self.send_response(202)
                self.end_headers()
            else:
                self._write_json(200, reply)
    return ThreadedMcpHTTPServer((host, port), McpHTTPHandler)

def main(argv):
    ap = _AP()
    ap.add_argument('--mcp', action='store_true')
    ap.add_argument('--url', default='')
    ns = ap.parse_args(argv[1:])
    return serve_jsonrpc_stdio(OmniBridgeClient(urls=[u] if (u := ns.url.strip()) else None).handle_request)
if __name__ == '__main__':
    sys.exit(main(sys.argv))
