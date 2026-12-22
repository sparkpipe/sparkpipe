import ast
import concurrent.futures
import http.server
import pathlib
import socketserver
import threading
import unittest
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[1]
SKIP = frozenset({".git", "tests", "__pycache__", "build", "dist", ".venv", "venv", "node_modules"})
BASES = frozenset({"HTTPServer", "ThreadingHTTPServer", "ThreadedHTTPServer", "TCPServer", "ThreadingTCPServer"})


def _bname(n):
    return getattr(n, "id", "") or getattr(n, "attr", "")


def _is_qsize(s):
    if isinstance(s, ast.Assign):
        return any(getattr(t, "id", "") == "request_queue_size" for t in s.targets)
    return isinstance(s, ast.AnnAssign) and getattr(s.target, "id", "") == "request_queue_size"


def _mod_ints(tree):
    out = {}
    for s in tree.body:
        if isinstance(s, ast.Assign) and isinstance(getattr(s, "value", None), ast.Constant) and type(s.value.value) is int:
            for t in s.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = s.value.value
    return out


def _cls_qsize(cls, consts):
    out = None
    for s in cls.body:
        if _is_qsize(s):
            val = getattr(s, "value", None)
            if isinstance(val, ast.Constant) and type(val.value) is int:
                out = val.value
            elif isinstance(val, ast.Name) and val.id in consts:
                out = consts[val.id]
    return out


def _scan(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    consts, known, out = _mod_ints(tree), {}, []
    for c in sorted((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)), key=lambda x: (x.lineno, x.col_offset)):
        bs = {_bname(b) for b in c.bases}
        if bs & (BASES | set(known)) or c.name.endswith("HTTPServer"):
            own = _cls_qsize(c, consts)
            val = own if own is not None else next((known[b] for b in bs if b in known), None)
            known[c.name] = val
            out.append((c.name, c, val))
    return out


def _router_cls(router_py):
    cls = next(c for n, c, _ in _scan(router_py) if n == "ThreadedHTTPServer")
    bases = [ast.Name(id="ThreadingMixIn", ctx=ast.Load()), ast.Name(id="HTTPServer", ctx=ast.Load())]
    node = ast.ClassDef(name="ThreadedHTTPServer", bases=bases, keywords=[], body=cls.body, decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = {"http": http, "socketserver": socketserver, "HTTPServer": http.server.HTTPServer, "ThreadingMixIn": socketserver.ThreadingMixIn}
    exec(compile(mod, str(router_py), "exec"), ns)
    return ns["ThreadedHTTPServer"]


class _Ok(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


class TestHttpServerBacklog(unittest.TestCase):
    def test_repo_http_servers_backlog_512(self):
        srvs = [
            (str(p.relative_to(REPO)), n, v)
            for p in sorted(REPO.rglob("*.py"))
            if not (set(p.relative_to(REPO).parts) & SKIP)
            for n, _, v in _scan(p)
        ]
        self.assertGreaterEqual(len(srvs), 1)
        self.assertEqual([f"{r}:{c}={v}" for r, c, v in srvs if v is None or v < 512], [])

    def test_dynamic_fleet_router_b64_burst(self):
        rp = REPO / "datacenter/tools/dynamic_fleet_router.py"
        if not rp.is_file():
            self.skipTest("datacenter/tools/dynamic_fleet_router.py absent")
        cls = _router_cls(rp)
        self.assertGreaterEqual(int(cls.request_queue_size), 512)
        srv = cls(("127.0.0.1", 0), _Ok)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/health"
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
                codes = list(ex.map(lambda _: urllib.request.urlopen(url, timeout=5).status, range(64)))
            self.assertEqual(codes, [200] * 64)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
