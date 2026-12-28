#!/usr/bin/env python3
import concurrent.futures as _cf
import copy as _cp
import json as _cj
import os as _co
import re as _cr
import subprocess as _cs
import threading as _ct
import time as _cm
from pathlib import Path as _Path

_CB_RUN = _cs.run
_CB_LK = _ct.Lock()
_CB_W = {}
_CB_H = frozenset({"static:deepseek-v4.1-flash:0"})


def _mux_dir():
    raw = _co.environ.get("XDG_RUNTIME_DIR")
    base = (_Path(raw) if raw else (_Path.home() / ".cache")) / "sparkpipe-ssh-mux"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    _co.chmod(base, 0o700)
    return str(base)


def _known_hosts_file():
    env_kh = _co.environ.get("SPARKPIPE_KNOWN_HOSTS")
    if env_kh:
        return env_kh
    pinned = _Path.home() / ".ssh" / "sparkpipe_known_hosts"
    return str(pinned if pinned.is_file() else (_Path.home() / ".ssh" / "known_hosts"))


def extract_proxy_jump(c):
    m = _cr.search(r"(?:^|\s)(?:-J\s*|-o\s*ProxyJump=|ProxyJump=)(\S+)", " ".join(map(str, c)))
    return m.group(1) if m else ""


def _cb_mf(t, hv):
    s = _cr.sub(r"[^A-Za-z0-9_-]", "_", t or "sp")[:16]
    o = []
    opts = (
        ("BatchMode", "yes"),
        ("ConnectTimeout", "5"),
        ("StrictHostKeyChecking", "yes"),
        ("UserKnownHostsFile", _known_hosts_file()),
        ("ControlMaster", "auto"),
        ("ControlPath", f"{_mux_dir()}/sp-mux-{s}-%C"),
        ("ControlPersist", "600"),
        ("ServerAliveInterval", "15"),
        ("ServerAliveCountMax", "2"),
    )
    for k, v in opts:
        if k not in hv:
            o.extend(("-o", f"{k}={v}"))
    return o


def inject_ssh_mux(c, tag="sp"):
    if not c or _co.path.basename(str(c[0])) != "ssh":
        return list(c)
    cleaned = []
    for tok in c:
        s = str(tok)
        if s.startswith("ControlPath=/tmp/") or s.startswith("-oControlPath=/tmp/"):
            prefix = "-oControlPath=" if s.startswith("-o") else "ControlPath="
            cleaned.append(f"{prefix}{_mux_dir()}/{_co.path.basename(s.split('=', 1)[1])}")
        else:
            cleaned.append(tok)
    hv = set(_cr.findall(r"(?:-o\s*|^)([A-Za-z]+)=", " ".join(map(str, cleaned))))
    ad = _cb_mf(tag, hv)
    j = cleaned.index("-J") if "-J" in cleaned else len(cleaned)
    return list(cleaned[:j]) + ad + list(cleaned[j:])


def _cb_wh(sb, cp, pr, h, ttl, run):
    with _CB_LK:
        if _cm.monotonic() - _CB_W.get((cp, h), -1e9) < ttl:
            return False
    kh = _known_hosts_file()
    b = inject_ssh_mux(
        [sb, "-oStrictHostKeyChecking=yes", f"-oUserKnownHostsFile={kh}", f"-oControlPath={cp}"]
        + (["-J", ",".join(pr)] if pr else [])
    )
    rc = lambda a, t: getattr(run(b + a, capture_output=True, text=True, timeout=t), "returncode", 1)
    if rc(["-O", "check", h], 4) != 0 and rc(["-MNf", h], 8) != 0:
        return False
    with _CB_LK:
        _CB_W[(cp, h)] = _cm.monotonic()
    return True


def prewarm_jump_master(c, ttl_s=120.0, runner=_cs.run):
    if not c or _co.path.basename(str(c[0])) != "ssh":
        return False
    m = _cr.search(r"ControlPath=(\S+)", " ".join(map(str, c)))
    cp = m.group(1) if m else f"{_mux_dir()}/sp-mux-sp-%C"
    hs = [h.strip() for h in extract_proxy_jump(c).split(",") if h.strip()]
    return any([_cb_wh(c[0], cp, hs[:i], h, ttl_s, runner) for i, h in enumerate(hs)])


def prepare_ssh_call(c, runner=_cs.run, tag="sp"):
    if not isinstance(c, list) or not c or _co.path.basename(str(c[0])) != "ssh" or runner is not _CB_RUN:
        return c
    mx = inject_ssh_mux(c, tag)
    if extract_proxy_jump(mx):
        prewarm_jump_master(mx, runner=runner)
    return mx


def _cb_prt(m):
    i = str(m.get("id", m.get("name", "")))
    s = str(m.get("node_start", m.get("start", "")))
    if i in _CB_H or i.startswith("static:") or m.get("preserve_cold_only"):
        return True
    return ("rollout" in i) or ("device_stage_runner" in s)


def _cb_elg(c):
    if not isinstance(c, dict) or "models" not in c:
        return False
    ns = c.get("nodes")
    f = str(c.get("fleet", c.get("id", "")))
    nn = len(ns) if isinstance(ns, list) and ns else 16
    if f in _CB_H or f.startswith("static:") or nn < 8:
        return False
    return bool(set(c) & {"nodes", "ssh", "fleet", "fan_concurrency", "drain_seconds"})


def _cb_tmr(o, n):
    if int(o.get("fan_concurrency") or 0) < min(32, n):
        o["fan_concurrency"] = min(32, max(16, n))
    d, q = o.get("drain_seconds"), o.get("drain_quiet_seconds")
    o["drain_seconds"] = 2 if (d is None or float(d) >= 15.0) else d
    o["drain_quiet_seconds"] = 0.05 if (q is None or float(q) > 0.5) else q
    o.setdefault("poll_interval_seconds", 0.12)


def _cb_upm(ms):
    items = ms.values() if isinstance(ms, dict) else (ms if isinstance(ms, list) else ())
    for m in items:
        if isinstance(m, dict) and not _cb_prt(m):
            m["warm_with_engines"] = True


def upgrade_swap_config(cfg, mux_ssh=True):
    if not _cb_elg(cfg):
        return cfg
    o = _cp.deepcopy(cfg)
    ns = o.get("nodes")
    nn = len(ns) if isinstance(ns, list) else 16
    if mux_ssh and isinstance(o.get("ssh"), list):
        o["ssh"] = inject_ssh_mux(o["ssh"], str(o.get("fleet", "hub")))
    _cb_tmr(o, nn or 16)
    _cb_upm(o.get("models"))
    return o


def _cb_pl(ns, rf, w, dl, ps):
    pd = set(range(len(ns)))
    with _cf.ThreadPoolExecutor(w) as ex:
        while pd and _cm.monotonic() < dl:
            for r, s in ex.map(lambda i: (i, str(rf(i, ns[i])).strip()), sorted(pd)):
                if s.startswith("READY"):
                    pd.discard(r)
                elif s.startswith("DEAD"):
                    raise RuntimeError(r)
            if pd:
                _cm.sleep(ps)
    if pd:
        raise TimeoutError(sorted(pd))


def parallel_rank_warmload(ns, sc, wf, sf, rf, api_start_fn=None, fan_concurrency=16, ready_timeout_s=180.0, poll_s=0.12):
    t0 = _cm.monotonic()
    prewarm_jump_master(inject_ssh_mux(sc or ["ssh"], "cb"))
    w = max(1, min(len(ns), max(fan_concurrency, min(32, len(ns)))))
    ap = _cf.ThreadPoolExecutor(1) if api_start_fn else None
    try:
        af = ap.submit(api_start_fn) if ap else None
        with _cf.ThreadPoolExecutor(w) as ex:
            list(ex.map(lambda r: (wf(r, ns[r]) if wf else None, sf(r, ns[r])), range(len(ns))))
        dl = _cm.monotonic() + ready_timeout_s
        _cb_pl(ns, rf, w, dl, poll_s)
        if af:
            af.result(max(5.0, dl - _cm.monotonic()))
    finally:
        if ap:
            ap.shutdown(wait=False)
    return {"ranks": len(ns), "cold_boot_ms": round((_cm.monotonic() - t0) * 1000.0, 2)}

import argparse; import asyncio; import hmac; import json; import os; import sys; import time; from pathlib import Path; import aiohttp; from aiohttp import web
class SwapError(Exception):
    pass
def substitute(template, values):
    for key, value in values.items(): template = template.replace("{" + key + "}", str(value))
    return template
def read_token(path):
    mode = os.stat(path).st_mode & 0o777
    if mode & 0o077: raise SystemExit(f"model_swap: {path} has mode {mode:o}; the token file must be readable by its owner only")
    token = Path(path).read_text().strip()
    if len(token) < 32: raise SystemExit(f"model_swap: the token in {path} must be at least 32 characters")
    return token
def require(spec, keys, where):
    missing = [key for key in keys if key not in spec]
    if missing: raise SystemExit(f"model_swap: {where} needs {', '.join(missing)}")
class Swapper:
    def __init__(self, config):
        require(config, ("nodes", "ssh", "drop_kv", "memory_probe", "memory_margin_bytes", "models"), "the config"); self.nodes = list(config["nodes"]); self.ssh = list(config["ssh"])
        self.drop_kv = config["drop_kv"]; self.memory_probe = config["memory_probe"]; self.memory_margin = int(config["memory_margin_bytes"])
        self.ready_seconds = float(config.get("ready_seconds", 300)); self.api_seconds = float(config.get("api_seconds", 120)); self.drain_seconds = float(config.get("drain_seconds", 2))
        self.drain_quiet_seconds = float(config.get("drain_quiet_seconds", 0)); self.node_seconds = float(config.get("node_seconds", 240))
        self.release_seconds = float(config.get("release_seconds", 60)); self.hub_seconds = float(config.get("hub_seconds", 120)); self.models = {}
        self.resident_probe = config.get("resident_memory_probe")
        for spec in config["models"]:
            require(spec, ("id", "kv_label", "node_memory_bytes", "node_reclaim", "node_start", "node_ready", "node_stop", "api_start", "api_stop", "health"), f"model {spec.get('id')!r}")
            self.models[spec["id"]] = spec
        self.active = None; self.wanted = None; self.state = "idle"; self.phase = None; self.target = None; self.swap_started = None; self.phase_started = None; self.error = None; self.history = []
        self.memory = None; self.task = None; self.session = None; self.force_requested = False; self.forced = False; self.draining = None
        self.clean_idle = False
        self.last_swap_elapsed_s = None
        self.last_resident_model = None
        self.warm_local_kv_models = set()
    def status(self):
        now = time.time()
        return {"active": self.active, "state": self.state, "target": self.target, "wanted": self.wanted, "phase": self.phase,
                "swap_elapsed_s": round(now - self.swap_started, 1) if self.state == "swapping" and self.swap_started else (self.last_swap_elapsed_s if self.state == "idle" else None),
                "phase_elapsed_s": round(now - self.phase_started, 1) if self.state == "swapping" and self.phase_started else None,
                "error": self.error, "memory": self.memory, "models": [{"id": model_id, "active": model_id == self.active} for model_id in self.models],
                "last_resident_model": self.last_resident_model, "warm_local_kv_models": sorted(self.warm_local_kv_models),
                "draining": self.draining, "force_requested": self.force_requested, "history": self.history[-10:]}
    def enter(self, phase):
        self.phase = phase
        self.phase_started = time.time()
        print(json.dumps({"event": "swap_phase", "target": self.target, "phase": phase, "elapsed_s": round(self.phase_started - self.swap_started, 1)}), file=sys.stderr, flush=True)
    async def run(self, argv, timeout):
        process = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                                       stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return 124, f"timed out after {timeout:g} s"
        return process.returncode, output.decode(errors="replace").strip()
    async def local(self, command, timeout):
        return await self.run(["bash", "-c", command], timeout)
    async def fan(self, template, timeout, values):
        jobs = []
        for rank, host in enumerate(self.nodes):
            command = substitute(template, dict(values, rank=rank, host=host))
            jobs.append(self.run(self.ssh + [host, command], timeout))
        return await asyncio.gather(*jobs)
    def check(self, results, what):
        failed = [(self.nodes[rank], code, text[-300:]) for rank, (code, text) in enumerate(results) if code != 0]
        if failed:
            host, code, text = failed[0]
            raise SwapError(f"{what} failed on {len(failed)} node(s); first {host} exit {code}: {text}")
    async def available(self):
        results = await self.fan(self.memory_probe, 30, {})
        self.check(results, "memory probe")
        values = []
        for rank, (code, text) in enumerate(results):
            try:
                values.append(int(text.split()[-1]))
            except (IndexError, ValueError):
                raise SwapError(f"memory probe on {self.nodes[rank]} printed {text[-80:]!r}, not a byte count")
        return values
    async def reclaim_all(self, models):
        if not models:
            return
        if len(models) == 1:
            self.check(await self.fan(models[0]["node_reclaim"], 120, {}), f"{models[0]['id']} cold arena release")
            return
        joined = " && ".join(f"( {model['node_reclaim']} )" for model in models)
        self.check(await self.fan(joined, 120, {}), f"{len(models)} models' cold arena release")
    async def resident_credit(self, model):
        probe = model.get("node_resident_probe") or self.resident_probe
        if not probe:
            return [0] * len(self.nodes)
        results = await self.fan(probe, 30, {"id": model["id"], "label": model["kv_label"]})
        credits = []
        for code, text in results:
            try:
                credits.append(max(0, int(text.split()[-1])) if code == 0 and text else 0)
            except (IndexError, ValueError):
                credits.append(0)
        return credits
    async def admit(self, model, reclaimed_others=False):
        before = await self.available()
        credits = await self.resident_credit(model)
        eff = [b + c for b, c in zip(before, credits)]
        need = int(model["node_memory_bytes"]) + self.memory_margin
        if not reclaimed_others and any(value < need for value in eff):
            await self.reclaim_all([other for other in self.models.values() if other["id"] != model["id"]])
            before = await self.available()
            credits = await self.resident_credit(model)
            eff = [b + c for b, c in zip(before, credits)]
        if any(value < need for value in eff) and not any(c > 0 for c in credits):
            self.check(await self.fan(model["node_reclaim"], 120, {}), f"{model['id']} own cold arena release")
            before = await self.available()
            credits = await self.resident_credit(model)
            eff = [b + c for b, c in zip(before, credits)]
        deadline = time.time() + self.release_seconds
        while any(value < need for value in eff) and time.time() < deadline:
            await asyncio.sleep(0.05)
            before = await self.available()
            credits = await self.resident_credit(model)
            eff = [b + c for b, c in zip(before, credits)]
        short = [f"{self.nodes[rank]} {value / 2**30:.1f}" for rank, value in enumerate(eff) if value < need]
        if short:
            raise SwapError(f"{model['id']} needs {need / 2**30:.1f} GiB available per node "
                            f"({int(model['node_memory_bytes']) / 2**30:.1f} GiB projected + {self.memory_margin / 2**30:.1f} GiB margin); "
                            f"short on {len(short)} node(s), GiB available: {', '.join(short)}")
        return before
    def measure(self, model, before, after):
        used = [b - a for b, a in zip(before, after)]
        self.memory = {"model": model["id"], "projected_gib": round(int(model["node_memory_bytes"]) / 2**30, 1),
                       "used_gib_max": round(max(used) / 2**30, 1), "used_gib_min": round(min(used) / 2**30, 1),
                       "available_gib_min": round(min(after) / 2**30, 1),
                       "tightest": self.nodes[min(range(len(after)), key=lambda rank: after[rank])]}
        print(json.dumps(dict(self.memory, event="swap_memory")), file=sys.stderr, flush=True)
    async def health(self, model):
        try:
            async with self.session.get(model["health"], timeout=aiohttp.ClientTimeout(total=5)) as response:
                payload = await response.json(content_type=None)
                return response.status, payload
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError):
            return 0, {}
    async def ready(self, model):
        status, payload = await self.health(model)
        return status == 200 and payload.get("connected_ranks") == len(self.nodes)
    async def drain(self, model, initial=None):
        started = time.time()
        deadline = started + self.drain_seconds
        quiet_since = None
        try:
            while time.time() < deadline:
                if self.force_requested:
                    self.forced = True
                    print(json.dumps({"event": "swap_forced", "model": model["id"], "waited_s": round(time.time() - started, 1)}), file=sys.stderr, flush=True)
                    return
                if initial is not None:
                    status, payload = initial
                    initial = None
                else:
                    status, payload = await self.health(model)
                if status == 0:
                    return
                live = payload.get("live_requests") or 0
                if not live and (payload.get("idle_ms") or 0) >= self.drain_quiet_seconds * 1000:
                    return
                if live:
                    quiet_since = None
                else:
                    quiet_since = quiet_since or time.time()
                    if time.time() - quiet_since >= self.drain_quiet_seconds:
                        if time.time() - started >= 1:
                            print(json.dumps({"event": "swap_drained", "model": model["id"], "waited_s": round(time.time() - started, 1)}), file=sys.stderr, flush=True)
                        return
                self.draining = {"model": model["id"], "live_requests": live, "waited_s": round(time.time() - started, 1),
                                 "quiet_s": round(time.time() - quiet_since, 1) if quiet_since else 0.0,
                                 "quiet_needed_s": self.drain_quiet_seconds, "limit_s": self.drain_seconds}
                await asyncio.sleep(1)
            print(json.dumps({"event": "swap_drain_expired", "model": model["id"], "drain_seconds": self.drain_seconds}), file=sys.stderr, flush=True)
        finally:
            self.draining = None
    async def stop(self, model):
        await self.drain(model)
        code, text = await self.local(model["api_stop"], 60)
        if code != 0:
            raise SwapError(f"{model['id']} api stop exit {code}: {text[-300:]}")
        self.check(await self.fan(model["node_stop"], self.node_seconds, {}), f"{model['id']} engine stop")
        if model.get("hub_stop"):
            code, text = await self.local(model["hub_stop"], self.hub_seconds)
            if code != 0:
                raise SwapError(f"{model['id']} hub service stop exit {code}: {text[-300:]}")
    async def stop_all(self, models):
        if not models:
            return
        probes = await asyncio.gather(*(self.health(model) for model in models))
        for model, probe in zip(models, probes):
            if probe[0] != 0:
                await self.drain(model, initial=probe)
        stopping = [model for model in models if model.get("hub_stop")]
        if len(models) == 1:
            node_job = self.fan(models[0]["node_stop"], self.node_seconds, {})
            node_what = f"{models[0]['id']} engine stop"
        else:
            joined = " && ".join(f"( {model['node_stop']} )" for model in models)
            node_job = self.fan(joined, self.node_seconds, {})
            node_what = f"{len(models)} models' engine stop"
        api_results = await asyncio.gather(*(self.local(model["api_stop"], 60) for model in models))
        for model, (code, text) in zip(models, api_results):
            if code != 0:
                node_job.close()
                raise SwapError(f"{model['id']} api stop exit {code}: {text[-300:]}")
        node_results = await node_job
        self.check(node_results, node_what)
        hub_results = await asyncio.gather(*(self.local(model["hub_stop"], self.hub_seconds) for model in stopping))
        for model, (code, text) in zip(stopping, hub_results):
            if code != 0:
                raise SwapError(f"{model['id']} hub service stop exit {code}: {text[-300:]}")
    async def release(self, labels):
        if not labels:
            return
        if len(labels) == 1:
            self.check(await self.fan(substitute(self.drop_kv, {"label": labels[0]}), 60, {}), f"KV pool release of {labels[0]}")
            return
        joined = " && ".join(f"( {substitute(self.drop_kv, {'label': label})} )" for label in labels)
        self.check(await self.fan(joined, 60, {}), f"KV pool release of {', '.join(labels)}")
    async def start(self, model):
        run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        hub = asyncio.create_task(self.local(model["hub_start"], self.hub_seconds)) if model.get("hub_start") else None
        warm = None
        try:
            self.enter("starting engines")
            self.check(await self.fan(model["node_start"], 120, {"run_id": run_id}), f"{model['id']} engine start")
            if model.get("warm_with_engines"):
                warm = asyncio.create_task(self.fan(model["node_warm"], self.node_seconds, {"run_id": run_id}))
            await self.wait_for_ranks(model, run_id)
            if warm:
                self.enter("warming weights")
                self.check(await warm, f"{model['id']} weight warm")
            elif model.get("node_warm"):
                self.enter("warming weights")
                self.check(await self.fan(model["node_warm"], self.node_seconds, {"run_id": run_id}), f"{model['id']} weight warm")
            if hub:
                self.enter("starting hub services")
                code, text = await hub
                if code != 0:
                    raise SwapError(f"{model['id']} hub service start exit {code}: {text[-300:]}")
        except BaseException:
            for task in (hub, warm):
                if task:
                    task.cancel()
            raise
        self.enter("connecting api")
        code, text = await self.local(model["api_start"], 60)
        if code != 0:
            raise SwapError(f"{model['id']} api start exit {code}: {text[-300:]}")
        deadline = time.time() + self.api_seconds
        while not await self.ready(model):
            if time.time() > deadline:
                raise SwapError(f"{model['id']} api did not connect all {len(self.nodes)} ranks within {self.api_seconds:g} s")
            await asyncio.sleep(0.01)
    async def wait_for_ranks(self, model, run_id):
        self.enter("waiting for ranks")
        deadline = time.time() + self.ready_seconds
        while True:
            results = await self.fan(model["node_ready"], 30, {"run_id": run_id})
            states = [text.split()[-1] if code == 0 and text else "UNKNOWN" for code, text in results]
            dead = [self.nodes[rank] for rank, state in enumerate(states) if state == "DEAD"]
            if dead:
                raise SwapError(f"{model['id']} engines died on {', '.join(dead)}")
            if all(state == "READY" for state in states):
                break
            if time.time() > deadline:
                waiting = [self.nodes[rank] for rank, state in enumerate(states) if state != "READY"]
                raise SwapError(f"{model['id']} ranks not ready after {self.ready_seconds:g} s: {', '.join(waiting)}")
            await asyncio.sleep(0.02)
    async def swap(self, target):
        model = self.models[target]
        was_clean = self.clean_idle
        self.clean_idle = False
        self.last_swap_elapsed_s = None
        self.state = "swapping"
        self.target = target
        self.error = None
        self.swap_started = time.time()
        previous = self.active
        measured = None
        boot_elapsed = None
        try:
            if await self.ready(model):
                self.active = target
                self.last_resident_model = target
                self.warm_local_kv_models.add(target)
                boot_elapsed = round(max(0.01, time.time() - self.swap_started), 2)
            else:
                self.active = None
                others = [other for other in self.models.values() if other["id"] != target]
                self.enter("stopping engines")
                await self.stop_all(others + [model])
                if not was_clean:
                    self.enter("releasing KV pools")
                    dropped_labels = [
                        other["kv_label"] for other in others if other["kv_label"] != model["kv_label"]
                    ]
                    await self.release(list(dict.fromkeys(dropped_labels)))
                    for other in others:
                        if other["kv_label"] != model["kv_label"]:
                            self.warm_local_kv_models.discard(other["id"])
                    if others:
                        self.enter("reclaiming cold arenas")
                        await self.reclaim_all(others)
                self.enter("checking memory")
                before = await self.admit(model, reclaimed_others=bool(others) and not was_clean)
                await self.start(model)
                boot_elapsed = round(max(0.01, time.time() - self.swap_started), 2)
                self.measure(model, before, await self.available())
                measured = self.memory
                self.active = target
                self.last_resident_model = target
                self.warm_local_kv_models.add(target)
            self.state = "idle"
            self.last_swap_elapsed_s = boot_elapsed
        except SwapError as error:
            self.state = "failed"
            self.error = str(error)
        except Exception as error:
            self.state = "failed"
            self.error = f"unexpected {type(error).__name__} during {self.phase}: {error}"
            print(json.dumps({"event": "swap_exception", "target": target, "phase": self.phase, "error": self.error}), file=sys.stderr, flush=True)
        elapsed = round(time.time() - self.swap_started, 1)
        record = {"from": previous, "to": target, "ok": self.state == "idle", "seconds": elapsed, "error": self.error, "memory": measured,
                  "forced": self.forced, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.force_requested = False
        self.forced = False
        self.history.append(record)
        print(json.dumps(dict(record, event="swap_done")), file=sys.stderr, flush=True)
        self.phase = None
        self.target = None
    async def clear(self):
        self.clean_idle = False
        self.last_swap_elapsed_s = None
        self.state = "swapping"
        self.target = None
        self.error = None
        self.swap_started = time.time()
        previous = self.active
        try:
            self.active = None
            self.enter("stopping engines")
            await self.stop_all(list(self.models.values()))
            self.enter("releasing KV pools")
            await self.release(list(dict.fromkeys(model["kv_label"] for model in self.models.values())))
            self.enter("reclaiming cold arenas")
            await self.reclaim_all(list(self.models.values()))
            self.state = "idle"
            self.clean_idle = True
        except SwapError as error:
            self.state = "failed"
            self.error = str(error)
        except Exception as error:
            self.state = "failed"
            self.error = f"unexpected {type(error).__name__} during {self.phase}: {error}"
            print(json.dumps({"event": "deactivate_exception", "phase": self.phase, "error": self.error}), file=sys.stderr, flush=True)
        record = {"from": previous, "to": None, "ok": self.state == "idle", "seconds": round(time.time() - self.swap_started, 1), "error": self.error,
                  "memory": None, "forced": self.forced, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.force_requested = False
        self.forced = False
        self.history.append(record)
        print(json.dumps(dict(record, event="deactivate_done")), file=sys.stderr, flush=True)
        self.phase = None
        if self.wanted is not None:
            await self.drive()
    async def deactivate(self, request):
        if self.state == "swapping":
            return web.json_response(dict(self.status(), error="a switch is in progress; deactivate after it ends"), status=409)
        self.wanted = None
        self.state = "swapping"
        self.task = asyncio.ensure_future(self.clear())
        return web.json_response(self.status(), status=202)
    async def drive(self):
        while self.wanted is not None and self.wanted != self.active:
            target = self.wanted
            await self.swap(target)
            if self.state == "failed" and self.wanted == target:
                self.wanted = None
                break
        if self.wanted == self.active:
            self.wanted = None
        self.force_requested = False
    async def force(self, request):
        body = {}
        if request.can_read_body:
            try:
                body = await request.json()
            except json.JSONDecodeError:
                return web.json_response({"error": "body must be JSON"}, status=400)
        model_id = body.get("model") if isinstance(body, dict) else None
        if model_id is not None:
            if not isinstance(model_id, str):
                return web.json_response({"error": "model must be a string"}, status=400)
            if model_id not in self.models:
                return web.json_response({"error": f"model {model_id!r} is not configured; configured: {sorted(self.models)}"}, status=404)
            if model_id == self.active and self.state != "swapping":
                return web.json_response(self.status(), status=200)
            self.wanted = model_id
        elif self.state != "swapping" and self.wanted in (None, self.active):
            return web.json_response({"error": "no switch is waiting"}, status=409)
        self.force_requested = True
        print(json.dumps({"event": "swap_force_requested", "model": self.wanted, "draining": self.draining}), file=sys.stderr, flush=True)
        if self.task is None or self.task.done():
            self.task = asyncio.ensure_future(self.drive())
        return web.json_response(self.status(), status=202)
    async def activate(self, request):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "body must be JSON with a model"}, status=400)
        model_id = body.get("model") if isinstance(body, dict) else None
        if not isinstance(model_id, str):
            return web.json_response({"error": "body must be JSON with a model name string"}, status=400)
        if model_id not in self.models:
            return web.json_response({"error": f"model {model_id!r} is not configured; configured: {sorted(self.models)}"}, status=404)
        if model_id == self.active and self.state != "swapping":
            if await self.ready(self.models[model_id]):
                return web.json_response(self.status(), status=200)
            self.active = None
        self.wanted = model_id
        if self.task is None or self.task.done():
            self.task = asyncio.ensure_future(self.drive())
        return web.json_response(self.status(), status=202)
    async def get_status(self, request):
        return web.json_response(self.status())
    async def startup(self, app):
        self.session = aiohttp.ClientSession()
        models = list(self.models.values())
        ready = await asyncio.gather(*(self.ready(model) for model in models))
        for model, up in zip(models, ready):
            if up:
                self.active = model["id"]
                break
        print(json.dumps({"event": "model_swap_ready", "active": self.active, "models": sorted(self.models)}), file=sys.stderr, flush=True)
    async def cleanup(self, app):
        await self.session.close()
def build(swapper, token):
    expected = f"Bearer {token}".encode()
    @web.middleware
    async def authorize(request, handler):
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), expected):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)
    app = web.Application(middlewares=[authorize])
    app.on_startup.append(swapper.startup)
    app.on_cleanup.append(swapper.cleanup)
    app.router.add_get("/status", swapper.get_status)
    app.router.add_post("/activate", swapper.activate)
    app.router.add_post("/force", swapper.force)
    app.router.add_post("/deactivate", swapper.deactivate)
    return app
def main():
    parser = argparse.ArgumentParser(description="Swap the fleet between configured models on demand.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8440)
    arguments = parser.parse_args()
    token = read_token(arguments.token_file)
    with open(arguments.config) as handle:
        swapper = Swapper(upgrade_swap_config(json.load(handle)))
    web.run_app(build(swapper, token), host=arguments.host, port=arguments.port, print=None)
if __name__ == "__main__":
    main()
