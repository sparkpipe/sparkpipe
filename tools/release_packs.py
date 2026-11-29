#!/usr/bin/env python3
import argparse, hashlib, json, os, pathlib, shlex, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent.parent
REMOTE = "import hashlib,json,os,pathlib,sys;p=json.loads(sys.argv[1]);sb,rec,H=p['s'],p['r'],set('0123456789abcdef')\ndef sh(f,n):\n h,sz=hashlib.sha256(),os.path.getsize(f)\n with open(f,'rb') as fp:\n  if n>0 and sz>3*n:\n   h.update(f'{sz}:{n}:'.encode())\n   for o in (0,(sz-n)//2,sz-n): fp.seek(o);h.update(fp.read(n))\n  else:\n   for b in iter(lambda:fp.read(4194304),b''): h.update(b)\n return sz,h.hexdigest()\nfor pk,dg in p['rows']:\n ps=(pk,dg,pk+'.experts')\n if any(os.path.islink(x) for x in ps): print('SYMLINK',pk);continue\n if not all(os.path.isfile(x) and os.path.getsize(x)>0 for x in ps): print('MISSING',pk);continue\n t=pathlib.Path(dg).read_text(errors='replace').split();w=t[0].lower() if t else ''\n if len(w)!=64 or set(w)-H: print('MISMATCH',pk,'invalid-digest');continue\n e=rec.get(pk);u=sb if (sb>0 and e and e.get('sample_bytes')==sb and 'sample_sha256' in e) else 0\n if e and e.get('sha256','').lower()!=w: print('MISMATCH',pk,'record-digest-mismatch');continue\n sz,g=sh(pk,u)\n if u>0 and (sz!=e.get('size') or g!=e['sample_sha256'].lower()): print('MISMATCH',pk,f'sample-mismatch size={sz}');continue\n if u==0 and (g!=w or (e and 'size' in e and sz!=e['size'])): print('MISMATCH',pk,f'expected={w} got={g}')\n"
def digest_file(pack: str, root: str) -> str:
    packs = os.path.join(root, "packs"); return os.path.join(packs, "pack.sha256") if os.path.dirname(pack) == packs else pack + ".sha256"
def pack_hash(path: str, n: int = 0) -> tuple[int, str]:
    h, sz = hashlib.sha256(), os.path.getsize(path)
    with open(path, "rb") as fp:
        if n > 0 and sz > 3 * n:
            h.update(f"{sz}:{n}:".encode()); [h.update((fp.seek(o), fp.read(n))[1]) for o in (0, (sz - n) // 2, sz - n)]
        else: [h.update(b) for b in iter(lambda: fp.read(4194304), b"")]
    return sz, h.hexdigest()
def check_script(host: str, listing: str, sample_bytes: int = 0, record: dict | None = None) -> str:
    rows = [(p, d) for n, p, d in (r.split(" ") for r in pathlib.Path(listing).read_text().splitlines() if r.strip()) if n == host]
    if not rows: return "echo MISSING no-pack-for-" + shlex.quote(host)
    return f"python3 -c {shlex.quote(REMOTE)} {shlex.quote(json.dumps({'rows': rows, 's': sample_bytes, 'r': {p: record[p] for p, _ in rows if record and p in record}}, separators=(',', ':')))}"
def list_rows(records: list[str]) -> list[tuple[str, str, str]]:
    lanes, out_rows = json.loads((ROOT / "deployment" / "lanes.json").read_text())["lanes"], []
    with tempfile.TemporaryDirectory() as scratch:
        for record in records or sorted(lanes):
            if record not in lanes: raise SystemExit(f"release_packs: {record} is not a lane record")
            out = os.path.join(scratch, record); subprocess.run([sys.executable, str(ROOT / "tools" / "lane_config.py"), "render", record, out], check=True, stdout=subprocess.DEVNULL)
            for name in sorted(os.listdir(out)):
                if not (name.startswith("adapter.") and name.endswith(".json")): continue
                host, pack = name[8:-5], json.loads(pathlib.Path(out, name).read_text()).get("stage_pack_path")
                if not pack: continue
                digest = digest_file(pack, lanes[record]["runtime_root"].format(host=host))
                if any(c.isspace() for c in pack + digest): raise SystemExit(f"release_packs: {record} on {host} names {pack!r}; the listing is space-separated")
                out_rows.append((host, pack, digest))
    return out_rows
def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--check", nargs=2); ap.add_argument("--verify-all", nargs="?", const=""); ap.add_argument("--write-record", nargs=2); ap.add_argument("--host"); ap.add_argument("--sample-bytes", type=int, default=0); ap.add_argument("--record"); ap.add_argument("--ssh", default="ssh -o BatchMode=yes"); ap.add_argument("--json", action="store_true"); ap.add_argument("lanes", nargs="*"); a = ap.parse_args(); rec = json.loads(pathlib.Path(a.record).read_text()) if a.record else None
    if a.check: print(check_script(a.check[0], a.check[1], a.sample_bytes, rec)); return 0
    if a.verify_all is not None:
        with tempfile.TemporaryDirectory() as scratch:
            lst = a.verify_all or os.path.join(scratch, "packs")
            if not a.verify_all: pathlib.Path(lst).write_text("\n".join(f"{h} {p} {d}" for h, p, d in list_rows([])) + "\n")
            by_host = {}; [by_host.setdefault(h, []).append((p, d)) for h, p, d in (r.split(" ") for r in pathlib.Path(lst).read_text().splitlines() if r.strip())]
            nodes = []
            for h in sorted(by_host):
                sc = check_script(h, lst, a.sample_bytes, rec); r = subprocess.run(["bash", "-c", sc] if a.ssh == "local" else shlex.split(a.ssh) + [h, sc], capture_output=True, text=True); bad = [l for l in r.stdout.splitlines() if l.startswith(("MISSING ", "MISMATCH ", "SYMLINK "))] + ([f"EXEC-FAILED rc={r.returncode} {r.stderr.strip()}"] if r.returncode else []); nodes.append({"host": h, "packs": len(by_host[h]), "ok": not bad, "failures": bad})
            ok = bool(nodes) and all(n["ok"] for n in nodes); print(json.dumps({"ok": ok, "nodes": nodes}, indent=2) if a.json else "\n".join(f"{n['host']}: {'OK' if n['ok'] else 'FAIL'} ({n['packs']} packs){'' if n['ok'] else ' ' + '; '.join(n['failures'])}" for n in nodes)); return 0 if ok else 1
    if a.write_record:
        out = {}
        for h, p, d in (r.split(" ") for r in pathlib.Path(a.write_record[0]).read_text().splitlines() if r.strip()):
            if a.host and h != a.host: continue
            if any(os.path.islink(x) or not (os.path.isfile(x) and os.path.getsize(x) > 0) for x in (p, d, p + ".experts")): return 1
            sz, full = pack_hash(p, 0); out[p] = {"size": sz, "sha256": full, **({"sample_bytes": a.sample_bytes, "sample_sha256": pack_hash(p, a.sample_bytes)[1]} if a.sample_bytes > 0 else {})}
        pathlib.Path(a.write_record[1]).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n"); return 0
    try: [print(h, p, d) for h, p, d in list_rows(a.lanes)]
    except SystemExit as err: print(err, file=sys.stderr); return 2
    return 0
if __name__ == "__main__": sys.exit(main())
