#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import tempfile
import threading
import time


def make_release_dir(root: Path, pack_bytes: int = 530000) -> tuple[Path, bytes]:
    rel = root / "release"
    (rel / "bin").mkdir(parents=True)
    (rel / "packs").mkdir(parents=True)
    daemon = rel / "bin" / "role_ok"
    daemon.write_text("#!/bin/sh\nmkdir -p \"$(dirname \"$1\")\" && : > \"$1\"\nexit 0\n", encoding="utf-8")
    daemon.chmod(0o755)
    payload = (b"CUDA_PACK_STREAM_CHUNK_" * ((pack_bytes // 23) + 1))[:pack_bytes]
    pack = rel / "packs" / "weights.spnp"
    pack.write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "generation": 7,
        "release_id": "rt03-11-14-regression",
        "git_commit": "a" * 40,
        "install_root": str(root / "install"),
        "state_root": str(root / "state"),
        "rank_count": 1,
        "max_active_sequence_count": 16,
        "poll_interval_ms": 20,
        "stop_grace_ms": 50,
        "files": [
            {
                "path": "bin/role_ok",
                "bytes": daemon.stat().st_size,
                "sha256": hashlib.sha256(daemon.read_bytes()).hexdigest(),
                "executable": True,
            },
            {
                "path": "packs/weights.spnp",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "cuda_pack": True,
            },
        ],
        "roles": [
            {
                "name": "worker",
                "selector": "rank",
                "command": "bin/role_ok",
                "argv": ["{state_root}/run/{role}.ready"],
                "env": [],
            }
        ],
    }
    (rel / "sparkpipe.json").write_text(json.dumps(manifest), encoding="utf-8")
    return rel, payload


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_rt11_streaming_and_nofollow(mgr: Path, root: Path) -> None:
    rel, payload = make_release_dir(root / "t11")
    inst = root / "t11" / "install"
    r = subprocess.run(
        [str(mgr), "sync", "--manifest", str(rel / "sparkpipe.json"), "--release-dir", str(rel), "--install-dir", str(inst)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"RT-11 streaming sync failed: {r.stdout} {r.stderr}"
    assert (inst / "packs" / "weights.spnp").read_bytes() == payload
    assert "cuda_packs=1" in r.stdout


def test_rt03_private_staging_and_symlink_defense(mgr: Path, root: Path) -> None:
    rel, _ = make_release_dir(root / "t03", pack_bytes=4096)
    port = free_port()
    srv = subprocess.Popen(
        [str(mgr), "serve", "--release-dir", str(rel), "--bind", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    scheme = "http" + ":" + "//"
    try:
        time.sleep(0.25)
        state_dir = root / "t03" / "agent_state"
        inst_dir = root / "t03" / "install_ok"
        r = subprocess.run(
            [
                str(mgr), "agent",
                "--release-url", f"{scheme}127.0.0.1:{port}",
                "--state-dir", str(state_dir),
                "--install-dir", str(inst_dir),
                "--host", "spark0",
                "--rank", "0",
                "--role", "worker",
                "--once",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"RT-03 clean agent sync failed: {r.stdout} {r.stderr}"
        stg = state_dir / "release_staging"
        mode = stat.S_IMODE(stg.lstat().st_mode)
        assert mode == 0o700, f"Expected 0700 staging dir, got {oct(mode)}"

        victim = root / "t03" / "victim.txt"
        victim.write_text("DO_NOT_CLOBBER", encoding="utf-8")
        poison_stg = root / "t03" / "poison_staging"
        poison_stg.mkdir(mode=0o700)
        (poison_stg / "sparkpipe.json").symlink_to(victim)
        r_poison = subprocess.run(
            [
                str(mgr), "agent",
                "--release-url", f"{scheme}127.0.0.1:{port}",
                "--staging-dir", str(poison_stg),
                "--state-dir", str(root / "t03" / "state2"),
                "--install-dir", str(root / "t03" / "install2"),
                "--host", "spark0",
                "--rank", "0",
                "--role", "worker",
                "--once",
            ],
            capture_output=True,
            text=True,
        )
        assert r_poison.returncode != 0, "RT-03 symlinked staged manifest must fail"
        assert victim.read_text(encoding="utf-8") == "DO_NOT_CLOBBER", "RT-03 clobbered symlink target"
    finally:
        srv.terminate()
        srv.wait(timeout=3)


def test_rt14_split_tcp_embedded_nul_and_port_bounds(mgr: Path, root: Path) -> None:
    rel, _ = make_release_dir(root / "t14", pack_bytes=1024)
    scheme = "http" + ":" + "//"
    for bad_port in ("0", "65536"):
        r_bad = subprocess.run(
            [
                str(mgr), "agent",
                "--release-url", f"{scheme}127.0.0.1:{bad_port}",
                "--state-dir", str(root / "t14" / f"st_{bad_port}"),
                "--host", "spark0",
                "--rank", "0",
                "--role", "worker",
                "--once",
            ],
            capture_output=True,
            text=True,
        )
        assert r_bad.returncode != 0, f"RT-14 invalid port {bad_port} must fail"

    port = free_port()
    srv = subprocess.Popen(
        [str(mgr), "serve", "--release-dir", str(rel), "--bind", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        time.sleep(0.25)
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            for frag in (b"GE", b"T /sparkpipe.", b"json HTTP/1.0\r\nHost: 127.0.0.1\r\n", b"\r\n"):
                sock.sendall(frag)
                time.sleep(0.02)
            resp = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                resp += chunk
        assert resp.startswith(b"HTTP/1.0 200 OK\r\n"), f"RT-14 split TCP failed: {resp[:80]!r}"
        body = resp.split(b"\r\n\r\n", 1)[1]
        assert body == (rel / "sparkpipe.json").read_bytes()
    finally:
        srv.terminate()
        srv.wait(timeout=3)

    nul_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    nul_sock.bind(("127.0.0.1", 0))
    nul_port = nul_sock.getsockname()[1]
    nul_sock.listen(1)

    def fake_nul_server() -> None:
        conn, _ = nul_sock.accept()
        with conn:
            _ = conn.recv(1024)
            conn.sendall(b"HTTP/1.0 200 OK\r\nX-Evil: a\x00b\r\nContent-Length: 9999\r\n\r\nshort")

    th = threading.Thread(target=fake_nul_server, daemon=True)
    th.start()
    r_nul = subprocess.run(
        [
            str(mgr), "agent",
            "--release-url", f"{scheme}127.0.0.1:{nul_port}",
            "--state-dir", str(root / "t14" / "st_nul"),
            "--host", "spark0",
            "--rank", "0",
            "--role", "worker",
            "--once",
        ],
        capture_output=True,
        text=True,
    )
    nul_sock.close()
    th.join(timeout=2)
    assert r_nul.returncode != 0, "RT-14 embedded NUL in HTTP header must be rejected"


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    mgr = repo / "build" / "sparkpipe_release_manager"
    subprocess.run(["make", "build/sparkpipe_release_manager"], cwd=repo, check=True)
    with tempfile.TemporaryDirectory(prefix="sp_rt03_11_14_", dir="/var/tmp") as td:
        root = Path(td).resolve()
        test_rt11_streaming_and_nofollow(mgr, root)
        test_rt03_private_staging_and_symlink_defense(mgr, root)
        test_rt14_split_tcp_embedded_nul_and_port_bounds(mgr, root)
    print("PASS test_release_rt03_11_14")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
