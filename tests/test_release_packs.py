#!/usr/bin/env python3
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOL = [sys.executable, str(ROOT / "tools" / "release_packs.py")]


def write_pack(path: pathlib.Path, payload: bytes, digest_text: str | None = None, write_digest: bool = True, write_experts: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    if write_experts:
        pathlib.Path(f"{path}.experts").write_bytes(b"e")
    if write_digest:
        pathlib.Path(f"{path}.sha256").write_text((digest_text if digest_text is not None else sha) + "\n")
    return sha


def main():
    lanes = json.loads((ROOT / "deployment" / "lanes.json").read_text())["lanes"]
    output = subprocess.run(TOOL, capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in output.splitlines()]
    failures = []
    stage = [record for record in lanes if lanes[record]["launcher"] == "stage_lane"]
    if len(rows) < 16 * len(stage):
        failures.append(f"{len(rows)} pack lines for {len(stage)} stage lanes; every stage lane names a pack on all 16 ranks")
    for host, pack, digest in rows:
        roots = [lanes[record]["runtime_root"].format(host=host) for record in lanes]
        inside = [root for root in roots if os.path.dirname(pack) == os.path.join(root, "packs")]
        if inside:
            if digest != os.path.join(inside[0], "packs", "pack.sha256"):
                failures.append(f"{host}: {pack} lies in its lane root's packs/, so its digest is that root's packs/pack.sha256 (residentd reads exactly one), not {digest}")
        elif digest != pack + ".sha256":
            failures.append(f"{host}: {pack} is a real pack file, so its digest is the .sha256 beside it, not {digest}")
    dense = [row for row in rows if "/sparkdata/dsv41flash-1017" in row[1]]
    if len(dense) != 16 or not all(row[2] == row[1] + ".sha256" for row in dense):
        failures.append(f"DeepSeek V4.1 Flash, the dense lane, must list 16 real pack files with the .sha256 beside each: {dense[:2]}")

    with tempfile.TemporaryDirectory() as scratch:
        base = pathlib.Path(scratch)
        valid = base / "a|b" / "rank0.spstage"
        lacking = base / "c;d" / "rank1.spstage"
        corrupted = base / "e f".replace(" ", "_") / "rank2.spstage"
        tampered_sha = base / "tampered" / "rank3.spstage"
        malformed_sha = base / "malformed" / "rank4.spstage"
        link_pack = base / "links" / "rank5.spstage"
        link_sha_pack = base / "links" / "rank6.spstage"

        valid_sha = write_pack(valid, b"valid-pack-bytes-0123456789" * 64)
        write_pack(lacking, b"missing-digest-pack", write_digest=False)
        write_pack(corrupted, b"original-bytes-for-corrupt-test", digest_text=hashlib.sha256(b"original-bytes-for-corrupt-test").hexdigest())
        corrupted.write_bytes(b"corrupted-bytes-for-corrupt-test")
        write_pack(tampered_sha, b"real-pack-content", digest_text="0" * 64)
        write_pack(malformed_sha, b"malformed-sha-content", digest_text="not-a-valid-sha256")

        link_pack.parent.mkdir(parents=True, exist_ok=True)
        link_pack.symlink_to(valid)
        pathlib.Path(f"{link_pack}.experts").write_bytes(b"e")
        pathlib.Path(f"{link_pack}.sha256").write_text(valid_sha + "\n")

        write_pack(link_sha_pack, b"valid-pack-bytes-0123456789" * 64, write_digest=False)
        pathlib.Path(f"{link_sha_pack}.sha256").symlink_to(pathlib.Path(f"{valid}.sha256"))

        listing = base / "packs"
        listing.write_text("\n".join([
            f"spark0 {valid} {valid}.sha256",
            f"spark0 {lacking} {lacking}.sha256",
            f"spark0 {corrupted} {corrupted}.sha256",
            f"spark0 {tampered_sha} {tampered_sha}.sha256",
            f"spark0 {malformed_sha} {malformed_sha}.sha256",
            f"spark0 {link_pack} {link_pack}.sha256",
            f"spark0 {link_sha_pack} {link_sha_pack}.sha256",
            f"spark1 {valid} {valid}.sha256",
        ]) + "\n")

        script = subprocess.run(TOOL + ["--check", "spark0", str(listing)], capture_output=True, text=True, check=True).stdout.strip()
        ran = subprocess.run(["bash", "-c", f"{script}; echo CHECKED"], capture_output=True, text=True)
        lines = ran.stdout.splitlines()
        if lines[-1:] != ["CHECKED"] or ran.stderr:
            failures.append(f"spark0 check did not run cleanly to CHECKED: {ran.stdout!r} {ran.stderr!r}")
        if [l for l in lines if l.startswith("MISSING ")] != [f"MISSING {lacking}"]:
            failures.append(f"expected exactly lacking in MISSING: {lines}")
        symlinks = [l for l in lines if l.startswith("SYMLINK ")]
        if symlinks != [f"SYMLINK {link_pack}", f"SYMLINK {link_sha_pack}"]:
            failures.append(f"expected both symlinked pack and symlinked digest in SYMLINK: {symlinks}")
        mismatches = [l for l in lines if l.startswith("MISMATCH ")]
        if len(mismatches) != 3 or not all(any(str(p) in m for m in mismatches) for p in (corrupted, tampered_sha, malformed_sha)):
            failures.append(f"expected corrupted, tampered_sha and malformed_sha in MISMATCH: {mismatches}")
        if any(str(valid) in l for l in lines[:-1]):
            failures.append(f"valid pack must not be flagged: {lines}")

        empty = subprocess.run(TOOL + ["--check", "sparkf", str(listing)], capture_output=True, text=True, check=True).stdout.strip()
        if not subprocess.run(["bash", "-c", empty], capture_output=True, text=True).stdout.startswith("MISSING"):
            failures.append("a host with no listed pack must report MISSING, not pass silently")

        clean_listing = base / "clean_packs"
        sampled = base / "sampled" / "big.spstage"
        big_bytes = (b"A" * 4096) + (b"B" * 4096) + (b"C" * 4096) + (b"D" * 4096)
        write_pack(sampled, big_bytes)
        clean_listing.write_text(f"spark0 {valid} {valid}.sha256\nspark1 {sampled} {sampled}.sha256\n")
        record_path = base / "release_record.json"
        subprocess.run(TOOL + ["--write-record", str(clean_listing), str(record_path), "--sample-bytes", "1024"], check=True)

        audit_ok = subprocess.run(TOOL + ["--verify-all", str(clean_listing), "--sample-bytes", "1024", "--record", str(record_path), "--ssh", "local", "--json"], capture_output=True, text=True)
        if audit_ok.returncode != 0 or not json.loads(audit_ok.stdout)["ok"]:
            failures.append(f"clean sampled --verify-all must pass: rc={audit_ok.returncode} out={audit_ok.stdout!r}")

        mutated = bytearray(big_bytes)
        mutated[len(mutated) // 2] ^= 0xFF
        sampled.write_bytes(bytes(mutated))
        audit_bad_mid = subprocess.run(TOOL + ["--verify-all", str(clean_listing), "--sample-bytes", "1024", "--record", str(record_path), "--ssh", "local", "--json"], capture_output=True, text=True)
        report_mid = json.loads(audit_bad_mid.stdout)
        if audit_bad_mid.returncode == 0 or report_mid["ok"]:
            failures.append(f"sampled verification must fail on middle-range byte corruption: {report_mid}")
        by_node = {n["host"]: n for n in report_mid["nodes"]}
        if not by_node["spark0"]["ok"] or by_node["spark1"]["ok"]:
            failures.append(f"per-node report must isolate spark1 failure while spark0 passes: {report_mid}")

        sampled.write_bytes(big_bytes)
        pathlib.Path(f"{sampled}.sha256").write_text("f" * 64 + "\n")
        audit_bad_rec = subprocess.run(TOOL + ["--verify-all", str(clean_listing), "--sample-bytes", "1024", "--record", str(record_path), "--ssh", "local", "--json"], capture_output=True, text=True)
        if audit_bad_rec.returncode == 0 or "record-digest-mismatch" not in audit_bad_rec.stdout:
            failures.append(f"tampered sidecar must fail against release record: {audit_bad_rec.stdout!r}")

        audit_full_fail = subprocess.run(TOOL + ["--verify-all", str(listing), "--ssh", "local"], capture_output=True, text=True)
        if audit_full_fail.returncode == 0 or "spark0: FAIL" not in audit_full_fail.stdout or "spark1: OK" not in audit_full_fail.stdout:
            failures.append(f"human per-node --verify-all report unexpected: rc={audit_full_fail.returncode} out={audit_full_fail.stdout!r}")

    for failure in failures:
        print("FAIL", failure)
    if failures:
        return 1
    print(f"PASS release packs: {len(rows)} rank packs; full and sampled SHA-256 verification catches corrupted packs, tampered/malformed digests, missing sidecars, and symlinks; per-node --verify-all reports cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
