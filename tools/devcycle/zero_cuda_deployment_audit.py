#!/usr/bin/env python3
"""Zero-CUDA License & Anti-Crippled-Deployment Compliance Verifier."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any, Mapping, Sequence

FORBIDDEN_CUDA_SONAME_RE = re.compile(
    r"\b(libcuda|libcudart|libcublas|libcublasLt|libnccl|libcufft|libcurand|libcusparse|libcusolver)"
    r"(?:[-._][A-Za-z0-9._+-]*)?\.(?:so|dylib|a)(?:\.[0-9]+)*\b",
    re.IGNORECASE,
)
FORBIDDEN_CUDA_RUNTIME_RE = re.compile(
    r"(?:\bCUDA\s+\d+(?:\.\d+)*\b|\blibcuda(?:rt)?\b|\bcuBLAS(?:Lt)?\b|\bNCCL\b)",
    re.IGNORECASE,
)
FORBIDDEN_RAID_PREFIXES: tuple[str, ...] = (
    "/mnt/cold-raid5",
    "/mnt/cold-raid6",
    "/mnt/dcraid5",
    "/mnt/dc-raid5",
    "/mnt/sneakerraid",
    "/mnt/flychess",
    "/mnt/model-warm",
)
PROTECTED_UNTOUCHED_TARGETS: frozenset[str] = frozenset({"m5u0", "m5u1", "fleet5"})
LEGACY_SEALED_RAIS_CUDA_ROW_CEILING: int = 12


def assert_protected_targets_untouched(targets: Sequence[str]) -> None:
    for raw_target in targets:
        token = raw_target.strip().lower()
        if token in PROTECTED_UNTOUCHED_TARGETS or token.startswith("fleet5-"):
            raise ValueError(f"protected target must remain untouched: {raw_target}")


def find_cuda_library_matches(text: str) -> list[str]:
    found = {match.group(0) for match in FORBIDDEN_CUDA_SONAME_RE.finditer(text or "")}
    return sorted(found)


def _decode_strtab_entry(strtab: bytes, offset: int) -> str:
    if offset >= len(strtab):
        return ""
    end_pos = strtab.find(b"\x00", offset)
    limit = end_pos if end_pos != -1 else len(strtab)
    return strtab[offset:limit].decode("utf-8", errors="replace")


def _parse_dynamic_needed_entries(dyn_bytes: bytes, strtab: bytes, step: int) -> list[str]:
    needed: list[str] = []
    stride = step if step >= 16 else 16
    for pos in range(0, len(dyn_bytes) - 15, stride):
        tag, val = struct.unpack_from("<qQ", dyn_bytes, pos)
        if tag == 0:
            break
        if tag == 1:
            entry = _decode_strtab_entry(strtab, val)
            if entry:
                needed.append(entry)
    return needed


def _read_elf64_sections(blob: bytes) -> list[tuple[int, ...]]:
    if len(blob) < 64 or blob[:6] != b"\x7fELF\x02\x01":
        return []
    sh_offset = struct.unpack_from("<Q", blob, 40)[0]
    ent_size, count = struct.unpack_from("<HH", blob, 58)
    valid_table = sh_offset > 0 and ent_size >= 64
    if not valid_table or sh_offset + ent_size * count > len(blob):
        return []
    return [
        struct.unpack_from("<IIQQQQIIQQ", blob, sh_offset + idx * ent_size)
        for idx in range(count)
    ]


def _extract_elf_dt_needed_bytes(blob: bytes) -> list[str]:
    sections = _read_elf64_sections(blob)
    needed: list[str] = []
    for section in sections:
        sh_type, sh_off, sh_sz, sh_link, sh_ent = section[0], section[4], section[5], section[6], section[9]
        if sh_type != 6 or sh_link >= len(sections):
            continue
        str_off, str_sz = sections[sh_link][4], sections[sh_link][5]
        if str_off + str_sz <= len(blob) and sh_off + sh_sz <= len(blob):
            needed.extend(_parse_dynamic_needed_entries(blob[sh_off : sh_off + sh_sz], blob[str_off : str_off + str_sz], sh_ent))
    return needed


def _probe_binary_tool_output(command: list[str]) -> str:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def _is_native_binary_header(blob: bytes) -> bool:
    if blob.startswith(b"\x7fELF"):
        return True
    return blob[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf")


def inspect_binary_cuda_links(binary_path: Path) -> list[str]:
    if not binary_path.is_file():
        return []
    try:
        blob = binary_path.read_bytes()
    except OSError:
        return []
    if not _is_native_binary_header(blob):
        return []
    hits = set(find_cuda_library_matches("\n".join(_extract_elf_dt_needed_bytes(blob))))
    for tool_name, flag in (("readelf", "-d"), ("ldd", "")):
        cmd = [tool_name, flag, str(binary_path)] if flag else [tool_name, str(binary_path)]
        hits.update(find_cuda_library_matches(_probe_binary_tool_output(cmd)))
    return sorted(hits)


def path_touches_forbidden_raid(raw_path: str) -> bool:
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return False
    normalized = os.path.normpath(cleaned)
    return any(normalized == prefix or normalized.startswith(prefix + "/") for prefix in FORBIDDEN_RAID_PREFIXES)


def _check_single_symlink(candidate: Path) -> str:
    if not candidate.is_symlink():
        return ""
    try:
        target = os.readlink(candidate)
    except OSError:
        return ""
    resolved = target if os.path.isabs(target) else os.path.normpath(str(candidate.parent / target))
    if path_touches_forbidden_raid(target) or path_touches_forbidden_raid(resolved):
        return f"{candidate} -> {target}"
    return ""


def audit_symlink_tree(root: Path, max_depth: int = 3) -> list[str]:
    if not root.exists():
        return []
    violations: list[str] = []
    base_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)
        if len(current_dir.parts) - base_parts >= max_depth:
            dirnames[:] = []
        for entry_name in list(dirnames) + filenames:
            hit = _check_single_symlink(current_dir / entry_name)
            if hit:
                violations.append(hit)
    return sorted(violations)


def _check_raid_and_omen_strings(doc: Mapping[str, Any], label: str) -> list[str]:
    issues: list[str] = []
    serialized = json.dumps(doc, separators=(',', ':'))
    for prefix in FORBIDDEN_RAID_PREFIXES:
        if prefix in serialized:
            issues.append(f"{label}: forbidden RAID path reference {prefix}")
    for field_name in ("draft_server", "drafter_endpoint", "drafter_url", "tap_host", "draft_tap"):
        field_val = str(doc.get(field_name) or "").strip().lower()
        if "omen5090" in field_val:
            issues.append(f"{label}: forbidden non-100G omen5090 drafter tap in {field_name}={field_val!r}")
    spec_block = doc.get("speculation")
    if isinstance(spec_block, Mapping) and "omen5090" in json.dumps(spec_block, separators=(',', ':')).lower():
        issues.append(f"{label}: forbidden non-100G omen5090 drafter tap in speculation block")
    return issues


def _has_configured_drafter(doc: Mapping[str, Any]) -> bool:
    if doc.get("draft_server") or doc.get("drafter_endpoint"):
        return True
    spec_block = doc.get("speculation")
    if isinstance(spec_block, Mapping):
        return bool(spec_block.get("draft_server") or spec_block.get("drafter"))
    return False


def _check_speculation_enabled(doc: Mapping[str, Any], label: str) -> list[str]:
    issues: list[str] = []
    if doc.get("spec") is False or doc.get("speculation_enabled") is False:
        issues.append(f"{label}: crippled deployment running spec=False")
    if "speculator_mask" in doc and int(doc.get("speculator_mask") or 0) == 0:
        issues.append(f"{label}: crippled deployment with speculator_mask=0")
    spec_block = doc.get("speculation")
    if isinstance(spec_block, Mapping) and spec_block.get("enabled") is False:
        issues.append(f"{label}: crippled deployment with speculation.enabled=False")
    if bool(doc.get("require_draft_server", True)) and not _has_configured_drafter(doc):
        issues.append(f"{label}: crippled deployment missing draft_server")
    return issues


def _check_row_limits_and_adapter(doc: Mapping[str, Any], label: str) -> list[str]:
    issues: list[str] = []
    scopes = [s for s in (doc, doc.get("runtime_limits"), doc.get("adapter")) if isinstance(s, Mapping)]
    for scope in scopes:
        for row_key in ("max_input_row_count", "max_input_rows", "max_shared_input_row_count", "max_prefill_rows"):
            if row_key in scope and int(scope.get(row_key) or 0) <= 1:
                issues.append(f"{label}: crippled 1-row bring-up adapter ({row_key}={scope.get(row_key)})")
    adapter_name = str(doc.get("adapter") or doc.get("adapter_mode") or "").lower()
    if any(token in adapter_name for token in ("1-row", "bringup", "bring_up")):
        issues.append(f"{label}: crippled bring-up adapter ({adapter_name!r})")
    return issues


def audit_deployment_descriptor(doc: Mapping[str, Any], label: str = "deployment") -> list[str]:
    issues: list[str] = []
    cuda_libs = find_cuda_library_matches(json.dumps(doc, separators=(',', ':')))
    if cuda_libs:
        issues.append(f"{label}: forbidden CUDA library reference {cuda_libs}")
    for field_name in ("runtime", "backend", "engine", "gpu_runtime", "execution_provider"):
        field_val = str(doc.get(field_name) or "")
        if FORBIDDEN_CUDA_RUNTIME_RE.search(field_val):
            issues.append(f"{label}: forbidden CUDA runtime in {field_name}={field_val!r}")
    issues.extend(_check_raid_and_omen_strings(doc, label))
    issues.extend(_check_speculation_enabled(doc, label))
    issues.extend(_check_row_limits_and_adapter(doc, label))
    return issues


def _collect_receipt_rows(rais_doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    primary = rais_doc.get("models")
    if isinstance(primary, list):
        return [entry for entry in primary if isinstance(entry, Mapping)]
    if isinstance(primary, Mapping):
        return [entry for entry in primary.values() if isinstance(entry, Mapping)]
    rows: list[Mapping[str, Any]] = []
    for value in rais_doc.values():
        if isinstance(value, list):
            rows.extend(entry for entry in value if isinstance(entry, Mapping))
    return rows


def extract_rais_cuda_rows(rais_doc: Mapping[str, Any]) -> list[dict[str, str]]:
    flagged: list[dict[str, str]] = []
    for idx, entry in enumerate(_collect_receipt_rows(rais_doc)):
        blob = json.dumps(entry, separators=(',', ':'))
        match = FORBIDDEN_CUDA_RUNTIME_RE.search(blob) or FORBIDDEN_CUDA_SONAME_RE.search(blob)
        if match:
            model_id = str(entry.get("id") or entry.get("model") or entry.get("name") or f"row_{idx}")
            flagged.append({"model": model_id, "match": match.group(0)})
    return flagged


def audit_referee_v2_receipt(receipt_doc: Mapping[str, Any], label: str = "receipt") -> list[str]:
    issues = [
        f"{label}: model {row['model']} cites forbidden CUDA runtime ({row['match']})"
        for row in extract_rais_cuda_rows(receipt_doc)
    ]
    serialized = json.dumps(receipt_doc, separators=(',', ':'))
    if not issues:
        runtime_match = FORBIDDEN_CUDA_RUNTIME_RE.search(serialized)
        if runtime_match:
            issues.append(f"{label}: cites forbidden CUDA runtime ({runtime_match.group(0)})")
    cuda_libs = find_cuda_library_matches(serialized)
    if cuda_libs:
        issues.append(f"{label}: links forbidden CUDA libraries {cuda_libs}")
    issues.extend(_check_raid_and_omen_strings(receipt_doc, label))
    if any(key in receipt_doc for key in ("spec", "draft_server", "runtime_limits", "max_input_row_count", "adapter")):
        issues.extend(_check_speculation_enabled(receipt_doc, label))
        issues.extend(_check_row_limits_and_adapter(receipt_doc, label))
    return issues


def _run_cli_checks(args: argparse.Namespace) -> list[str]:
    violations: list[str] = []
    if args.deployment:
        dep_doc = json.loads(args.deployment.read_text(encoding="utf-8"))
        violations.extend(audit_deployment_descriptor(dep_doc, str(args.deployment)))
    if args.receipt:
        rec_doc = json.loads(args.receipt.read_text(encoding="utf-8"))
        violations.extend(audit_referee_v2_receipt(rec_doc, str(args.receipt)))
    for binary_path in args.binary:
        hits = inspect_binary_cuda_links(binary_path)
        if hits:
            violations.append(f"{binary_path}: forbidden CUDA DT_NEEDED/ldd {hits}")
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-CUDA & Anti-Crippled-Deployment Gate")
    parser.add_argument("--deployment", type=Path, help="Validate a deployment.json file")
    parser.add_argument("--receipt", type=Path, help="Validate a referee_v2 / RAIS receipt JSON")
    parser.add_argument("--binary", type=Path, action="append", default=[], help="Audit binary for CUDA links")
    violations = _run_cli_checks(parser.parse_args(argv))
    if violations:
        for item in violations:
            print(f"FAIL {item}", file=sys.stderr)
        return 1
    print("PASS zero-cuda & anti-crippled-deployment audit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
