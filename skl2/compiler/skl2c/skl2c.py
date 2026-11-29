import argparse
import glob
import hashlib
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKLC_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "sklc")
if SCRIPT_DIR not in sys.path: sys.path.insert(0, SCRIPT_DIR)
if SKLC_DIR not in sys.path: sys.path.append(SKLC_DIR)

from cubin_elf import build_manifest
from skl2_frontend import Skl2CompileError, load_unit
from skl2_lint import audit_repo
from skl2_lower import build_lockfile, compile_unit, emit_c_header, emit_embedded_c_header, emit_policy_header, match_bundle_patterns, resolve_models, resolve_version, select_primitive_kernels, verify_lockfile


def _write_if_changed(path, data):
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() == raw: return
    with open(path, "wb") as f: f.write(raw)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    is_lock = bool(raw and raw[0] == "lock")
    if is_lock: raw = raw[1:]
    ap = argparse.ArgumentParser(prog="skl2c")
    ap.add_argument("inputs", nargs="*")
    for flg, kw in (
        (("-o", "--output"), {"default": None}), (("--manifest",), {"default": None}),
        (("--arch",), {"default": "sm121", "choices": ["sm121", "sm121a", "sm_121", "sm_121a", "sm120", "sm120a", "sm_120", "sm_120a"]}),
        (("--only",), {"action": "append", "default": []}), (("--rename",), {"action": "append", "default": []}),
        (("--model",), {"action": "append", "default": []}), (("--primitive",), {"action": "append", "default": []}),
        (("--emit-model-manifest",), {"default": None}), (("--emit-deps",), {"default": None}),
        (("--emit-c-header",), {"default": None}), (("--emit-embedded-h", "--emit-header"), {"dest": "emit_embedded_h", "default": None}),
        (("--emit-policy-h",), {"default": None}), (("--fallback-include",), {"default": None}), (("--prefix",), {"default": "Skl2Embedded"}),
        (("--audit-repo",), {"default": None}), (("--verify-lock",), {"default": None}),
        (("--check",), {"action": "store_true"}), (("--stats",), {"action": "store_true"}),
    ):
        ap.add_argument(*flg, **kw)
    args = ap.parse_args(raw)
    args.arch = args.arch.replace("sm_", "sm")
    if args.audit_repo:
        print(json.dumps(audit_repo(args.audit_repo), indent=2, sort_keys=True))
        return 0
    skl2_root = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    if not args.inputs:
        if args.model:
            args.inputs = [os.path.join(skl2_root, "models", "families.skl2")]
            if args.output or args.check or args.emit_c_header or args.emit_embedded_h:
                args.inputs.extend(sorted(glob.glob(os.path.join(skl2_root, "kernels", "*.skl2"))))
        elif args.primitive:
            args.inputs = sorted(glob.glob(os.path.join(skl2_root, "stdlib", "*.skl2")))
            if args.output or args.check or args.emit_c_header or args.emit_embedded_h:
                args.inputs.extend(sorted(glob.glob(os.path.join(skl2_root, "kernels", "*.skl2"))))
        else:
            ap.error("the following arguments are required: inputs")

    renames = {}
    for spec in args.rename:
        if "=" not in spec or not all(spec.split("=", 1)):
            raise SystemExit(f"invalid --rename spec (expected SRC=DST): {spec!r}")
        src, dst = spec.split("=", 1)
        renames[src] = dst

    search_roots = [skl2_root]
    model_plan = None
    try:
        unit = load_unit(args.inputs, search_roots=search_roots)
        if args.verify_lock:
            with open(args.verify_lock, "r", encoding="utf-8") as f: verify_lockfile(unit, json.load(f))
        if is_lock or args.model or args.emit_model_manifest:
            doc = build_lockfile(unit, args.model if args.model and "all" not in args.model else None) if is_lock else resolve_models(unit, args.model if args.model and "all" not in args.model else None)
            if not is_lock: model_plan = doc
            out_txt, dst_p = json.dumps(doc, indent=2, sort_keys=True) + "\n", (args.output if is_lock else args.emit_model_manifest)
            if dst_p:
                with open(dst_p, "w", encoding="utf-8") as f: f.write(out_txt)
            elif not args.emit_c_header and not args.emit_embedded_h and not args.emit_policy_h and not args.output: print(out_txt, end="")
            if is_lock or (not args.output and not args.check and not args.emit_c_header and not args.emit_embedded_h and not args.emit_policy_h): return 0
        if args.emit_policy_h:
            p_name, p_ver = (args.primitive[0].split("@", 1) if "@" in args.primitive[0] else (args.primitive[0], "latest")) if len(args.primitive) == 1 else (None, "latest")
            _write_if_changed(args.emit_policy_h, emit_policy_header(unit, prim_name=p_name, version=p_ver, model_plan=model_plan, fallback_include=args.fallback_include))
            if args.emit_deps and not args.output and not args.emit_c_header and not args.emit_embedded_h:
                _write_if_changed(args.emit_deps, f"{args.emit_policy_h}: {' '.join(unit['files'])}\n")
            if not args.output and not args.check and not args.emit_c_header and not args.emit_embedded_h: return 0
        only_set = set(args.only) if args.only else None
        avail = {k["name"] for k in unit["kernels"]} | {i["name"] for i in unit["instantiations"]}
        if not only_set and args.primitive:
            pinned = {pn: pv.split(":", 1)[0] for pn, pv in next(iter(model_plan["models"].values())).get("resolved_primitives", {}).items()} if (model_plan and len(model_plan.get("models", {})) == 1) else {}
            prim_specs = [s if "@" in s else f"{s}@{pinned.get(s, 'latest')}" for s in args.primitive]
            if args.emit_embedded_h and args.fallback_include and all(resolve_version(unit["primitives"], *s.split("@", 1), kind="primitive")[0] == resolve_version(unit["primitives"], s.split("@", 1)[0], "latest", kind="primitive")[0] for s in prim_specs):
                _write_if_changed(args.emit_embedded_h, f'#include "{args.fallback_include}"\n')
                if args.emit_deps: _write_if_changed(args.emit_deps, f"{args.emit_embedded_h}: {' '.join(unit['files'])}\n")
                return 0
            picked = select_primitive_kernels(unit, prim_specs, avail)
            if picked: only_set = picked
        elif not only_set and model_plan and not args.emit_c_header:
            picked = set()
            if args.emit_embedded_h:
                for m in model_plan["models"].values():
                    pats = m.get("spec", {}).get("bundle_select")
                    if isinstance(pats, list): picked |= match_bundle_patterns(avail, pats)
            if not picked:
                picked = {k for m in model_plan["models"].values() for k in m.get("compiled_kernels", []) if k in avail}
            if picked: only_set = picked
        images, cubin = compile_unit(unit, arch=args.arch, only_set=only_set, renames=renames, allow_unused_lib=bool(only_set))
    except Skl2CompileError as err:
        print(str(err), file=sys.stderr)
        return 1

    if args.output: _write_if_changed(args.output, cubin)
    if args.emit_c_header: _write_if_changed(args.emit_c_header, emit_c_header(images, model_plan=model_plan, arch=args.arch, unit=unit))
    if args.manifest or args.emit_embedded_h:
        combined = [open(fp, "rb").read() for fp in unit["files"]]
        src_label = args.inputs[0] if len(args.inputs) == 1 else ",".join(args.inputs)
        manifest_txt = build_manifest(images, cubin, src_label, b"\n".join(combined), arch=args.arch)
        if args.manifest: _write_if_changed(args.manifest, manifest_txt)
        if args.emit_embedded_h: _write_if_changed(args.emit_embedded_h, emit_embedded_c_header(images, cubin, manifest_txt, prefix=args.prefix))
    if args.emit_deps:
        target = args.emit_embedded_h or args.output or args.emit_c_header or args.emit_policy_h or "skl2.out"
        _write_if_changed(args.emit_deps, f"{target}: {' '.join(unit['files'])}\n")
    if args.stats or args.check:
        print(f"skl2c: {len(images)} kernels compiled for {args.arch} ({len(cubin)}B, sha256={hashlib.sha256(cubin).hexdigest()[:12]})")
        for k in images:
            print(f"  {k.name}: insns={len(k.insns)} regs={k.registers} block={k.max_threads} smem={k.smem_bytes} barriers={k.barriers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
