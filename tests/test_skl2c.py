#!/usr/bin/env python3
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKL2C = ROOT / "build" / "skl2c"
SKL2_DIR = ROOT / "skl2"


def ensure_skl2c():
    if not SKL2C.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    return str(SKL2C)


def run_skl2c(args, cwd=ROOT):
    return subprocess.run([ensure_skl2c(), *args], cwd=cwd, capture_output=True, text=True, check=False)


def expect_error(src, expected_code):
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "neg_test.skl2"
        p.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", "--check", str(p)])
        assert res.returncode != 0, f"expected {expected_code}, but compilation succeeded"
        m = re.search(r":(\d+): error\[([^\]]+)\]:\s*(.*)", res.stderr)
        assert m, f"expected structured error[{expected_code}], got:\n{res.stderr}"
        line, code, msg = int(m.group(1)), m.group(2), m.group(3)
        assert code == expected_code, f"expected {expected_code}, got {code}: {res.stderr}"
        return line, code, msg, res.stderr


def compile_src(src, arch="sm121", filename="ok_test.skl2"):
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / filename
        cubin = pathlib.Path(tmp) / "out.cubin"
        p.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", arch, str(p), "-o", str(cubin)])
        assert res.returncode == 0, f"skl2c failed for {filename}:\n{res.stderr}"
        blob = cubin.read_bytes()
        return list(cubin_code(blob)), blob


def dump_ir_src(src, filename="ir_test.skl2"):
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / filename
        p.write_text(src, encoding="utf-8")
        res = run_skl2c(["--dump-ir", "-", str(p)])
        assert res.returncode == 0, f"skl2c --dump-ir failed:\n{res.stderr}"
        return json.loads(res.stdout)


def test_anti_slop_hard_errors():
    dup_block = "\n".join(f"    reg u32 v{i} = tid + {i + 1};" for i in range(10))
    dup_sum = " + ".join(f"v{i}" for i in range(10))
    _, _, _, err_dup = expect_error(
        f"""
kernel[128, 32] k_a(global u32* dst) {{
    reg u32 tid = tid_x();
{dup_block}
    stg32(ptr_add(dst, tid, 4), {dup_sum});
}}
kernel[128, 32] k_b(global u32* dst) {{
    reg u32 tid = tid_x();
{dup_block.replace("v", "w")}
    stg32(ptr_add(dst, tid, 4), {dup_sum.replace("v", "w")});
}}
""",
        "E_DUP_SUBTREE",
    )
    assert "neg_test.skl2:" in err_dup, err_dup

    cb_a = "\n".join(f"    reg u32 a{i} = (tid + {i + 1}) ^ {(i + 3) * 7};" for i in range(8))
    cb_b = "\n".join(f"    reg u32 b{i} = (tid + {i + 101}) ^ {(i + 19) * 11};" for i in range(8))
    cb_sa = " + ".join(f"a{i}" for i in range(8))
    cb_sb = " + ".join(f"b{i}" for i in range(8))
    expect_error(
        f"""
kernel[128, 32] k_cb_a(global u32* dst) {{
    reg u32 tid = tid_x();
{cb_a}
    stg32(ptr_add(dst, tid, 4), {cb_sa});
}}
kernel[128, 32] k_cb_b(global u32* dst) {{
    reg u32 tid = tid_x();
{cb_b}
    stg32(ptr_add(dst, tid, 4), {cb_sb});
}}
""",
        "E_DUP_SUBTREE",
    )

    ifs = "\n".join(f"    if (tid == {i}) {{ acc = acc + {i + 1}; }}" for i in range(17))
    expect_error(
        f"""
kernel[128, 32] too_complex(global u32* dst) {{
    reg u32 tid = tid_x();
    reg u32 acc = 0;
{ifs}
    stg32(ptr_add(dst, tid, 4), acc);
}}
""",
        "E_COMPLEXITY",
    )

    expect_error(
        """
kernel[128, 32] too_nested(global u32* dst, u32 n) {
    reg u32 tid = tid_x();
    if (tid < n) {
        if (tid > 0) {
            if (tid < 64) {
                if (tid > 1) {
                    if (tid != 5) {
                        stg32(ptr_add(dst, tid, 4), tid);
                    }
                }
            }
        }
    }
}
""",
        "E_COMPLEXITY",
    )

    long_body = "\n".join(f"    acc = acc + {i + 1};" for i in range(82))
    expect_error(
        f"""
kernel[128, 32] too_long(global u32* dst) {{
    reg u32 tid = tid_x();
    reg u32 acc = tid;
{long_body}
    stg32(ptr_add(dst, tid, 4), acc);
}}
""",
        "E_KERNEL_TOO_LONG",
    )

    expect_error(
        """
kernel[128, 16] reg_spill(global u32* dst, global u32* src) {
    reg u32 tid = tid_x();
    reg u32x8 a = ldg256_stream(ptr_add(src, tid, 32));
    reg u32x8 b = ldg256_stream(ptr_add(src, tid + 1, 32));
    reg u32x8 c = ldg256_stream(ptr_add(src, tid + 2, 32));
    stg32(ptr_add(dst, tid, 4), a[0] + b[0] + c[0]);
}
""",
        "E_REG_SPILL",
    )

    expect_error(
        """
macro never_used(x) {
    x = x + 1;
}
kernel[128, 32] k_ok(global u32* dst) {
    reg u32 tid = tid_x();
    stg32(ptr_add(dst, tid, 4), tid);
}
""",
        "E_DEAD_CODE",
    )

    expect_error(
        """
kernel[128, 32] dead_local(global u32* dst) {
    reg u32 tid = tid_x();
    reg u32 unused_var = tid + 1;
    stg32(ptr_add(dst, tid, 4), tid);
}
""",
        "E_DEAD_CODE",
    )

    expect_error(
        """
template kernel[128, 32] uninst<N>(global u32* dst) {
    reg u32 tid = tid_x();
    stg32(ptr_add(dst, tid, 4), tid + N);
}
kernel[128, 32] k_live(global u32* dst) {
    reg u32 tid = tid_x();
    stg32(ptr_add(dst, tid, 4), tid);
}
""",
        "E_DEAD_CODE",
    )

    expect_error(
        """
@pdl
kernel[128, 32] pdl_store_early(global u32* dst) {
    reg u32 tid = tid_x();
    stg32(ptr_add(dst, tid, 4), tid);
    acqbulk();
    preexit();
}
""",
        "E_PDL_HAZARD",
    )

    expect_error(
        """
@pdl
kernel[128, 32] pdl_no_preexit(global u32* dst, u32 n) {
    acqbulk();
    reg u32 tid = tid_x();
    if (tid >= n) { return; }
    stg32(ptr_add(dst, tid, 4), tid);
    preexit();
}
""",
        "E_PDL_HAZARD",
    )


def test_stdlib_policy_versioning_and_lockfile():
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        for ver, expected_var in (
            ("latest", "SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128"),
            ("v4", "SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128"),
            ("v3", "SKL2_VAR_ALLREDUCE_HYBRID_FUSED_1CTA_128"),
            ("v2", "SKL2_VAR_ALLREDUCE_HYBRID_SINGLE_ACQUIRE_128"),
            ("v1", "SKL2_VAR_ALLREDUCE_HYBRID_INLINE_128"),
        ):
            ph = td / f"pol_{ver}.h"
            res = run_skl2c(["--primitive", f"std.allreduce@{ver}", "--emit-policy-h", str(ph), str(SKL2_DIR / "stdlib" / "allreduce.skl2")])
            assert res.returncode == 0, res.stderr
            ptxt = ph.read_text(encoding="utf-8")
            assert expected_var in ptxt, (ver, expected_var, ptxt)

        pin_src = """
import "models/reference.skl2";
model dev_hybrid extends ReferenceHybridTransformer@latest {
    hidden = 5120;
    tp_degree = 16;
}
model pinned_v3_hybrid extends ReferenceHybridTransformer@v1 {
    hidden = 5120;
    tp_degree = 16;
    use std.allreduce@v3;
}
model pinned_v2_hybrid extends ReferenceHybridTransformer@v1 {
    hidden = 5120;
    tp_degree = 16;
    use std.allreduce@v2;
}
model pinned_hybrid extends ReferenceHybridTransformer@v1 {
    hidden = 5120;
    tp_degree = 16;
    use std.allreduce@v1;
}
"""
        pin_p = td / "version_test.skl2"
        pin_p.write_text(pin_src, encoding="utf-8")
        res_plan = run_skl2c([
            "--model", "dev_hybrid", "--model", "pinned_v3_hybrid",
            "--model", "pinned_v2_hybrid", "--model", "pinned_hybrid",
            str(pin_p),
        ])
        assert res_plan.returncode == 0, res_plan.stderr
        plan_ver = json.loads(res_plan.stdout)
        assert plan_ver["models"]["dev_hybrid"]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128", plan_ver
        assert plan_ver["models"]["pinned_v3_hybrid"]["resolved_primitives"]["std.allreduce"] == "v3:hybrid_fused_1cta_128", plan_ver
        assert plan_ver["models"]["pinned_v2_hybrid"]["resolved_primitives"]["std.allreduce"] == "v2:hybrid_single_acquire_128", plan_ver
        assert plan_ver["models"]["pinned_hybrid"]["resolved_primitives"]["std.allreduce"] == "v1:hybrid_inline_128", plan_ver

        locks = {}
        for m in ("dev_hybrid", "pinned_v3_hybrid", "pinned_v2_hybrid", "pinned_hybrid"):
            lp = td / f"lock_{m}.json"
            rl = run_skl2c(["lock", "--model", m, str(pin_p), "-o", str(lp)])
            assert rl.returncode == 0, rl.stderr
            locks[m] = json.loads(lp.read_text(encoding="utf-8"))
        assert locks["dev_hybrid"]["models"]["dev_hybrid"]["sha256"] != locks["pinned_hybrid"]["models"]["pinned_hybrid"]["sha256"]
        assert locks["dev_hybrid"]["models"]["dev_hybrid"]["sha256"] != locks["pinned_v2_hybrid"]["models"]["pinned_v2_hybrid"]["sha256"]
        assert locks["dev_hybrid"]["models"]["dev_hybrid"]["sha256"] != locks["pinned_v3_hybrid"]["models"]["pinned_v3_hybrid"]["sha256"]
        assert locks["dev_hybrid"]["resolved_models"]["dev_hybrid"]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128"
        assert locks["pinned_v3_hybrid"]["resolved_models"]["pinned_v3_hybrid"]["resolved_primitives"]["std.allreduce"] == "v3:hybrid_fused_1cta_128"
        assert locks["pinned_v2_hybrid"]["resolved_models"]["pinned_v2_hybrid"]["resolved_primitives"]["std.allreduce"] == "v2:hybrid_single_acquire_128"
        assert locks["pinned_hybrid"]["resolved_models"]["pinned_hybrid"]["resolved_primitives"]["std.allreduce"] == "v1:hybrid_inline_128"

        fam_lock = td / "fam.lock.json"
        rl_all = run_skl2c(["lock", str(SKL2_DIR / "models" / "families.skl2"), "-o", str(fam_lock)])
        assert rl_all.returncode == 0, rl_all.stderr
        lock_doc = json.loads(fam_lock.read_text(encoding="utf-8"))
        assert lock_doc["schema"] == "skl2.lock.v1"
        assert lock_doc["primitives"]["std.allreduce"]["version"] == "v4"
        assert "std.linear" in lock_doc["primitives"]
        rv = run_skl2c(["--verify-lock", str(fam_lock), "--model", "all", str(SKL2_DIR / "models" / "families.skl2")])
        assert rv.returncode == 0, rv.stderr

        bad_lock = json.loads(json.dumps(lock_doc))
        bad_lock["primitives"]["std.allreduce"]["sha256"] = "0" * 64
        bad_lock_p = td / "bad.lock.json"
        bad_lock_p.write_text(json.dumps(bad_lock), encoding="utf-8")
        rv_bad = run_skl2c(["--verify-lock", str(bad_lock_p), "--model", "all", str(SKL2_DIR / "models" / "families.skl2")])
        assert rv_bad.returncode != 0 and "error[E_LOCK_MISMATCH]:" in rv_bad.stderr, rv_bad.stderr


def test_differential_models_and_dedup():
    res = run_skl2c(["--model", "all", str(SKL2_DIR / "models" / "families.skl2")])
    assert res.returncode == 0, res.stderr
    plan = json.loads(res.stdout)
    expected_models = {
        "qwen38_27b", "qwen38_flash", "qwen38_max",
        "deepseek_v41_flash", "kimi_k31_pro",
        "glm53", "glm53_flash",
        "gemma4_31b", "gemma4_26b_a4b", "ling_30_flash",
        "mimo26", "motif", "hy4", "inkling2_mini", "inkling2_small", "ergo", "muse_spark", "minimax_m31_flash", "step5_preview", "nemotron_h", "drafters", "nemotron_sigma", "raon1", "mistral4", "ernie55", "gigachat4", "beam", "keye_vl",
    }
    assert set(plan["models"].keys()) == expected_models, plan["models"].keys()
    assert plan["models"]["deepseek_v41_flash"]["inheritance"] == [
        "deepseek_v41_flash@v1",
        "ReferenceMlaTransformer@v1",
        "ReferenceMoeTransformer@v1",
        "ReferenceTransformer@v1",
    ]
    for m in expected_models:
        assert plan["models"][m]["resolved_fields"] >= 10, (m, plan["models"][m])
        assert plan["models"][m]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128", (m, plan["models"][m])
    assert plan["dedup_ratio"] >= 0.65, f"expected >=65% cross-model dedup across 15 models, got {plan['dedup_ratio']}"
    assert "allreduce.hybrid_epilogue_fused_1cta_128_fused_rmsnorm" in plan["shared_kernels"]

    families_lines = len((SKL2_DIR / "models" / "families.skl2").read_text(encoding="utf-8").splitlines())
    assert families_lines <= 250, f"expected all 15 differential models in <=250 lines, got {families_lines}"


def misaligned_wide_operands(insns):
    """Register fields of 64-bit and wider instructions that are off the boundary the device requires."""
    bad = []
    for index, (lo, hi) in enumerate(insns):
        op12, op16, rd, ra, rb = lo & 0xFFF, lo & 0xFFFF, (lo >> 16) & 0xFF, (lo >> 24) & 0xFF, (lo >> 32) & 0xFF
        fields = []
        if op12 == 0x981:
            fields = [("LDG dst", rd, {0x1B00: 2, 0x1D00: 4}.get(hi & 0x1F00, 1))]
        elif op12 == 0x986:
            fields = [("STG value", rb, {0x1B00: 2, 0x1D00: 4}.get(hi & 0x1F00, 1))]
        elif op16 == 0x7984:
            fields = [("LDS dst", rd, {0x0A00: 2, 0x0C00: 4}.get(hi & 0x0E00, 1))]
        elif op12 in (0x988, 0x388):
            fields = [("STS value", rb, {0x0A00: 2, 0x0C00: 4}.get(hi & 0x0E00, 1))]
        elif op12 == 0x97E:
            fields = [("LDG256 low", rd, 4), ("LDG256 high", hi & 0xFF, 4)]
        elif op12 == 0x97F:
            fields = [("STG256 high", rd, 4), ("STG256 low", rb, 4)]
        elif op16 == 0x783B:
            fields = [("LDSM dst", rd, 2)]
        elif op16 == 0x7235:
            fields = [("IADD64 dst", rd, 2), ("IADD64 a", ra, 2), ("IADD64 b", rb, 2)]
        elif op16 in (0x7825, 0x7225):
            fields = [("IMAD.WIDE dst", rd, 2), ("IMAD.WIDE addend", hi & 0xFF, 2)]
        elif op12 == 0x9A8 and (hi & 0x0F00) == 0x0500:
            fields = [("ATOMG64 dst", rd, 2), ("ATOMG64 value", rb, 2)]
        elif op12 == 0x3A9:
            fields = [("CAS64 dst", rd, 2), ("CAS64 compare", rb, 2), ("CAS64 value", hi & 0xFF, 2)]
        bad.extend((index, what, reg) for what, reg, need in fields if reg != 0xFF and reg % need)
    return bad


def cubin_code(blob):
    """Each executable section of a cubin as (name, [(lo, hi), ...])."""
    shoff, shentsize, shnum, shstrndx = struct.unpack_from("<Q", blob, 0x28)[0], *struct.unpack_from("<HHH", blob, 0x3A)
    def header(index):
        name, _, flags, _, offset, size = struct.unpack_from("<IIQQQQ", blob, shoff + index * shentsize)
        return name, flags, offset, size
    strings = header(shstrndx)[2]
    for index in range(shnum):
        name, flags, offset, size = header(index)
        if flags & 4:
            yield blob[strings + name:blob.index(b"\0", strings + name)].decode(), [struct.unpack_from("<QQ", blob, offset + at) for at in range(0, size, 16)]


def test_wide_operands_are_aligned():
    k = "kernel[32, 24] t"
    for src in (
        k + "(global u32* o, u64 n) { reg u32 pad = 1; reg u64 off = n + 16; stg32(o, u64_lo(ptr_add(0, off, 1)) + pad); }",
        k + "(global u32* o, u64 n, u32 b) { reg u32 pad = 1; reg u32 base = b + 3; reg u64 off = n + 16; stg32(o, u64_lo(ptr_add(base, off, 1)) + pad); }",
        k + "(global u32* o, u64 n, u32 b) { reg u32 pad = 1; reg u32 base = b + 3; reg u32 idx = b + 5; stg32(o, u64_lo(ptr_add(base, idx, 4)) + pad + u64_lo(n)); }",
    ):
        sections, _ = compile_src(src, filename="wide_test.skl2")
        insns = sections[0][1]
        assert misaligned_wide_operands(insns) == [], (src, misaligned_wide_operands(insns))
        adds = [(lo >> 24) & 0xFF for lo, _ in insns if lo & 0xFFFF == 0x7235]
        wides = [hi & 0xFF for lo, hi in insns if lo & 0xFFFF in (0x7825, 0x7225)]
        assert adds or wides, src
    assert misaligned_wide_operands([(0x7235 | (4 << 16) | (87 << 24) | (84 << 32), 0)]) == [(0, "IADD64 a", 87)]
    assert misaligned_wide_operands([(0x981 | (6 << 16), 0x1D00), (0x986 | (5 << 32), 0x1B00), (0x981 | (5 << 16), 0x1900)]) == [(0, "LDG dst", 6), (1, "STG value", 5)]


def test_full_cubin_emission_and_cli():
    assert not list((ROOT / "inference" / "kernels" / "skl").glob("*.skl")), "legacy .skl v1 files must be retired"
    inputs = [
        str(SKL2_DIR / "stdlib" / "allreduce.skl2"),
        *(str(p) for p in sorted((SKL2_DIR / "kernels").glob("*.skl2"))),
    ]
    for arch, expected_sm in (("sm_121a", 121), ("sm_120a", 120)):
        with tempfile.TemporaryDirectory() as tmp:
            cubin_path = pathlib.Path(tmp) / f"skl2_{arch}.cubin"
            manifest_path = pathlib.Path(tmp) / f"skl2_{arch}.manifest"
            bundle_path = pathlib.Path(tmp) / f"skl2_{arch}.skl2bin"
            lock_path = pathlib.Path(tmp) / "skl2.lock"
            res = run_skl2c(["--arch", arch, *inputs, "-o", str(cubin_path), "--manifest", str(manifest_path), "--emit-bundle", str(bundle_path), "--stats"])
            assert res.returncode == 0, f"skl2c failed for {arch}: {res.stderr}"
            blob = cubin_path.read_bytes()
            assert blob[:4] == b"\x7fELF"
            sections = list(cubin_code(blob))
            misaligned = {name: found[:3] for name, code in sections if (found := misaligned_wide_operands(code))}
            assert len(sections) >= 1281 and not misaligned, f"{arch}: {len(sections)} code sections, misaligned wide operands in {misaligned}"
            assert struct.unpack_from("<H", blob, 18)[0] == 190
            assert ((struct.unpack_from("<I", blob, 48)[0] >> 8) & 0xFF) == expected_sm
            mtxt = manifest_path.read_text(encoding="utf-8")
            assert f"cubin {hashlib.sha256(blob).hexdigest()} {len(blob)}" in mtxt

            bnd = bundle_path.read_bytes()
            assert bnd[:8] == b"SKL2BIN\x00", f"bad bundle magic for {arch}: {bnd[:8]!r}"
            ver, hdr_sz = struct.unpack_from("<II", bnd, 8)
            bnd_arch = bnd[16:32].split(b"\x00", 1)[0].decode("utf-8")
            bnd_sha = bnd[112:144]
            kcnt, kt_len, m_len, c_len = struct.unpack_from("<IIQQ", bnd, 144)
            assert ver == 2 and hdr_sz == 168 and bnd_arch == arch and kcnt == len(sections)
            assert bnd_sha == hashlib.sha256(bnd[:112] + b"\x00" * 32 + bnd[144:]).digest(), f"bundle SHA-256 mismatch for {arch}"
            assert bnd[hdr_sz:hdr_sz + kt_len].count(b"\x00") == kcnt
            assert bnd[hdr_sz + kt_len:hdr_sz + kt_len + m_len] == mtxt.encode("utf-8") + b"\x00"
            assert bnd[hdr_sz + kt_len + m_len:hdr_sz + kt_len + m_len + c_len] == blob
            if arch == "sm_121a":
                e_shoff, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<Q10xHHH", blob, 40)
                sh_str_off, sh_str_sz = struct.unpack_from("<QQ", blob, e_shoff + e_shstrndx * e_shentsize + 24)
                sh_str = blob[sh_str_off:sh_str_off + sh_str_sz]
                nv_8b = {}
                for si in range(e_shnum):
                    sh_name = struct.unpack_from("<I", blob, e_shoff + si * e_shentsize)[0]
                    sh_off, sh_sz = struct.unpack_from("<QQ", blob, e_shoff + si * e_shentsize + 24)
                    sname = sh_str[sh_name:sh_str.find(b"\x00", sh_name)].decode("utf-8")
                    if sname.startswith(".nv.info."):
                        sdata = blob[sh_off:sh_off + sh_sz]
                        p8, cur = set(), 0
                        while cur + 4 <= len(sdata):
                            fmt_b, attr_b, asz = struct.unpack_from("<BBH", sdata, cur)
                            cur += 4
                            if fmt_b == 4 and attr_b == 0x17 and asz == 12 and cur + 12 <= len(sdata):
                                _, _, p_off, p_flags = struct.unpack_from("<IIHH", sdata, cur)
                                if (p_flags >> 2) == 8:
                                    p8.add(0x380 + p_off)
                            if fmt_b == 4:
                                cur += asz
                        nv_8b[sname[len(".nv.info."):]] = p8
                narrowed_8b = []
                for sec_name, insns in sections:
                    kn = sec_name[len(".text."):] if sec_name.startswith(".text.") else sec_name
                    p8 = nv_8b.get(kn, ())
                    if not p8:
                        continue
                    ldc_w = {}
                    for lo, hi in insns:
                        if (lo & 0xFFFF) == 0x7B82 and ((lo >> 24) & 0xFF) == 255 and ((lo >> 54) & 0x1F) == 0:
                            co = ((lo >> 38) & 0xFFFF) - (0x10000 if ((lo >> 38) & 0x8000) else 0)
                            ldc_w.setdefault(co, set()).add((hi >> 8) & 0xFF)
                    for co in sorted(p8):
                        ws = ldc_w.get(co)
                        if ws and 0x0A not in ws and (co + 4) not in ldc_w:
                            narrowed_8b.append((kn, hex(co)))
                assert not narrowed_8b, f"8-byte kernel params narrowed to LDC.U32 (SKL2-I38): {narrowed_8b[:10]}"

            for required in (
                "skinny_bf16_b1", "skinny_fp8_b1", "skinny_mxfp4_b1", "skinny_nvfp4_b1",
                "skinny_bf16_b2", "skinny_bf16_b4", "skinny_bf16_b1_residual", "skinny_bf16_b1_silu",
                "mma_bf16_gemm_bf16", "mma_bf16_gemm_f32",
                "qwen_exact_bf16_multi_w1x4_r4_n4", "qwen_exact_bf16_gate_up_swiglu_w1x4_r4_n4",
                "qwen_bf16_dense_mma_16x64", "qwen_bf16_dense_mma_128x64",
                "qwen_bf16_fused_swiglu_mma_16x64", "qwen_bf16_fused_swiglu_mma_128x64",
                "qwen_bf16_smalln_mma_16", "qwen_bf16_smalln_mma_wide_32",
                "qwen_hybrid_attn_prep_tp1", "qwen_attn_prep_local_tp1", "qwen_prior_kv_direct_4_256",
                "qwen_local_prefill_attn_4_256_direct", "qwen_gqa_split_decode_24_4_256", "qwen_gqa_direct_decode_gate_24_4_256",
                "qwen_gdn_conv_split_serial_4_128_pdl", "qwen_gdn_conv_prefill_2d_4_128_pdl",
                "qwen_gdn_conv_window_commit_4_pdl", "qwen_gdn_gate_only_128_pdl", "qwen_gdn_split_expand_gate_256_128_pdl",
                "qwen_gdn_exact_edge_pre_128_128_pdl", "qwen_gdn_exact_edge_post_128_128_pdl", "qwen_gdn_scalar_chunk_128_128_128_pdl",
                "rmsnorm_bf16_vec16", "fused_residual_rmsnorm_bf16x8", "rmsnorm_rope_bf16", "rmsnorm_rope_fp8_bf16",
                "allreduce_wqe_stg128", "allreduce_combine_rmsnorm_bf16",
                "latent_attn_decode_512_64", "gqa_split_reduce_sigmoid_gate_pdl_exact_bf16",
                "delta_rule_decode1_256_128_128_4_pdl", "gdn_conv_split_tiled_4_128_pdl",
                "causal_conv_serial_256_4_swish_bf16_pdl", "causal_conv_tiled_4_swish_bf16_pdl",
                "router_softmax_256", "router_softmax_bf16_256", "mx_quantize_e4m3_ue8m0",
                "head_certified_reduce_f32", "head_certified_rescore_batched_f32_bf16",
                "head_certified_fp8_score_1024", "head_certified_fp8_score_mma_64x64", "sample_rows_pdl_256",
                "head_candidate_256_1024_pdl_bf16", "head_softmax_pdl_f32",
                "stage_embedding_lookup_pdl_bf16x8", "stage_row_dot_pdl_bf16x8", "stage_softcap_pdl_f32",
                "tp_mesh_wait", "tp_sum_ranks_f32", "tp_hw_fused_direct", "tp_piece_stream_gather",
                "tp_f32_to_bf16_vec16", "device_program_copy_exact", "device_program_fill_exact",
                "ple_key_query_gate_norm_256_w2048", "ple_key_query_gate_norm_256_w4096",
                "index_qk_exact_skip_128", "index_q_mma_skip_32x64", "index_q_mma_skip_64x64",
                "index_q_prep_qonly_128", "index_q_prep_256", "index_block_store_128", "index_tail_128",
                "index_pack_local_keys_256", "index_score_sharded_h4_256", "index_gathered_score_h4_256",
                "index_local_topk_pack_256", "index_local_mask_from_scores_256", "index_gathered_select_mask_256",
                "d41_exchange_pack_256", "d41_exchange_unpack_r16", "d41_shuffle_sum_r16",
                "d41_hc_post_fused_m1_256", "d41_moe_send_vec_256", "d41_finalize_slice_256",
                "d41_moe_finalize_f32_bf16_256", "d41_whole_block_max_256", "d41_compact_active_experts_256",
                "k3_splitk_mma_32x64", "k3_wide_mma_32x64", "k3_kda_proj_mma_32x64",
                "k3_index_head_mma_skip_32x32", "k3_index_q_mma_wide_skip_128x128",
                "k3_kda_proj_prefill_mma_128x128", "k3_moe_down_route_prefill_mma_64x64",
                "k3_shared_w1_situ_prefill_mma_128x128", "k3_routed_up_add_prefill_mma_128x128",
                "k3_topk_route_build_row1_256", "k3_route_build_fast_256",
                "k3_partial_add_attnres_norm_256", "k3_moe_finalize_token224_224",
                "k3_kda_norm_gate_out_r1", "k3_mla_gate_out_r1",
                "d41_compressor_rows_256", "d41_window_fold_256", "d41_window_fold_whole_tiled4_256",
                "d41_window_fold_spread_256", "d41_rms_norm_qdq_256", "d41_qkv_norm_rope_qdq_256",
                "d41_exchange_counts_r16_e384", "d41_exchange_slots_r16_e384", "d41_engram_slots_r16",
                "d41_index_score_direct_256", "d41_shared_partials_r8_256", "d41_cell_fp4_gemv_c8_m1",
                "d41_topk_exact_fast_256", "d41_topk_exact_chunk_reg_256", "d41_topk_exact_gather_reg_256",
                "d41_kv_fp4_qdq_vec_256", "d41_engram_gate_256", "d41_fp8_qdq_256", "d41_sink_attention_256",
                "d41_compress_finish_store_256", "d41_index_query_prep_64", "d41_rope_table_32", "d41_rope_rows_32",
                "d41_window_ring_store_256", "d41_merge_sink_256", "d41_spread_output_256", "d41_spread_output_ring_256",
                "d41_columns_256", "d41_route_local_256", "d41_balance_route_256", "d41_topk_balance_route_256",
                "d41_topk_route_packed_256", "d41_fused_router_balance_r8_256", "d41_fused_router_packed_r8_256",
                "d41_hc_mix_norm_r8_128", "d41_hc_mix_norm_staged_r8_256", "d41_hc_mix_norm_ksplit_r8_256",
                "k3_cell_mma_w1_situ_c2", "k3_cell_mma_w2_slice_c4_stream",
                "k3_cell_skinny_w1_situ_b1", "k3_cell_skinny_w2_finalize_row1", "k3_cell_skinny_w2_b4",
                "k3_runner_fused_pack_256", "k3_runner_mla_down_rows_256", "k3_runner_latent_logits_256",
                "k3_fold_l2_norm_128", "k3_streamed_state_compose_256", "k3_streamed_fold_records_256",
                "k3_exact_split_8x4_256", "k3_split_fused_proj_256",
                "k3_kda_prep_finish_128", "k3_kda_norm_gate_128",
                "k3_rms_norm_slice_256", "k3_unpack_prior_kv_128", "k3_fill_dense_selected_256",
                "k3_rms_norm_kv_shard_store_64", "k3_layer_norm_kv_shard_store_32", "k3_sparse_score_slots_256",
                "k3_mla_gather_prefill_sparse_256", "k3_mla_gather_prefill_6head_256",
                "k3_dispatch_gather_plan_32", "k3_dispatch_pair_256", "k3_l2_load_256",
                "k3_streamed_accum_bf16_256", "k3_streamed_f32_to_bf16_256",
                "k3_latent_rope_broadcast_256", "k3_latent_value_expand_256",
                "k3_attn_block_partial_192_128_256", "k3_expanded_gather_prefill_256",
                "g5n_build_tile_prefix_32", "g5n_moe_exact_w1_act_fp8", "g5n_moe_exact_w2_bf16",
                "g5n_moe_b1_w1_act_fp8", "g5n_moe_b1_w2_finalize_fp8", "g5n_shared_down_finalize_exact_r8",
                "g5n_moe_mma_w1_act_fp8_m64", "g5n_moe_mma_w2_k128_fp8_m128", "g5n_shared_down_finalize_add_mma_m64",
                "g5n_exact_linear_l32_r8", "g5n_exact_split_linear_256",
                "g5n_kda_causal_conv_prefill_128", "g5n_pool_permute_256", "g5n_unpack_prior_kv_64",
                "g5n_dsa_pre_store_256", "g5n_hc_multi_dot24_plain", "g5n_hc_multi_dot24_fuse_post",
                "g5n_mla_gather_prefill_dense_256", "g5n_mla_gather_prefill_sparse_256",
                "g5n_pool_score_mma_256", "g5n_multipart_mma_64x128",
                "g5n_kda_wy_prepare_256", "g5n_kda_wy_state_256",
                "mesh_fast_publish", "mesh_fast_rsag_fused", "mesh_fast_gather_fused",
                "mesh_fast_2d_stage", "mesh_fast_2d_reduce_publish", "mesh_fast_2d_gather",
                "mesh_fast_wide_stream_gather", "mesh_mxfp8_stage_b32_s1", "mesh_mxfp8_gather_expand_b32_s1",
                "motif_hc_finish_norm_256", "motif_hc_post_inplace_256", "motif_kv_norm_rope_store_128",
                "motif_polynorm_active_256", "motif_route_prepare_256", "motif_mla_local_prefill_256",
                "mimo_attn_prep_store_256", "mimo_dense_silu_mul_256", "mimo_moe_weighted_finalize_256",
                "mimo_sigmoid_route_small_e384_256", "mimo_local_prefill_attn_sinks_128",
                "mimo_gqa_decode_g16_tree_512", "mimo_moe_fast_w1w3_silu_128", "mimo_mxfp4_experts_m4_w13_256",
                "hy4_hc_fused_single_pass_p1", "hy4_gather_prefill_sparse_256",
                "hy4_multi_linear_mxfp8_128x128", "hy4_moe_mma_w1w3_mxfp8_m64", "hy4_moe_mma_w2_fp8_m96",
                "hy4_flash_index_pool_group_128", "hy4_flash_index_score_groups_256",
                "hy4_flash_engram_gather_norm_fp8_128", "hy4_flash_engram_gate_add_256", "hy4_flash_sigmoid_topk16_32",
                "beam_attn_prep_store_rope", "beam_attn_prep_store_nope", "beam_attn_gate_bias_128", "beam_post_norm_depth_add_256",
                "draft_topk_bf16_pass1_256", "draft_markov_row_256", "draft_split_gqa128_ring_256",
                "draft_ring_single_pass_160", "draft_k31_ctx_attn_256", "draft_q38_attn_split_128",
                "draft_ds41_expert_down_256", "draft_g53f_conv_fin_rms_256",
                "motif_diff_gate_64", "motif_polynorm_dense_256", "glm52_row_digest_256", "ngram_hash_64",
                "hc_expand_streams_256", "hc_streams_mean_256", "hc_group_rmsnorm_256_w4096",
                "d41_cell_pack_mxfp4_256", "d41_mx_quantize_rows_256", "d41_mx_gemm_dense_128x128", "d41_cell_mx_exp_c4",
                "std_linear_skinny_dense_bf16", "std_linear_skinny_dense_mxfp4", "std_linear_skinny_grouped_bf16",
                "std_linear_skinny_grouped_nvfp4", "std_linear_skinny_cell_256",
                "std_gemm_mma_bf16_128", "std_gemm_mma_mxfp4_128", "std_cell_mma_128",
                "std_proj_head_gemv_128", "std_proj_head_mma_128", "std_proj_split2_256",
                "std_proj_rope_half_fp32_256", "std_proj_rope_inter_rt_256",
                "route_topk_select_256", "route_build_generic_256", "route_moe_finalize_256",
                "idx_select_local_256", "idx_select_merge_256", "idx_shard_topk_256",
                "idx_score_bf16_paged_f32_w16", "idx_score_bf16_packed_f32_w16", "idx_score_fp8_256",
                "device_tensor_map_build_exact",
                "sh_kv_shard_store_256", "sh_kv_shard_remap_256", "sh_attn_decode_256",
                "sh_attn_latent_partial_512_64_h1", "sh_attn_latent_prefill_512_64",
                "sh_attn_latent_prefill_q16_dense", "sh_gqa_shard_tiled_128_128_d",
                "sh_delta_rule_column_128", "sh_delta_rule_chunk_64",
                "sh_causal_conv_tiled_4_swish_f32", "sh_causal_conv_tiled_4_d3_swish_bf16",
                "ink2_fa_prefill_tc", "ink2_moe_nvfp4_mma_w1w3_m64", "ink2_moe_mxfp8_mma_w2_m64",
            ):
                assert f"kernel {required} " in mtxt, f"missing {required} in {arch} manifest"
            assert "spill_stores 0 spill_loads 0" in mtxt

            res_lock = run_skl2c(["lock", str(SKL2_DIR / "models" / "families.skl2"), "-o", str(lock_path)])
            assert res_lock.returncode == 0, res_lock.stderr
            res_v = run_skl2c(["--verify-lock", str(lock_path), "--model", "all", str(SKL2_DIR / "models" / "families.skl2")])
            assert res_v.returncode == 0, res_v.stderr

            hdr_path = pathlib.Path(tmp) / f"qwen38_27b_{arch}.h"
            res_hdr = run_skl2c(["--arch", arch, "--model", "qwen38_27b", "--emit-c-header", str(hdr_path), str(SKL2_DIR / "models" / "families.skl2"), *inputs])
            assert res_hdr.returncode == 0, f"skl2c --emit-c-header failed: {res_hdr.stderr}"
            htxt = hdr_path.read_text(encoding="utf-8")
            assert "//" not in htxt and "/*" not in htxt, "generated C99 header must be comment-free"
            for tok in (
                "#define SKL2_QWEN38_27B_HIDDEN 5120u",
                f"SKL2_ORD_COUNT = {len(sections)}",
                "Skl2ModuleLoad",
                "Skl2KernelLayout",
                "Skl2Launch_qwen_bf16_dense_mma_16x64",
                "Skl2Launch_qwen_local_prefill_attn_4_256_direct",
                "Skl2Launch_qwen_gdn_scalar_chunk_128_128_128_pdl",
                "Skl2Select_allreduce",
                "Skl2Ordinal_allreduce",
                "SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128",
                "Skl2Select_linear",
                "Skl2Select_attention",
            ):
                assert tok in htxt, f"missing {tok!r} in generated C99 header"
            cc_res = subprocess.run(
                ["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", f"-I{ROOT / 'include'}", "-x", "c", str(hdr_path)],
                capture_output=True, text=True, check=False,
            )
            assert cc_res.returncode == 0, f"generated C99 header failed cc -std=c99 -Wall -Wextra -Werror:\n{cc_res.stderr}"
            if arch == "sm_121a":
                c_test = pathlib.Path(tmp) / "test_policy_c99.c"
                c_bin = pathlib.Path(tmp) / "test_policy_c99"
                c_test.write_text(
                    f'#include <assert.h>\n#include "{hdr_path.name}"\n'
                    "int main(void) {\n"
                    "    uint32_t cnt = 0u, bytes = 0u;\n"
                    "    assert(Skl2Select_allreduce(10240u, 16u, SKL2_TAG_NONE) == SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128);\n"
                    "    assert(Skl2Select_allreduce(131072u, 16u, SKL2_TAG_HYBRID_MODE0) == SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128);\n"
                    "    assert(Skl2Select_allreduce(65536u, 16u, SKL2_TAG_2D_4X4) == SKL2_VAR_ALLREDUCE_TWO_D_4X4);\n"
                    "    assert(Skl2Select_allreduce(65536u, 16u, SKL2_TAG_NONE) == SKL2_VAR_ALLREDUCE_HYBRID_DMA_RING);\n"
                    "    assert(Skl2Ordinal_allreduce(SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128) == SKL2_ORD_allreduce_wqe_stg128);\n"
                    "    assert(Skl2Ordinal_allreduce(SKL2_VAR_ALLREDUCE_HYBRID_DMA_RING) == SKL2_ORD_allreduce_combine_rmsnorm_bf16);\n"
                    "    assert(Skl2Select_linear(4u) == SKL2_VAR_LINEAR_SKINNY_GEMV);\n"
                    "    assert(Skl2Select_linear(32u) == SKL2_VAR_LINEAR_MMA_GEMM);\n"
                    "    assert(Skl2Select_moe(8u) == SKL2_VAR_MOE_GROUPED_SKINNY);\n"
                    "    assert(Skl2Select_moe(16u) == SKL2_VAR_MOE_GROUPED_MMA);\n"
                    "    assert(Skl2Select_attention(SKL2_TAG_MLA_SPARSE) == SKL2_VAR_ATTENTION_MLA_SPARSE_CSA2);\n"
                    "    assert(Skl2Select_attention(SKL2_TAG_MLA) == SKL2_VAR_ATTENTION_MLA_LATENT);\n"
                    "    assert(Skl2Select_attention(SKL2_TAG_NONE) == SKL2_VAR_ATTENTION_GQA_FLASH);\n"
                    "    assert(Skl2Select_recurrent(SKL2_TAG_HYBRID_KDA) == SKL2_VAR_RECURRENT_KDA_DECODE);\n"
                    "    assert(Skl2Select_recurrent(SKL2_TAG_NONE) == SKL2_VAR_RECURRENT_GDN_DECODE);\n"
                    "    assert(Skl2Select_norm_rope(1u, 0u) == SKL2_VAR_NORM_ROPE_RMSNORM_ROPE_FP8);\n"
                    "    assert(Skl2Select_norm_rope(0u, 1u) == SKL2_VAR_NORM_ROPE_FUSED_RESIDUAL_RMSNORM);\n"
                    "    assert(Skl2Select_norm_rope(0u, 0u) == SKL2_VAR_NORM_ROPE_RMSNORM_VEC16);\n"
                    "    assert(Skl2Select_route_topk() == SKL2_VAR_ROUTE_TOPK_WARP_EXACT_TOPK);\n"
                    "    assert(Skl2Select_head(SKL2_TAG_BF16) == SKL2_VAR_HEAD_CERTIFIED_BF16);\n"
                    "    assert(Skl2Select_head(SKL2_TAG_NONE) == SKL2_VAR_HEAD_CERTIFIED_FP8_RESCORE);\n"
                    "    assert(Skl2KernelLayout(SKL2_ORD_qwen_bf16_dense_mma_16x64, &cnt, &bytes) != 0 && cnt == 6u && bytes == 36u);\n"
                    "    return 0;\n"
                    "}\n",
                    encoding="utf-8",
                )
                cc_run = subprocess.run(
                    ["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'include'}", f"-I{tmp}", str(c_test), "-o", str(c_bin)],
                    capture_output=True, text=True, check=False,
                )
                assert cc_run.returncode == 0, f"C99 runtime policy test failed to compile:\n{cc_run.stderr}"
                exec_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=False)
                assert exec_res.returncode == 0, f"C99 runtime policy test failed:\n{exec_res.stderr}"
                emb_hdr = pathlib.Path(tmp) / "embedded.h"
                emb_res = run_skl2c(["--arch", "sm_121a", "--only", "qwen_bf16_dense_mma_16x64", "--prefix", "TestEmb", "--emit-embedded-h", str(emb_hdr), str(SKL2_DIR / "kernels" / "mma_gemm.skl2")])
                assert emb_res.returncode == 0, f"--emit-embedded-h failed:\n{emb_res.stderr}"
                etxt = emb_hdr.read_text(encoding="utf-8")
                for tok in ("TESTEMB_qwen_bf16_dense_mma_16x64 = 0", "kTestEmbNames[1]", "kTestEmbCubin[", "0x7f,0x45,0x4c,0x46", "kTestEmbManifest["):
                    assert tok in etxt, f"missing {tok!r} in embedded header"
                emb_cc = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(emb_hdr)], capture_output=True, text=True, check=False)
                assert emb_cc.returncode == 0, f"embedded header failed cc:\n{emb_cc.stderr}"


def test_pdl_preexit_and_mio_war_invariants():
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / "pdl.cubin"
        res = run_skl2c(["--arch", "sm121", "--only", "head_rmsnorm_silu_gate_pdl_exact_128_bf16", str(SKL2_DIR / "kernels" / "norm_rope.skl2"), "-o", str(cubin_path)])
        assert res.returncode == 0, res.stderr
        insns = list(cubin_code(cubin_path.read_bytes()))[0][1]
    last_stg = max(i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x986)
    preexits = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x782D]
    assert preexits and all(p > last_stg for p in preexits), f"PREEXIT before last STG: preexits={preexits} last_stg={last_stg}"
    rd_bar = {}
    for pc, (lo, hi) in enumerate(insns):
        op16, wr, wait = lo & 0xFFFF, (hi >> 46) & 7, (hi >> 52) & 0x3F
        rd_r, ra_r = (lo >> 16) & 0xFF, (lo >> 24) & 0xFF
        if wait:
            rd_bar = {r: (m & ~wait) for r, m in rd_bar.items() if (m & ~wait)}
        if op16 in (0x7589, 0x7F89) and wr < 6:
            rd_bar[ra_r] = rd_bar.get(ra_r, 0) | (1 << wr)
        elif (lo & 0xFFF) in (0x220, 0x802, 0x202) and rd_r in rd_bar:
            raise AssertionError(f"MIO WAR hazard at pc={pc*16:#x}: writes R{rd_r} while SHFL bar mask {rd_bar[rd_r]:#x} pending")
    with tempfile.TemporaryDirectory() as tmp:
        m_cubin = pathlib.Path(tmp) / "merge.cubin"
        res_m = run_skl2c(["--arch", "sm121", "--only", "draft_attn_merge_ring_128", str(SKL2_DIR / "kernels" / "attention.skl2"), "-o", str(m_cubin)])
        assert res_m.returncode == 0, res_m.stderr
        m_insns = list(cubin_code(m_cubin.read_bytes()))[0][1]
    bars = [i for i, (lo, _) in enumerate(m_insns) if (lo & 0xFFFF) == 0x7B1D]
    lds = [i for i, (lo, _) in enumerate(m_insns) if (lo & 0xFFFF) == 0x7984]
    assert len(bars) >= 2 and lds and bars[-1] > lds[-1], f"block_reduce_sum_small missing trailing BAR.SYNC: bars={bars} lds={lds}"


def test_repo_wide_dry_policy_and_model_cubin():
    res_aud = run_skl2c(["--audit-repo", str(SKL2_DIR)])
    assert res_aud.returncode == 0, res_aud.stderr
    audit = json.loads(res_aud.stdout)
    assert not audit["model_files"], f"FORBIDDEN model-prefixed .skl2 files (use parameterized stdlib instead): {audit['model_files']}"
    assert audit["total_lines"] <= 29623, f".skl2 line budget exceeded: {audit['total_lines']} > 29623"
    assert audit.get("train_lines", 0) <= 1500, f".skl2 kLLM-0.1 train line budget exceeded: {audit.get('train_lines', 0)} > 1500"
    assert audit["dup_cross"] == 0, f"cross-file 8-stmt structural duplicates must be 0, got {audit['dup_cross']} ({audit['top_dup_pairs'][:5]})"
    assert audit["dup_total"] == 0, f"repo-wide 8-stmt structural duplicates must be 0, got {audit['dup_total']} ({audit['top_dup_pairs'][:5]})"
    with tempfile.TemporaryDirectory() as tmp:
        pol_h = pathlib.Path(tmp) / "skl2_allreduce_policy.h"
        res_p = run_skl2c(["--emit-policy-h", str(pol_h), str(SKL2_DIR / "stdlib" / "allreduce.skl2")])
        assert res_p.returncode == 0, res_p.stderr
        ptxt = pol_h.read_text(encoding="utf-8")
        assert "//" not in ptxt and "/*" not in ptxt
        for tok in (
            '#define SKL2_ALLREDUCE_VERSION "v4"',
            "#define SKL2_ALLREDUCE_GRAPH_MAX_ACTIVE 24u",
            "#define SKL2_ALLREDUCE_GRAPH_MAX_BYTES 671088640ull",
            "#define SKL2_ALLREDUCE_GRAPH_MEM_FLOOR_DIV 14u",
            "#define SKL2_ALLREDUCE_GRAPH_BYTES_NODE_FLOOR 16384ull",
            "#define SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS 65536u",
            "#define SKL2_ALLREDUCE_A2A_FUSED_MAX_ELEMENTS 8192u",
            "#define SKL2_ALLREDUCE_GATHER_FUSED_MAX_LOCAL 4096u",
            "Skl2Select_allreduce",
        ):
            assert tok in ptxt, f"missing {tok!r} in policy header"
        cc_p = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(pol_h)], capture_output=True, text=True, check=False)
        assert cc_p.returncode == 0, cc_p.stderr
        mcubin = pathlib.Path(tmp) / "dsv41_model.cubin"
        mman = pathlib.Path(tmp) / "dsv41_model.manifest"
        model_inputs = [
            str(SKL2_DIR / "models" / "families.skl2"),
            str(SKL2_DIR / "kernels" / "linear.skl2"),
            str(SKL2_DIR / "kernels" / "norm_rope.skl2"),
            str(SKL2_DIR / "kernels" / "attention.skl2"),
            str(SKL2_DIR / "kernels" / "route_quant.skl2"),
            str(SKL2_DIR / "kernels" / "head.skl2"),
        ]
        res_m = run_skl2c(["--arch", "sm121", "--model", "deepseek_v41_flash", "-o", str(mcubin), "--manifest", str(mman), *model_inputs])
        assert res_m.returncode == 0, res_m.stderr
        mmtxt = mman.read_text(encoding="utf-8")
        for req in ("allreduce_wqe_stg128", "skinny_bf16_b1", "latent_attn_decode_512_64", "fused_residual_rmsnorm_bf16x8", "head_certified_fp8_score_1024"):
            assert f"kernel {req} " in mmtxt, f"model-driven cubin missing {req}: {mmtxt}"
        ar_hdr = pathlib.Path(tmp) / "allreduce_emb.h"
        res_ar = run_skl2c(["--arch", "sm_121a", "--primitive", "std.allreduce@latest", "--prefix", "AllReduceTest", "--emit-header", str(ar_hdr)])
        assert res_ar.returncode == 0, res_ar.stderr
        artxt = ar_hdr.read_text(encoding="utf-8")
        for tok in ("ALLREDUCETEST_mesh_fast_publish", "ALLREDUCETEST_mesh_fast_rsag_fused", "ALLREDUCETEST_mesh_fast_2d_gather", "ALLREDUCETEST_runner_combine_tp4_tree_bf16", "ALLREDUCETEST_runner_pass_older_keys_u128", "ALLREDUCETEST_stage_chain_advance_u32", "ALLREDUCETEST_tp_mesh_wait", "ALLREDUCETEST_tp_sum_ranks_f32", "ALLREDUCETEST_tp_hw_fused_direct", "kAllReduceTestNames[77]"):
            assert tok in artxt, f"missing {tok!r} in std.allreduce@latest embedded header"
        cc_ar = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(ar_hdr)], capture_output=True, text=True, check=False)
        assert cc_ar.returncode == 0, cc_ar.stderr
        hd_hdr = pathlib.Path(tmp) / "head_emb.h"
        res_hd = run_skl2c(["--arch", "sm_121a", "--primitive", "std.head@latest", "--prefix", "HeadTest", "--emit-header", str(hd_hdr)])
        assert res_hd.returncode == 0, res_hd.stderr
        hdtxt = hd_hdr.read_text(encoding="utf-8")
        for tok in ("HEADTEST_head_certified_fp8_score_mma_64x64", "HEADTEST_sample_rows_pdl_256", "HEADTEST_stage_softcap_pdl_f32", "HEADTEST_stage_embedding_lookup_pdl_bf16x8", "kHeadTestNames[28]"):
            assert tok in hdtxt, f"missing {tok!r} in std.head@latest embedded header"
        cc_hd = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(hd_hdr)], capture_output=True, text=True, check=False)
        assert cc_hd.returncode == 0, cc_hd.stderr
        nm_hdr = pathlib.Path(tmp) / "norm_emb.h"
        res_nm = run_skl2c(["--arch", "sm_121a", "--primitive", "std.norm_rope@latest", "--prefix", "NormTest", "--emit-header", str(nm_hdr)])
        assert res_nm.returncode == 0, res_nm.stderr
        nmtxt = nm_hdr.read_text(encoding="utf-8")
        for tok in ("NORMTEST_lm_layer_norm_bf16_pdl", "NORMTEST_lm_situ_mul_pdl", "NORMTEST_hc_sinkhorn_row_4_32", "NORMTEST_head_logits_rows_pdl_bf16", "kNormTestNames[46]"):
            assert tok in nmtxt, f"missing {tok!r} in std.norm_rope@latest embedded header"
        cc_nm = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(nm_hdr)], capture_output=True, text=True, check=False)
        assert cc_nm.returncode == 0, cc_nm.stderr
        k3_hdr = pathlib.Path(tmp) / "k3_auto.h"
        res_k3 = run_skl2c(["--arch", "sm_121a", "--model", "kimi_k31_pro", "--prefix", "K3Auto", "--emit-header", str(k3_hdr)])
        assert res_k3.returncode == 0, res_k3.stderr
        k3_txt = k3_hdr.read_text(encoding="utf-8")
        for tok in ("K3AUTO_k3_splitk_mma_32x64", "K3AUTO_k3_attn_block_partial_192_128_256", "K3AUTO_k3_expanded_gather_prefill_256", "K3AUTO_k3_dispatch_pair_256"):
            assert tok in k3_txt, f"missing {tok!r} in kimi_k31_pro embedded header"
        mimo_hdr = pathlib.Path(tmp) / "mimo26_auto.h"
        res_mimo = run_skl2c(["--arch", "sm_121a", "--model", "mimo26", "--prefix", "Mimo26Auto", "--emit-header", str(mimo_hdr)])
        assert res_mimo.returncode == 0, res_mimo.stderr
        assert "MIMO26AUTO_mimo_mxfp4_experts_m4_w13_256" in mimo_hdr.read_text(encoding="utf-8")
        motif_hdr = pathlib.Path(tmp) / "motif_auto.h"
        res_motif = run_skl2c(["--arch", "sm_121a", "--model", "motif", "--prefix", "MotifAuto", "--emit-header", str(motif_hdr)])
        assert res_motif.returncode == 0, res_motif.stderr
        assert "MOTIFAUTO_motif_mla_local_prefill_256" in motif_hdr.read_text(encoding="utf-8")
        draft_hdr = pathlib.Path(tmp) / "drafters_auto.h"
        res_draft = run_skl2c(["--arch", "sm_121a", "--model", "drafters", "--prefix", "DraftersAuto", "--emit-header", str(draft_hdr)])
        assert res_draft.returncode == 0, res_draft.stderr
        assert "DRAFTERSAUTO_draft_ds41_expert_down_256" in draft_hdr.read_text(encoding="utf-8")
        lin_hdr = pathlib.Path(tmp) / "linear_emb.h"
        res_lin = run_skl2c(["--arch", "sm_121a", "--primitive", "std.linear@latest", "--prefix", "LinearTest", "--emit-header", str(lin_hdr)])
        assert res_lin.returncode == 0, res_lin.stderr
        lintxt = lin_hdr.read_text(encoding="utf-8")
        for tok in ("LINEARTEST_std_linear_skinny_dense_bf16_r1", "LINEARTEST_std_linear_skinny_dense_fp8_r1", "LINEARTEST_std_linear_skinny_dense_bf16", "LINEARTEST_std_linear_skinny_split_bf16_r1", "LINEARTEST_std_linear_skinny_split_bf16_256", "LINEARTEST_std_linear_skinny_cell_256", "LINEARTEST_std_linear_f8c12_decode_dense_256", "LINEARTEST_std_linear_f8c12_decode_escapes_256", "LINEARTEST_std_linear_f8c12_gather_rows_256", "LINEARTEST_std_linear_f8c12_gemv_b1", "LINEARTEST_std_gemm_mma_bf16_128", "LINEARTEST_std_gemm_bf16_128x128", "LINEARTEST_std_gemm_bf16_f32_128x128", "LINEARTEST_std_gemm_fp8_128x128", "LINEARTEST_std_gemm_mxfp4_128x128", "LINEARTEST_std_gemm_nvfp4_128x128", "LINEARTEST_std_gemm_b32_bf16_128", "LINEARTEST_std_gemm_b32_mxfp4_128", "LINEARTEST_std_gemm_b32_nvfp4_128", "LINEARTEST_std_gemm_multi_fp8_32x64", "LINEARTEST_std_gemm_multi_fp8_64x64", "LINEARTEST_std_gemm_multi_fp8_128x128", "LINEARTEST_std_gemm_multi_mxfp8_128x128", "LINEARTEST_std_cell_mma_128", "LINEARTEST_std_proj_head_mma_128", "LINEARTEST_std_proj_split2_256", "LINEARTEST_std_gemm_grp_fp8_128x128", "LINEARTEST_std_gemm_grp_fp8_64x128", "LINEARTEST_std_gemm_grp_fp8_32x128", "kLinearTestNames[76]"):
            assert tok in lintxt, f"missing {tok!r} in std.linear@latest embedded header"
        cc_lin = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(lin_hdr)], capture_output=True, text=True, check=False)
        assert cc_lin.returncode == 0, cc_lin.stderr
        rt_hdr = pathlib.Path(tmp) / "route_emb.h"
        res_rt = run_skl2c(["--arch", "sm_121a", "--primitive", "std.route_topk@latest", "--prefix", "RouteTest", "--emit-header", str(rt_hdr)])
        assert res_rt.returncode == 0, res_rt.stderr
        rttxt = rt_hdr.read_text(encoding="utf-8")
        for tok in ("ROUTETEST_route_topk_select_256", "ROUTETEST_route_topk_warp_256", "ROUTETEST_route_build_generic_256", "ROUTETEST_idx_select_local_256", "ROUTETEST_idx_select_merge_256", "ROUTETEST_idx_score_bf16_paged_f32_w16", "ROUTETEST_idx_score_fp8_256", "kRouteTestNames[29]"):
            assert tok in rttxt, f"missing {tok!r} in std.route_topk@latest embedded header"
        cc_rt = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(rt_hdr)], capture_output=True, text=True, check=False)
        assert cc_rt.returncode == 0, cc_rt.stderr
        att_hdr = pathlib.Path(tmp) / "attn_shared_emb.h"
        res_att = run_skl2c(["--arch", "sm_121a", "--primitive", "std.attention@latest", "--primitive", "std.recurrent@latest", "--prefix", "AttnSharedTest", "--emit-header", str(att_hdr)])
        assert res_att.returncode == 0, res_att.stderr
        att_txt = att_hdr.read_text(encoding="utf-8")
        for tok in ("ATTNSHAREDTEST_sh_kv_shard_store_256", "ATTNSHAREDTEST_sh_attn_decode_256", "ATTNSHAREDTEST_sh_gqa_shard_tiled_128_128_d", "ATTNSHAREDTEST_sh_delta_rule_column_128", "ATTNSHAREDTEST_sh_causal_conv_tiled_4_swish_f32", "ATTNSHAREDTEST_sh_causal_conv_3s_serial_4_swish_bf16", "ATTNSHAREDTEST_sh_causal_conv_3s_serial_4_swish_f32", "kAttnSharedTestNames[47]"):
            assert tok in att_txt, f"missing {tok!r} in std.attention+std.recurrent embedded header"
        cc_att = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(att_hdr)], capture_output=True, text=True, check=False)
        assert cc_att.returncode == 0, cc_att.stderr


def test_macro_param_shadows_template_field():
    src = """
    codec C0 { code = 0; }
    codec C1 { code = 1; }
    macro pick_code(C, out) {
        if constexpr (C.code == 1) { stg32(out, 111); }
        else { stg32(out, 222); }
    }
    @concept(linear)
    template kernel[32, 32] tpl_shadow<C>(global u32* out) {
        pick_code(C0, out);
    }
    instantiate tpl_shadow<C1> as shadow_check_32;
    """
    lowered = dump_ir_src(src, filename="shadow_test.skl2")
    body_str = str(lowered["kernels"][0]["body"])
    assert "222" in body_str and "111" not in body_str, f"macro param C was shadowed by template param C: {body_str}"


def test_skl2c_1_1_hardening():
    # 1. unroll and if constexpr are exempted from MAX_NESTING = 4
    unroll_ok = """
    const FLAG = 1;
    kernel[32, 32] unroll_deep_ok(global u32* dst, u32 n) {
        reg u32 tid = tid_x();
        reg u32 acc = 0;
        if (tid < n) {
            if (tid > 0) {
                if (tid < 32) {
                    if (tid != 5) {
                        if constexpr (FLAG == 1) {
                            unroll (i = 0..2) {
                                unroll (j = 0..2) {
                                    acc = acc + i + j;
                                }
                            }
                        }
                    }
                }
            }
        }
        stg32(ptr_add(dst, tid, 4), acc);
    }
    """
    compile_src(unroll_ok)

    # 2. E_EAGER_TERNARY_MEM rejects runtime ternary with memory op, allows const cond
    expect_error(
        """
        kernel[32, 32] eager_tern_ldg(global u32* dst, global u32* src, u32 n) {
            reg u32 tid = tid_x();
            reg u32 v = tid < n ? ldg32_persist(ptr_add(src, tid, 4)) : 0;
            stg32(ptr_add(dst, tid, 4), v);
        }
        """,
        "E_EAGER_TERNARY_MEM",
    )
    expect_error(
        """
        kernel[32, 32] eager_tern_lds(global u32* dst, u32 n) {
            shared u32 sm[32];
            reg u32 tid = tid_x();
            sts32(sm, tid, tid);
            barrier();
            reg u32 v = tid < n ? lds32(sm, tid) : 0;
            stg32(ptr_add(dst, tid, 4), v);
        }
        """,
        "E_EAGER_TERNARY_MEM",
    )
    const_tern_ok = """
    const USE_LOAD = 1;
    kernel[32, 32] const_tern_ok(global u32* dst, global u32* src) {
        reg u32 tid = tid_x();
        reg u32 v = USE_LOAD != 0 ? ldg32_persist(ptr_add(src, tid, 4)) : 0;
        stg32(ptr_add(dst, tid, 4), v);
    }
    """
    compile_src(const_tern_ok)

    # 3. E_PIPELINE_SHAPE rejects non-pipelinable pipeline for loops
    expect_error(
        """
        kernel[32, 32] bad_pipe_noload(global u32* dst, u32 n) {
            reg u32 tid = tid_x();
            pipeline for (reg u32 i = 0; i < n; i += 1) {
                stg32(ptr_add(dst, tid + i, 4), i);
            }
        }
        """,
        "E_PIPELINE_SHAPE",
    )
    expect_error(
        """
        kernel[32, 32] bad_pipe_cond(global u32* dst, global u32* src, u32 n) {
            reg u32 tid = tid_x();
            pipeline for (reg u32 i = 0; i != n; i += 1) {
                reg u32 v = ldg32_persist(ptr_add(src, tid + i, 4));
                stg32(ptr_add(dst, tid + i, 4), v);
            }
        }
        """,
        "E_PIPELINE_SHAPE",
    )
    good_pipe = """
    kernel[32, 32] good_pipe_ok(global u32* dst, global u32* src, u32 n) {
        reg u32 tid = tid_x();
        reg u32 acc = 0;
        pipeline for (reg u32 i = 0; i < n; i += 1) {
            reg u32 v = ldg32_persist(ptr_add(src, tid + i, 4));
            acc = acc + v;
        }
        stg32(ptr_add(dst, tid, 4), acc);
    }
    """
    compile_src(good_pipe)

    # 4. Signed i32 >> emits SHF.R.S32.HI (0x00011400) while u32 >> emits SHF.R.U32.HI (0x00011600)
    shf_src = """
    kernel[32, 32] test_i32_u32_shr(global i32* os, global u32* ou, i32 a, u32 b, u32 sh) {
        reg i32 s1 = a >> 1;
        reg i32 s2 = a >> sh;
        reg u32 u1 = b >> 1;
        reg u32 u2 = b >> sh;
        stg32(os, s1);
        stg32(ptr_add(os, 1, 4), s2);
        stg32(ou, u1);
        stg32(ptr_add(ou, 1, 4), u2);
    }
    """
    shf_secs, _ = compile_src(shf_src)
    shf_insns = [(lo & 0xFFFF, hi & 0x0003FF00) for lo, hi in shf_secs[0][1] if (lo & 0xFFF) in (0x819, 0x219, 0x899) and (hi & 0x00010000)]
    assert any(op in (0x7819, 0x7899) and fl == 0x00011400 for op, fl in shf_insns), f"missing imm SHF/USHF.R.S32.HI: {shf_insns}"
    assert shf_insns.count((0x7219, 0x00011400)) >= 1, f"missing reg SHF.R.S32.HI: {shf_insns}"
    assert any(op in (0x7819, 0x7899) and fl == 0x00011600 for op, fl in shf_insns), f"missing imm SHF/USHF.R.U32.HI: {shf_insns}"
    assert shf_insns.count((0x7219, 0x00011600)) >= 1, f"missing reg SHF.R.U32.HI: {shf_insns}"

    # 5. E_MACRO_MULTI_EVAL rejects passing memory load into multi-use macro param
    expect_error(
        """
        macro dup_add(dst, x) {
            stg32(dst, x + x);
        }
        kernel[32, 32] bad_macro_eval(global u32* dst, global u32* src) {
            reg u32 tid = tid_x();
            dup_add(ptr_add(dst, tid, 4), ldg32_persist(ptr_add(src, tid, 4)));
        }
        """,
        "E_MACRO_MULTI_EVAL",
    )
    macro_ok = """
    macro dup_add(dst, x) {
        stg32(dst, x + x);
    }
    macro once_add(dst, x) {
        stg32(dst, x + 1);
    }
    kernel[32, 32] ok_macro_eval(global u32* dst, global u32* src) {
        reg u32 tid = tid_x();
        reg u32 v = ldg32_persist(ptr_add(src, tid, 4));
        dup_add(ptr_add(dst, tid, 4), v);
        once_add(ptr_add(dst, tid + 32, 4), ldg32_persist(ptr_add(src, tid, 4)));
    }
    """
    compile_src(macro_ok)

    # 6. ldgsts128_addr emits unconditional LDGSTS.E.128 with zfill_pred=PT (no predicate burn)
    ldgsts_src = """
    kernel[32, 32] test_ldgsts128_addr(global u32* dst, global u32* src) {
        shared u32 sm[128];
        reg u32 tid = tid_x();
        reg u32 off = tid * 16;
        ldgsts128_addr(off, ptr_add(src, tid, 16));
        ldgdepbar();
        depbar_le(0);
        barrier();
        reg u32 v = lds32(sm, tid * 4);
        stg32(ptr_add(dst, tid, 4), v);
    }
    """
    lg_secs, _ = compile_src(ldgsts_src)
    ldgsts_ops = [(lo, hi) for lo, hi in lg_secs[0][1] if (lo & 0xFFFF) == 0x7FAE]
    assert len(ldgsts_ops) == 1, f"expected 1 LDGSTS.E.128 op, got {len(ldgsts_ops)}"
    assert ((ldgsts_ops[0][1] >> 23) & 0x7) == 7, f"expected PT zfill_pred=7, got {(ldgsts_ops[0][1] >> 23) & 0x7}"


def test_allreduce_stdlib_update_propagates_to_unpinned_and_preserves_pinned():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = pathlib.Path(tmp)
        skl2_copy = tmp_root / "skl2"
        for sub in ("stdlib", "models", "kernels"):
            shutil.copytree(SKL2_DIR / sub, skl2_copy / sub)
        ar_file = skl2_copy / "stdlib" / "allreduce.skl2"
        ar_file.write_text(
            ar_file.read_text(encoding="utf-8")
            + """
@concept(allreduce)
kernel[128, 32] allreduce_v5_probe(global u32* dst, u32 n) {
    reg u32 tid = tid_x();
    if (tid < n) { stg32(ptr_add(dst, tid, 4), tid + 5); }
}

primitive std.allreduce @v5 {
    concept = allreduce;
    arch = sm_121a;
    bundle_select = ["allreduce_*"];
    variant hybrid_v5_fast_128 {
        kernel = allreduce_v5_probe;
        rsag_fused_max_elements = 98304;
        max_fused_bytes = 262144;
    }
    variant hybrid_dma_ring {
        kernel = allreduce_combine_rmsnorm_bf16;
    }
    policy {
        when msg_bytes <= 262144 && ranks <= 16 && topology == "hybrid_mode0" => hybrid_v5_fast_128;
        default => hybrid_dma_ring;
    }
}
""",
            encoding="utf-8",
        )
        fam_file = skl2_copy / "models" / "families.skl2"
        fam_txt = fam_file.read_text(encoding="utf-8")
        assert "model glm53 extends ReferenceMlaTransformer@latest {" in fam_txt
        fam_file.write_text(
            fam_txt.replace(
                "model glm53 extends ReferenceMlaTransformer@latest {",
                "model glm53 extends ReferenceMlaTransformer@latest {\n    use std.allreduce@v4;",
                1,
            ),
            encoding="utf-8",
        )
        pol_latest = tmp_root / "policy_latest.h"
        pol_unpinned = tmp_root / "policy_k31.h"
        pol_unpinned_fb = tmp_root / "policy_k31_fb.h"
        pol_pinned = tmp_root / "policy_glm53.h"
        emb_latest = tmp_root / "emb_latest.h"
        emb_unpinned_fb = tmp_root / "emb_k31_fb.h"
        emb_pinned = tmp_root / "emb_glm53.h"
        lock_out = tmp_root / "skl2.lock"
        for args in (
            ["--primitive", "std.allreduce", "--emit-policy-h", str(pol_latest)],
            ["--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--emit-policy-h", str(pol_unpinned)],
            ["--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_policy.h", "--emit-policy-h", str(pol_unpinned_fb)],
            ["--model", "glm53", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_policy.h", "--emit-policy-h", str(pol_pinned)],
            ["--arch", "sm_121a", "--primitive", "std.allreduce@latest", "--prefix", "ArV5", "--emit-embedded-h", str(emb_latest)],
            ["--arch", "sm_121a", "--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_embedded.h", "--prefix", "ArK31", "--emit-embedded-h", str(emb_unpinned_fb)],
            ["--arch", "sm_121a", "--model", "glm53", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_embedded.h", "--prefix", "ArG53", "--emit-embedded-h", str(emb_pinned)],
            ["lock", str(fam_file), "-o", str(lock_out)],
        ):
            res = run_skl2c(args, cwd=tmp_root)
            assert res.returncode == 0, f"cmd failed: {args}\n{res.stderr}"

        # Unpinned models automatically pick up @v5 and forward when --fallback-include is given
        p_latest = pol_latest.read_text(encoding="utf-8")
        p_k31 = pol_unpinned.read_text(encoding="utf-8")
        assert '#define SKL2_ALLREDUCE_VERSION "v5"' in p_latest and '#define SKL2_ALLREDUCE_VERSION "v5"' in p_k31
        assert "#define SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS 98304u" in p_latest
        assert "#define SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS 98304u" in p_k31
        assert "SKL2_VAR_ALLREDUCE_HYBRID_V5_FAST_128" in p_k31
        assert pol_unpinned_fb.read_text(encoding="utf-8").strip() == '#include "build/skl2_allreduce_policy.h"'
        assert emb_unpinned_fb.read_text(encoding="utf-8").strip() == '#include "build/skl2_allreduce_embedded.h"'

        # Pinned glm53 stays frozen at @v4 and never falls back to @latest include
        p_g53 = pol_pinned.read_text(encoding="utf-8")
        assert '#include "build/skl2_allreduce_policy.h"' not in p_g53
        assert '#define SKL2_ALLREDUCE_VERSION "v4"' in p_g53
        assert "#define SKL2_ALLREDUCE_RSAG_FUSED_MAX_ELEMENTS 65536u" in p_g53
        assert "SKL2_VAR_ALLREDUCE_HYBRID_EPILOGUE_FUSED_1CTA_128" in p_g53
        assert "HYBRID_V5_FAST_128" not in p_g53
        e_v5 = emb_latest.read_text(encoding="utf-8")
        e_g53 = emb_pinned.read_text(encoding="utf-8")
        assert '#include "build/skl2_allreduce_embedded.h"' not in e_g53
        assert "ARV5_allreduce_v5_probe" in e_v5
        assert "ARG53_mesh_fast_publish" in e_g53
        assert hashlib.sha256(e_v5.encode()).hexdigest() != hashlib.sha256(e_g53.encode()).hexdigest()

        # Lockfile reflects @v5 for all unpinned models and @v4 for pinned glm53
        lock_doc = json.loads(lock_out.read_text(encoding="utf-8"))
        assert lock_doc["primitives"]["std.allreduce"]["version"] == "v5"
        assert lock_doc["resolved_models"]["glm53"]["resolved_primitives"]["std.allreduce"].startswith("v4:")
        for unpinned in ("kimi_k31_pro", "deepseek_v41_flash", "qwen38_27b", "glm53_flash"):
            assert lock_doc["resolved_models"][unpinned]["resolved_primitives"]["std.allreduce"].startswith("v5:"), unpinned

    # Verify Makefile rebuild wiring: clean wipes build/, allreduce headers track stdlib + compiler and feed CUDA_HEADER_DEPS
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "clean:\n\trm -rf build\n" in mk
    assert "$(SKL2_ALLREDUCE_POLICY_H): skl2/stdlib/allreduce.skl2" in mk
    assert "$(SKL2_ALLREDUCE_EMBEDDED): $(SKL2_COMPILER_DEPS)" in mk
    assert "CUDA_HEADER_DEPS := $(SKL2_ALLREDUCE_POLICY_H) $(SKL2_ALLREDUCE_EMBEDDED)" in mk


def test_skl2c_1_2_audit_hardening():
    # #2462: break inside pipeline for rejected with E_PIPELINE_BREAK (both direct and via macro)
    expect_error(
        """
        kernel[32, 32] pipe_brk(global u32* dst, global u32* src, u32 n) {
            for (reg u32 j = 0; j < n; j += 1) {
                pipeline for (reg u32 i = 0; i < n; i += 1) {
                    reg u32 x = ldg32_stream(ptr_add(src, i, 4));
                    if (x == 0) { break; }
                    stg32(ptr_add(dst, i, 4), x);
                }
                stg32(dst, j);
            }
        }
        """,
        "E_PIPELINE_BREAK",
    )
    expect_error(
        """
        macro do_brk(x) { if (x == 0) { break; } }
        kernel[32, 32] pipe_brk_m(global u32* dst, global u32* src, u32 n) {
            pipeline for (reg u32 i = 0; i < n; i += 1) {
                reg u32 x = ldg32_stream(ptr_add(src, i, 4));
                do_brk(x);
                stg32(ptr_add(dst, i, 4), x);
            }
        }
        """,
        "E_PIPELINE_BREAK",
    )

    # #2463: BSSY/BSYNC depth > 16 raises E_SYNC_DEPTH on divergent conditions, while warp-uniform conditions elide BSSY/BSYNC
    deep_macros = ""
    for m in range(5, 0, -1):
        inner = f"m{m + 1}(p, a);" if m < 5 else "stg32(p, a); reg u32 z = a + 1; stg32(p, z);"
        deep_macros += f"macro m{m}(p, a) {{ if (a > {m}0) {{ stg32(p, a); if (a > {m}1) {{ stg32(p, a); if (a > {m}2) {{ stg32(p, a); if (a > {m}3) {{ stg32(p, a); {inner} }} }} }} }} }}\n"
    expect_error(deep_macros + "kernel[32, 32] too_deep_bssy(global u32* out, u32 a) { reg u32 v = a + lane_id(); m1(out, v); }\n", "E_SYNC_DEPTH")
    wuni_secs, _ = compile_src(deep_macros + "kernel[32, 32] deep_wuni_ok(global u32* out, u32 a) { m1(out, a); }\n")
    assert not any((lo & 0xFFFF) in (0x7945, 0x7941) for lo, _ in wuni_secs[0][1])

    # #2464: early if (c) { preexit(); return; } and post-preexit if (c) { return; } branch to EPILOGUE PREEXIT+EXIT
    pdl_early = """
    @pdl
    kernel[32, 32] pdl_early_ret(global u32* dst, u32 n) {
        acqbulk();
        reg u32 tid = tid_x();
        if (tid >= n) { preexit(); return; }
        stg32(ptr_add(dst, tid, 4), tid);
        preexit();
        if (tid == 0) { return; }
    }
    """
    pdl_secs, _ = compile_src(pdl_early, filename="pdl_early.skl2")
    pdl_insns = pdl_secs[0][1]
    exits = [(i, lo) for i, (lo, _) in enumerate(pdl_insns) if (lo & 0xFFF) == 0x94D]
    preexits = [i for i, (lo, _) in enumerate(pdl_insns) if (lo & 0xFFFF) == 0x782D]
    last_stg = max(i for i, (lo, _) in enumerate(pdl_insns) if (lo & 0xFFF) == 0x986)
    assert len(exits) == 1 and ((exits[0][1] >> 12) & 0xF) == 7, f"expected single unconditional EXIT at epilogue: {exits}"
    assert len(preexits) == 1 and last_stg < preexits[0] < exits[0][0], f"PREEXIT must sit between last STG and EXIT: stg={last_stg} pre={preexits} exit={exits}"

    # #2465: u64 unary minus emits IADD.64 Rd, RZ, -Rb (0x7235 with ra=0xFF, neg_b=1)
    neg64_src = """
    kernel[32, 32] neg64_k(global u64* dst, u64 x) {
        reg u64 y = -x;
        stg64(dst, y);
    }
    """
    n64_secs, _ = compile_src(neg64_src, filename="neg64.skl2")
    iadd64_ops = [(lo, hi) for lo, hi in n64_secs[0][1] if (lo & 0xFFFF) == 0x7235]
    assert len(iadd64_ops) == 1 and ((iadd64_ops[0][0] >> 24) & 0xFF) == 0xFF and ((iadd64_ops[0][0] >> 63) & 1) == 1, iadd64_ops

    # #2466: self-referential pack_u32x4 / u64_pack stages through temp regs when dst overlaps later src
    pack_src = """
    kernel[32, 32] self_pack_k(global u32* dst, global u32* src, u64 x) {
        reg u32x4 v = ldg128_stream(src);
        v = pack_u32x4(v.y, v.x, v.z, v.w);
        stg128(dst, v);
        reg u64 p = x;
        p = u64_pack(u64_hi(p), u64_lo(p));
        stg64(ptr_add(dst, 16, 1), p);
    }
    """
    pk_secs, _ = compile_src(pack_src, filename="pack.skl2")
    mov_pairs = [((lo >> 16) & 0xFF, (lo >> 32) & 0xFF) for lo, _ in pk_secs[0][1] if (lo & 0xFFF) == 0x202]
    assert len(mov_pairs) >= 5 and all(rd != rb for rd, rb in mov_pairs), f"expected non-clobbering temp-staged MOVs, got {mov_pairs}"
    sim = {r: f"init_{r}" for r in range(32)}
    for rd, rb in mov_pairs[:3]:
        sim[rd] = sim[rb]
    v_base = next(((lo >> 16) & 0xFF) for lo, _ in pk_secs[0][1] if (lo & 0xFFF) == 0x981)
    assert (sim[v_base], sim[v_base + 1], sim[v_base + 2], sim[v_base + 3]) == (
        f"init_{v_base + 1}", f"init_{v_base}", f"init_{v_base + 2}", f"init_{v_base + 3}"
    ), sim

    # #2467: strict type checker rejects f32/int mixing & preserves i32 signedness
    for bad in (
        "kernel[32, 32] t1(global f32* o, f32 f) { stg32(o, f32_as_u32(2 * f)); }",
        "kernel[32, 32] t2(global f32* o, f32 f) { stg32(o, f32_as_u32(f + 1)); }",
        "kernel[32, 32] t3(global f32* o, f32 f, u32 u) { stg32(o, f32_as_u32(f + u)); }",
        "kernel[32, 32] t4(global f32* o) { reg f32 x = 1; stg32(o, f32_as_u32(x)); }",
        "kernel[32, 32] t5(global u32* o, u32 u) { stg32(o, u * 0.5f); }",
        "kernel[32, 32] t6(global u32* o, u32 u) { if (u < 0.5f) { stg32(o, u); } }",
        "kernel[32, 32] t7(global u32* o, f32 f) { if (f < 1) { stg32(o, 1); } }",
        "kernel[32, 32] t8(global u32* o, f32 f, u32 u) { reg u32 v = u > 0 ? f : u; stg32(o, v); }",
    ):
        expect_error(bad, "E_TYPE")
    i32_cmp_src = """
    kernel[32, 32] i32_sub_cmp(global u32* o, i32 a, i32 b) {
        if ((a - b) < 0) { stg32(o, 1); }
    }
    """
    ic_secs, _ = compile_src(i32_cmp_src, filename="i32cmp.skl2")
    isetps = [hi for lo, hi in ic_secs[0][1] if (lo & 0xFFFF) in (0x780C, 0x720C)]
    assert isetps and all((hi >> 9) & 1 == 1 for hi in isetps), f"expected signed ISETP (.S32 bit 9), got {[hex(h) for h in isetps]}"

    # #2468: shift range & vector / reg_array index bounds
    for bad in (
        "kernel[32, 32] sh1(global u32* o, u32 x) { stg32(o, x << 32); }",
        "kernel[32, 32] sh2(global u32* o, u32 x) { stg32(o, x >> -1); }",
        "kernel[32, 32] sh3(global u64* o, u64 x) { stg64(o, x << 64); }",
    ):
        expect_error(bad, "E_SHIFT_RANGE")
    for bad in (
        "kernel[32, 32] vi1(global u32* o, global u32* s) { reg u32x4 v = ldg128_stream(s); stg32(o, v[4]); }",
        "kernel[32, 32] vi2(global u32* o, global u32* s) { reg u32x4 v = ldg128_stream(s); stg32(o, v[-1]); }",
        "kernel[32, 32] vi3(global u32* o, global u32* s) { reg u32x2 v = ldg64_stream(s); stg32(o, v.w); }",
        "kernel[32, 32] vi4(global u32* o) { reg u32 a[2]; a[0] = 1; a[1] = 2; stg32(o, a[2]); }",
    ):
        expect_error(bad, "E_VEC_INDEX")

    # #2469: while/for && and || short-circuit (branch BEFORE RHS load!)
    sc_src = """
    kernel[32, 32] sc_while(global u32* dst, global u32* src, u32 n) {
        reg u32 i = 0;
        while (i < n && ldg32_stream(ptr_add(src, i, 4)) != 0) {
            i += 1;
        }
        stg32(dst, i);
    }
    """
    sc_secs, _ = compile_src(sc_src, filename="sc.skl2")
    bras = [i for i, (lo, _) in enumerate(sc_secs[0][1]) if (lo & 0xFFF) == 0x947]
    ldgs = [i for i, (lo, _) in enumerate(sc_secs[0][1]) if (lo & 0xFFF) == 0x981]
    assert bras and ldgs and bras[0] < ldgs[0], f"while(a && load) must branch before LDG: bras={bras} ldgs={ldgs}"

    # #2470: E_CONST_SHADOW, E_DUP_DEF, E_REDECL
    expect_error("const N = 4;\nkernel[32, 32] cs(global u32* o) { reg u32 N = 1; stg32(o, N); }", "E_CONST_SHADOW")
    expect_error("kernel[32, 32] dup(global u32* o) { stg32(o, 1); }\nkernel[32, 32] dup(global u32* o) { stg32(o, 2); }", "E_DUP_DEF")
    expect_error("macro m(p) { stg32(p, 1); }\nmacro m(p) { stg32(p, 2); }\nkernel[32, 32] k(global u32* o) { m(o); }", "E_DUP_DEF")
    expect_error("kernel[32, 32] rd(global u32* o) { reg u32 x = 1; reg u32 x = 2; stg32(o, x); }", "E_REDECL")

    # #2471: const-folded if stays block-scoped (does not overwrite outer variable)
    cf_src = """
    const N = 4;
    kernel[32, 32] cf_scope(global u32* o) {
        reg u32 v = 1;
        if (N == 4) { reg u32 v = 2; stg32(o, v); }
        stg32(ptr_add(o, 1, 4), v);
    }
    """
    cf_secs, _ = compile_src(cf_src, filename="cf.skl2")
    stgs = [((lo >> 32) & 0xFF) for lo, _ in cf_secs[0][1] if (lo & 0xFFF) == 0x986]
    assert len(stgs) == 2 and stgs[0] != stgs[1], f"const-folded if overwrote outer reg v: stg regs={stgs}"

    # #2472: macro hygiene rejects free variables
    expect_error(
        """
        macro inner(p) { stg32(p, t); }
        macro outer(p) { reg u32 t = 99; inner(p); stg32(p, t); }
        kernel[32, 32] k(global u32* o) { reg u32 t = 7; outer(o); stg32(o, t); }
        """,
        "E_MACRO_HYGIENE",
    )

    # #2473: intrinsic argument counts & unknown attributes
    expect_error("kernel[32, 32] bad_ac1(global u32* o) { stg32(o); }", "E_ARG_COUNT")
    expect_error("kernel[32, 32] bad_ac2(global u32* o) { stg32(o, tid_x(1)); }", "E_ARG_COUNT")
    expect_error("@bogus\nkernel[32, 32] bad_at(global u32* o) { stg32(o, 1); }", "E_ATTR")

    # #2474: semantic errors carry file:line
    for bad, code in (
        ("kernel[32, 32] e1(global u32* o) { stg32(o, missing_var); }", "E_UNDEF"),
        ("kernel[32, 32] e2(global u32* o) { stg32(o, bogus_fn(1)); }", "E_INTRINSIC"),
        ("kernel[32, 32] e3(global u32* o, u32 n) { n = 1; stg32(o, n); }", "E_ASSIGN_PARAM"),
        ("kernel[32, 32] e4(global u32* o, u32 n) { stg32(o, !n); }", "E_UNSUPPORTED_OP"),
        ("kernel[32, 32] e5(global u32* o, u32 n) { stg32(o, n / 3); }", "E_INT_DIV"),
        ("kernel[32, 32] e6(global u32* o) { break; stg32(o, 1); }", "E_BREAK"),
        ("macro rec(p) { rec(p); }\nkernel[32, 32] e7(global u32* o) { rec(o); }", "E_MACRO_RECURSION"),
    ):
        ln, _, _, err_txt = expect_error(bad, code)
        assert "neg_test.skl2:" in err_txt and ln >= 1, err_txt

    # #2477: PDL lint catches atomg_max_u32 and macro-hidden PDL without @pdl
    expect_error(
        """
        @pdl
        kernel[32, 32] pdl_amax(global u32* o, u32 n) {
            reg u32 old = atomg_max_u32(o, n);
            acqbulk();
            stg32(o, old);
            preexit();
        }
        """,
        "E_PDL_HAZARD",
    )
    expect_error(
        """
        macro wait_then(p, v) { acqbulk(); stg32(p, v); preexit(); }
        kernel[32, 32] pdl_hidden(global u32* o, u32 n) {
            stg32(o, n);
            wait_then(o, n);
        }
        """,
        "E_PDL_HAZARD",
    )

    # #2478: lockfile hashes consts/macros/templates/instantiations/kernels bidirectionally
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        lk_src = td / "lk.skl2"
        lk_json = td / "lk.json"
        lk_src.write_text("const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\n", encoding="utf-8")
        rl = run_skl2c(["lock", str(lk_src), "-o", str(lk_json)])
        assert rl.returncode == 0, rl.stderr
        lk = json.loads(lk_json.read_text(encoding="utf-8"))
        assert "K" in lk["consts"] and "m" in lk["macros"] and "lk" in lk["kernels"]
        rv = run_skl2c(["--verify-lock", str(lk_json), "--check", str(lk_src)])
        assert rv.returncode == 0, rv.stderr
        for tampered in (
            "const K = 8;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\n",
            "const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 2); }\n",
            "const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\nkernel[32, 32] extra(global u32* o) { stg32(o, 1); }\n",
        ):
            lk_src.write_text(tampered, encoding="utf-8")
            rv_bad = run_skl2c(["--verify-lock", str(lk_json), "--check", str(lk_src)])
            assert rv_bad.returncode != 0 and "error[E_LOCK_MISMATCH]:" in rv_bad.stderr, rv_bad.stderr

    # #2479: policy expressions reject floats, ternaries, and unknown variables
    for bad_pol in (
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when batch > 0.5 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when (batch > 4 ? 1 : 0) == 1 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when bacth <= 8 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
    ):
        expect_error(bad_pol, "E_POLICY_EXPR")

    # #2481: head_codec default is consistently FP8_E4M3 in resolve_models
    with tempfile.TemporaryDirectory() as tmp:
        hc_p = pathlib.Path(tmp) / "hc.skl2"
        hc_p.write_text("model hc_default { hidden = 4096; }\n", encoding="utf-8")
        res_hc = run_skl2c(["--model", "hc_default", str(hc_p)])
        assert res_hc.returncode == 0, res_hc.stderr
        plan_hc = json.loads(res_hc.stdout)
        assert "head.certified_fp8_e4m3" in plan_hc["models"]["hc_default"]["kernels"], plan_hc["models"]["hc_default"]["kernels"]


def test_loop_condition_short_circuit():
    src = """
kernel[128, 32] k_loop_sc(global u32* arr, global u32* out, u32 last, u32 target) {
    reg u32 i = 0;
    while (i < last && ldg32_persist(ptr_add(arr, i + 1, 4)) == target) {
        i = i + 1;
    }
    reg u32 acc = i;
    for (reg u32 j = 0; j < last && ldg32_persist(ptr_add(arr, j + 1, 4)) == target; j += 1) {
        acc = acc + 1;
    }
    if (tid_x() == 0) { stg32(out, acc); }
}
"""
    prog = dump_ir_src(src, filename="loop_sc.skl2")
    body = prog["kernels"][0]["body"]
    whiles = [st for st in body if st[0] == "while"]
    fors = [st for st in body if st[0] == "for"]
    assert len(whiles) == 1 and len(fors) == 1, (whiles, fors)
    # Neither loop header may directly evaluate the RHS load inside &&:
    assert whiles[0][1] == ["int", 1], whiles[0][1]
    assert fors[0][5] == ["int", 1], fors[0][5]
    # Both loops must guard the RHS ldg32_persist inside a nested `if (i < last)` before `if (__sc == 0) { break; }`:
    for loop_body in (whiles[0][2], fors[0][7]):
        assert loop_body[0][0] == "decl" and loop_body[0][3].startswith("__sc_"), loop_body[0]
        assert loop_body[1][0] == "if" and loop_body[1][1][0] == "bin" and loop_body[1][1][1] == "<", loop_body[1]
        assert loop_body[2][0] == "if" and loop_body[2][2][0][0] == "break", loop_body[2]
    sections, cubin = compile_src(src, filename="loop_sc.skl2")
    assert len(sections) == 1 and cubin[:4] == b"\x7fELF"


def test_assignment_widths_unset_registers_and_constant_rules():
    k = "kernel[32, 16] t"
    for bad in (
        k + "(global u32* o, u32 x) { reg u32x4 v = x; stg128(o, v); }",
        k + "(global u32* o, u64 y) { reg u32 lo = y; stg32(o, lo); }",
        k + "(global u64* o, f32 f) { reg u64 w = f; stg64(o, w); }",
    ):
        expect_error(bad, "E_TYPE")
    for bad in (
        k + "(global u32* o) { reg u32 x; stg32(o, x); }",
        k + "(global u32* o) { reg u32 x; x += 1; stg32(o, x); }",
        k + "(global u32* o, u32 n) { reg u32 x; for (reg u32 i = 0; i < n; i += 1) { stg32(o, x); x = i; } }",
        k + "(global u32* o, u32 a) { reg u32 r[2]; r[0] = a; stg32(o, r[0] + r[1]); }",
    ):
        expect_error(bad, "E_UNINIT")
    ln, _, msg, err_txt = expect_error(k + "(global u32* o, u32 a) {\n\n  reg u32 r[2]; r[0] = a; stg32(o, r[0] + r[1]); }", "E_UNINIT")
    assert ln == 3 and "r[1]" in msg, err_txt
    for good in (
        k + "(global u64* o, u32 x) { reg u64 w = x; stg64(o, w); }",
        k + "(global u32* o, u64 y) { reg u32 lo = u64_lo(y); stg32(o, lo); }",
        k + "(global u32* o, u32 a) { reg u32 x; x = a + 1; stg32(o, x); }",
        k + "(global u32* o, u32 a) { reg u32 x; if (a > 3) { x = a; stg32(o, a); } else { x = 0; stg32(o, 0); } stg32(o, x); }",
        k + "(global u32* o, u32 a) { reg u32x4 v; v.x = a; v.y = a; v.z = a; v.w = a; stg128(o, v); }",
        k + "(global u32* o, u32 a) { reg u32 r[4]; unroll (i = 0..4) { r[i] = a + i; } stg32(o, r[0] + r[3]); }",
        "macro inc(x, out) { out = x + 1; }\n" + k + "(global u32* o, u32 a) { reg u32 y; inc(a, y); stg32(o, y); }",
        k + "(global u32* o, u32 y) { reg u32 b = (~0 == 0xFFFFFFFF); stg32(o, b + y); }",
    ):
        sections, _ = compile_src(good)
        assert len(sections) == 1
    folded = "const C = -7 / 2;\nconst D = 7 / -2;\nconst E = 7 / 2;\nconst F = -8 / 2;\n" + k + "(global u32* o) { stg32(o, C + D + E + F); }"
    consts = dump_ir_src(folded, filename="fold_test.skl2")["consts"]
    assert (consts["C"], consts["D"], consts["E"], consts["F"]) == (-3, -3, 3, -4), consts
    for bad in (
        "const Z = 4 / 0;\n" + k + "(global u32* o) { stg32(o, Z); }",
        "const B = (~0 == 0xFFFFFFFF);\n" + k + "(global u32* o) { stg32(o, B); }",
        k + "(global u32* o) { if constexpr (0xFFFFFFFF > -1) { stg32(o, 1); } }",
    ):
        expect_error(bad, "E_CONST")


def test_accuracy_invariants():
    math_src = (SKL2_DIR / "stdlib" / "math.skl2").read_text(encoding="utf-8")
    m_rope = re.search(r"macro g4_rope_pair_scaled_f32\([^\)]*\)\s*\{([^}]*)\}", math_src, re.S)
    assert m_rope and "_s_lo = lo" in m_rope.group(1) and "_s_hi = hi" in m_rope.group(1), "g4_rope_pair_scaled_f32 must snapshot lo/hi before writing out_lo"
    m_mul = re.search(r"macro u64_mul_lo_parts\([^\)]*\)\s*\{([^}]*)\}", math_src, re.S)
    assert m_mul and "_s_alo = a_lo" in m_mul.group(1) and "_s_ahi = a_hi" in m_mul.group(1), "u64_mul_lo_parts must snapshot a_lo/a_hi before writing out_lo"
    sm_src = (SKL2_DIR / "kernels" / "stage_mem.skl2").read_text(encoding="utf-8")
    assert "ptr_add(payload, loc_lo * head_dim" not in sm_src, "ngram_gather_tpl must use 64-bit nested ptr_add(ptr_add(...)) to avoid 32-bit overflow"
    assert "ptr_add(scale, loc_lo * (head_dim >> 5)" not in sm_src, "ngram_gather_tpl scale load must use 64-bit nested ptr_add"
    nr_src = (SKL2_DIR / "kernels" / "norm_rope.skl2").read_text(encoding="utf-8")
    assert "(lds32(red, 0) + lds32(red, 2)) + (lds32(red, 1) + lds32(red, 3))" in nr_src, "k3_fold_l2_norm_128 must match k3_kda_prep_finish_128 (0+2)+(1+3) sum order"
    assert "(lds32(red, 4) + lds32(red, 6)) + (lds32(red, 5) + lds32(red, 7))" in nr_src, "k3_fold_l2_norm_128 key norm must match (0+2)+(1+3) sum order"


def test_audit_f1_skl2_hardening():
    k = "kernel[32, 32] t"
    for bad in (
        k + "(global u32* o, global u32* p) { reg u32 x = ldg128_stream(p); stg32(o, x); }",
        k + "(global u32* o, u32 x) { stg128(o, x); }",
        k + "(global u32* o, global u32* p) { reg u32x4 v = ldg128_stream(p); stg256(o, v); }",
        k + "(global u32* o, u32 x) { shared u32 s[8]; sts128(s, 0, x); stg32(o, lds32(s, 0)); }",
        k + "(global u32* o, global u32* p) { reg u32x2 v = ldg64_stream(p); reg u32x2 h = hi_u32x2(v); stg64(o, h); }",
    ):
        expect_error(bad, "E_TYPE")

    expect_error(
        k + "(global u32* o, global u32* s, u64 n) { reg u32 acc = 0; pipeline for (reg u64 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(s, i, 4)); acc = acc + v; } stg32(o, acc); }",
        "E_PIPELINE_SHAPE",
    )
    expect_error(k + "(global u32* o) { reg u32 y = y + 1; stg32(o, y); }", "E_UNDEF")
    expect_error(k + "(global u32* o, blob[16385, 8] b) { stg32(o, param_u32(b, 0)); }", "E_ELF")

    pipe_src = """
kernel[32, 40] pipe_cond(global u32* o, global u32* s, u32 n, u32 flag) {
    reg u32 acc = 0;
    pipeline for (reg u32 i = 0; i < n; i += 1) {
        reg u32 v = ldg32_stream(ptr_add(s, i, 4));
        if (flag != 0) { acc = acc + v; }
    }
    stg32(o, acc);
}
"""
    secs, _ = compile_src(pipe_src)
    insns = secs[0][1]
    waits_45 = [idx for idx, (lo, hi) in enumerate(insns) if ((hi >> 52) & 0x30) != 0]
    assert len(waits_45) >= 4, f"expected unconditional SB4/SB5 waits in pipelined phases+epilogues, got {waits_45}"
    for wi in waits_45:
        lo, _ = insns[wi]
        assert ((lo >> 12) & 0xF) == 7, f"SB4/SB5 wait at insn {wi} must be unpredicated"

    u8_src = """
kernel[32, 32] u8_params(global u32* o, u8 a, u8 b, u16 c, u16 d) {
    stg32(o, a + b + c + d);
}
"""
    secs, _ = compile_src(u8_src)
    insns = secs[0][1]
    ldc_offs = [((lo >> 40) & 0xFFFF) * 4 for lo, _ in insns if (lo & 0xFFFF) == 0x7B82]
    assert all((off & 3) == 0 for off in ldc_offs), ldc_offs
    lop3_imms = [(lo >> 32) & 0xFFFFFFFF for lo, _ in insns if (lo & 0xFFFF) == 0x7812]
    assert lop3_imms.count(0xFF) == 2 and lop3_imms.count(0xFFFF) == 1, lop3_imms

    cl_src = """@cluster(2, 1, 1)
kernel[32, 32] cl_lds_addr(global u32* o) {
    shared u32 s[32];
    reg u32 b = smem_base(s);
    sts32_addr(b, tid_x());
    barrier();
    stg32(ptr_add(o, tid_x(), 4), lds32_addr(b));
}
"""
    secs, _ = compile_src(cl_src)
    lds_ur = [(lo >> 32) & 0xFF for lo, _ in secs[0][1] if (lo & 0xFFFF) == 0x7984]
    assert lds_ur and all(u == 8 for u in lds_ur), f"@cluster lds*_addr must use UR8 (ur_cga), got {lds_ur}"

    gt_src = """
kernel[32, 32] gt_order(global u64* o, global u32* dst, u32 v) {
    reg u64 t0 = globaltimer_u64();
    stg32(dst, v);
    reg u64 t1 = globaltimer_u64();
    stg64(o, t1 - t0);
}
"""
    secs, _ = compile_src(gt_src)
    insns = secs[0][1]
    gts = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x7805]
    gt_srs = [((insns[i][1] >> 8) & 0xFF) for i in gts]
    stgs = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x986]
    assert gt_srs == [0x53, 0x52, 0x53, 0x53, 0x52, 0x53], (gts, gt_srs)
    assert any(gts[2] < s < gts[3] for s in stgs), (gts, stgs)

    shadow_src = """
kernel[32, 32] shadow_ok(global u32* o, u32 a) {
    reg u32 x = a;
    if (a > 0) { reg u32 x = x + 1; stg32(o, x); }
}
"""
    assert len(compile_src(shadow_src)[0]) == 1

    i32_src = """
kernel[32, 32] i32_ptr(global u32* o, i32 d) {
    stg32(ptr_add(o, d, 4), 7);
}
"""
    secs, _ = compile_src(i32_src)
    assert any((lo & 0xFFFF) in (0x7819, 0x7899) and (hi & 0x0001FF00) == 0x00011400 and ((lo >> 32) & 0xFF) == 31 for lo, hi in secs[0][1]), "i32 ptr_add must sign-extend via SHF/USHF.R.S32.HI 31"

    meta_src = """
const A = (0 && (1 / 0));
const B = (1 || (1 / 0));
const C = (0x8000000000000000 > 0);
const D = (0x8000000000000000 >> 1);
const E = ((~0x8000000000000000) == 0x7FFFFFFFFFFFFFFF);
kernel[32, 32] m_ok(global u32* o) { stg32(o, A + B + C + E + ((D == 0x4000000000000000) ? 1 : 0)); }
"""
    consts = dump_ir_src(meta_src, filename="meta_lazy.skl2")["consts"]
    assert (consts["A"], consts["B"], consts["C"], consts["D"], consts["E"]) == (0, 1, 1, 0x4000000000000000, 1), consts

    hmma_src = """
kernel[32, 48] hmma_cf(global f32* o, u32 n) {
    reg u32x4 a = pack_u32x4(0, 0, 0, 0);
    reg u32x2 b = pack_u32x2(0, 0);
    reg f32x4 c = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
    for (reg u32 i = 0; i < n; i += 1) {
        c = hmma16816_bf16(a, b, c);
    }
    stg32(o, f32_as_u32(c[0]));
}
"""
    secs, _ = compile_src(hmma_src)
    insns = secs[0][1]
    hmm = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x723C]
    assert len(hmm) == 1
    h_idx = hmm[0]
    bra_idx = next(i for i in range(h_idx + 1, len(insns)) if (insns[i][0] & 0xFFF) == 0x947)
    cyc = sum((insns[j][1] >> 41) & 0xF for j in range(h_idx, bra_idx + 1))
    assert cyc >= 28, f"cross-branch HMMA drain insufficient: {cyc} cycles"

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        emb_h = td / "emb.h"
        out_c = td / "out.cubin"
        res = run_skl2c([
            "--arch", "sm_121a", "--primitive", "std.allreduce@latest",
            "--fallback-include", "dummy.h", "--emit-embedded-h", str(emb_h), "-o", str(out_c),
        ])
        assert res.returncode == 0, res.stderr
        assert out_c.exists() and out_c.stat().st_size > 0, "early fallback return must not skip -o cubin"


def test_audit_c_compiler_fixes():
    cas_src = """
kernel[32, 32] cas_disp(global u64* o, u64 cmp, u64 val) {
    reg u64 r0 = atomg_cas_u64(ptr_add(o, -8, 1), cmp, val);
    reg u64 r1 = atomg_cas_u64(ptr_add(o, 40000, 1), cmp, val);
    stg64(o, r0 + r1);
}
"""
    secs, _ = compile_src(cas_src)
    cas_insns = [(lo, hi) for lo, hi in secs[0][1] if (lo & 0xFFF) == 0x3A9]
    assert len(cas_insns) == 2, cas_insns
    assert (cas_insns[0][0] >> 56) == 0 and ((cas_insns[0][0] >> 40) & 0xFFFF) == 0xFFF8, hex(cas_insns[0][0])
    assert (cas_insns[1][0] >> 56) == 0 and ((cas_insns[1][0] >> 40) & 0xFFFF) == 0, hex(cas_insns[1][0])

    gt_cond_src = """
kernel[32, 32] gt_cond(global u64* o, u32 flag) {
    if (flag != 0) { stg64(o, globaltimer_u64()); }
}
"""
    secs, _ = compile_src(gt_cond_src)
    gt_srs = [((hi >> 8) & 0xFF) for lo, hi in secs[0][1] if (lo & 0xFFFF) == 0x7805]
    assert gt_srs == [0x53, 0x52, 0x53], gt_srs

    qmma_src = """
kernel[32, 64] qmma_ur_haz(global f32* o) {
    reg u32x4 a = pack_u32x4(0, 0, 0, 0);
    reg u32x2 b = pack_u32x2(0, 0);
    reg f32x4 c = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
    reg u32 sa = 0; reg u32 sb = 0;
    c = qmma_mxf8_e4m3(a, b, c, sa, sb, 1, 0);
    c = qmma_mxf8_e4m3(a, b, c, sa, sb, 2, 1);
    stg32(o, f32_as_u32(c[0]));
}
"""
    secs, _ = compile_src(qmma_src)
    insns = secs[0][1]
    umovs = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x7882]
    qmmas = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x747A]
    assert len(umovs) == 2 and len(qmmas) == 2, (umovs, qmmas)
    umov_urs = [(insns[i][0] >> 16) & 0xFF for i in umovs]
    assert umov_urs == [6, 9] and umovs[1] < qmmas[0], (umov_urs, umovs, qmmas)
    raw0 = sum((insns[j][1] >> 41) & 0xF for j in range(umovs[0], qmmas[0]))
    raw1 = sum((insns[j][1] >> 41) & 0xF for j in range(umovs[1], qmmas[1]))
    assert raw0 >= 9 and raw1 >= 9, f"UR->PIPE_MMA RAW stall too short: {raw0}, {raw1}"

    pipe_shfl_src = """
kernel[32, 48] pipe_shfl(global u32* o, global u32* s, u32 n) {
    reg u32 acc = 0;
    pipeline for (reg u32 i = 0; i < n; i += 1) {
        reg u32 v = ldg32_stream(ptr_add(s, i, 4));
        acc = acc + ballot(v != 0);
    }
    stg32(o, acc);
}
"""
    secs, _ = compile_src(pipe_shfl_src)
    insns = secs[0][1]
    ws_waits = [((hi >> 52) & 0x30) for lo, hi in insns if (lo & 0xFFFF) == 0x7948]
    assert ws_waits and all(w == 0 for w in ws_waits), f"interior WARPSYNC must not wait on SB4/SB5: {ws_waits}"
    pend_waits = [((hi >> 52) & 0x30) for lo, hi in insns if ((lo >> 12) & 0xF) == 7]
    assert any(w == 0x30 for w in pend_waits), f"warp-uniform PEND must drain SB4/SB5 (0x30): {pend_waits}"
    secs_div, _ = compile_src(pipe_shfl_src.replace("reg u32 i = 0; i < n; i += 1", "reg u32 i = lane_id(); i < n; i += 32"))
    bsync_waits = [((hi >> 52) & 0x30) for lo, hi in secs_div[0][1] if (lo & 0xFFFF) == 0x7941]
    assert any(w == 0x30 for w in bsync_waits), f"divergent PEND BSYNC must drain SB4/SB5 (0x30): {bsync_waits}"

    div_src = """
const MIN64 = (-9223372036854775807 - 1);
const Q = (MIN64 / -1);
const WIDE = (0xFFFFFFFF80000000u | 0u);
kernel[32, 32] const_ok(global u64* o) { stg64(o, WIDE); stg64(ptr_add(o, 8, 1), Q); }
"""
    assert len(compile_src(div_src)[0]) == 1
    expect_error("kernel[32, 32] bad_sh0(global u32* o) { shared u32 s[0]; stg32(o, lds32(s, 0)); }", "E_SHARED")
    expect_error("kernel[32, 32] bad_sh_big(global u32* o) { shared u32 s[40000]; stg32(o, lds32(s, 0)); }", "E_SHARED")

    expect_error(
        "kernel[32, 32] pdl_if_cas(global u64* o) { if (atomg_cas_u64(o, 0, 1) == 0) {} acqbulk(); preexit(); }",
        "E_PDL_HAZARD",
    )
    expect_error(
        "kernel[32, 32] pdl_while_cas(global u64* o) { while (atomg_cas_u64(o, 0, 1) != 0) {} acqbulk(); preexit(); }",
        "E_PDL_HAZARD",
    )
    zpred_src = """
kernel[32, 48] zpred_war(global u32* g, u32 n) {
    shared u32 s[64];
    reg u32 b = smem_base(s);
    ldgsts128_z(b, ptr_add(g, 0, 16), 0 < n);
    ldgsts128_z(b + 16, ptr_add(g, 1, 16), 1 < n);
    ldgsts128_z(b + 32, ptr_add(g, 2, 16), 2 < n);
    ldgsts128_z(b + 48, ptr_add(g, 3, 16), 3 < n);
    ldgsts128_z(b + 64, ptr_add(g, 4, 16), 4 < n);
    ldgdepbar();
    depbar_le(0);
    stg32(g, lds32(s, 0));
}
"""
    secs, _ = compile_src(zpred_src)
    insns = secs[0][1]
    ldgsts_p1 = [i for i, (lo, hi) in enumerate(insns) if (lo & 0xFFF) == 0xFAE and ((hi >> 23) & 7) == 1]
    isetp_p1 = [i for i, (lo, hi) in enumerate(insns) if (lo & 0xFFFF) in (0x720C, 0x780C) and ((hi >> 17) & 7) == 1]
    assert len(ldgsts_p1) >= 2 and len(isetp_p1) >= 2, (ldgsts_p1, isetp_p1)
    next_write = next(i for i in isetp_p1 if i > ldgsts_p1[0])
    pwar_cyc = sum((insns[j][1] >> 41) & 0xF for j in range(ldgsts_p1[0], next_write))
    assert pwar_cyc >= 6, f"ldgsts128_z P1 WAR stall too short: {pwar_cyc}"

    ws_src = """
kernel[32, 32] ws_smem(global u32* o, u32 v) {
    shared u32 s[32];
    sts32(s, lane_id(), v);
    warpsync();
    stg32(ptr_add(o, lane_id(), 4), lds32(s, lane_id() ^ 1));
}
"""
    secs, _ = compile_src(ws_src)
    assert any((lo & 0xFFFF) == 0x7948 for lo, _ in secs[0][1])
    expect_error(
        "macro in2(x, o) { o = x + x; } macro out2(y, o) { in2(y, o); } "
        "kernel[32, 32] k(global u32* p) { reg u32 o = 0; out2(ldg32_stream(p), o); stg32(p, o); }",
        "E_MACRO_MULTI_EVAL",
    )
    expect_error(
        "macro lp(x, n, o) { for (reg u32 i = 0; i < n; i += 1) { o = o + x; } } "
        "kernel[32, 32] k(global u32* p, u32 n) { reg u32 o = 0; lp(ldg32_stream(p), n, o); stg32(p, o); }",
        "E_MACRO_MULTI_EVAL",
    )
    expect_error(
        "kernel[32, 32] bad_pipe(global u32* p, u32 n) { reg u32 idx = 0; reg u32 a = 0; "
        "pipeline for (reg u32 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(p, idx, 4)); idx = v; a = a + v; } "
        "stg32(p, a); }",
        "E_PIPELINE_SHAPE",
    )
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        src_f = td / "tiny.skl2"
        emb_h = td / "tiny.h"
        bnd_f = td / "tiny.skl2bin"
        src_f.write_text("kernel[32, 32] tk(global u32* o) { stg32(o, 1); }\n", encoding="utf-8")
        res = run_skl2c(["--arch", "sm121a", "--prefix", "TinySkl2", "--emit-header", str(emb_h), "--emit-bundle", str(bnd_f), str(src_f)])
        assert res.returncode == 0, res.stderr
        htxt = emb_h.read_text(encoding="utf-8")
        assert 'SparkNvrmBundleAcquireEmbedded("TinySkl2", "sm_121a"' in htxt
        assert "SparkNvrmBundleRelease(" in htxt
        assert "#define TINYSKL2_LAUNCH(" in htxt
        assert bnd_f.read_bytes()[16:32].split(b"\x00", 1)[0] == b"sm_121a"


def test_codegen_perf_optimizations():
    fuse_src = """
kernel[32, 32] fuse3(global u32* o, u32 a, u32 b, u32 c) {
    stg32(o, (a + b) + c);
    stg32(ptr_add(o, 1, 4), (a * b) + c);
    stg32(ptr_add(o, 2, 4), (a & b) | c);
}
"""
    secs, _ = compile_src(fuse_src)
    insns = secs[0][1]
    iadd3s = [(lo, hi) for lo, hi in insns if (lo & 0xFFF) in (0x210, 0x290)]
    imads = [(lo, hi) for lo, hi in insns if (lo & 0xFFFF) in (0x7224, 0x72A4)]
    lop3s = [(lo, hi) for lo, hi in insns if (lo & 0xFFFF) in (0x7212, 0x7292)]
    assert len(iadd3s) == 1 and (iadd3s[0][1] & 0xFF) != 0xFF, iadd3s
    assert len(imads) == 1 and (imads[0][1] & 0xFF) != 0xFF, imads
    assert len(lop3s) == 1 and (lop3s[0][1] & 0xFF) != 0xFF and ((lop3s[0][1] >> 8) & 0xFF) == 0xF8, lop3s

    ifconv_src = """
kernel[32, 48] if_conv_tie(global u32* oi, global u32* ov, f32 cand, u32 ci, f32 best, u32 bi) {
    reg f32 bv = best;
    reg u32 bk = bi;
    if (cand > bv) { bv = cand; bk = ci; }
    else if (cand == bv) { if (ci < bk) { bk = ci; } }
    stg32(oi, bk);
    stg32(ov, f32_as_u32(bv));
}
"""
    secs, _ = compile_src(ifconv_src)
    insns = secs[0][1]
    body = insns[:next(i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x94D)]
    assert not any((lo & 0xFFFF) in (0x7945, 0x7941) or (lo & 0xFFF) == 0x947 for lo, _ in body)
    assert sum(1 for lo, _ in body if (lo & 0xFFFF) == 0x7207) == 4

    dce_src = """
kernel[32, 32] dce_alias(global u32* o, f32 a, f32 b, u32 x) {
    reg f32 r = 0.0f;
    reg u32 alias = x;
    r = a + b;
    stg32(o, f32_as_u32(r) + alias);
}
"""
    secs, _ = compile_src(dce_src)
    insns = secs[0][1]
    assert not any((lo & 0xFFF) in (0x802, 0x202) for lo, _ in insns), insns

    qmma_loop_src = """
kernel[32, 64] qmma_hoist(global f32* o, u32 n) {
    reg u32x4 a = pack_u32x4(0, 0, 0, 0);
    reg u32x2 b = pack_u32x2(0, 0);
    reg f32x4 c = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
    reg u32 sa = 0; reg u32 sb = 0;
    for (reg u32 i = 0; i < n; i += 1) {
        c = qmma_mxf8_e4m3(a, b, c, sa, sb, 1, 0);
        c = qmma_mxf8_e4m3(a, b, c, sa, sb, 1, 0);
    }
    stg32(o, f32_as_u32(c[0]));
}
"""
    secs, _ = compile_src(qmma_loop_src)
    insns = secs[0][1]
    assert sum(1 for lo, _ in insns if (lo & 0xFFFF) == 0x7882) == 1

    ieee_src = """
kernel[32, 32] ieee_exact(global u32* o, f32 x, f32 y, f32 z) {
    stg32(o, f32_as_u32((x * y) + z));
    stg32(ptr_add(o, 1, 4), f32_as_u32(-0.0f));
}
"""
    secs, _ = compile_src(ieee_src)
    insns = secs[0][1]
    assert not any((lo & 0xFFF) == 0x223 for lo, _ in insns)
    assert any((lo & 0xFFF) == 0x802 and ((lo >> 32) & 0xFFFFFFFF) == 0x80000000 for lo, _ in insns)

    r2_pack_hmma = """
kernel[32, 32] hmma_zero_alias(global u32* o, global u32* pa) {
    reg u32x4 a = ldg128_stream(pa);
    reg u32x2 b = pack_u32x2(a[0], a[1]);
    reg f32x4 c = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
    c = hmma16816_bf16(a, b, c);
    stg32(o, f32_as_u32(c[0]));
}
"""
    secs, _ = compile_src(r2_pack_hmma)
    insns = secs[0][1]
    hmmas = [(lo, hi) for lo, hi in insns if (lo & 0xFFFF) == 0x723C]
    assert len(hmmas) == 1 and (hmmas[0][1] & 0xFF) == 0xFF, hmmas
    assert not any((lo & 0xFFF) in (0x802, 0x202) for lo, _ in insns), insns

    r2_bf16_shf = """
kernel[32, 32] bf16_round_shf(global u32* o, f32 x, u32 u) {
    reg f32 r = bf16_lo(f32_to_bf16(x));
    stg32(o, f32_as_u32(r) ^ ((u & 0xFFFF) << 16));
}
"""
    secs, _ = compile_src(r2_bf16_shf)
    insns = secs[0][1]
    f2fps = [lo for lo, _ in insns if (lo & 0xFFFF) == 0x723E]
    assert len(f2fps) == 1 and ((f2fps[0] >> 32) & 0xFF) == 0xFF, f2fps
    assert sum(1 for lo, _ in insns if (lo & 0xFFFF) in (0x7819, 0x7899)) == 1
    assert not any((lo & 0xFFFF) in (0x7812, 0x7892) and ((lo >> 32) & 0xFFFFFFFF) == 0xFFFF for lo, _ in insns)

    r2_pdl_cval = """@pdl
kernel[32, 32] pdl_early_cval(global u32* o, u32 idx, u32 n) {
    acqbulk();
    if (idx >= n) { preexit(); return; }
    reg u32 dv = 64;
    reg u32 q = 0;
    if ((dv & (dv - 1)) == 0) { q = idx >> ctz(dv); }
    else { q = f32_as_u32(rcp(u32_to_f32(dv))); }
    stg32(o, q);
    preexit();
}
"""
    secs, _ = compile_src(r2_pdl_cval)
    insns = secs[0][1]
    assert not any((lo & 0xFFFF) in (0x7945, 0x7941, 0x7308) for lo, _ in insns), insns

    r2_hoist_loop = """
kernel[32, 32] hoist_loop_consts(global u32* o, u32 n, f32 x) {
    reg f32 s = x;
    for (reg u32 i = 0; i < n; i += 1) {
        s = fma(-s, maxf(s, -88.0f), 1.0f);
    }
    stg32(o, f32_as_u32(s));
}
"""
    secs, _ = compile_src(r2_hoist_loop)
    insns = secs[0][1]
    ffma_pc = next(i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x223)
    movi_pcs = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x7802 and ((lo >> 32) & 0xFFFFFFFF) in (0x3F800000, 0xC2B00000)]
    assert len(movi_pcs) == 2 and all(pc < ffma_pc for pc in movi_pcs), (movi_pcs, ffma_pc)
    assert not any((lo & 0xFFFF) in (0x7945, 0x7941) for lo, _ in insns)
    assert not any((lo & 0xFFFF) == 0x7918 and ((hi >> 52) & 0x3F) != 0 for lo, hi in insns)

    r3_rdma_prefetch_overlap = """
kernel[64, 40] rdma_prefetch_overlap(global u32* o, global u32* w_ptr, global u64* flag_p, u64 expect) {
    reg u32x4 w = ldg128_stream(ptr_add(w_ptr, tid_x(), 16));
    if (tid_x() < 32) {
        while (ldg64_acq_sys(flag_p) != expect) {
            nanosleep(64);
        }
    }
    stg32(ptr_add(o, tid_x(), 4), w.x + w.y + w.z + w.w);
}
"""
    secs, _ = compile_src(r3_rdma_prefetch_overlap)
    raw_insns = secs[0][1]
    exit_pc = next(i for i, (lo, _) in enumerate(raw_insns) if (lo & 0xFFF) == 0x94D)
    insns = raw_insns[:exit_pc + 1]
    assert not any((lo & 0xFFFF) in (0x7945, 0x7941) for lo, _ in insns), "warp-uniform split + poll loop must elide BSSY/BSYNC"
    ldg128_pc = next(i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x981)
    sb_w = (insns[ldg128_pc][1] >> 46) & 7
    assert sb_w < 6, f"expected scoreboard on ldg128_stream, got {sb_w}"
    back_bras = [i for i, (lo, hi) in enumerate(insns) if (lo & 0xFFF) == 0x947 and (hi & 0x3FFFF) == 0x3FFFF]
    assert len(back_bras) == 1, back_bras
    assert any((lo & 0xFFFF) == 0x795D for lo, _ in insns[ldg128_pc:back_bras[0]]), "expected NANOSLEEP inside poll loop"
    early_waits = [i for i in range(ldg128_pc + 1, back_bras[0] + 1) if ((insns[i][1] >> 52) & (1 << sb_w)) != 0]
    assert not early_waits, f"ldg128_stream SB{sb_w} waited prematurely inside if/RDMA poll loop at PCs {early_waits}"
    post_waits = [i for i in range(back_bras[0] + 1, len(insns)) if ((insns[i][1] >> 52) & (1 << sb_w)) != 0]
    assert post_waits, f"ldg128_stream SB{sb_w} must be waited when w is consumed after poll loop"

    r3_div_guards = """
kernel[32, 32] div_if_and_break(global u32* o, global u32* s, u32 n) {
    reg u32 acc = 0;
    if (lane_id() < 4) { acc = ldg32_stream(ptr_add(s, lane_id(), 4)) + 1; }
    for (reg u32 i = 0; i < n; i += 1) {
        if (lane_id() == i) { break; }
        acc += 1;
    }
    stg32(ptr_add(o, lane_id(), 4), acc);
}
"""
    secs, _ = compile_src(r3_div_guards)
    insns = secs[0][1]
    assert sum(1 for lo, _ in insns if (lo & 0xFFFF) == 0x7945) == 2, "divergent if + divergent-break loop must keep BSSY"
    assert sum(1 for lo, _ in insns if (lo & 0xFFFF) == 0x7941) == 2, "divergent if + divergent-break loop must keep BSYNC"

    for stages, want_wrs, want_mask in ((3, {3, 4, 5}, 0x38), (4, {2, 3, 4, 5}, 0x3C)):
        p_src = f"""
kernel[32, 48] pipe_k{stages}(global u32* o, global u32* s, u32 n) {{
    reg u32 acc = 0;
    pipeline({stages}) for (reg u32 i = 0; i < n; i += 1) {{
        reg u32 v = ldg32_stream(ptr_add(s, i, 4));
        acc = acc + (v ^ i);
    }}
    stg32(o, acc);
}}
"""
        secs, _ = compile_src(p_src)
        insns = secs[0][1]
        ldg_wrs = {((hi >> 46) & 7) for lo, hi in insns if (lo & 0xFFF) == 0x981}
        assert ldg_wrs == want_wrs, f"pipeline({stages}) expected wr {want_wrs}, got {ldg_wrs}"
        pend_waits = [((hi >> 52) & want_mask) for lo, hi in insns if ((lo >> 12) & 0xF) == 7]
        assert any(w == want_mask for w in pend_waits), f"pipeline({stages}) PEND must drain {hex(want_mask)}: {pend_waits}"
        secs_div, _ = compile_src(p_src.replace("reg u32 i = 0; i < n; i += 1", "reg u32 i = lane_id(); i < n; i += 32"))
        bs_waits = [((hi >> 52) & want_mask) for lo, hi in secs_div[0][1] if (lo & 0xFFFF) == 0x7941]
        assert any(w == want_mask for w in bs_waits), f"pipeline({stages}) BSYNC must drain {hex(want_mask)}: {bs_waits}"
    expect_error(
        "kernel[32, 32] bad_p1(global u32* p, u32 n) { reg u32 a = 0; pipeline(1) for (reg u32 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(p, i, 4)); a += v; } stg32(p, a); }",
        "E_CONST",
    )
    expect_error(
        "kernel[32, 32] bad_p5(global u32* p, u32 n) { reg u32 a = 0; pipeline(5) for (reg u32 i = 0; i < n; i += 1) { reg u32 v = ldg32_stream(ptr_add(p, i, 4)); a += v; } stg32(p, a); }",
        "E_CONST",
    )

    self_mod_src = """
kernel[32, 32] self_mod_no_double_fold(global u32* o, u32 d, u32 r, u32 c) {
    reg u32 x = ldg32_stream(o);
    x = x * d;
    reg u32 y = x + r;
    reg u32 s = ldg32_stream(ptr_add(o, 1, 4));
    s = s << 6;
    reg u32 z = s * 64 + c;
    reg u32 k = ldg32_stream(ptr_add(o, 2, 4));
    k += 1;
    reg u32 w = r + k;
    stg32(o, y ^ z ^ w);
}
"""
    secs, _ = compile_src(self_mod_src)
    insns = secs[0][1]
    imad_r_ops = [(lo, hi) for lo, hi in insns if (lo & 0xFFFF) == 0x7224]
    assert len(imad_r_ops) == 1, f"self-modifying x = x * d must not fold into second IMAD: {len(imad_r_ops)}"
    imad_i_imms = [(lo >> 32) & 0xFFFFFFFF for lo, _ in insns if (lo & 0xFFFF) == 0x7824]
    assert imad_i_imms == [64], f"self-modifying s = s << 6 must not fold into IMAD * 4096: {imad_i_imms}"
    iadd3_i_imms = [(lo >> 32) & 0xFFFFFFFF for lo, _ in insns if (lo & 0xFFFF) == 0x7810]
    assert iadd3_i_imms.count(1) == 1, f"self-modifying k += 1 must not fold +1 into r + k: {iadd3_i_imms}"

    warp_store_src = """
kernel[32, 32] warp_store_drain(global u32* o, u32 x) {
    shared u32 s[4];
    reg u32 lane = lane_id();
    if (lane == 0) {
        reg u32 y = ldg32_stream(o);
        sts32(s, 0, 0);
        sts32(s, 1, x ^ y);
    }
    reg u32 m0 = ballot(0);
    reg u32 v = lds32(s, 1);
    stg32_sys(ptr_add(o, lane, 4), v ^ m0);
    reg u32 m1 = ballot(0);
    if (lane == 0) {
        stg32_sys(ptr_add(o, 32, 4), m1);
    }
}
"""
    secs, _ = compile_src(warp_store_src)
    insns = secs[0][1]
    sts_rds = [((hi >> 49) & 7) for lo, hi in insns if (lo & 0xFFF) in (0x388, 0x988)]
    assert len(sts_rds) >= 2 and all(rd < 6 for rd in sts_rds), f"every STS including STS [0x0], RZ must assign rd < 6: {sts_rds}"
    rd_bit = 1 << sts_rds[0]
    bsync_waits = [((hi >> 52) & 0x3F) for lo, hi in insns if (lo & 0xFFFF) == 0x7941]
    ws_waits = [((hi >> 52) & 0x3F) for lo, hi in insns if (lo & 0xFFFF) == 0x7948]
    assert any((w & rd_bit) != 0 for w in bsync_waits), f"BSYNC after divergent STS must drain store rd bit {hex(rd_bit)}: {bsync_waits}"
    assert any((w & rd_bit) != 0 for w in ws_waits), f"WARPSYNC.ALL (ballot) after STG must drain store rd bit {hex(rd_bit)}: {ws_waits}"


def test_issues_2528_to_2538_regressions():
    for bad_parse in (
        "use",
        "use foo.",
        "use foo::",
        "use 123;",
        'use "str";',
        "use {;",
        "use foo@123;",
        "primitive",
        "model",
        "model M@v1 extends",
        "concept {",
        "@",
    ):
        expect_error(bad_parse, "E_SYNTAX")

    shfl64_src = """
kernel[32, 32] shfl64_no_lane_clobber(global u64* out, u64 v_in, u32 lane_in) {
    reg u32 lane = lane_in & 31;
    reg u64 res = u64_pack(lane, 0);
    res = shfl_idx_u64(v_in, lane);
    reg u64 x = shfl_xor_u64(res, 1);
    stg64(out, x);
}
"""
    secs, _ = compile_src(shfl64_src)
    shfl_ops = [(lo, hi) for lo, hi in secs[0][1] if (lo & 0xFFF) in (0x589, 0xF89)]
    assert len(shfl_ops) == 4, f"expected 4 SHFL ops (2 idx + 2 bfly), got {len(shfl_ops)}"
    d0 = (shfl_ops[0][0] >> 16) & 0xFF
    c0 = (shfl_ops[0][0] >> 32) & 0xFF
    d1 = (shfl_ops[1][0] >> 16) & 0xFF
    b1 = (shfl_ops[1][0] >> 24) & 0xFF
    c1 = (shfl_ops[1][0] >> 32) & 0xFF
    assert c0 == c1 and d0 != c1 and d0 != b1 and d0 != d1, f"shfl_idx_u64 clobbered lane/hi reg: d0={d0} d1={d1} b1={b1} lane={c1}"
    xd0 = (shfl_ops[2][0] >> 16) & 0xFF
    xb1 = (shfl_ops[3][0] >> 24) & 0xFF
    assert xd0 != xb1, f"shfl_xor_u64 clobbered hi source reg: xd0={xd0} xb1={xb1}"

    scope_arr_src = """
kernel[32, 32] reg_arr_scoped(global u32* out, u32 cond, u32 v) {
    reg u32 x[2];
    x[0] = v + 10;
    x[1] = v + 20;
    reg u32 s = 0;
    if (cond != 0) {
        reg u32x4 x = ldg128_stream(out);
        s = x[0] + x[3];
    } else {
        reg u32 x[4];
        x[0] = 1;
        x[1] = 2;
        x[2] = 3;
        x[3] = 4;
        s = x[0] + x[1] + x[2] + x[3];
    }
    stg32(out, s + x[0] + x[1]);
}
"""
    secs, _ = compile_src(scope_arr_src)
    assert len(secs) == 1
    expect_error(
        "kernel[32, 32] bad_disjoint_oob(global u32* o, u32 c) { if (c != 0) { reg u32 x[2]; x[0] = 1; x[1] = 2; stg32(o, x[2]); } else { reg u32 x[4]; unroll (k = 0..4) { x[k] = k; } stg32(o, x[3]); } }",
        "E_VEC_INDEX",
    )

    meta_src = """
const MIN64 = -9223372036854775808;
const IS_NEG = (MIN64 < 0) ? 11 : 22;
const U64_NOT_NEG = (-9223372036854775808u < 0) ? 11 : 22;
const UMAX_POS_FLOAT = ((0xFFFFFFFFFFFFFFFFu + 0.0) > 1.0e19) ? 33 : 44;
kernel[32, 32] meta_check(global u32* o) {
    stg32(o, IS_NEG * 10000 + U64_NOT_NEG * 100 + UMAX_POS_FLOAT);
}
"""
    with tempfile.TemporaryDirectory() as td:
        Path = pathlib.Path
        mp = Path(td) / "meta.skl2"
        mp.write_text(meta_src, encoding="utf-8")
        r_ir = run_skl2c(["--dump-ir", "-", str(mp)])
        assert r_ir.returncode == 0, r_ir.stderr
        ir = json.loads(r_ir.stdout)
        assert ir["consts"]["IS_NEG"] == 11, ir["consts"]
        assert ir["consts"]["U64_NOT_NEG"] == 22, ir["consts"]
        assert ir["consts"]["UMAX_POS_FLOAT"] == 33, ir["consts"]

        hdr_model = Path(td) / "hdr_model.skl2"
        hdr_model.write_text(
            """
primitive p.test@v1 {
    concept = test_con;
    variant v_a { kernel = k_hdr; bytes = 8589934592; neg = -1; u64m = 0xFFFFFFFFFFFFFFFFu; min64 = -9223372036854775808; }
    policy { default => v_a; }
}
primitive p.ver@v1 { concept = ver_con; variant v1k { kernel = k_hdr; tag_v = 1; } policy { default => v1k; } }
primitive p.ver@v4294967296 { concept = ver_con; variant vbig { kernel = k_hdr; tag_v = 2; } policy { default => vbig; } }
model MTest@v1 {
    mask64 = 0xFFFFFFFFFFFFFFFFu;
    neg_one = -1;
    min_i64 = -9223372036854775808;
    big_u64 = 8589934592;
    bundle_select = ["[]k]_hdr", "[!]z]*", "!a*a*a*a*a*a*a*a*a*a*a*a*b"];
}
kernel[32, 32] k_hdr(global u32* o) { stg32(o, 1); }
kernel[32, 32] aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaac(global u32* o) { stg32(o, 2); }
""",
            encoding="utf-8",
        )
        ch_path = Path(td) / "mtest.h"
        pol_path = Path(td) / "pol.h"
        bnd_path = Path(td) / "mtest.skl2bin"
        t0 = time.monotonic()
        r_m = run_skl2c(["--model", "MTest", "--emit-c-header", str(ch_path), "--emit-bundle", str(bnd_path), str(hdr_model)])
        assert r_m.returncode == 0, r_m.stderr
        assert time.monotonic() - t0 < 5.0
        r_p = run_skl2c(["--primitive", "p.test@v1", "--emit-policy-h", str(pol_path), str(hdr_model)])
        assert r_p.returncode == 0, r_p.stderr
        pol_ver = Path(td) / "pol_ver.h"
        r_pv = run_skl2c(["--primitive", "p.ver@latest", "--emit-policy-h", str(pol_ver), str(hdr_model)])
        assert r_pv.returncode == 0, r_pv.stderr
        ch_txt = ch_path.read_text(encoding="utf-8")
        assert "#define SKL2_MTEST_MASK64 18446744073709551615ull\n" in ch_txt, ch_txt
        assert "#define SKL2_MTEST_NEG_ONE -1\n" in ch_txt, ch_txt
        assert "#define SKL2_MTEST_MIN_I64 (-9223372036854775807ll - 1ll)\n" in ch_txt, ch_txt
        assert "#define SKL2_MTEST_BIG_U64 8589934592ull\n" in ch_txt, ch_txt
        pol_ver_txt = pol_ver.read_text(encoding="utf-8")
        assert '#define SKL2_VER_CON_VERSION "v4294967296"' in pol_ver_txt, pol_ver_txt
        assert "#define SKL2_VER_CON_TAG_V 2u" in pol_ver_txt, pol_ver_txt
        c_check = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude", "-fsyntax-only", "-x", "c", str(ch_path)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert c_check.returncode == 0, c_check.stderr

        cli_bin = ROOT / "build" / "sparkpipe_cli"
        if cli_bin.exists():
            ok_v = subprocess.run([str(cli_bin), "verify-bundle", str(bnd_path)], capture_output=True, text=True)
            assert ok_v.returncode == 0, ok_v.stderr
            tampered = bytearray(bnd_path.read_bytes())
            tampered[32] ^= 1
            tamp_path = Path(td) / "tampered_hdr.skl2bin"
            tamp_path.write_bytes(bytes(tampered))
            bad_v = subprocess.run([str(cli_bin), "verify-bundle", str(tamp_path)], capture_output=True, text=True)
            assert bad_v.returncode != 0, "verify-bundle must reject header tampering"

        coll_src = Path(td) / "coll.skl2"
        coll_src.write_text("kernel[32, 32] k1(global u32* o) { stg32(o, 1); }\nkernel[32, 32] k2(global u32* o) { stg32(o, 2); }\n", encoding="utf-8")
        r_coll = run_skl2c(["--rename", "k1=foo$bar", "--rename", "k2=foo_bar", "--emit-header", str(Path(td) / "emb.h"), str(coll_src)])
        assert r_coll.returncode != 0 and "E_DUP_DEF" in r_coll.stderr, r_coll.stderr

        bad_ver = Path(td) / "bad_ver.skl2"
        bad_ver.write_text("primitive p@v99999999999999999999999999 { concept = c; variant a { kernel = k; } policy { default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }\n", encoding="utf-8")
        r_bver = run_skl2c(["--primitive", "p@latest", "--emit-policy-h", str(Path(td) / "bv.h"), str(bad_ver)])
        assert r_bver.returncode != 0 and "E_VERSION" in r_bver.stderr, r_bver.stderr

        lib_a = Path(td) / "lib_a.skl2"
        lib_b = Path(td) / "lib_b.skl2"
        lib_a.write_text("@export macro m_imp(o) { stg32(o, 7); }\n", encoding="utf-8")
        os.link(lib_a, lib_b)
        imp_main = Path(td) / "imp_main.skl2"
        imp_main.write_text('import "lib_a.skl2";\nimport "./lib_b.skl2";\nkernel[32, 32] k_imp(global u32* o) { m_imp(o); }\n', encoding="utf-8")
        r_imp = run_skl2c(["--check", str(imp_main)])
        assert r_imp.returncode == 0, r_imp.stderr
        long_imp = Path(td) / "long_imp.skl2"
        long_path_str = "a" * 4100 + ".skl2"
        long_imp.write_text(f'import "{long_path_str}";\nkernel[32, 32] k(global u32* o) {{ stg32(o, 1); }}\n', encoding="utf-8")
        r_limp = run_skl2c(["--check", str(long_imp)])
        assert r_limp.returncode != 0 and "E_IMPORT" in r_limp.stderr, r_limp.stderr

    expect_error("kernel[32, 32] k(global u32* p) { shared u32 s[8]; ldgsts128(s, -1, p); barrier(); stg32(p, lds32(s, 0)); }", "E_CONST")
    expect_error("kernel[32, 32] k(global u32* p) { shared u32 s[4]; ldgsts128(s, 1, p); barrier(); stg32(p, lds32(s, 0)); }", "E_CONST")
    expect_error("kernel[32, 32] k(global u32* p) { shared u32 s[2]; ldgsts128(s, 0, p); barrier(); stg32(p, lds32(s, 0)); }", "E_CONST")
    secs_ok, _ = compile_src("kernel[32, 32] k(global u32* p) { shared u32 s[4]; ldgsts128(s, 0, p); ldgdepbar(); depbar_le(0); barrier(); stg32(p, lds32(s, 0)); }")
    assert len(secs_ok) == 1

    expect_error("kernel[32, 32] k(global u32* p) { unroll (i = 0..0x8000000000000000) { stg32(p, 1); } }", "E_CONST")
    expect_error("kernel[32, 32] k(global u32* p) { unroll (i = 0..300) { stg32(p, i); } }", "E_COMPLEXITY")
    expect_error(
        "const N = 64;\nkernel[32, 32] k(global u32* p) { reg u32 s = 0; unroll (a = 0..N) { unroll (b = 0..N) { unroll (c = 0..8) { s += 1; } } } stg32(p, s); }",
        "E_COMPLEXITY",
    )

    with tempfile.TemporaryDirectory() as td:
        Path = pathlib.Path
        asan_c = Path(td) / "asan_longjmp.c"
        asan_bin = Path(td) / "asan_longjmp"
        asan_c.write_text(
            r"""
#include "skl2_common.h"
#include <assert.h>
static void run_fail_case(const char *src) {
    Skl2Arena a; skl2_arena_init(&a);
    Skl2Err err; memset(&err, 0, sizeof(err)); err.has_jmp = 1;
    if (setjmp(err.jmp) == 0) {
        Skl2Unit *u = skl2_parse_file(&a, &err, src, "mem.skl2");
        Skl2LoweredProg *p = skl2_lower_unit(&a, &err, u, NULL, NULL, 1);
        size_t n = 0u; Skl2KernelImage **imgs = sklc_compile_program(&a, &err, p, 1, &n);
        Skl2Buf cub; skl2_buf_init(&cub); sklc_build_cubin(&err, imgs, n, "bad_arch", &cub);
        assert(0 && "expected skl2_fail");
    }
    skl2_arena_free(&a);
}
int main(void) {
    const char *cases[] = {
        "/* unterminated",
        "use foo.",
        "kernel[32, 32] k(global u32* o) { reg u32 x = y; stg32(o, x); }",
        "kernel[32, 32] k(global u32* o) { reg u32 x; stg32(o, x); }",
        "kernel[32, 32] k(global u32* o) { shared u32 s[4]; ldgsts128(s, 1, o); stg32(o, lds32(s, 0)); }",
        "kernel[32, 32] k(global u32* o) { stg32(o, 1); }"
    };
    for (int it = 0; it < 50; ++it)
        for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i) run_fail_case(cases[i]);
    return 0;
}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                "cc", "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-I.", "-Iinclude", "-Iskl2/compiler_c",
                str(asan_c),
                "skl2/compiler_c/skl2_lex.c", "skl2/compiler_c/skl2_parse.c", "skl2/compiler_c/skl2_lower.c",
                "skl2/compiler_c/sklc_codegen.c", "skl2/compiler_c/sklc_elf.c", "skl2/compiler_c/sklc_isa_sm121.c",
                "src/spark_sha256.c", "-lm", "-o", str(asan_bin),
            ],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert comp.returncode == 0, comp.stderr
        run_asan = subprocess.run([str(asan_bin)], capture_output=True, text=True)
        assert run_asan.returncode == 0, run_asan.stderr


def sim_sm121_lane(insns, lane_id, cbank, gmem, smem=None):
    regs = [0] * 256
    uregs = [0] * 64
    preds = [False] * 8
    preds[7] = True
    upreds = [False] * 8
    upreds[7] = True

    def gr(r):
        return 0 if (r & 0xFF) == 0xFF else (regs[r & 0xFF] & 0xFFFFFFFF)

    def sr_wr(r, v):
        if (r & 0xFF) != 0xFF:
            regs[r & 0xFF] = v & 0xFFFFFFFF

    def ur(u):
        return 0 if (u & 0xFF) >= 63 else (uregs[u & 0x3F] & 0xFFFFFFFF)

    def ur_wr(u, v):
        if (u & 0xFF) < 63:
            uregs[u & 0x3F] = v & 0xFFFFFFFF

    def sxt(v, bits):
        m = 1 << (bits - 1)
        return ((v & ((1 << bits) - 1)) ^ m) - m

    pc = 0
    steps = 0
    while 0 <= pc < len(insns):
        steps += 1
        assert steps < 10000, f"SASS VM infinite loop at pc={pc}"
        lo, hi = insns[pc]
        opc12 = lo & 0xFFF
        opc16 = lo & 0xFFFF
        p_idx = (lo >> 12) & 7
        p_neg = ((lo >> 15) & 1) != 0
        p_ok = (not preds[p_idx]) if p_neg else preds[p_idx]
        up_ok = (not upreds[p_idx]) if p_neg else upreds[p_idx]
        rd = (lo >> 16) & 0xFF
        ra = (lo >> 24) & 0xFF
        op32 = (lo >> 32) & 0xFFFFFFFF
        rc = hi & 0xFF
        if opc16 in (0x7918, 0x7945, 0x7941, 0x782E, 0x782D, 0x7948, 0x798D, 0x7954, 0x7B1D, 0x7992, 0x798F):
            pc += 1
            continue
        if opc12 == 0x94D:
            if p_ok:
                break
            pc += 1
            continue
        if opc12 in (0x947, 0x547):
            bu_idx = ((lo >> 24) & 7) if opc12 == 0x547 else ((hi >> 23) & 7)
            bu_neg = (((lo >> 27) & 1) != 0) if opc12 == 0x547 else (((hi >> 26) & 1) != 0)
            bu_ok = (not upreds[bu_idx]) if bu_neg else upreds[bu_idx]
            if p_ok and bu_ok:
                off4 = ((lo >> 16) & 0xFF) | (((lo >> 34) & 0x3FFFFFFF) << 8) | ((hi & 0x3FFFF) << 38)
                delta = sxt(off4, 56) << 2
                pc += 1 + (delta // 16)
            else:
                pc += 1
            continue
        if opc16 == 0x7919:
            sr_id = (hi >> 8) & 0xFF
            sr_wr(rd, lane_id if sr_id in (0x00, 0x21) else 0)
        elif opc16 == 0x79C3:
            ur_wr(rd, 0)
        elif opc16 == 0x77AC:
            nw = 4 if (hi & 0xFF00) == 0x0C00 else (2 if (hi & 0xFF00) == 0x0A00 else 1)
            coff = sxt(((lo >> 39) & 0x3FFF) << 2, 16) & 0xFFFFFFFF
            assert (coff & (7 if nw >= 2 else 3)) == 0, f"misaligned LDCU.{nw * 32} at {coff:#x}"
            if coff + nw * 4 <= len(cbank):
                for k in range(nw):
                    ur_wr(rd + k, struct.unpack_from("<I", cbank, coff + 4 * k)[0])
        elif opc16 == 0x7882:
            ur_wr(rd, op32)
        elif opc16 == 0x7C82:
            ur_wr(rd, ur(op32 & 0xFF))
        elif opc12 == 0x2CA:
            if p_ok:
                ur_wr(rd, gr(ra))
        elif opc16 == 0x7291:
            ur_wr(rd, (ur(ra) + (ur(op32 & 0xFF) << ((hi >> 11) & 0x1F))) & 0xFFFFFFFF)
        elif opc12 in (0x290, 0x890):
            if up_ok:
                va = (-ur(ra) if ((hi >> 8) & 1) else ur(ra)) & 0xFFFFFFFF
                vb = (ur(op32 & 0xFF) if opc12 == 0x290 else op32) & 0xFFFFFFFF
                if opc12 == 0x290 and ((lo >> 63) & 1):
                    vb = (-vb) & 0xFFFFFFFF
                ur_wr(rd, (va + vb + ur(rc)) & 0xFFFFFFFF)
        elif opc16 in (0x788C, 0x728C):
            vb = ur(op32 & 0xFF) if opc16 == 0x728C else op32
            va = ur(ra)
            if (hi >> 9) & 1:
                va, vb = sxt(va, 32), sxt(vb, 32)
            cmp_op = (hi >> 12) & 7
            upd = (hi >> 17) & 7
            upreds[upd] = {1: va < vb, 2: va == vb, 3: va <= vb, 4: va > vb, 5: va != vb, 6: va >= vb}[cmp_op]
        elif opc16 in (0x78A4, 0x72A4):
            vb = ur(op32 & 0xFF) if opc16 == 0x72A4 else op32
            ur_wr(rd, (ur(ra) * vb + ur(rc)) & 0xFFFFFFFF)
        elif opc16 == 0x7899:
            sh = op32 & 31
            if (hi & 0x1000) != 0:
                cv = ur(rc)
                if (hi & 0x200) == 0 and (cv & 0x80000000):
                    ur_wr(rd, ((cv - 0x100000000) >> sh) & 0xFFFFFFFF)
                else:
                    ur_wr(rd, cv >> sh)
            else:
                ur_wr(rd, (ur(ra) << sh) & 0xFFFFFFFF)
        elif opc16 in (0x7892, 0x7292):
            vb = ur(op32 & 0xFF) if opc16 == 0x7292 else op32
            va, vc, lut = ur(ra), ur(rc), (hi >> 8) & 0xFF
            out = 0
            for b in range(8):
                t = va if (b & 4) else (~va & 0xFFFFFFFF)
                t &= vb if (b & 2) else (~vb & 0xFFFFFFFF)
                t &= vc if (b & 1) else (~vc & 0xFFFFFFFF)
                if (lut >> b) & 1:
                    out |= t
            ur_wr(rd, out)
        elif opc16 == 0x7B82:
            is64 = (hi & 0xFF00) == 0x0A00
            coff = (sxt(((lo >> 40) & 0x3FFF) << 2, 16) + gr(ra)) & 0xFFFFFFFF
            assert (coff & (7 if is64 else 3)) == 0, f"misaligned LDC.{64 if is64 else 32} at {coff:#x}"
            sr_wr(rd, struct.unpack_from("<I", cbank, coff)[0])
            if is64:
                sr_wr(rd + 1, struct.unpack_from("<I", cbank, coff + 4)[0])
        elif opc12 in (0x202, 0x802, 0xC02):
            if p_ok:
                sr_wr(rd, gr(op32 & 0xFF) if opc12 == 0x202 else (ur(op32 & 0xFF) if opc12 == 0xC02 else op32))
        elif opc12 in (0x210, 0x810):
            if p_ok:
                va = (-gr(ra) if ((hi >> 8) & 1) else gr(ra)) & 0xFFFFFFFF
                vb = (gr(op32 & 0xFF) if opc12 == 0x210 else op32) & 0xFFFFFFFF
                if opc12 == 0x210 and ((lo >> 63) & 1):
                    vb = (-vb) & 0xFFFFFFFF
                sr_wr(rd, (va + vb + gr(rc)) & 0xFFFFFFFF)
        elif opc16 == 0x7235:
            a64 = gr(ra) | (gr(ra + 1) << 32)
            rb = op32 & 0xFF
            b64 = gr(rb) | (gr(rb + 1) << 32)
            if (hi >> 8) & 1:
                a64 = -a64
            if (lo >> 63) & 1:
                b64 = -b64
            r64 = (a64 + b64) & 0xFFFFFFFFFFFFFFFF
            sr_wr(rd, r64 & 0xFFFFFFFF)
            sr_wr(rd + 1, r64 >> 32)
        elif opc16 in (0x7824, 0x7224):
            vb = gr(op32 & 0xFF) if opc16 == 0x7224 else op32
            sr_wr(rd, (gr(ra) * vb + gr(rc)) & 0xFFFFFFFF)
        elif opc16 in (0x7825, 0x7225):
            vb = gr(op32 & 0xFF) if opc16 == 0x7225 else op32
            c64 = 0 if rc == 0xFF else (gr(rc) | (gr(rc + 1) << 32))
            r64 = (gr(ra) * vb + c64) & 0xFFFFFFFFFFFFFFFF
            sr_wr(rd, r64 & 0xFFFFFFFF)
            sr_wr(rd + 1, r64 >> 32)
        elif opc16 in (0x7819, 0x7219):
            sh = (gr(op32 & 0xFF) if opc16 == 0x7219 else op32) & 31
            is_right = (hi & 0x1000) != 0
            is_hi = (hi & 0x10000) != 0
            if is_right:
                if is_hi:
                    cv = gr(rc)
                    if (hi & 0x200) == 0 and (cv & 0x80000000):
                        sr_wr(rd, ((cv - 0x100000000) >> sh) & 0xFFFFFFFF)
                    else:
                        sr_wr(rd, cv >> sh)
                else:
                    sr_wr(rd, ((gr(ra) >> sh) | (0 if sh == 0 else (gr(rc) << (32 - sh)))) & 0xFFFFFFFF)
            else:
                if is_hi:
                    sr_wr(rd, ((gr(rc) << sh) | (0 if sh == 0 else (gr(ra) >> (32 - sh)))) & 0xFFFFFFFF)
                else:
                    sr_wr(rd, (gr(ra) << sh) & 0xFFFFFFFF)
        elif opc16 in (0x7812, 0x7212):
            vb = gr(op32 & 0xFF) if opc16 == 0x7212 else op32
            va, vc, lut = gr(ra), gr(rc), (hi >> 8) & 0xFF
            out = 0
            for b in range(8):
                t = va if (b & 4) else (~va & 0xFFFFFFFF)
                t &= vb if (b & 2) else (~vb & 0xFFFFFFFF)
                t &= vc if (b & 1) else (~vc & 0xFFFFFFFF)
                if (lut >> b) & 1:
                    out |= t
            sr_wr(rd, out)
        elif opc16 == 0x7816:
            b8 = struct.pack("<II", gr(ra), gr(rc))
            sel = op32 & 0xFFFF
            out_b = bytearray(4)
            for j in range(4):
                c4 = (sel >> (j * 4)) & 0xF
                out_b[j] = b8[c4] if c4 < 8 else (0xFF if (b8[c4 & 7] & 0x80) else 0x00)
            sr_wr(rd, struct.unpack("<I", out_b)[0])
        elif opc16 in (0x780B, 0x720B):
            fa = struct.unpack("<f", struct.pack("<I", gr(ra)))[0]
            fb = struct.unpack("<f", struct.pack("<I", gr(op32 & 0xFF) if opc16 == 0x720B else op32))[0]
            cmp_op = (hi >> 12) & 0xF
            pd = (hi >> 17) & 7
            is_nan = (fa != fa) or (fb != fb)
            preds[pd] = bool(cmp_op & 8) if is_nan else bool(cmp_op & (1 if fa < fb else (2 if fa == fb else 4)))
        elif opc16 in (0x780C, 0x720C):
            vb = gr(op32 & 0xFF) if opc16 == 0x720C else op32
            va = gr(ra)
            if (hi >> 9) & 1:
                va, vb = sxt(va, 32), sxt(vb, 32)
            cmp_op = (hi >> 12) & 7
            pd = (hi >> 17) & 7
            preds[pd] = {1: va < vb, 2: va == vb, 3: va <= vb, 4: va > vb, 5: va != vb, 6: va >= vb}[cmp_op]
        elif opc16 in (0x7807, 0x7207):
            vb = gr(op32 & 0xFF) if opc16 == 0x7207 else op32
            sp = (hi >> 23) & 7
            cond = (not preds[sp]) if ((hi >> 26) & 1) else preds[sp]
            sr_wr(rd, gr(ra) if cond else vb)
        elif opc16 == 0x7209:
            ab = gr(ra) & (0x7FFFFFFF if ((hi >> 9) & 1) else 0xFFFFFFFF)
            bb = gr(op32 & 0xFF) & (0x7FFFFFFF if ((lo >> 62) & 1) else 0xFFFFFFFF)
            fa = struct.unpack("<f", struct.pack("<I", ab))[0]
            fb = struct.unpack("<f", struct.pack("<I", bb))[0]
            res = max(fa, fb) if ((hi >> 23) & 0xF) == 0xF else min(fa, fb)
            sr_wr(rd, struct.unpack("<I", struct.pack("<f", res))[0])
        elif opc12 in (0x221, 0x421):
            if p_ok:
                ab = gr(ra)
                if (hi >> 9) & 1:
                    ab &= 0x7FFFFFFF
                if (hi >> 8) & 1:
                    ab ^= 0x80000000
                bb = gr(op32 & 0xFF) if opc12 == 0x221 else op32
                if opc12 == 0x221 and ((lo >> 63) & 1):
                    bb ^= 0x80000000
                fa = struct.unpack("<f", struct.pack("<I", ab))[0]
                fb = struct.unpack("<f", struct.pack("<I", bb))[0]
                sr_wr(rd, struct.unpack("<I", struct.pack("<f", fa + fb))[0])
        elif opc12 in (0x223, 0x823):
            if p_ok:
                fa = struct.unpack("<f", struct.pack("<I", gr(ra)))[0]
                fb = struct.unpack("<f", struct.pack("<I", gr(op32 & 0xFF) if opc12 == 0x223 else op32))[0]
                fc = struct.unpack("<f", struct.pack("<I", gr(hi & 0xFF)))[0]
                sr_wr(rd, struct.unpack("<I", struct.pack("<f", fa * fb + fc))[0])
        elif opc12 in (0x220, 0x820):
            if p_ok:
                fa = struct.unpack("<f", struct.pack("<I", gr(ra)))[0]
                fb = struct.unpack("<f", struct.pack("<I", gr(op32 & 0xFF) if opc12 == 0x220 else op32))[0]
                sr_wr(rd, struct.unpack("<I", struct.pack("<f", fa * fb))[0])
        elif opc12 == 0x981:
            if p_ok:
                wb = hi & 0x1F00
                addr = ((gr(ra) | (gr(ra + 1) << 32)) + sxt(lo >> 40, 24)) & 0xFFFFFFFFFFFFFFFF
                if wb == 0x1100:
                    sr_wr(rd, gmem[addr])
                elif wb == 0x1500:
                    sr_wr(rd, struct.unpack_from("<H", gmem, addr)[0])
                else:
                    for w in range({0x1B00: 2, 0x1D00: 4}.get(wb, 1)):
                        sr_wr(rd + w, struct.unpack_from("<I", gmem, addr + w * 4)[0])
        elif opc12 == 0x986:
            if p_ok:
                nw = {0x1B00: 2, 0x1D00: 4}.get(hi & 0x1F00, 1)
                rval = (lo >> 32) & 0xFF
                addr = ((gr(ra) | (gr(ra + 1) << 32)) + sxt(lo >> 40, 24)) & 0xFFFFFFFFFFFFFFFF
                for w in range(nw):
                    struct.pack_into("<I", gmem, addr + w * 4, gr(rval + w))
        elif opc16 == 0x7245:
            sr_wr(rd, struct.unpack("<I", struct.pack("<f", float(gr(op32 & 0xFF))))[0])
        elif opc16 == 0x7308:
            fv = struct.unpack("<f", struct.pack("<I", gr(op32 & 0xFF)))[0]
            rv = float("inf") if fv == 0.0 else (1.0 / fv)
            sr_wr(rd, struct.unpack("<I", struct.pack("<f", rv))[0])
        elif opc16 == 0x7301:
            sr_wr(rd, int(f"{gr(op32 & 0xFF):032b}"[::-1], 2))
        elif opc16 == 0x7309:
            sr_wr(rd, bin(gr(op32 & 0xFF)).count("1"))
        elif opc16 == 0x723E and (hi & 0xFFFFFFFF) == 0x000010FF:
            f2bf16 = lambda w: 0x7FC0 if (w & 0x7FFFFFFF) > 0x7F800000 else (((w + 0x7FFF + ((w >> 16) & 1)) >> 16) & 0xFFFF)
            sr_wr(rd, (f2bf16(gr(ra)) << 16) | f2bf16(gr(op32 & 0xFF)))
        elif opc16 == 0x7984:
            if p_ok:
                nw = {0x0A00: 2, 0x0C00: 4}.get(hi & 0x0F00, 1)
                saddr = (gr(ra) + sxt(lo >> 40, 24)) & 0xFFFFFFFF
                for w in range(nw):
                    sr_wr(rd + w, struct.unpack_from("<I", smem, saddr + w * 4)[0])
        elif opc12 in (0x388, 0x988):
            if p_ok:
                nw = {0x0A00: 2, 0x0C00: 4}.get(hi & 0x0F00, 1)
                rval = (lo >> 32) & 0xFF
                saddr = (gr(ra) + sxt(lo >> 40, 24)) & 0xFFFFFFFF
                for w in range(nw):
                    struct.pack_into("<I", smem, saddr + w * 4, gr(rval + w))
        elif opc16 == 0x7300:
            v = gr(op32 & 0xFF)
            sr_wr(rd, 0xFFFFFFFF if v == 0 else (32 - v.bit_length()))
        else:
            raise AssertionError(f"unhandled SASS op at pc={pc}: lo={lo:#x} hi={hi:#x}")
        pc += 1


def test_issues_2506_2507_2508():
    coll_txt = (SKL2_DIR / "kernels" / "collective.skl2").read_text(encoding="utf-8")
    assert "mesh_u32_divmod" not in coll_txt and "u32_divmod(" in coll_txt

    with tempfile.TemporaryDirectory() as td:
        abi_skl = pathlib.Path(td) / "abi_test.skl2"
        abi_hdr = pathlib.Path(td) / "abi_test_embedded.h"
        abi_skl.write_text(
            "kernel[128, 32] k_abi(global u32* p, u32 n, u64 stride, blob[128, 64] tmap) {\n"
            "    if (tid_x() < n) { stg32(ptr_add(p, tid_x(), 4), u64_lo(stride) + param_u32(tmap, 0)); }\n"
            "}\n"
            "kernel[32, 16] k_zero() { return; }\n",
            encoding="utf-8",
        )
        r_hdr = run_skl2c(["--arch", "sm_121a", "--prefix", "AbiTest", "--emit-header", str(abi_hdr), str(abi_skl)])
        assert r_hdr.returncode == 0, r_hdr.stderr

        c_src = pathlib.Path(td) / "host_abi.c"
        c_src.write_text(
            f'#include "sparkpipe/spark_gpu.h"\n#include "{abi_hdr}"\n'
            "SparkGpuError test_ok(const void *p, uint32_t n, uint64_t st, const uint8_t (*tm)[128], uint32_t dyn, SparkGpuStream s) {\n"
            "    const SparkGpuArg ga[4] = { SG_P(p), SG_U32(n), SG_U64(st), SG_V_ALIGN(*tm, 64u) };\n"
            "    (void)AbiTest_k_abi(1u, 1u, 1u, 0u, 0u, s, p, n, st, *tm);\n"
            "    (void)AbiTest_k_zero(1u, 1u, 1u, 0u, 0u, s);\n"
            "    (void)AbiTestLaunchArgs(dyn, 1u, 1u, 1u, 128u, 0u, 0u, s, ga, 4u);\n"
            "    return ABITEST_LAUNCH(ABITEST_k_abi, 1u, 1u, 1u, 128u, 0u, 0u, s, SG_P(p), SG_U32(n), SG_U64(st), SG_V_ALIGN(*tm, 64u));\n"
            "}\n"
            "#if BAD_CASE == 1\n"
            "SparkGpuError b1(const void *p, uint32_t n, SparkGpuStream s) { return ABITEST_LAUNCH(ABITEST_k_abi, 1u, 1u, 1u, 128u, 0u, 0u, s, SG_P(p), SG_U32(n)); }\n"
            "#elif BAD_CASE == 2\n"
            "SparkGpuError b2(const void *p, uint64_t n, uint64_t st, const uint8_t (*tm)[128], SparkGpuStream s) { return ABITEST_LAUNCH(ABITEST_k_abi, 1u, 1u, 1u, 128u, 0u, 0u, s, SG_P(p), SG_U64(n), SG_U64(st), SG_V_ALIGN(*tm, 64u)); }\n"
            "#elif BAD_CASE == 3\n"
            "SparkGpuError b3(const void *p, uint32_t n, uint64_t st, const uint8_t (*tm)[128], SparkGpuStream s) { return ABITEST_LAUNCH(ABITEST_k_abi, 1u, 1u, 1u, 128u, 0u, 0u, s, SG_P(p), SG_U32(n), SG_U64(st), SG_V_ALIGN(*tm, 8u)); }\n"
            "#elif BAD_CASE == 4\n"
            "SparkGpuError b4(SparkGpuStream s) { return ABITEST_LAUNCH(ABITEST_k_zero, 1u, 1u, 1u, 32u, 0u, 0u, s, SG_U32(1u)); }\n"
            "#elif BAD_CASE == 5\n"
            "SparkGpuError b5(SparkGpuStream s) { return AbiTestLaunchArgs(99u, 1u, 1u, 1u, 32u, 0u, 0u, s, 0, 0u); }\n"
            "#endif\n",
            encoding="utf-8",
        )
        cc_base = ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I.", "-Iinclude", "-c", str(c_src), "-o", "/dev/null"]
        ok_res = subprocess.run(cc_base, cwd=ROOT, capture_output=True, text=True)
        assert ok_res.returncode == 0, ok_res.stderr
        for bad_id, exp_sym in ((1, "SparkGpuAbiCountFail"), (2, "SparkGpuAbiParamFail"), (3, "SparkGpuAbiParamFail"), (4, "SparkGpuAbiCountFail"), (5, "SparkGpuAbiIdFail")):
            bad_res = subprocess.run([*cc_base, f"-DBAD_CASE={bad_id}"], cwd=ROOT, capture_output=True, text=True)
            assert bad_res.returncode != 0 and exp_sym in bad_res.stderr, (bad_id, bad_res.returncode, bad_res.stderr)

        reg_skl = pathlib.Path(td) / "reg_compact.skl2"
        reg_cub = pathlib.Path(td) / "reg_compact.cubin"
        reg_man = pathlib.Path(td) / "reg_compact.manifest"
        reg_skl.write_text(
            "kernel[256, 96] k_compact(global u32* src, global u32* dst, u32 n, u32 salt) {\n"
            "    reg u32 tid = tid_x();\n"
            "    reg u32 acc = salt ^ 0x13579BDF;\n"
            "    for (reg u32 i = tid; i < n; i += 32) {\n"
            "        reg u32 v = ldg32_stream(ptr_add(src, i, 4));\n"
            "        if ((i & 1) != 0) {\n"
            "            reg u32 zext = (v << 12) >> 12;\n"
            "            reg u32 t1 = (zext + 0x13579BDF) ^ (i * 5);\n"
            "            acc = acc + t1;\n"
            "        } else {\n"
            "            reg u32 t2 = (v ^ 0x2468ACE1) + (i * 3);\n"
            "            acc = acc ^ t2;\n"
            "        }\n"
            "    }\n"
            "    reg u64 out_p = ptr_add(dst, mul_wide_u32(tid, 4), 1);\n"
            "    stg32(out_p, acc);\n"
            "}\n",
            encoding="utf-8",
        )
        r_reg = run_skl2c(["--arch", "sm_121a", str(reg_skl), "-o", str(reg_cub), "--manifest", str(reg_man)])
        assert r_reg.returncode == 0, r_reg.stderr
        m_reg = re.search(r"^kernel k_compact short k_compact registers (\d+)\b", reg_man.read_text(encoding="utf-8"), re.M)
        assert m_reg is not None
        used_regs = int(m_reg.group(1))
        assert 16 <= used_regs <= 28, f"expected compacted registers <= 28 (6 CTAs/SM on SM121), got {used_regs}"
        blob = reg_cub.read_bytes()
        sections = list(cubin_code(blob))
        insns = sections[0][1]
        assert misaligned_wide_operands(insns) == []

        n_elems, salt = 96, 0xA5A55A5A
        src_vals = [((i * 2654435761) + 17) & 0xFFFFFFFF for i in range(n_elems)]
        gmem = bytearray(4096)
        src_off, dst_off = 256, 1024
        for i, v in enumerate(src_vals):
            struct.pack_into("<I", gmem, src_off + i * 4, v)
        cbank = bytearray(0x400)
        struct.pack_into("<QQII", cbank, 0x380, src_off, dst_off, n_elems, salt)
        for lane in range(32):
            sim_sm121_lane(insns, lane, cbank, gmem)
        for lane in range(32):
            acc = (salt ^ 0x13579BDF) & 0xFFFFFFFF
            for i in range(lane, n_elems, 32):
                v = src_vals[i]
                if i & 1:
                    zext = v & 0x000FFFFF
                    t1 = ((zext + 0x13579BDF) & 0xFFFFFFFF) ^ ((i * 5) & 0xFFFFFFFF)
                    acc = (acc + t1) & 0xFFFFFFFF
                else:
                    t2 = ((v ^ 0x2468ACE1) + ((i * 3) & 0xFFFFFFFF)) & 0xFFFFFFFF
                    acc = (acc ^ t2) & 0xFFFFFFFF
            got = struct.unpack_from("<I", gmem, dst_off + lane * 4)[0]
            assert got == acc, f"SASS VM lane {lane} mismatch: got {got:#x} expected {acc:#x}"


def test_cycle3_compiler_optimizations():
    u_meta = """
const TOP_POS = ((1u << 63) > 0) ? 1 : 0;
const SHR_TOP = (((1u << 63) >> 1) == 0x4000000000000000) ? 1 : 0;
const SHR_ONE = (1u << 63) >> 63;
const MUL_BIG = ((0xFFFFFFFFu * 0xFFFFFFFFu) > 0x7FFFFFFFFFFFFFFF) ? 1 : 0;
const ADD_BIG = ((0x7FFFFFFFFFFFFFFFu + 1) > 0) ? 1 : 0;
const NEG_HEX = (-0x10 < 0) ? 1 : 0;
kernel[32, 24] k_umeta(global u32* o, u32 x) {
    reg u32 acc = x & ~0xFFu;
    unroll (k = 0..SHR_ONE) { acc += k + 1; }
    stg32(o, acc + TOP_POS * 16 + SHR_TOP * 8 + MUL_BIG * 4 + ADD_BIG * 2 + NEG_HEX);
}
"""
    ir_u = dump_ir_src(u_meta)
    assert ir_u["consts"]["TOP_POS"] == 1 and ir_u["consts"]["SHR_TOP"] == 1, ir_u["consts"]
    assert ir_u["consts"]["SHR_ONE"] == 1 and ir_u["consts"]["MUL_BIG"] == 1 and ir_u["consts"]["ADD_BIG"] == 1, ir_u["consts"]
    assert ir_u["consts"]["NEG_HEX"] == 1, ir_u["consts"]
    secs_u, _ = compile_src(u_meta)
    gmem_u = bytearray(256)
    cb_u = bytearray(0x400)
    struct.pack_into("<QI", cb_u, 0x380, 64, 0x123456AB)
    sim_sm121_lane(secs_u[0][1], 0, cb_u, gmem_u)
    assert struct.unpack_from("<I", gmem_u, 64)[0] == (0x12345600 + 1 + 31), struct.unpack_from("<I", gmem_u, 64)[0]

    fabs_src = """
kernel[32, 32] k_fabs_fuse(global u32* dst, global u32* sx, global u32* sy) {
    reg u32 tid = tid_x();
    reg f32 x = u32_as_f32(ldg32_stream(ptr_add(sx, tid, 4)));
    reg f32 y = u32_as_f32(ldg32_stream(ptr_add(sy, tid, 4)));
    reg f32 m1 = maxf(y, fabsf(x));
    reg f32 m2 = minf(fabsf(x), fabsf(y));
    reg f32 a1 = fabsf(x) + y;
    reg f32 a2 = y + fabsf(x);
    reg f32 a3 = fabsf(x) + 2.5f;
    reg f32 a4 = -fabsf(x) + y;
    reg u32x4 out4 = pack_u32x4(f32_as_u32(m1), f32_as_u32(m2), f32_as_u32(a1 + a2), f32_as_u32(a3 + a4));
    stg128(ptr_add(dst, tid, 16), out4);
}
"""
    secs_f, _ = compile_src(fabs_src)
    ins_f = secs_f[0][1]
    assert not any((lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) == 0x7FFFFFFF for lo, _ in ins_f), "fabsf LOP3 must fuse into FMNMX/FADD"
    assert sum(1 for lo, hi in ins_f if (lo & 0xFFFF) == 0x7209 and (((lo >> 62) & 1) or ((hi >> 9) & 1))) == 2
    assert sum(1 for lo, hi in ins_f if (lo & 0xFFF) in (0x221, 0x421) and ((hi >> 9) & 1)) >= 3
    gf = bytearray(4096)
    cbf = bytearray(0x400)
    dst_o, sx_o, sy_o = 512, 128, 256
    struct.pack_into("<QQQ", cbf, 0x380, dst_o, sx_o, sy_o)
    xs = [(-0.0 if i == 0 else ((-1.25 * i) if (i & 1) else (0.75 * i + 0.5))) for i in range(32)]
    ys = [((2.0 * i - 15.0) if (i & 2) else (-0.5 * i - 1.0)) for i in range(32)]
    for i in range(32):
        struct.pack_into("<f", gf, sx_o + i * 4, xs[i])
        struct.pack_into("<f", gf, sy_o + i * 4, ys[i])
    for lane in range(32):
        sim_sm121_lane(ins_f, lane, cbf, gf)
        f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
        ax, ay, yv = abs(f32(xs[lane])), abs(f32(ys[lane])), f32(ys[lane])
        em1 = max(yv, ax)
        em2 = min(ax, ay)
        ea12 = f32(f32(ax + yv) + f32(yv + ax))
        ea34 = f32(f32(ax + 2.5) + f32(-ax + yv))
        got4 = struct.unpack_from("<4I", gf, dst_o + lane * 16)
        exp4 = struct.unpack("<4I", struct.pack("<4f", em1, em2, ea12, ea34))
        assert got4 == exp4, (lane, got4, exp4)

    bar_ptr_src = """@pdl
kernel[32, 32] k_bar_ptr_cse(global u32* base, u32 salt) {
    acqbulk();
    reg u32 tid = tid_x();
    reg u32 s = salt ^ 3;
    reg u64 row = ptr_add(base, tid, 16);
    reg u64 p_in = ptr_add(row, 3, 16);
    reg u32x4 v = ldg128_stream(p_in);
    warpsync();
    reg u64 row2 = ptr_add(base, tid, 16);
    reg u64 p_out = ptr_add(row2, 3, 16);
    stg64(p_out, u64_pack(v.x ^ s, v.y + s + (v.z ^ (v.w + 7))));
    preexit();
}
"""
    secs_bp, _ = compile_src(bar_ptr_src)
    ins_bp = secs_bp[0][1]
    assert misaligned_wide_operands(ins_bp) == []
    imad_w_bp = [(lo, hi) for lo, hi in ins_bp if (lo & 0xFFFF) in (0x7825, 0x7225)]
    assert len(imad_w_bp) == 1, f"expected 1 IMAD.WIDE after barrier CSE + 24b offset fold, got {len(imad_w_bp)}"
    ldg_offs = [((lo >> 40) & 0xFFFFFF) for lo, _ in ins_bp if (lo & 0xFFF) == 0x981]
    stg_offs = [((lo >> 40) & 0xFFFFFF) for lo, _ in ins_bp if (lo & 0xFFF) == 0x986]
    assert ldg_offs == [48] and stg_offs == [48], (ldg_offs, stg_offs)
    gbp = bytearray(2048)
    cbbp = bytearray(0x400)
    struct.pack_into("<QI", cbbp, 0x380, 128, 0xCAFEBABE)
    for i in range(40 * 4):
        struct.pack_into("<I", gbp, 128 + i * 4, (i * 1009 + 3) & 0xFFFFFFFF)
    for lane in range(32):
        sim_sm121_lane(ins_bp, lane, cbbp, gbp)
    for lane in range(32):
        b = 4 * (lane + 3)
        ev = [(b * 1009 + 3) & 0xFFFFFFFF, ((b + 1) * 1009 + 3) & 0xFFFFFFFF, ((b + 2) * 1009 + 3) & 0xFFFFFFFF, ((b + 3) * 1009 + 3) & 0xFFFFFFFF]
        sv = 0xCAFEBABE ^ 3
        want = (ev[0] ^ sv, (ev[1] + sv + (ev[2] ^ ((ev[3] + 7) & 0xFFFFFFFF))) & 0xFFFFFFFF)
        got = struct.unpack_from("<2I", gbp, 128 + (lane + 3) * 16)
        assert got == want, (lane, got, want)

    with tempfile.TemporaryDirectory() as td:
        wq_skl = pathlib.Path(td) / "web_quad.skl2"
        wq_cub = pathlib.Path(td) / "web_quad.cubin"
        wq_man = pathlib.Path(td) / "web_quad.manifest"
        wq_skl.write_text(
            "kernel[128, 96] k_web_quad(global u32* a, global u32* b, global u32* out, u32 n) {\n"
            "    reg u32 tid = tid_x();\n"
            "    reg u32 acc = 0;\n"
            "    for (reg u32 i = tid; i < n; i += 32) {\n"
            "        reg u32x4 qa = ldg128_stream(ptr_add(a, i, 16));\n"
            "        reg u32 sa = (qa.x ^ qa.y) + (qa.z ^ qa.w);\n"
            "        reg u32x4 qb = ldg128_stream(ptr_add(b, i, 16));\n"
            "        reg u32 sb = (qb.x + qb.y) ^ (qb.z + qb.w);\n"
            "        if ((i & 1) == 0) { acc += sa ^ (sb + 0x11111111); }\n"
            "        else { acc = acc ^ (sb + (sa ^ 0x22222222)); }\n"
            "    }\n"
            "    stg32(ptr_add(out, tid, 4), acc);\n"
            "}\n",
            encoding="utf-8",
        )
        r_wq = run_skl2c(["--arch", "sm_121a", str(wq_skl), "-o", str(wq_cub), "--manifest", str(wq_man)])
        assert r_wq.returncode == 0, r_wq.stderr
        m_wq = re.search(r"^kernel k_web_quad short k_web_quad registers (\d+)\b", wq_man.read_text(encoding="utf-8"), re.M)
        assert m_wq is not None and int(m_wq.group(1)) <= 24, wq_man.read_text(encoding="utf-8")
        ins_wq = list(cubin_code(wq_cub.read_bytes()))[0][1]
        assert misaligned_wide_operands(ins_wq) == []
        gwq = bytearray(8192)
        cbwq = bytearray(0x400)
        ao, bo, oo = 256, 2304, 4352
        struct.pack_into("<QQQI", cbwq, 0x380, ao, bo, oo, 64)
        for idx in range(64 * 4):
            struct.pack_into("<I", gwq, ao + idx * 4, (idx * 7919 + 11) & 0xFFFFFFFF)
            struct.pack_into("<I", gwq, bo + idx * 4, (idx * 65537 + 29) & 0xFFFFFFFF)
        for lane in range(32):
            sim_sm121_lane(ins_wq, lane, cbwq, gwq)
            acc = 0
            for i in range(lane, 64, 32):
                qa = [struct.unpack_from("<I", gwq, ao + (i * 4 + k) * 4)[0] for k in range(4)]
                qb = [struct.unpack_from("<I", gwq, bo + (i * 4 + k) * 4)[0] for k in range(4)]
                sa = ((qa[0] ^ qa[1]) + (qa[2] ^ qa[3])) & 0xFFFFFFFF
                sb = ((qb[0] + qb[1]) & 0xFFFFFFFF) ^ ((qb[2] + qb[3]) & 0xFFFFFFFF)
                if (i & 1) == 0:
                    acc = (acc + (sa ^ ((sb + 0x11111111) & 0xFFFFFFFF))) & 0xFFFFFFFF
                else:
                    acc = acc ^ ((sb + (sa ^ 0x22222222)) & 0xFFFFFFFF)
            assert struct.unpack_from("<I", gwq, oo + lane * 4)[0] == acc

    far_stall_src = """
kernel[32, 32] k_far_stall(global u32* o, u32 n, u32 a, u32 b) {
    reg u32 s = a;
    reg u64 p = mul_wide_u32(a, b);
    for (reg u32 i = 0; i < n; i += 1) {
        s = ((s + 1) ^ 3) + 5;
        s = ((s ^ 7) + 11) ^ 13;
        s = s + u64_lo(p) + u64_hi(p);
        p = mul_wide_u32(s, b);
    }
    stg32(o, s + u64_lo(p));
}
"""
    secs_fs, _ = compile_src(far_stall_src)
    ins_fs = secs_fs[0][1]
    exit_fs = next(i for i, (lo, _) in enumerate(ins_fs) if (lo & 0xFFF) == 0x94D)
    body_fs = ins_fs[:exit_fs + 1]
    assert not any((lo & 0xFFFF) == 0x7918 and ((hi >> 52) & 0x3F) == 0 for lo, hi in body_fs), "expected zero pure stall NOPs"
    mw_stalls = [((hi >> 41) & 0xF) for lo, hi in body_fs if (lo & 0xFFFF) in (0x7825, 0x7225)]
    assert len(mw_stalls) == 2 and mw_stalls[1] <= 3, f"distant consumer across backedge must not pad IMAD.WIDE stall: {mw_stalls}"

    near_bsync_src = """
kernel[32, 32] k_near_bsync(global u64* o, global u32* flag, u32 a, u32 b, u64 base) {
    reg u64 p = 0;
    if (lane_id() < 16) { stg32(flag, a); p = mul_wide_u32(a, b); }
    else { p = mul_wide_u32(b, a + 1); }
    stg64(o, p + base);
}
"""
    secs_nb, _ = compile_src(near_bsync_src)
    ins_nb = secs_nb[0][1]
    bsync_i = next(i for i, (lo, _) in enumerate(ins_nb) if (lo & 0xFFFF) == 0x7941)
    iadd64_i = next(i for i, (lo, _) in enumerate(ins_nb) if (lo & 0xFFFF) == 0x7235 and i > bsync_i)
    mws_nb = [i for i, (lo, _) in enumerate(ins_nb) if (lo & 0xFFFF) in (0x7825, 0x7225) and i < bsync_i]
    assert len(mws_nb) == 2
    else_cyc = sum((ins_nb[k][1] >> 41) & 0xF for k in range(mws_nb[1], iadd64_i))
    assert else_cyc >= 11, f"IMAD.WIDE -> BSYNC -> IADD64 must preserve >=11 cycles, got {else_cyc}"


def test_cycle4_fixes_and_optimizations():
    tpl_pdl_src = """
template kernel[128, 32] tpl_pdl<USE_PDL>(global u32* out) {
    if constexpr (USE_PDL == 1) { reg u32 v = 7; acqbulk(); stg32(out, v); preexit(); }
    else { stg32(out, 9); }
}
instantiate tpl_pdl<1> as tpl_pdl_on;
instantiate tpl_pdl<0> as tpl_pdl_off;
@pdl kernel[128, 32] dead_branch_store(global u32* out) {
    if constexpr (0 == 1) { stg32(out, 99); }
    acqbulk();
    stg32(out, 7);
    preexit();
}
"""
    secs_pdl, _ = compile_src(tpl_pdl_src)
    assert len(secs_pdl) == 3

    expect_error("@pdl kernel[128, 32] z_unroll(global u32* out) { unroll (i = 0..0) { acqbulk(); preexit(); } stg32(out, 7); }", "E_PDL_HAZARD")
    expect_error("@pdl kernel[128, 32] post_pe(global u32* out) { acqbulk(); preexit(); stg32(out, 7); }", "E_PDL_HAZARD")
    expect_error("@pdl kernel[128, 32] br_pe(global u32* out) { acqbulk(); if (tid_x() == 0) { preexit(); } stg32(out, 7); preexit(); }", "E_PDL_HAZARD")
    expect_error("@pdl kernel[128, 32] unroll2_pe(global u32* out) { unroll (i = 0..2) { acqbulk(); stg32(out, i); preexit(); } }", "E_PDL_HAZARD")

    with tempfile.TemporaryDirectory() as td:
        dm_skl = pathlib.Path(td) / "divmod_c4.skl2"
        dm_cub = pathlib.Path(td) / "divmod_c4.cubin"
        dm_skl.write_text(
            'import "stdlib/math.skl2";\n'
            "kernel[32, 48] k_dm_c4(global u32* nums, global u32* dens, global u32* qs, global u32* rs) {\n"
            "    reg u32 tid = tid_x();\n"
            "    reg u32 n = ldg32_stream(ptr_add(nums, tid, 4));\n"
            "    reg u32 d = ldg32_stream(ptr_add(dens, tid, 4));\n"
            "    reg u32 q = 0; reg u32 r = 0;\n"
            "    u32_divmod(n, d, q, r);\n"
            "    stg32(ptr_add(qs, tid, 4), q);\n"
            "    stg32(ptr_add(rs, tid, 4), r);\n"
            "}\n",
            encoding="utf-8",
        )
        r_dm = run_skl2c(["--arch", "sm_121a", str(dm_skl), "-o", str(dm_cub)])
        assert r_dm.returncode == 0, r_dm.stderr
        ins_dm = list(cubin_code(dm_cub.read_bytes()))[0][1]
        assert sum(1 for lo, _ in ins_dm if (lo & 0xFFFF) == 0x7945) <= 1, "u32_divmod must have zero while-loop BSSY"
        pairs = [
            (0, 0), (42, 0), (0, 1), (0xFFFFFFFF, 1), (0xFFFFFFFF, 2), (0xFFFFFFFF, 3), (0xFFFFFFFF, 7),
            (1151, 72), (1152, 72), (1535, 24), (0xFFFFFFFF, 0x3FFFFFF3), (0xFFFFFFFF, 0x3FFFFFFF),
            (0xFFFFFFFF, 0x40000001), (0xFFFFFFFF, 0x7FFFFFFF), (0x7FFFFFFF, 0x80000000),
            (0x80000000, 0x80000000), (0xFFFFFFFF, 0x80000000), (0xFFFFFFFF, 0x80000001),
            (0xFFFFFFFE, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF),
        ]
        while len(pairs) < 32:
            k = len(pairs)
            pairs.append(((k * 2654435761 + 19) & 0xFFFFFFFF, k * 13 + 3))
        gdm = bytearray(2048)
        cbdm = bytearray(0x400)
        no, do, qo, ro = 128, 384, 640, 896
        struct.pack_into("<QQQQ", cbdm, 0x380, no, do, qo, ro)
        for i, (nv, dv) in enumerate(pairs):
            struct.pack_into("<I", gdm, no + i * 4, nv)
            struct.pack_into("<I", gdm, do + i * 4, dv)
        for lane in range(32):
            sim_sm121_lane(ins_dm, lane, cbdm, gdm)
            nv, dv = pairs[lane]
            eq = 0xFFFFFFFF if dv == 0 else (nv // dv)
            er = nv if dv == 0 else (nv % dv)
            gq = struct.unpack_from("<I", gdm, qo + lane * 4)[0]
            gr_v = struct.unpack_from("<I", gdm, ro + lane * 4)[0]
            assert (gq, gr_v) == (eq, er), (lane, hex(nv), hex(dv), (gq, gr_v), (eq, er))

    ldc_wuni_src = """
macro set_wuni_part(b, out_p, out_n) {
    out_p = (ctaid_x() < param_u32(b, 8)) ? 0 : 1;
    out_n = param_u32(b, 12);
}
kernel[32, 48] k_ldc_wuni(blob[32, 8] args, u32 trip) {
    reg u32 part = 0; reg u32 n = 0;
    set_wuni_part(args, part, n);
    reg u32 tid = tid_x();
    reg u32 acc = 0;
    if (part == 0) {
        pipeline(2) for (reg u32 i = 0; i < trip; i += 1) {
            reg u32 v = ldg32_stream(ptr_add(param_u64(args, 0), i * 32 + tid, 4));
            acc = acc + (v ^ param_u32(args, 12));
        }
    }
    unroll (u = 0..4) { acc = acc + param_u32(args, 16) + u32_lo_check: 0; }
    stg32(ptr_add(param_u64(args, 24), tid, 4), acc + n);
}
""".replace(" + u32_lo_check: 0", "")
    secs_lw, _ = compile_src(ldc_wuni_src)
    ins_lw = secs_lw[0][1]
    assert not any((lo & 0xFFFF) == 0x7945 for lo, _ in ins_lw), "macro-assigned wuni + uniform pipeline loop must elide all BSSY"
    ldc_offs = [((((lo >> 39) & 0x3FFF) << 2) if (lo & 0xFFFF) == 0x77AC else (((lo >> 40) & 0xFFFF) << 2)) for lo, _ in ins_lw if (lo & 0xFFFF) in (0x7B82, 0x77AC)]
    assert ldc_offs.count(0x380 + 16) == 1 and ldc_offs.count(0x380 + 12) == 1, f"expected CSE/hoisted LDC/LDCUs, got {ldc_offs}"


def test_cycle5_fixes_and_optimizations():
    src_2575 = """
const C_NOT_POS = ((~0u) > 0) ? 1 : 0;
const C_SHR_63 = ((~0u) >> 1) == 0x7FFFFFFFFFFFFFFF ? 1 : 0;
const C_DIV_POS = (((~0u) / 2u) > 0) ? 1 : 0;
const C_SUB_POS = ((0u - 1u) > 0) ? 1 : 0;
const C_NEG_CMP = (-1 < 1u) ? 1 : 0;
const C_SGN_SHR = ((-8) >> 1u);

template kernel[32, 32] tpl_u<U>(global u32* o) {
    if constexpr ((~U) > 0) {
        stg32(o, (~U) >> 16);
    } else {
        stg32(o, 999);
    }
}
instantiate tpl_u<0u> as k_tpl_u0;

kernel[32, 32] k_issue_2575(global u32* o, global u32* src, u32 x) {
    reg u32 z = 0;
    reg u32 rt = (~z) >> 16;
    reg u32 ct = (~0u) >> 16;
    reg u32 s24 = (0u - 1u) >> 24;
    reg u32 m20 = (-1u) >> 20;
    reg u32 d3 = (~0u) / 3u;
    reg u32 m8 = x & ~0xFFu;
    reg u32 wid = warp_id();
    reg u32 ln = lane_id() & 31;
    reg u32 packed = (x << 5) | ln;
    reg u32 neg_ld = ldg32_persist(ptr_add(src, -1, 4)) + ldg32_persist(ptr_add(src, 2 - 4, 4));
    if (ln == 0) {
        stg32(ptr_add(o, 0, 4), C_NOT_POS + C_SHR_63 + C_DIV_POS + C_SUB_POS + (C_NEG_CMP == 0 ? 1 : 0) + (C_SGN_SHR == -4 ? 1 : 0));
        stg32(ptr_add(o, 1, 4), (ct == rt && ct == 0xFFFF) ? 1 : 0);
        stg32(ptr_add(o, 2, 4), (s24 << 16) | m20);
        stg32(ptr_add(o, 3, 4), d3);
        stg32(ptr_add(o, 4, 4), m8 + wid);
        stg32(ptr_add(o, 5, 4), neg_ld);
    }
    stg32(ptr_add(o, 8 + ln, 4), packed);
}
"""
    secs_c5, _ = compile_src(src_2575)
    by_nm = {nm: ins for nm, ins in secs_c5}
    ins_tpl = by_nm[".text.k_tpl_u0"]
    g_tpl = bytearray(64)
    cb_tpl = bytearray(0x400)
    struct.pack_into("<Q", cb_tpl, 0x380, 0)
    sim_sm121_lane(ins_tpl, 0, cb_tpl, g_tpl)
    assert struct.unpack_from("<I", g_tpl, 0)[0] == 0xFFFF

    ins_k = by_nm[".text.k_issue_2575"]
    assert not any((lo & 0xFFFF) == 0x7919 and ((hi >> 8) & 0xFF) == 0x21 for lo, hi in ins_k), "single-warp warp_id() must fold to 0 without S2R SR_TID.X"
    assert any((lo & 0xFFFF) == 0x7824 and ((lo >> 32) & 0xFFFFFFFF) == 32 for lo, _ in ins_k), "disjoint (x << 5) | ln must fuse to IMAD_I * 32 + ln"
    ldg_offs = [((((lo >> 40) & 0xFFFFFF) ^ 0x800000) - 0x800000) for lo, _ in ins_k if (lo & 0xFFF) == 0x981]
    assert sorted(ldg_offs) == [-8, -4], f"expected negative ptr_add displacements [-8, -4], got {ldg_offs}"

    g_k = bytearray(1024)
    cb_k = bytearray(0x400)
    struct.pack_into("<QQI", cb_k, 0x380, 256, 128, 0x12345678)
    struct.pack_into("<I", g_k, 128 - 4, 100)
    struct.pack_into("<I", g_k, 128 - 8, 250)
    for ln in range(32):
        sim_sm121_lane(ins_k, ln, cb_k, g_k)
    assert struct.unpack_from("<I", g_k, 256 + 0)[0] == 6
    assert struct.unpack_from("<I", g_k, 256 + 4)[0] == 1
    assert struct.unpack_from("<I", g_k, 256 + 8)[0] == ((0xFF << 16) | 0xFFF)
    assert struct.unpack_from("<I", g_k, 256 + 12)[0] == 0x55555555
    assert struct.unpack_from("<I", g_k, 256 + 16)[0] == 0x12345600
    assert struct.unpack_from("<I", g_k, 256 + 20)[0] == 350
    for ln in range(32):
        assert struct.unpack_from("<I", g_k, 256 + (8 + ln) * 4)[0] == (((0x12345678 << 5) | ln) & 0xFFFFFFFF)

    bssy_loop_src = """
kernel[32, 32] k_bssy_backedge(global u32* dst, global u32* src, u32 n) {
    reg u32 ln = lane_id();
    reg u32 magic = 0x13579BDF;
    if (ln + magic != 0) {
        reg u64 sp = ptr_add(src, ln, 4);
        reg u64 dp = ptr_add(dst, ln, 4);
        for (reg u32 i = 0; i < n; i += 1) {
            reg u32 v = ldg32_stream(sp);
            stg32(dp, v + 1);
            sp = ptr_add(sp, 32, 4);
            dp = ptr_add(dp, 32, 4);
        }
    }
}
"""
    secs_bl, _ = compile_src(bssy_loop_src)
    ins_bl = secs_bl[0][1]
    assert not any((lo & 0xFFFF) == 0x7918 and ((hi >> 52) & 0x3F) != 0 for lo, hi in ins_bl), "pointer-advancing copy loop must not emit wait-only NOPs"
    assert not any((lo & 0xFFFF) == 0x7802 and ((lo >> 32) & 0xFFFFFFFF) == 0x13579BDF for lo, _ in ins_bl), "constant defined before BSSY must fold across BSSY without MOV_I"


def test_cycle6_predicate_cse_and_reg_compaction():
    src = """
kernel[32, 32] k_pred_cse(global u32* out, u32 n, i32 a, i32 b) {
    reg u32 ln = lane_id();
    if (ln < n) { stg32(ptr_add(out, ln, 4), 100 + ln); }
    if (ln < n) { stg32(ptr_add(out, 32 + ln, 4), 200 + ln); }
    reg u32 v1 = (ln >= n) ? 7u : 9u;
    reg u32 c1 = (a < b) ? 1u : 0u;
    reg u32 c2 = (b > a) ? 2u : 0u;
    reg u32 c3 = (a >= b) ? 4u : 0u;
    stg32(ptr_add(out, 64 + ln, 4), (v1 << 8) | c1 | c2 | c3);
}
kernel[32, 32] k_fsetp_nan(global u32* out, f32 x, f32 y) {
    if (lane_id() == 0) {
        reg u32 lt = (x < y) ? 1u : 0u;
        reg u32 gt_sw = (y > x) ? 2u : 0u;
        reg u32 ge = (x >= y) ? 4u : 0u;
        stg32(out, lt | gt_sw | ge);
    }
}
kernel[32, 32] k_sel_and_clobber(global u32* out, u32 x, u32 y, u32 z, u32 flag) {
    if (lane_id() == 0) {
        reg u32 s1 = (flag != 0) ? x : y;
        reg u32 s2 = (flag != 0) ? s1 : z;
        reg u32 m = x;
        reg u32 b1 = (m < 10) ? 1u : 0u;
        m = m + 10;
        reg u32 b2 = (m < 10) ? 2u : 0u;
        stg32(out, s2);
        stg32(ptr_add(out, 1, 4), b1 | b2);
    }
}
kernel[32, 32] k_sub_hole(global u32* out, global u32* src, u32 s) {
    reg u32 ln = lane_id();
    reg u64 sp = ptr_add(src, ln * 8, 4);
    reg u32x4 q0 = ldg128_stream(sp);
    reg u32x4 q1 = ldg128_stream(ptr_add(sp, 4, 4));
    reg u32 base = q0.x + q0.y + q0.z + q0.w + q1.x + q1.y + q1.z + q1.w;
    reg u32 t0 = base + s;
    reg u32 t1 = (t0 ^ 0x11111111u) + ln;
    reg u32 t2 = (t1 ^ 0x22222222u) + s;
    reg u32 t3 = (t2 ^ 0x33333333u) + base;
    reg u32 t4 = (t3 ^ 0x44444444u) + t0;
    reg u32 t5 = (t4 ^ 0x55555555u) + t1;
    reg u32 t6 = (t5 ^ 0x66666666u) + t2;
    reg u32 t7 = (t6 ^ 0x77777777u) + t3;
    reg u32 t8 = (t7 ^ 0x88888888u) + t4;
    stg32(ptr_add(out, ln, 4), t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8);
}
"""
    secs, raw = compile_src(src)
    by_nm = {nm: ins for nm, ins in secs}

    ins_p = by_nm[".text.k_pred_cse"]
    isetp_r = [ins for ins in ins_p if (ins[0] & 0xFFFF) == 0x720C]
    assert len(isetp_r) == 2, f"expected 2 ISETP_R after CSE/inversion/commute, got {len(isetp_r)}"
    for n_val, a_val, b_val, exp_ab in [(12, -5, 3, 3), (12, 3, 3, 4), (12, 9, -2, 4)]:
        gp = bytearray(1024)
        cbp = bytearray(0x400)
        struct.pack_into("<Qiii", cbp, 0x380, 0, n_val, a_val, b_val)
        for ln in range(32):
            sim_sm121_lane(ins_p, ln, cbp, gp)
        for ln in range(32):
            assert struct.unpack_from("<I", gp, ln * 4)[0] == (100 + ln if ln < n_val else 0)
            assert struct.unpack_from("<I", gp, (32 + ln) * 4)[0] == (200 + ln if ln < n_val else 0)
            exp_v1 = 7 if ln >= n_val else 9
            assert struct.unpack_from("<I", gp, (64 + ln) * 4)[0] == ((exp_v1 << 8) | exp_ab)

    ins_fn = by_nm[".text.k_fsetp_nan"]
    fsetp_r = [((hi >> 12) & 0xF) for lo, hi in ins_fn if (lo & 0xFFFF) == 0x720B]
    assert len(fsetp_r) == 2 and sorted(fsetp_r) == [1, 6], f"FSETP_R must commute (y>x)==(x<y) but NEVER invert (x>=y): got {fsetp_r}"

    ins_sc = by_nm[".text.k_sel_and_clobber"]
    sel_r = [lo for lo, _ in ins_sc if (lo & 0xFFFF) == 0x7207]
    assert len(sel_r) == 1, f"single-use SEL chain must fold to 1 SEL_R, got {len(sel_r)}"
    for flg, exp_s in [(0, 99), (1, 5)]:
        gsc = bytearray(64)
        cbsc = bytearray(0x400)
        struct.pack_into("<QIIII", cbsc, 0x380, 0, 5, 77, 99, flg)
        sim_sm121_lane(ins_sc, 0, cbsc, gsc)
        assert struct.unpack_from("<I", gsc, 0)[0] == exp_s
        assert struct.unpack_from("<I", gsc, 4)[0] == 1

    ins_sh = by_nm[".text.k_sub_hole"]
    quad_rds = [((lo >> 16) & 0xFF) for lo, hi in ins_sh if (lo & 0xFFF) == 0x981 and (hi & 0x1F00) == 0x1D00]
    assert len(quad_rds) == 2 and all((r & 3) == 0 for r in quad_rds), f"LDG128 destinations must remain 4-aligned: {quad_rds}"
    quad_lanes = {q + u for q in quad_rds for u in range(4)}
    alu_rds = [((lo >> 16) & 0xFF) for lo, _ in ins_sh if (lo & 0xFFFF) in (0x7812, 0x7212) or (lo & 0xFFF) in (0x210, 0x810)]
    assert any(r in quad_lanes for r in alu_rds) and max(alu_rds) < 16, f"scalars must reuse dead quad lanes: quad={quad_rds}, alu={alu_rds}"
    gsh = bytearray(4096)
    cbsh = bytearray(0x400)
    struct.pack_into("<QQI", cbsh, 0x380, 0, 1024, 17)
    for i in range(256):
        struct.pack_into("<I", gsh, 1024 + i * 4, i + 1)
    for ln in range(32):
        sim_sm121_lane(ins_sh, ln, cbsh, gsh)
        vals = [ln * 8 + k + 1 for k in range(8)]
        base = sum(vals) & 0xFFFFFFFF
        t0 = (base + 17) & 0xFFFFFFFF
        t1 = ((t0 ^ 0x11111111) + ln) & 0xFFFFFFFF
        t2 = ((t1 ^ 0x22222222) + 17) & 0xFFFFFFFF
        t3 = ((t2 ^ 0x33333333) + base) & 0xFFFFFFFF
        t4 = ((t3 ^ 0x44444444) + t0) & 0xFFFFFFFF
        t5 = ((t4 ^ 0x55555555) + t1) & 0xFFFFFFFF
        t6 = ((t5 ^ 0x66666666) + t2) & 0xFFFFFFFF
        t7 = ((t6 ^ 0x77777777) + t3) & 0xFFFFFFFF
        t8 = ((t7 ^ 0x88888888) + t4) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gsh, ln * 4)[0] == ((t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8) & 0xFFFFFFFF)


def test_cycle7_jump_threading_dominator_cse_and_fneg():
    src = """
kernel[32, 32] k_c7_fneg_and_reuse(global u32* out, f32 x, f32 y, f32 z, f32 w) {
    if (lane_id() == 0) {
        reg f32 a = fma(-x, 2.5f, z);
        reg f32 b = fma(-y, 1.0f, z);
        reg f32 c = (-x) * 3.0f;
        reg f32 r0 = fma(x, y, z);
        reg f32 r1 = fma(x, w, z);
        stg32(out, f32_as_u32(r0 + r1 + a + b + c));
    }
}
kernel[64, 32] k_c7_dom_ldc64_and_jmp(blob[32, 8] desc, u32 n, u32 mode) {
    reg u32 tid = tid_x();
    reg u32 ln = lane_id();
    reg u64 out_base = param_u64(desc, 0);
    reg u32 acc = 0;
    for (reg u32 i = 0; i < n; i += 1) {
        reg u64 src_p = param_u64(desc, 8);
        reg u32 idx = (i << 5) | ln;
        reg u32 m_tid = tid & 63u;
        acc += ldg32_stream(ptr_add(src_p, idx, 4)) + m_tid;
    }
    if (mode == 1) {
        if (n > 2) { acc += 10u; } else { acc += 20u; }
    } else {
        acc += 30u;
    }
    stg32(ptr_add(out_base, tid, 4), acc);
}
"""
    secs, _ = compile_src(src)
    by_nm = {nm: ins for nm, ins in secs}

    ins_f = by_nm[".text.k_c7_fneg_and_reuse"]
    assert not any((lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) == 0x80000000 for lo, _ in ins_f), (
        "fneg into FFMA_I / FMUL_I must fold into constant sign without LOP3_I ^0x80000000"
    )
    ffma_r = [(lo, hi) for lo, hi in ins_f if (lo & 0xFFF) == 0x223]
    ffma_all = [(lo, hi) for lo, hi in ins_f if (lo & 0xFFF) in (0x223, 0x823)]
    assert len(ffma_r) == 2 and any(((hi >> 58) & 0x7) == 0x5 for _, hi in ffma_all or [(0, 0)]), (
        f"FFMA sharing ra and rc with next op must set reuse=0x5, got {[hex((h >> 58) & 0xF) for _, h in ffma_all]}"
    )
    gf = bytearray(64)
    cbf = bytearray(0x400)
    struct.pack_into("<Qffff", cbf, 0x380, 0, 2.0, -4.0, 1.5, 3.0)
    sim_sm121_lane(ins_f, 0, cbf, gf)
    exp_f = (-2.0 * 2.5 + 1.5) + (4.0 * 1.0 + 1.5) + (-2.0 * 3.0) + (2.0 * -4.0 + 1.5) + (2.0 * 3.0 + 1.5)
    got_f = struct.unpack_from("<f", gf, 0)[0]
    assert abs(got_f - exp_f) < 1e-5, (got_f, exp_f)

    ins_d = by_nm[".text.k_c7_dom_ldc64_and_jmp"]
    ldc64_offs = [((((lo >> 39) & 0x3FFF) * 4) if (lo & 0xFFFF) == 0x77AC else (((lo >> 40) & 0xFFFF) * 4)) for lo, hi in ins_d if (lo & 0xFFFF) in (0x7B82, 0x77AC) and ((hi >> 8) & 0xF) == 10]
    assert ldc64_offs.count(0x388) == 1, f"loop-invariant param_u64(desc, 8) must hoist to 1 LDC/LDCU.64, got {ldc64_offs}"
    assert not any((lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) == 63 for lo, _ in ins_d), (
        "entry-dominator kz for tid_x in block=64 must eliminate (tid & 63) inside loop"
    )
    assert any((lo & 0xFFFF) == 0x7824 and ((lo >> 32) & 0xFFFFFFFF) == 32 for lo, _ in ins_d), (
        "entry-dominator kz for lane_id must fuse (i << 5) | ln -> IMAD_I * 32 + ln inside loop"
    )
    uncond_bra_targets = set()
    pcs_uncond_bra = set()
    for idx, (lo, _) in enumerate(ins_d):
        if (lo & 0xFFF) == 0x947 and ((lo >> 12) & 0xF) == 7:
            pcs_uncond_bra.add(idx)
    for idx, (lo, _) in enumerate(ins_d):
        if (lo & 0xFFF) == 0x947:
            rel = ((lo >> 16) & 0xFFFFFFFFFFFF)
            if rel & (1 << 47):
                rel -= (1 << 48)
            tgt = idx + 1 + (rel // 16)
            uncond_bra_targets.add(tgt)
    assert not (uncond_bra_targets & pcs_uncond_bra), f"jump threading must eliminate BRA -> unconditional BRA hops: {uncond_bra_targets & pcs_uncond_bra}"

    gd = bytearray(4096)
    cbd = bytearray(0x400)
    struct.pack_into("<QQ", cbd, 0x380, 0, 1024)
    struct.pack_into("<II", cbd, 0x3A0, 3, 1)
    for k in range(128):
        struct.pack_into("<I", gd, 1024 + k * 4, k + 5)
    for ln in range(32):
        sim_sm121_lane(ins_d, ln, cbd, gd)
        exp_acc = sum(((it * 32 + ln) + 5) + ln for it in range(3)) + 10
        assert struct.unpack_from("<I", gd, ln * 4)[0] == exp_acc


def test_cycle8_u64_mul_funnel_shf_kz_and_reuse():
    expect_error("kernel[32, 32] bad_u64_f32(global u64* o, u64 a, f32 b) { stg64(o, a * b); }", "E_TYPE")

    src = """
kernel[32, 32] k_c8_u64_and_funnel(global u64* out64, global u32* out32, u64 a, u64 b, u32 x, u32 y) {
    reg u32 ln = lane_id();
    reg u64 v = a + u32_to_u64(ln);
    reg u64 p_var = v * b;
    reg u64 p_wc = v * 0x100000003;
    reg u64 p_cm = 0x200000005 * v;
    reg u64 p_p2 = v * 8;
    reg u64 p_one = v * 1;
    reg u64 p_zero = v * 0;
    reg u64 shl7 = p_var << 7;
    reg u64 shr11 = p_wc >> 11;
    stg64(ptr_add(out64, ln, 8), shl7 ^ shr11 ^ p_cm ^ p_p2 ^ p_one ^ p_zero);

    reg u32 f1 = (x << 13) | (y >> 19);
    reg u32 f2 = (y * 8192) + (x >> 19);
    reg u32 d1 = (x << 1) + 7;
    reg u32 d2 = (y << 1) - x;
    reg u32 r1 = (x + 11) ^ (x + 23);
    stg32(ptr_add(out32, ln, 4), f1 ^ f2 ^ d1 ^ d2 ^ r1);
}
kernel[32, 32] k_c8_kz_wide_and_smem(global u32* out, global u32* tab, u32 wrap_x) {
    shared u32 sm[64];
    reg u32 ln = lane_id();
    sts32_addr(smem_base(sm) + ((ln << 4) | 4), ln + 50);
    sts32_addr(smem_base(sm) + ((ln << 4) | 8), ln + 100);
    barrier();
    reg u32 sm_v = lds32_addr(smem_base(sm) + ((ln << 4) | 8));
    reg u32 safe_ld = ldg32_stream(ptr_add(tab, (ln + 3) << 2, 12));
    reg u32 wrap_ld = ldg32_stream(ptr_add(tab, wrap_x << 2, 4));
    stg32(ptr_add(out, ln, 4), sm_v + safe_ld + wrap_ld);
}
"""
    secs, _ = compile_src(src)
    by_nm = {nm: ins for nm, ins in secs}

    ins_u = by_nm[".text.k_c8_u64_and_funnel"]
    assert misaligned_wide_operands(ins_u) == []
    funnel_shfs = [(lo, hi) for lo, hi in ins_u if (lo & 0xFFFF) == 0x7819 and (hi & 0x00011600) == 0x00010600 and ((lo >> 24) & 0xFF) != 0xFF and (hi & 0xFF) != 0xFF]
    assert len(funnel_shfs) >= 4, f"expected >=4 hardware funnel SHF.L.U32.HI (ra!=RZ, rc!=RZ) ops, got {len(funnel_shfs)}"
    iadd3_i_dup = [
        (lo, hi) for lo, hi in ins_u
        if (lo & 0xFFF) in (0x810, 0x890) and ((lo >> 24) & 0xFF) == (hi & 0xFF) and ((lo >> 32) & 0xFFFFFFFF) == 7
    ]
    assert len(iadd3_i_dup) == 1, "(x << 1) + 7 must fuse into single IADD3_I(x, 7, x)"
    iadd3_r_sub = [
        (lo, hi) for lo, hi in ins_u
        if (lo & 0xFFF) in (0x210, 0x290) and ((lo >> 32) & 0xFF) == (hi & 0xFF) and ((hi >> 8) & 1) == 1
    ]
    assert len(iadd3_r_sub) == 1, "(y << 1) - x must fuse into single IADD3_R(-x + y + y)"
    assert any(((hi >> 58) & 0x7) != 0 and (lo & 0xFFF) in (0x810, 0x210, 0x812, 0x824, 0x224, 0x819) for lo, hi in ins_u), (
        "expected generalized SM121 .reuse flags on integer ALU ops"
    )

    gu = bytearray(2048)
    cbu = bytearray(0x400)
    av, bv, xv, yv = 0x0123456789ABCDEF, 0x0000000300000007, 0xCAFEBABE, 0x87654321
    struct.pack_into("<QQQQII", cbu, 0x380, 0, 512, av, bv, xv, yv)
    m64 = 0xFFFFFFFFFFFFFFFF
    m32 = 0xFFFFFFFF
    for ln in range(32):
        sim_sm121_lane(ins_u, ln, cbu, gu)
        vv = (av + ln) & m64
        pv = (vv * bv) & m64
        pw = (vv * 0x100000003) & m64
        pc = (0x200000005 * vv) & m64
        pp = (vv * 8) & m64
        exp64 = (((pv << 7) & m64) ^ (pw >> 11) ^ pc ^ pp ^ vv ^ 0) & m64
        got64 = struct.unpack_from("<Q", gu, ln * 8)[0]
        assert got64 == exp64, (ln, hex(got64), hex(exp64))
        f1 = (((xv << 13) | (yv >> 19)) & m32)
        f2 = (((yv * 8192) + (xv >> 19)) & m32)
        d1 = (((xv << 1) + 7) & m32)
        d2 = (((yv << 1) - xv) & m32)
        r1 = (((xv + 11) & m32) ^ ((xv + 23) & m32))
        got32 = struct.unpack_from("<I", gu, 512 + ln * 4)[0]
        assert got32 == (f1 ^ f2 ^ d1 ^ d2 ^ r1), (ln, hex(got32))

    ins_k = by_nm[".text.k_c8_kz_wide_and_smem"]
    assert misaligned_wide_operands(ins_k) == []
    imad_w_imms = [((lo >> 32) & 0xFFFFFFFF) for lo, _ in ins_k if (lo & 0xFFFF) == 0x7825]
    assert 48 in imad_w_imms, f"kz-bounded ((ln + 3) << 2) * 12 must fuse into IMAD.WIDE_I * 48, got {imad_w_imms}"
    assert 16 not in imad_w_imms, f"unbounded (wrap_x << 2) * 4 must NOT unsafely fuse across 32-bit wrap: {imad_w_imms}"
    lds_offs = [((lo >> 40) & 0xFFFFFF) for lo, _ in ins_k if (lo & 0xFFFF) == 0x7984]
    sts_offs = sorted(((lo >> 40) & 0xFFFFFF) for lo, _ in ins_k if (lo & 0xFFF) in (0x388, 0x988))
    assert lds_offs == [8] and sts_offs == [4, 8], f"disjoint ((ln << 4) | 4/8) must fold into LDS/STS offsets: lds={lds_offs}, sts={sts_offs}"

    gk = bytearray(8192)
    cbk = bytearray(0x400)
    wrap_x = 0x40000002
    struct.pack_into("<QQI", cbk, 0x380, 0, 512, wrap_x)
    for k in range(512):
        struct.pack_into("<I", gk, 512 + k * 4, k * 3 + 7)
    for ln in range(32):
        sm_buf = bytearray(512)
        sim_sm121_lane(ins_k, ln, cbk, gk, smem=sm_buf)
        exp_safe = struct.unpack_from("<I", gk, 512 + ((ln + 3) << 2) * 12)[0]
        exp_wrap = struct.unpack_from("<I", gk, 512 + ((wrap_x << 2) & 0xFFFFFFFF) * 4)[0]
        got_k = struct.unpack_from("<I", gk, ln * 4)[0]
        assert got_k == (ln + 100) + exp_safe + exp_wrap, (ln, got_k, (ln + 100) + exp_safe + exp_wrap)


def test_cycle9_dynamic_ldc_dom_cse_rd_bar_and_regressions():
    src = """
kernel[32, 32] k_c9_dyn_ldc_and_eq_sel(blob[128, 8] desc, global u64* out64, global u32* out32, global u32* in32) {
    reg u32 ln = lane_id();
    reg u32 idx = ln & 7;
    reg u32 u = param_u32(desc, idx << 2);
    reg f32 f = param_f32(desc, 32 + (idx << 2));
    reg u64 p = param_u64(desc, 64 + (idx << 3));
    reg u32 ld = ldg32_stream(ptr_add(in32, ln, 4));
    reg u32 s1 = (u == ld) ? u : ld;
    reg u32 s2 = (u == ld) ? ((ln < 16) ? u : ld) : ld;
    reg u32 s3 = (u == 77) ? 77 : u;
    if ((ln & 1) != 0) {
        stg32(ptr_add(out32, ln, 4), s1 + s2 + s3 + (((u ^ 0x5A5A5A5Au) + 19) ^ ld));
    } else {
        stg32(ptr_add(out32, ln, 4), s1 + s2 + s3 + (((u ^ 0x5A5A5A5Au) + 19) + 3));
    }
    stg64(ptr_add(out64, ln, 8), p + u32_to_u64(u + f32_as_u32(f)));
}
"""
    secs, _ = compile_src(src)
    insns = dict(secs)[".text.k_c9_dyn_ldc_and_eq_sel"]
    assert misaligned_wide_operands(insns) == []
    dyn_ldcs = [(lo, hi) for lo, hi in insns if (lo & 0xFFFF) == 0x7B82 and ((lo >> 24) & 0xFF) != 0xFF]
    assert len(dyn_ldcs) == 3, f"expected 3 indexed LDCs (u32, f32, u64), got {len(dyn_ldcs)}"
    dyn_offs = sorted((((lo >> 40) & 0x3FFF) << 2) - 0x380 for lo, _ in dyn_ldcs)
    assert dyn_offs == [0, 32, 64], f"expected folded static base offsets [0, 32, 64], got {dyn_offs}"
    sels = [lo for lo, _ in insns if (lo & 0xFFFF) in (0x7207, 0x7807)]
    assert sels == [], f"expected equality-predicate SEL chains to fold away completely, got {len(sels)}"
    xor_5a = [lo for lo, _ in insns if (lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) == 0x5A5A5A5A]
    assert len(xor_5a) == 1, f"expected opt_hoist_dom_alu to hoist shared LOP3_I across diamond, got {len(xor_5a)}"
    ldg_rds = [((hi >> 49) & 0x7) for lo, hi in insns if (lo & 0xFFF) in (0x381, 0x981)]
    stg_rds = [((hi >> 49) & 0x7) for lo, hi in insns if (lo & 0xFFF) in (0x386, 0x986)]
    assert all(r == 7 for r in ldg_rds), f"expected unpredicated ro-addr LDG rd_bar elision (7), got {ldg_rds}"
    assert all(r < 6 for r in stg_rds), f"expected STG to retain sync rd_bar (<6), got {stg_rds}"

    gmem = bytearray(4096)
    cb = bytearray(0x500)
    u_vals = [10 * k + 77 for k in range(8)]
    f_vals = [1.5 * k + 0.25 for k in range(8)]
    p_vals = [0x1000000000000000 + k * 0x100000007 for k in range(8)]
    for k in range(8):
        struct.pack_into("<I", cb, 0x380 + k * 4, u_vals[k])
        struct.pack_into("<f", cb, 0x380 + 32 + k * 4, f_vals[k])
        struct.pack_into("<Q", cb, 0x380 + 64 + k * 8, p_vals[k])
    struct.pack_into("<QQQ", cb, 0x380 + 128, 0, 512, 1024)
    for ln in range(32):
        struct.pack_into("<I", gmem, 1024 + ln * 4, 77 if ln == 0 else (ln * 9 + 3))
    for ln in range(32):
        sim_sm121_lane(insns, ln, cb, gmem)
        idx = ln & 7
        uv = u_vals[idx]
        fbits = struct.unpack("<I", struct.pack("<f", f_vals[idx]))[0]
        ldv = 77 if ln == 0 else (ln * 9 + 3)
        exp64 = (p_vals[idx] + ((uv + fbits) & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        base_dom = ((uv ^ 0x5A5A5A5A) + 19) & 0xFFFFFFFF
        dom_v = (base_dom ^ ldv) if (ln & 1) else ((base_dom + 3) & 0xFFFFFFFF)
        exp32 = (ldv + ldv + uv + dom_v) & 0xFFFFFFFF
        assert struct.unpack_from("<Q", gmem, ln * 8)[0] == exp64
        assert struct.unpack_from("<I", gmem, 512 + ln * 4)[0] == exp32

    expect_error("kernel[32,16] b(blob[16,8] d, global u32* o){ stg32(o, param_u32(d, 16)); }", "E_PARAM_BOUNDS")
    expect_error("kernel[32,16] b(blob[16,8] d, global u32* o, f32 x){ stg32(o, param_u32(d, x)); }", "E_TYPE")
    expect_error("kernel[32,16] b(blob[16,8] d, global u32* o, u64 x){ stg32(o, param_u32(d, x)); }", "E_TYPE")

    gemma_hdr = (ROOT / "model-families" / "gemma4" / "source" / "gemma4_stage.h").read_text()
    i_128x128 = gemma_hdr.index("GEMMA4SKL2_g4_dense_mma_128x128")
    i_64x32 = gemma_hdr.index("GEMMA4SKL2_g4_dense_mma_64x32")
    assert i_128x128 < i_64x32, "GemmaDualDenseMma must check rows > 96u (128x128) before rows <= 128u (64x32)"

    audit_bin = ROOT / "build" / "sparkpipe_audit"
    if audit_bin.exists():
        with tempfile.TemporaryDirectory() as td:
            sm = pathlib.Path(td) / "a.c"
            sm.write_text("int x = 1;\nint y = 2;\nint z = 3;\n")
            r_clamp = subprocess.run([str(audit_bin), "dup", td, "--min-lines", "4294967297"], capture_output=True, text=True)
            assert r_clamp.returncode == 0, r_clamp.stderr
            long_root = ("./" * 2050) + td
            for subcmd in ("size", "comments", "dup", "purity", "defaults"):
                r_ovf = subprocess.run([str(audit_bin), subcmd, long_root], capture_output=True, text=True)
                assert r_ovf.returncode != 0 and "path overflow" in (r_ovf.stdout + r_ovf.stderr), (subcmd, r_ovf.returncode, r_ovf.stdout, r_ovf.stderr)


def test_cycle10_smem_wide_sel_reuse_and_regressions():
    sxt24 = lambda v: ((v & 0xFFFFFF) - 0x1000000) if (v & 0x800000) else (v & 0xFFFFFF)
    smem_src = """
kernel[32, 32] k_smem_c10(blob[64, 8] pb, global u32* out, u32 idx) {
    shared u32 s[160];
    reg u32 ln = lane_id();
    sts32(s, (ln + 4) + 3, ln * 11 + 5);
    sts32_addr((smem_base(s) + (ln << 2)) + 256, ln * 7 + 9);
    reg u32 bsh = (ln + 100) << 2;
    sts32_addr(smem_base(s) + bsh, bsh + 1);
    warpsync();
    reg u32 v0 = lds32(s, (ln + 3) + 4);
    reg u32 v1 = lds32_addr((smem_base(s) + 256) + (ln << 2));
    reg u32 v2 = lds32_addr(smem_base(s) + ((ln + 100) << 2));
    reg u32 v3 = param_u32(pb, ((idx & 3) + 2) << 2);
    stg32(ptr_add(out, ln, 4), v0 + v1 + v2 + v3);
}
"""
    secs_sm, _ = compile_src(smem_src)
    ins_sm = secs_sm[0][1]
    lds_offs = [sxt24(lo >> 40) for lo, _ in ins_sm if (lo & 0xFFFF) == 0x7984]
    sts_offs = [sxt24(lo >> 40) for lo, _ in ins_sm if (lo & 0xFFF) in (0x388, 0x988)]
    assert 28 in lds_offs and 256 in lds_offs and 400 in lds_offs, lds_offs
    assert 28 in sts_offs and 256 in sts_offs, sts_offs
    ldc_offs = [(((lo >> 40) & 0x3FFF) << 2) for lo, _ in ins_sm if (lo & 0xFFFF) == 0x7B82]
    assert (0x380 + 8) in ldc_offs, ldc_offs
    gsm = bytearray(1024)
    cbsm = bytearray(0x400)
    for k in range(16):
        struct.pack_into("<I", cbsm, 0x380 + k * 4, 1000 + k * 37)
    struct.pack_into("<QI", cbsm, 0x380 + 64, 256, 5)
    for ln in range(32):
        sim_sm121_lane(ins_sm, ln, cbsm, gsm, smem=bytearray(1024))
        v0 = ln * 11 + 5
        v1 = ln * 7 + 9
        v2 = ((ln + 100) << 2) + 1
        v3 = 1000 + ((5 & 3) + 2) * 37
        assert struct.unpack_from("<I", gsm, 256 + ln * 4)[0] == (v0 + v1 + v2 + v3) & 0xFFFFFFFF

    wide_dom_src = """
kernel[32, 32] k_wide_dom(global u32* base, global u32* out, u32 n) {
    reg u32 ln = tid_x();
    reg u64 p1 = ptr_add(base, 32, 4);
    reg u64 p2 = ptr_add(base, 64, 4);
    reg u32 acc = 0;
    for (reg u32 step = 0; step < n; step += 1) {
        reg u32 idx = ln + (step & 3);
        reg u32 a0 = ldg32_stream(ptr_add(base, idx, 4));
        reg u32 a1 = ldg32_stream(ptr_add(p1, idx, 4));
        reg u32 a2 = ldg32_stream(ptr_add(p2, idx, 4));
        reg u32 a3 = ldg32_stream(ptr_add(base, idx + 8, 4));
        acc += (a0 ^ a1) + (a2 ^ a3);
    }
    stg32(ptr_add(out, ln, 4), acc);
}
"""
    secs_wd, _ = compile_src(wide_dom_src)
    ins_wd = secs_wd[0][1]
    imad_w_wd = [(lo, hi) for lo, hi in ins_wd if (lo & 0xFFFF) in (0x7825, 0x7225)]
    assert len(imad_w_wd) == 2, f"expected 1 loop IMAD.WIDE + 1 store IMAD.WIDE, got {len(imad_w_wd)}"
    ldg_offs_wd = sorted(sxt24(lo >> 40) for lo, _ in ins_wd if (lo & 0xFFF) == 0x981)
    assert ldg_offs_wd == [0, 32, 128, 256], ldg_offs_wd
    gwd = bytearray(4096)
    cbwd = bytearray(0x400)
    struct.pack_into("<QQI", cbwd, 0x380, 128, 2048, 3)
    for k in range(160):
        struct.pack_into("<I", gwd, 128 + k * 4, (k * 2654435761 + 13) & 0xFFFFFFFF)
    for ln in range(32):
        sim_sm121_lane(ins_wd, ln, cbwd, gwd)
        acc = 0
        for st in range(3):
            idx = ln + (st & 3)
            vals = [struct.unpack_from("<I", gwd, 128 + (idx + d) * 4)[0] for d in (0, 32, 64, 8)]
            acc = (acc + (vals[0] ^ vals[1]) + (vals[2] ^ vals[3])) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gwd, 2048 + ln * 4)[0] == acc

    wrap_src = """
kernel[32, 32] k_wide_wrap(global u32* base, global u32* out, u32 x) {
    reg u32 a = ldg32_stream(ptr_add(base, x, 4));
    reg u32 b = ldg32_stream(ptr_add(base, x + 8, 4));
    stg32(out, a ^ b);
}
"""
    secs_wr, _ = compile_src(wrap_src)
    ins_wr = secs_wr[0][1]
    assert sum(1 for lo, _ in ins_wr if (lo & 0xFFFF) in (0x7825, 0x7225)) == 2, "potentially wrapping u32 x + 8 must not fold into 64-bit displacement"

    sel_src = """
kernel[32, 32] k_sel_c10(global u32* out, u32 thresh) {
    reg u32 ln = lane_id();
    reg u32 b = (ln > thresh) ? 1 : 0;
    reg u32 m = b * 13;
    reg u32 sl = b << 5;
    reg u32 sr = (b * 12) >> 2;
    reg u32 ng = 0 - b;
    reg u32 lp = (b ^ 0xFF) & 0x3F;
    reg u32 fp = f32_as_u32(u32_to_f32(b * 3));
    reg u32 dup = (ln > thresh) ? 13 : 0;
    stg32(ptr_add(out, ln, 4), m + sl + sr + ng + lp + fp + dup);
}
"""
    secs_sl, _ = compile_src(sel_src)
    ins_sl = secs_sl[0][1]
    assert not any((lo & 0xFFFF) == 0x7245 for lo, _ in ins_sl), "I2FP_U32 on SEL_I(RZ, v) must fold to SEL_I"
    gsl = bytearray(1024)
    cbsl = bytearray(0x400)
    struct.pack_into("<QI", cbsl, 0x380, 128, 11)
    for ln in range(32):
        sim_sm121_lane(ins_sl, ln, cbsl, gsl)
        b = 1 if ln > 11 else 0
        fp = struct.unpack("<I", struct.pack("<f", float(b * 3)))[0]
        exp = (b * 13 + (b << 5) + ((b * 12) >> 2) + ((-b) & 0xFFFFFFFF) + ((b ^ 0xFF) & 0x3F) + fp + (13 if b else 0)) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gsl, 128 + ln * 4)[0] == exp

    reuse_src = """
kernel[32, 32] k_reuse_c10(global u32* src, global u32* dst) {
    reg u32 ln = lane_id();
    reg f32 a = u32_as_f32(ldg32_stream(ptr_add(src, ln, 4)));
    reg f32 b = u32_as_f32(ldg32_stream(ptr_add(src, ln + 32, 4)));
    reg f32 m0 = a * b;
    reg f32 m1 = a * 2.5f;
    reg f32 s0 = m0 + m1;
    reg f32 s1 = m0 + 1.25f;
    reg f32 x0 = maxf(s0, s1);
    reg f32 x1 = minf(s0, b);
    reg u32 c0 = (x0 > x1) ? f32_as_u32(x0) : f32_as_u32(x1);
    reg u32 c1 = (x0 < b) ? f32_as_u32(x0) : c0;
    stg32(ptr_add(dst, ln, 4), c1 ^ pack_u16x2(c0, c1));
}
"""
    secs_ru, _ = compile_src(reuse_src)
    ins_ru = secs_ru[0][1]
    assert sum(((hi >> 58) & 0xF) != 0 for lo, hi in ins_ru if (lo & 0xFFF) in (0x220, 0x820, 0x221, 0x421) or (lo & 0xFFFF) in (0x7209, 0x7207, 0x7807, 0x720B, 0x780B, 0x7816)) >= 3
    gru = bytearray(2048)
    cbru = bytearray(0x400)
    struct.pack_into("<QQ", cbru, 0x380, 128, 1024)
    for k in range(64):
        struct.pack_into("<f", gru, 128 + k * 4, (k - 20) * 0.375)
    f32r = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    for ln in range(32):
        sim_sm121_lane(ins_ru, ln, cbru, gru)
        av = struct.unpack_from("<f", gru, 128 + ln * 4)[0]
        bv = struct.unpack_from("<f", gru, 128 + (ln + 32) * 4)[0]
        m0, m1 = f32r(av * bv), f32r(av * 2.5)
        s0, s1 = f32r(m0 + m1), f32r(m0 + 1.25)
        x0, x1 = max(s0, s1), min(s0, bv)
        c0 = struct.unpack("<I", struct.pack("<f", x0 if x0 > x1 else x1))[0]
        c1 = struct.unpack("<I", struct.pack("<f", x0))[0] if x0 < bv else c0
        pk = ((c1 & 0xFFFF) << 16) | (c0 & 0xFFFF)
        assert struct.unpack_from("<I", gru, 1024 + ln * 4)[0] == (c1 ^ pk)

    m4_txt = (SKL2_DIR / "kernels" / "mistral4.skl2").read_text(encoding="utf-8")
    assert "u64_lo(dst_stride)" not in m4_txt and "u64_lo(layer_off)" not in m4_txt

    secs_u1, _ = compile_src("""
kernel[32, 32] k_unaligned_blob(u8 a, blob[24, 1] b, u16 c, blob[16, 2] b2, global u64* out64, global u32* out32) {
    reg u32 idx = lane_id() & 3;
    stg32(ptr_add(out32, lane_id(), 4), param_u32(b, 0) ^ param_u32(b, idx << 2) ^ param_u32(b2, 4));
    stg64(ptr_add(out64, lane_id(), 8), param_u64(b, 8));
}
""")
    ins_u1 = dict(secs_u1)[".text.k_unaligned_blob"]
    cbu1, gmu1 = bytearray(0x500), bytearray(512)
    cbu1[0x380] = 0xAA
    for k in range(6):
        struct.pack_into("<I", cbu1, 0x381 + k * 4, 0x11223344 + k * 0x01020304)
    struct.pack_into("<I", cbu1, 0x39C + 4, 0xCAFEBABE)
    struct.pack_into("<QQ", cbu1, 0x3B0, 256, 0)
    for ln in range(32):
        sim_sm121_lane(ins_u1, ln, cbu1, gmu1)
        w32 = (0x11223344 ^ (0x11223344 + (ln & 3) * 0x01020304) ^ 0xCAFEBABE) & 0xFFFFFFFF
        w64 = struct.unpack_from("<Q", cbu1, 0x381 + 8)[0]
        assert struct.unpack_from("<I", gmu1, ln * 4)[0] == w32
        assert struct.unpack_from("<Q", gmu1, 256 + ln * 8)[0] == w64

    secs_u2, _ = compile_src("""
kernel[32, 32] k_misaligned_ldc64(u32 pad, blob[16, 4] b4, blob[64, 8] b8, global u64* out) {
    reg u32 idx = lane_id() & 3;
    stg64(ptr_add(out, lane_id(), 8), param_u64(b4, 0) + param_u64(b8, (idx << 3) + 4));
}
""")
    ins_u2 = dict(secs_u2)[".text.k_misaligned_ldc64"]
    assert all(((((lo >> 40) & 0x3FFF) << 2) & 7) == 0 for lo, hi in ins_u2 if (lo & 0xFFFF) == 0x7B82 and (hi & 0xFF00) == 0x0A00)
    cbu2, gmu2 = bytearray(0x500), bytearray(512)
    struct.pack_into("<Q", cbu2, 0x384, 0x0123456789ABCDEF)
    for k in range(16):
        struct.pack_into("<I", cbu2, 0x398 + k * 4, (0x10000000 + k * 0x1111111) & 0xFFFFFFFF)
    struct.pack_into("<Q", cbu2, 0x3D8, 0)
    for ln in range(32):
        sim_sm121_lane(ins_u2, ln, cbu2, gmu2)
        v_dyn = struct.unpack_from("<Q", cbu2, 0x398 + ((ln & 3) << 3) + 4)[0]
        assert struct.unpack_from("<Q", gmu2, ln * 8)[0] == (0x0123456789ABCDEF + v_dyn) & 0xFFFFFFFFFFFFFFFF

    secs_u3, _ = compile_src("""
kernel[32, 32] k_coff_gt_7ffc(blob[16000, 8] b0, blob[16000, 8] b1, u32 tail, global u32* out) {
    stg32(ptr_add(out, lane_id(), 4), tail + param_u32(b1, 15996));
}
""")
    ins_u3 = dict(secs_u3)[".text.k_coff_gt_7ffc"]
    assert not any((((lo >> 40) & 0x3FFF) << 2) >= 0x8000 for lo, _ in ins_u3 if (lo & 0xFFFF) == 0x7B82)
    cbu3, gmu3 = bytearray(0x10000), bytearray(256)
    struct.pack_into("<I", cbu3, 0x4200 + 15996, 0x33445566)
    struct.pack_into("<I", cbu3, 0x8080, 0x11220000)
    struct.pack_into("<Q", cbu3, 0x8088, 0)
    sim_sm121_lane(ins_u3, 0, cbu3, gmu3)
    assert struct.unpack_from("<I", gmu3, 0)[0] == (0x11220000 + 0x33445566) & 0xFFFFFFFF

    for skl_rel, k_names in (
        ("inkling2.skl2", ("ink2_tap_f32_to_bf16", "ink2_tap_bf16")),
        ("mistral4.skl2", ("m4_tap_copy_bf16_256",)),
        ("norm_rope.skl2", ("lm_add_rows_strided_pdl_bf16x8", "lm_copy_rows_strided_pdl_bf16x8", "lm_situ_mul_pdl", "lm_stream_mean_rows_pdl")),
        ("moe_route.skl2", ("d41_sum_sources_f32_256", "d41_sum_gathered_256", "d41_finalize_slice_256")),
        ("stage_mem.skl2", ("d41_whole_block_max_256", "d41_whole_block_apply_256")),
        ("attention.skl2", ("qwen_hybrid_multi_merge_gate_gen", "sh_attn_latent_merge_256", "sh_attn_latent_fold_256", "sh_attn_latent_split_merge_256", "sh_gqa_shard_merge_256")),
    ):
        secs_f, _ = compile_src((SKL2_DIR / "kernels" / skl_rel).read_text(encoding="utf-8"), filename=skl_rel)
        sec_map = dict(secs_f)
        for kn in k_names:
            ins_k = sec_map[f".text.{kn}"]
            assert any((lo & 0xFFFF) == 0x7235 for lo, _ in ins_k), f"{skl_rel}:{kn} missing 64-bit IADD64 stride arithmetic"

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((
        *DEFAULT_SKL2_HEADERS,
        "build/skl2_allreduce_embedded.h",
        "build/skl2_drafters_embedded.h",
        "build/skl2_raon1_embedded.h",
        "build/skl2_glm5next_embedded.h",
    ))
    for lib_tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/sparkpipe_pack"):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-c10-bugs-") as td:
        tdp = pathlib.Path(td)
        pack_bin = ROOT / "build" / "sparkpipe_pack"
        out_pk = tdp / "out.pack"
        ckpt_dir = tdp / "ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text('{"model_type": "raon1_nano", "hidden_size": 128, "num_hidden_layers": 1, "vocab_size": 256, "num_attention_heads": 4, "q_lora_rank": 64, "kv_lora_rank": 64, "intermediate_size": 256}\n', encoding="utf-8")
        st_hdr = b'{"model.embed_tokens.weight":{"dtype":"BF16","shape":[256,128],"data_offsets":[0,65536]}}'
        st_hdr += b" " * ((8 - (len(st_hdr) % 8)) % 8)
        (ckpt_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + b"\x00" * 32)
        for bad_args in (
            ["pack-raon1", str(ckpt_dir), str(out_pk), "--tp", "2", "--rank", "-1"],
            ["pack-raon1", str(ckpt_dir), str(out_pk), "--tp", "0", "--rank", "0"],
            ["pack-raon1", str(ckpt_dir), str(out_pk), "--tp", "2", "--rank", "4294967296"],
            ["pack-raon1", str(ckpt_dir), str(out_pk), "--tp", "2", "--rank", "0x"],
        ):
            r_cli = subprocess.run([str(pack_bin), *bad_args], capture_output=True, text=True)
            assert r_cli.returncode == 2, (bad_args, r_cli.returncode, r_cli.stderr)
        r_trunc = subprocess.run([str(pack_bin), "pack-raon1", str(ckpt_dir), str(out_pk)], capture_output=True, text=True)
        assert r_trunc.returncode != 0, (r_trunc.returncode, r_trunc.stderr)
        (ckpt_dir / "config.json").write_text('{"model_type": "raon1_nano", "hidden_size": 4294967296, "num_hidden_layers": 1, "vocab_size": 256}\n', encoding="utf-8")
        r_ovf = subprocess.run([str(pack_bin), "pack-raon1", str(ckpt_dir), str(out_pk)], capture_output=True, text=True)
        assert r_ovf.returncode != 0, r_ovf.stderr

        c_probe = tdp / "c10_regressions.c"
        c_bin = tdp / "c10_regressions"
        c_probe.write_text(
            '#include <assert.h>\n'
            '#include <stdint.h>\n'
            '#include <stdio.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            '#include "inference/kernels/dflash2_stage_common.h"\n'
            '#include "inference/kernels/dspark_standard_transformer.h"\n'
            '#include "sparkpipe/spark_raon1_stage_model.h"\n'
            '#include "model-families/raon1/source/raon1_stage.h"\n'
            '#include "sparkpipe/spark_glm53_flash_tp16_stage_model.h"\n'
            '#include "model-families/glm5_next/source/glm5_next_stage.h"\n'
            'static SparkStatus noop_ring_cb(DsparkRingSequence *s, uint32_t n, void *c) { (void)s; (void)n; (void)c; return SPARK_STATUS_OK; }\n'
            'static void write_glm_pack(const char *path, uint32_t tkind, uint64_t dir_off) {\n'
            '    uint8_t img[512]; Glm5NextPackHeader h; Glm5NextPackEntry e;\n'
            '    memset(img, 0, sizeof(img)); memset(&h, 0, sizeof(h)); memset(&e, 0, sizeof(e));\n'
            '    h.magic = GLM5_NEXT_PACK_MAGIC; h.format_version = GLM5_NEXT_PACK_VERSION;\n'
            '    h.header_bytes = sizeof(h); h.directory_entry_bytes = sizeof(e);\n'
            '    h.codec_abi_version = SPARK_WEIGHT_CODEC_ABI_VERSION;\n'
            '    h.tp_degree = 16u; h.tp_rank = 0u; h.stage_count = 1u; h.stage_index = 0u;\n'
            '    h.layer_count = G5N_LAYERS; h.total_layer_count = G5N_LAYERS;\n'
            '    h.hidden_dimension = G5N_HIDDEN; h.vocab_count = G5N_VOCAB; h.routed_expert_count = G5N_EXPERTS;\n'
            '    h.tensor_count = 2u; h.file_bytes = sizeof(img); h.directory_offset = dir_off;\n'
            '    h.linear_weight_codec = SPARK_WEIGHT_CODEC_BF16; h.expert_weight_codec = SPARK_WEIGHT_CODEC_BF16; h.kv_cache_codec = SPARK_WEIGHT_CODEC_BF16;\n'
            '    e.tensor_kind = tkind; e.layer_index = GLM5_NEXT_PACK_GLOBAL_LAYER;\n'
            '    e.weight_codec = SPARK_WEIGHT_CODEC_BF16; e.rows = 1u; e.columns = G5N_HIDDEN;\n'
            '    e.payload_offset = 256u; e.payload_bytes = (uint64_t)G5N_HIDDEN * 2u < 256u ? (uint64_t)G5N_HIDDEN * 2u : 128u;\n'
            '    memcpy(img, &h, sizeof(h));\n'
            '    if (dir_off <= sizeof(img) - sizeof(e)) memcpy(img + dir_off, &e, sizeof(e));\n'
            '    FILE *f = fopen(path, "wb"); assert(f != 0);\n'
            '    assert(fwrite(img, 1u, sizeof(img), f) == sizeof(img)); fclose(f);\n'
            '}\n'
            'int main(const int argc, const char **argv) {\n'
            '    assert(argc == 2);\n'
            '    SparkDraftProposePlan plan; memset(&plan, 0, sizeof(plan));\n'
            '    plan.requested = UINT32_MAX; plan.limit = UINT32_MAX;\n'
            '    SparkDraftPlanFinish(8u, &plan);\n'
            '    assert(plan.drafts == 8u && plan.tree == 0u);\n'
            '    SparkJsonDocument doc; const char *jtxt = "{\\"tensors\\":{\\"w\\":{\\"offset\\":16,\\"bytes\\":32}}}";\n'
            '    assert(SparkJsonParseText(jtxt, strlen(jtxt), &doc) == SPARK_STATUS_OK);\n'
            '    const void *vp = 0; const uint16_t *bp = 0;\n'
            '    assert(DsparkTensorBytes(0, &doc, UINT64_MAX - 8u, "t", "w", 32u, &vp) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    assert(DsparkTensorBf16(0, &doc, 0u, "t", "w", (UINT64_MAX / 2u) + 1u, &bp) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    SparkJsonDocumentDestroy(&doc);\n'
            '    DsparkPagedPool pp; memset(&pp, 0, sizeof(pp));\n'
            '    DsparkPagedPoolConfig(&pp, 16u, 0u, 4096u, 4u, 4u, 65536u);\n'
            '    assert(DsparkPagedFind(&pp, 1u, 1u) == 0);\n'
            '    DsparkPagedPoolConfig(&pp, 16u, 4u, 4096u, 4u, 4u, 65536u);\n'
            '    DsparkPagedSequence *ps = DsparkPagedFind(&pp, 1u, 1u); assert(ps != 0);\n'
            '    assert(DsparkPagedEnsurePages(&pp, ps, UINT64_MAX - 4u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    uint16_t tap_val[8] = {0}; uint32_t req_idx = 0u; SparkTapStreamHello hello;\n'
            '    SparkTapStreamReaderFrame fr; memset(&hello, 0, sizeof(hello)); memset(&fr, 0, sizeof(fr));\n'
            '    hello.hidden = 1u; fr.hello = &hello; fr.required_count = 1u; fr.required_index = &req_idx; fr.row_elements = 1u; fr.rows = tap_val;\n'
            '    fr.header.sequence_id = 1u; fr.header.first_position = 60u; fr.header.row_count = 8u;\n'
            '    uint64_t fc = 0u, rc = 0u;\n'
            '    assert(DsparkPagedIngestFrame(&pp, 1u, 1u, 8u, &fr, 0, 0, 0, 0, 0, &fc, &rc, 0, 0, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    DsparkPagedFreeAll(&pp);\n'
            '    DsparkRingPool rp; memset(&rp, 0, sizeof(rp)); rp.window = 16u;\n'
            '    fr.header.first_position = (uint64_t)UINT32_MAX - 2u; fr.header.row_count = 4u;\n'
            '    assert(DsparkRingIngestFrame(&rp, 1u, 1u, 8u, &fr, 0, 0, 0, 0, 0, &fc, &rc, noop_ring_cb, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Dflash2Config dfc; memset(&dfc, 0, sizeof(dfc)); dfc.vocab = 256u; dfc.log_tag = "df"; dfc.bad_pack_fmt = "bad %s";\n'
            '    Dflash2Draft dfd; Dflash2State dfs; DsparkRingSequence rseq; uint32_t spl = 0u;\n'
            '    memset(&dfd, 0, sizeof(dfd)); memset(&dfs, 0, sizeof(dfs)); memset(&rseq, 0, sizeof(rseq));\n'
            '    dfs.cfg = &dfc; dfs.forward.host_draft = &dfd;\n'
            '    assert(Dflash2Prepare(&dfs, &rseq, 0u, (uint64_t)UINT32_MAX - 2u, 0u, 0, 0u, &spl) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    const char *bad_df = "{\\"config\\":{\\"checkpoint_config\\":{\\"hidden_size\\":128,\\"sliding_window\\":2048,\\"is_causal\\":false,\\"intermediate_size\\":4294967296,\\"num_hidden_layers\\":1,\\"num_attention_heads\\":65536,\\"num_key_value_heads\\":1,\\"head_dim\\":65536,\\"vocab_size\\":256,\\"rms_norm_eps\\":1e-5,\\"dflash_config\\":{\\"block_size\\":8,\\"conv_group_size\\":16,\\"conv_kernel_size\\":2,\\"selector_rank\\":256,\\"selector_top_k\\":16,\\"target_layer_ids\\":[0]},\\"rope_parameters\\":{\\"rope_theta\\":10000.0}}}}";\n'
            '    dfc.hidden = 128u; dfc.layers = 1u; dfc.taps = 1u;\n'
            '    assert(SparkJsonParseText(bad_df, strlen(bad_df), &doc) == SPARK_STATUS_OK);\n'
            '    assert(Dflash2ReadShape(&dfs, &doc) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    SparkJsonDocumentDestroy(&doc);\n'
            '    DsparkStandardConfig dsc; DsparkStandardDraft dsd; DsparkStandardState dss;\n'
            '    memset(&dsc, 0, sizeof(dsc)); memset(&dsd, 0, sizeof(dsd)); memset(&dss, 0, sizeof(dss));\n'
            '    dsc.vocab = 256u; dsc.block = 8u; dsc.window = 64u; dss.cfg = &dsc; dss.forward.host_draft = &dsd;\n'
            '    assert(DsparkStandardPrepareRing(&dss, &rseq, 0u, (uint64_t)UINT32_MAX - 2u, 0u, 0, 4u, &spl) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Glm5NextModelState gs; SparkStageRunnerModelGeometry gg;\n'
            '    memset(&gs, 0, sizeof(gs)); memset(&gg, 0, sizeof(gg)); gs.base.tp_degree = 16u;\n'
            '    write_glm_pack(argv[1], 64u, 128u);\n'
            '    assert(Glm5NextPackOpen(&gs, argv[1], SPARK_WEIGHT_CODEC_BF16, &gg) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    free(gs.entries); memset(&gs, 0, sizeof(gs)); gs.base.tp_degree = 16u;\n'
            '    write_glm_pack(argv[1], 0u, UINT64_C(0) - 128u);\n'
            '    assert(Glm5NextPackOpen(&gs, argv[1], SPARK_WEIGHT_CODEC_BF16, &gg) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    free(gs.entries);\n'
            '    {\n'
            '        const char *rj = "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":1,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":3,\\"vocab\\":256,\\"ple_dim\\":64},\\"tensors\\":{}}";\n'
            '        uint8_t rimg[512]; uint32_t m = SPARK_NAMED_PACK_MAGIC, v = SPARK_NAMED_PACK_VERSION; uint64_t jb = strlen(rj);\n'
            '        memset(rimg, 0, sizeof(rimg)); memcpy(rimg, &m, 4u); memcpy(rimg + 4u, &v, 4u); memcpy(rimg + 8u, &jb, 8u); memcpy(rimg + 16u, rj, jb);\n'
            '        FILE *rf = fopen(argv[1], "wb"); assert(rf != 0); assert(fwrite(rimg, 1u, sizeof(rimg), rf) == sizeof(rimg)); fclose(rf);\n'
            '        Raon1State rs; SparkStageRunnerConfiguration ro; memset(&rs, 0, sizeof(rs)); memset(&ro, 0, sizeof(ro)); ro.tp_degree = 1u; ro.tp_rank = 0u;\n'
            '        assert(SparkNamedPackOpen(argv[1], SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, &rs.pack_state.pack) == SPARK_STATUS_OK);\n'
            '        assert(Raon1ConfigFn(&rs, &ro) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '        SparkNamedPackClose(&rs.pack_state.pack);\n'
            '    }\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        cc_cmd = [
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH", "-DRAON1_TP_DEGREE=1u",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
            f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            f"-I{ROOT / 'model-families' / 'raon1' / 'include'}",
            f"-I{ROOT / 'modules' / 'raon1_resident_decode_stage' / 'include'}",
            f"-I{ROOT / 'model-families' / 'glm5_next' / 'include'}",
            f"-I{ROOT / 'modules' / 'glm53_flash_tp16_resident_decode_stage' / 'include'}",
            str(c_probe),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-o", str(c_bin),
        ]
        subprocess.run(cc_cmd, cwd=str(ROOT), check=True)
        subprocess.run([str(c_bin), str(tdp / "bad_glm.pack")], cwd=str(ROOT), check=True)


def test_cycle11_peepholes_kz_ernie55_and_packer_regressions():
    secs_w, _ = compile_src("""
kernel[32, 32] k_c11_wide(global u32* src, global u64* out64, global u32* out32, u64 base, u32 off) {
    reg u32 ln = lane_id();
    reg u32 idx = ln & 7;
    reg u64 sum64 = base + u32_to_u64(off);
    reg u32 v0 = ldg32_stream(ptr_add(src, idx * 6, 4));
    reg u32 v1 = ldg32_stream(ptr_add(src, idx << 3, 4));
    stg64(ptr_add(out64, ln, 8), sum64);
    stg32(ptr_add(out32, ln, 4), v0 ^ v1);
}
""")
    ins_w = secs_w[0][1]
    assert not any((lo & 0xFFFF) == 0x7235 for lo, _ in ins_w), "base + u32_to_u64(off) must fold IADD64 -> IMAD_WIDE_I"
    assert not any((lo & 0xFFFF) == 0x7824 for lo, _ in ins_w), "idx * 6 into ptr_add(..., 4) must fuse into IMAD_WIDE_I 24"
    imad_w_imms = [((lo >> 32) & 0xFFFFFFFF) for lo, _ in ins_w if (lo & 0xFFFF) == 0x7825]
    assert 1 in imad_w_imms and 24 in imad_w_imms and 32 in imad_w_imms, imad_w_imms
    cbw, gmw = bytearray(0x400), bytearray(4096)
    for k in range(80):
        struct.pack_into("<I", gmw, 256 + k * 4, (0x13579BDF * (k + 1)) & 0xFFFFFFFF)
    struct.pack_into("<QQQQI", cbw, 0x380, 256, 1024, 2048, 0x123456789ABCDEF0, 0xFEDCBA98)
    for ln in range(32):
        sim_sm121_lane(ins_w, ln, cbw, gmw)
        idx = ln & 7
        exp32 = struct.unpack_from("<I", gmw, 256 + idx * 24)[0] ^ struct.unpack_from("<I", gmw, 256 + idx * 32)[0]
        assert struct.unpack_from("<Q", gmw, 1024 + ln * 8)[0] == (0x123456789ABCDEF0 + 0xFEDCBA98) & 0xFFFFFFFFFFFFFFFF
        assert struct.unpack_from("<I", gmw, 2048 + ln * 4)[0] == exp32

    secs_is, _ = compile_src("""
kernel[32, 32] k_c11_isetp(global u32* out, u32 x, u32 y) {
    reg u32 ln = lane_id();
    reg u32 c0 = ((x + 17) == 50) ? 1 : 0;
    reg u32 c1 = ((x + 2) == 1) ? 2 : 0;
    reg u32 c2 = ((x - 9) != 4) ? 4 : 0;
    reg u32 c3 = (((y & 0xFF) + 10) < 30) ? 8 : 0;
    reg u32 c4 = ((x + 10) < 30) ? 16 : 0;
    reg u32 c5 = ((x ^ 0xA5A500FF) == 0x12340055) ? 32 : 0;
    reg u32 c6 = ((x >> 5) >= 7) ? 64 : 0;
    stg32(ptr_add(out, ln, 4), c0 | c1 | c2 | c3 | c4 | c5 | c6);
}
""")
    ins_is = secs_is[0][1]
    isetp_imms = [((lo >> 32) & 0xFFFFFFFF) for lo, _ in ins_is if (lo & 0xFFFF) == 0x780C]
    assert 33 in isetp_imms and 0xFFFFFFFF in isetp_imms and 13 in isetp_imms, isetp_imms
    assert 20 in isetp_imms and (0xA5A500FF ^ 0x12340055) in isetp_imms and (7 << 5) in isetp_imms, isetp_imms
    cbis, gmis = bytearray(0x400), bytearray(512)
    for xv, yv in ((33, 0x105), (0xFFFFFFFF, 0x114), (0xFFFFFFFC, 0x113), (13, 0x100), (0xA5A500FF ^ 0x12340055, 25), (223, 19), (224, 20)):
        struct.pack_into("<QII", cbis, 0x380, 0, xv, yv)
        sim_sm121_lane(ins_is, 0, cbis, gmis)
        exp = ((1 if ((xv + 17) & 0xFFFFFFFF) == 50 else 0) |
               (2 if ((xv + 2) & 0xFFFFFFFF) == 1 else 0) |
               (4 if ((xv - 9) & 0xFFFFFFFF) != 4 else 0) |
               (8 if ((yv & 0xFF) + 10) < 30 else 0) |
               (16 if ((xv + 10) & 0xFFFFFFFF) < 30 else 0) |
               (32 if (xv ^ 0xA5A500FF) == 0x12340055 else 0) |
               (64 if (xv >> 5) >= 7 else 0))
        assert struct.unpack_from("<I", gmis, 0)[0] == exp, (hex(xv), hex(yv), struct.unpack_from("<I", gmis, 0)[0], exp)

    secs_kz, _ = compile_src("""
kernel[32, 32] k_c11_kz_bf16(global u8* b8, global u16* b16, global u32* out, u32 x, f32 fa, f32 fb) {
    reg u32 ln = lane_id();
    reg u32 u = ldg8_stream(ptr_add(b8, ln, 1));
    reg u32 h = ldg16_stream(ptr_add(b16, ln, 2));
    reg u32 pc = popc(x ^ ln);
    reg u32 z = (u >> 8) + (u & 0xFF00) + (h >> 16) + (pc >> 6) + ((x - x) * 9);
    reg u32 id = (u & 0xFF) + (h & 0xFFFF) + (pc & 0x3F);
    reg u32 lo_b = f32_as_u32(bf16_lo(pack_bf16x2(fa, fb)));
    reg u32 hi_b = f32_as_u32(bf16_hi(pack_bf16x2(fa, fb)));
    stg32(ptr_add(out, ln, 4), z + id + (lo_b ^ hi_b));
}
""")
    ins_kz = secs_kz[0][1]
    assert not any((lo & 0xFFFF) == 0x7819 for lo, _ in ins_kz), "known-zero shifts and bf16_lo SHF_L_I 16 must fold away"
    assert not any((lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) in (0xFF, 0xFFFF, 0x3F, 0xFF00, 0xFFFF0000) for lo, _ in ins_kz)
    cbkz, gmkz = bytearray(0x400), bytearray(1024)
    for k in range(32):
        gmkz[64 + k] = (k * 7 + 3) & 0xFF
        struct.pack_into("<H", gmkz, 128 + k * 2, (k * 513 + 17) & 0xFFFF)
    fa_v, fb_v = 1.3759765625, -2.62890625
    struct.pack_into("<QQQIff", cbkz, 0x380, 64, 128, 256, 0xF0F0A5A5, fa_v, fb_v)
    bf16_rne = lambda fv: ((struct.unpack("<I", struct.pack("<f", fv))[0] + 0x7FFF + ((struct.unpack("<I", struct.pack("<f", fv))[0] >> 16) & 1)) & 0xFFFF0000)
    for ln in range(32):
        sim_sm121_lane(ins_kz, ln, cbkz, gmkz)
        uv = gmkz[64 + ln]
        hv = struct.unpack_from("<H", gmkz, 128 + ln * 2)[0]
        pcv = bin((0xF0F0A5A5 ^ ln) & 0xFFFFFFFF).count("1")
        exp = (uv + hv + pcv + ((bf16_rne(fa_v) >> 16 << 16) ^ (bf16_rne(fb_v) >> 16 << 16))) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gmkz, 256 + ln * 4)[0] == exp

    secs_clob, _ = compile_src("""
kernel[32, 32] k_c11_bf16_clob(global u32* out, f32 fa, f32 fb) {
    reg u32 pk = pack_bf16x2(fa, fb);
    reg u32 lo_b = f32_as_u32(bf16_lo(pk));
    reg u32 hi_b = f32_as_u32(bf16_hi(pk));
    stg32(ptr_add(out, lane_id(), 4), lo_b ^ hi_b);
}
""")
    cbcl, gmcl = bytearray(0x400), bytearray(256)
    struct.pack_into("<Qff", cbcl, 0x380, 0, fa_v, fb_v)
    sim_sm121_lane(secs_clob[0][1], 0, cbcl, gmcl)
    assert struct.unpack_from("<I", gmcl, 0)[0] == (bf16_rne(fa_v) ^ bf16_rne(fb_v))

    secs_2620, _ = compile_src("""
kernel[32, 32] k_2620_sel_lop3(global u32* out, u32 flag, blob[8, 4] b, u32 off) {
    reg u32 ln = lane_id();
    reg u32 x1 = (flag != 0) ? 5 : 0;
    reg u32 x2 = (flag != 0) ? 5 : 0;
    reg u32 x3 = (flag != 0) ? 5 : 0;
    reg i32 sn = (flag != 0) ? -7 : 0;
    reg u32 v_or = x1 | 0xF0;
    reg u32 v_all = x2 | 0xFF;
    reg u32 v_xor = x3 ^ 0xFF;
    reg u32 v_s0 = sn >> 0;
    reg u32 v_dyn = param_u32(b, off + 1);
    stg32(ptr_add(out, ln, 4), (v_or ^ v_all ^ v_xor ^ v_s0) + v_dyn);
}
""")
    ins_2620 = secs_2620[0][1]
    assert sum(1 for lo, _ in ins_2620 if (lo & 0xFFFF) == 0x7B82 and (((lo >> 40) & 0x3FFF) << 2) == 0x38C) == 1
    assert not any((lo & 0xFFFF) == 0x7816 for lo, _ in ins_2620), "param_u32(b, off + 1) on aligned blob must not split unaligned +1 into PRMT"
    cb2620, gm2620 = bytearray(0x400), bytearray(256)
    for flg in (0, 1):
        struct.pack_into("<QIIII", cb2620, 0x380, 0, flg, 0x11111111, 0x22334455, 3)
        sim_sm121_lane(ins_2620, 0, cb2620, gm2620)
        xv = 5 if flg else 0
        snv = (-7 & 0xFFFFFFFF) if flg else 0
        exp2620 = (((xv | 0xF0) ^ (xv | 0xFF) ^ (xv ^ 0xFF) ^ snv) + 0x22334455) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gm2620, 0)[0] == exp2620, (flg, hex(struct.unpack_from("<I", gm2620, 0)[0]), hex(exp2620))

    e55_src = (SKL2_DIR / "kernels" / "ernie55.skl2").read_text(encoding="utf-8")
    assert "u64 count" in e55_src and "u64 rec_stride" in e55_src and "u64 layer_off" in e55_src
    secs_e55, _ = compile_src(e55_src, filename="ernie55.skl2")
    e55_map = dict(secs_e55)
    for kn in ("e55_multimax_f32_256", "e55_hca_ring_compress_256", "e55_hca_attend_shard_256", "draft_e55_kv_ring_store_256", "draft_e55_swa_attn_256"):
        ins_k = e55_map[f".text.{kn}"]
        assert any((lo & 0xFFFF) in (0x7235, 0x7825, 0x7225) for lo, _ in ins_k), kn

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((*DEFAULT_SKL2_HEADERS, "build/skl2_nemotron_h_embedded.h"))
    for lib_tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/sparkpipe_pack"):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    def write_st(path: pathlib.Path, meta: dict, payload_bytes: int = 64):
        hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * payload_bytes)

    with tempfile.TemporaryDirectory(prefix="skl2-c11-bugs-") as td:
        tdp = pathlib.Path(td)
        pack_bin = ROOT / "build" / "sparkpipe_pack"
        out_dir = tdp / "out"
        out_dir.mkdir()
        ck = tdp / "ck"
        ck.mkdir()
        write_st(ck / "model.safetensors", {"embed_tokens.weight": {"dtype": "BF16", "shape": [256, 64], "data_offsets": [0, 32768]}}, 32768)

        for bad_cli in (
            ["pack-nemotron", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-nemotron", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "-2"],
            ["pack-ernie55", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-mistral4", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-inkling2", "--source", str(ck), "--out", str(out_dir), "--tp", "0"],
            ["pack-inkling2", "--source", str(ck), "--out", str(out_dir), "--tp", "2", "--rank", "2"],
            ["pack-qwen4", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-muse-spark", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-muse-spark", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "-1"],
        ):
            r_cli = subprocess.run([str(pack_bin), *bad_cli], capture_output=True, text=True)
            assert r_cli.returncode == 2, (bad_cli, r_cli.returncode, r_cli.stderr)

        (ck / "config.json").write_text(json.dumps({
            "hidden_size": 128, "num_hidden_layers": 200, "vocab_size": 256,
            "hybrid_override_pattern": "M" * 200, "mamba_num_heads": 16, "mamba_head_dim": 8,
            "ssm_state_size": 16, "n_groups": 8, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 64,
        }), encoding="utf-8")
        r_nem = subprocess.run([str(pack_bin), "pack-nemotron", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_nem.returncode != 0, r_nem.stderr

        (ck / "config.json").write_text(json.dumps({
            "hidden_size": 4096, "num_hidden_layers": 2, "vocab_size": 131072,
            "num_attention_heads": 32, "head_dim": 128, "o_proj_groups": 0, "compress_rope_theta": 1.0,
        }), encoding="utf-8")
        r_e55 = subprocess.run([str(pack_bin), "pack-ernie55", "--source", str(ck), "--out", str(out_dir)], capture_output=True, text=True)
        assert r_e55.returncode != 0, r_e55.stderr

        (ck / "params.json").write_text(json.dumps({
            "dim": 4096, "n_layers": 2, "vocab_size": 131072, "n_heads": 32,
            "rope_theta": 1.0, "mtp": {"depth": 0},
        }), encoding="utf-8")
        r_m4 = subprocess.run([str(pack_bin), "pack-mistral4", "--source", str(ck), "--out", str(out_dir)], capture_output=True, text=True)
        assert r_m4.returncode != 0, r_m4.stderr

        (ck / "config.json").write_text(json.dumps({
            "model_type": "inkling2", "hidden_size": 2048, "num_hidden_layers": 4, "vocab_size": 65536,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 4096,
            "loop_config": {"prelude": 3, "recurrence": 2, "coda": 1, "mean_recurrence": 2},
        }), encoding="utf-8")
        r_ink = subprocess.run([str(pack_bin), "pack-inkling2", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_ink.returncode != 0, r_ink.stderr

        (ck / "config.json").write_text("{not valid json", encoding="utf-8")
        df_out = out_dir / "bad_dflash2.sp"
        r_df = subprocess.run([str(pack_bin), "pack-dflash2", "--draft-source", str(ck), "--target-source", str(ck), "--out", str(df_out)], capture_output=True, text=True)
        assert r_df.returncode != 0 and not df_out.exists() and not pathlib.Path(f"{df_out}.payload").exists()

        (ck / "config.json").write_text('{"hidden_size": 128}\n', encoding="utf-8")
        write_st(ck / "model.safetensors", {"bad.weight": {"dtype": "BF16", "shape": [65536, 65536], "data_offsets": [0, 32]}}, 64)
        r_df2 = subprocess.run([str(pack_bin), "pack-dflash2", "--draft-source", str(ck), "--target-source", str(ck), "--out", str(df_out)], capture_output=True, text=True)
        assert r_df2.returncode != 0 and not df_out.exists() and not pathlib.Path(f"{df_out}.payload").exists()

        (ck / "config.json").write_text(json.dumps({
            "text_config": {"hidden_size": 2048, "num_hidden_layers": 4, "vocab_size": 151936, "full_attention_interval": 0}
        }), encoding="utf-8")
        r_q4 = subprocess.run([str(pack_bin), "pack-qwen4", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_q4.returncode != 0, r_q4.stderr

        (ck / "config.json").write_text(json.dumps({
            "hidden_size": 128, "num_hidden_layers": 1, "vocab_size": 256,
            "replaid_vocab_size": 64, "replaid_dim": 16,
        }), encoding="utf-8")
        write_st(ck / "model.safetensors", {
            "replaid_embedding_matrix.matrix": {"dtype": "I64", "shape": [64, 16], "data_offsets": [0, 8192]},
        }, 8192)
        r_sig = subprocess.run([str(pack_bin), "pack-nemotron-sigma", "--source", str(ck), "--out", str(out_dir / "sig.sp")], capture_output=True, text=True)
        assert r_sig.returncode != 0, r_sig.stderr

        msd_out = out_dir / "msdraft"
        msd_out.mkdir()
        (ck / "config.json").write_text("{broken json", encoding="utf-8")
        r_msd = subprocess.run([str(pack_bin), "pack-muse-spark-drafter", "--source", str(ck), "--target-source", str(ck), "--out", str(msd_out)], capture_output=True, text=True)
        assert r_msd.returncode != 0 and not list(msd_out.iterdir())

        c_probe = tdp / "c11_nem_cfg.c"
        c_bin = tdp / "c11_nem_cfg"
        c_probe.write_text(
            '#include <assert.h>\n'
            '#include <stdint.h>\n'
            '#include <stdio.h>\n'
            '#include <string.h>\n'
            '#include "sparkpipe/spark_nemotron_h_stage_model.h"\n'
            '#include "model-families/nemotron_h/source/nemotron_h_stage.h"\n'
            'static SparkStatus run_nem_cfg(const char *path, const char *jtxt) {\n'
            '    uint8_t img[1024]; uint32_t m = SPARK_NAMED_PACK_MAGIC, v = SPARK_NAMED_PACK_VERSION; uint64_t jb = strlen(jtxt);\n'
            '    memset(img, 0, sizeof(img)); memcpy(img, &m, 4u); memcpy(img + 4u, &v, 4u); memcpy(img + 8u, &jb, 8u); memcpy(img + 16u, jtxt, jb);\n'
            '    FILE *f = fopen(path, "wb"); assert(f != 0); assert(fwrite(img, 1u, sizeof(img), f) == sizeof(img)); fclose(f);\n'
            '    static NemState ns; SparkStageRunnerConfiguration rc;\n'
            '    memset(&ns, 0, sizeof(ns)); memset(&rc, 0, sizeof(rc)); rc.tp_degree = NEM_TP; rc.tp_rank = 0u;\n'
            '    assert(SparkNamedPackOpen(path, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, &ns.pack_state.pack) == SPARK_STATUS_OK);\n'
            '    SparkStatus st = NemConfigFn(&ns, &rc);\n'
            '    SparkNamedPackClose(&ns.pack_state.pack);\n'
            '    return st;\n'
            '}\n'
            'int main(const int argc, const char **argv) {\n'
            '    assert(argc == 2);\n'
            '    assert(run_nem_cfg(argv[1], "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":16,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":2,\\"vocab\\":256,\\"n_groups\\":0},\\"tensors\\":{}}") == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    assert(run_nem_cfg(argv[1], "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":16,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":2,\\"vocab\\":256,\\"use_rope\\":1,\\"rope_theta_bits\\":0},\\"tensors\\":{}}") == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    assert(run_nem_cfg(argv[1], "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":16,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":2,\\"vocab\\":256,\\"mtp_layers\\":1,\\"mtp_sublayers\\":0},\\"tensors\\":{}}") == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    assert(run_nem_cfg(argv[1], "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":16,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":193,\\"vocab\\":256},\\"tensors\\":{}}") == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    assert(run_nem_cfg(argv[1], "{\\"format\\":\\"bf16\\",\\"config\\":{\\"tp_degree\\":16,\\"tp_rank\\":0,\\"hidden\\":128,\\"layers\\":2,\\"vocab\\":256},\\"tensors\\":{}}") == SPARK_STATUS_OK);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        cc_cmd = [
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH", "-DNEMOTRON_H_TP_DEGREE=16",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
            f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            f"-I{ROOT / 'model-families' / 'nemotron_h' / 'include'}",
            f"-I{ROOT / 'modules' / 'nemotron_h_resident_decode_stage' / 'include'}",
            str(c_probe),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-o", str(c_bin),
        ]
        subprocess.run(cc_cmd, cwd=str(ROOT), check=True)
        subprocess.run([str(c_bin), str(tdp / "nem.pack")], cwd=str(ROOT), check=True)


def test_cycle12_u64_branch_bf16_idemp_isetp_and_pack_regressions():
    secs_u64, _ = compile_src("""
kernel[32, 32] c12_u64_rel(global u32* out, u64 a, u64 b, u32 c32) {
    reg u32 r = 0;
    if (a < b) { r = r | 1; }
    if (a <= b) { r = r | 2; }
    if (a > b) { r = r | 4; }
    if (a >= b) { r = r | 8; }
    if (a < u32_to_u64(c32)) { r = r | 16; }
    if (u32_to_u64(c32) <= a) { r = r | 32; }
    if (a < 0x100000000) { r = r | 64; }
    if (a <= 0x1FFFFFFFF) { r = r | 128; }
    if (a >= 0x100000005) { r = r | 256; }
    reg u32 v = ((a < b ? 1 : 0) << 9) | ((a <= 0x1FFFFFFFF ? 1 : 0) << 10) | ((a >= u32_to_u64(c32) ? 1 : 0) << 11);
    stg32(out, r | v);
}
""")
    ins_u64 = secs_u64[0][1]
    cb_u64, gm_u64 = bytearray(0x400), bytearray(64)
    vals_u64 = [0, 5, 0xFFFFFFFF, 0x100000000, 0x100000004, 0x100000005, 0x1FFFFFFFF, 0x200000000]
    for av in vals_u64:
        for bv in (0, 5, 0x100000000, 0x100000005, 0x200000000):
            c32 = 5
            struct.pack_into("<QQQI", cb_u64, 0x380, 0, av, bv, c32)
            sim_sm121_lane(ins_u64, 0, cb_u64, gm_u64)
            exp = (
                (1 if av < bv else 0) | (2 if av <= bv else 0) | (4 if av > bv else 0) | (8 if av >= bv else 0)
                | (16 if av < c32 else 0) | (32 if c32 <= av else 0) | (64 if av < 0x100000000 else 0)
                | (128 if av <= 0x1FFFFFFFF else 0) | (256 if av >= 0x100000005 else 0)
                | ((1 if av < bv else 0) << 9) | ((1 if av <= 0x1FFFFFFFF else 0) << 10) | ((1 if av >= c32 else 0) << 11)
            )
            got = struct.unpack_from("<I", gm_u64, 0)[0]
            assert got == exp, (hex(av), hex(bv), hex(got), hex(exp))

    secs_sel, _ = compile_src("""
kernel[32, 48] c12_sel_bf16(global u32* out, global u32x4* vec_in, u32 f1, u32 f2, u32 tv, u32 fv, f32 fx, f32 fy) {
    reg u32 ln = lane_id();
    reg u32x4 qv = ldg128_stream(ptr_add(vec_in, ln, 16));
    reg u32 s_and = (f1 != 0 && f2 != 0) ? tv : fv;
    reg u32 s_or = (f1 != 0 || f2 != 0) ? tv : fv;
    reg f32 sf = (f1 != 0 && f2 != 0) ? fx : 1.5f;
    reg u32 pk = pack_bf16x2(bf16_lo(f32_to_bf16(fx)), bf16_lo(f32_to_bf16(fy)));
    stg32(ptr_add(out, ln * 3, 4), (s_and ^ (s_or << 1) ^ f32_as_u32(sf)) + qv.x + qv.w);
    stg32(ptr_add(out, ln * 3 + 2, 4), pk);
}
kernel[32, 32] c12_isetp_cse(global u32* out, u32 f1, u32 f2, u32 shx) {
    reg u32 ln = lane_id();
    reg u32 s_b = (f1 != 0 && f2 != 0) ? 16 : 0;
    reg u32 p_cse = (s_b == 0 ? 1 : 0) | ((s_b != 0 ? 1 : 0) << 1) | ((s_b >= 16 ? 1 : 0) << 2) | ((s_b < 16 ? 1 : 0) << 3) | ((s_b == 8 ? 1 : 0) << 4);
    reg u32 m_cmp = (((ln & 28) == 0 ? 1 : 0) << 5) | (((ln & 28) != 0 ? 1 : 0) << 6) | ((((shx & 0xFF) << 2) < 64 ? 1 : 0) << 7) | ((((shx & 0xFF) << 2) >= 64 ? 1 : 0) << 8);
    stg32(ptr_add(out, ln * 3 + 1, 4), p_cse | m_cmp);
}
""")
    ins_sel, ins_isetp = secs_sel[0][1], secs_sel[1][1]
    assert sum(1 for lo, _ in ins_sel if (lo & 0xFFFF) == 0x723E) == 1, "redundant f32_to_bf16 feeding pack_bf16x2 must fold to single OP_F2FP_BF16_PACK"
    cb_sel, cb_is, gm_sel = bytearray(0x400), bytearray(0x400), bytearray(4096)
    for ln in range(8):
        struct.pack_into("<IIII", gm_sel, 2048 + ln * 16, 10 + ln, 20 + ln, 30 + ln, 40 + ln)
    fx_bits = struct.unpack("<I", struct.pack("<f", -3.5))[0]
    fy_bits = struct.unpack("<I", struct.pack("<f", 1.0 + 3.0 / 256.0))[0]
    f15_bits = struct.unpack("<I", struct.pack("<f", 1.5))[0]
    for f1 in (0, 1):
        for f2 in (0, 1):
            for shx in (0, 15, 16, 17):
                struct.pack_into("<QQIIIIII", cb_sel, 0x380, 0, 2048, f1, f2, 0x12345678, 0x9ABCDEF0, fx_bits, fy_bits)
                struct.pack_into("<QIII", cb_is, 0x380, 0, f1, f2, shx)
                for ln in (0, 3, 4, 7):
                    sim_sm121_lane(ins_sel, ln, cb_sel, gm_sel)
                    sim_sm121_lane(ins_isetp, ln, cb_is, gm_sel)
                    g0, g1, g2 = struct.unpack_from("<III", gm_sel, ln * 12)
                    both = f1 != 0 and f2 != 0
                    either = f1 != 0 or f2 != 0
                    s_and = 0x12345678 if both else 0x9ABCDEF0
                    s_or = 0x12345678 if either else 0x9ABCDEF0
                    sf_b = fx_bits if both else f15_bits
                    exp0 = ((s_and ^ ((s_or << 1) & 0xFFFFFFFF) ^ sf_b) + (10 + ln) + (40 + ln)) & 0xFFFFFFFF
                    exp1 = (
                        (0 if both else 1) | ((1 if both else 0) << 1) | ((1 if both else 0) << 2) | ((0 if both else 1) << 3)
                        | ((1 if (ln & 28) == 0 else 0) << 5) | ((1 if (ln & 28) != 0 else 0) << 6)
                        | ((1 if ((shx & 0xFF) << 2) < 64 else 0) << 7) | ((1 if ((shx & 0xFF) << 2) >= 64 else 0) << 8)
                    )
                    exp2 = ((fx_bits >> 16) & 0xFFFF) | (((((fy_bits + 0x8000) >> 16) & 0xFFFF)) << 16)
                    assert (g0, g1, g2) == (exp0, exp1, exp2), (f1, f2, shx, ln, (hex(g0), hex(g1), hex(g2)), (hex(exp0), hex(exp1), hex(exp2)))

    gc4_src = (SKL2_DIR / "kernels" / "gigachat4.skl2").read_text(encoding="utf-8")
    beam_src = (SKL2_DIR / "kernels" / "beam.skl2").read_text(encoding="utf-8")
    assert "mul_wide_u32(row, dim)" in gc4_src and "mul_wide_u32(row, dst_stride)" in gc4_src
    assert "mul_wide_u32(" in beam_src
    compile_src(gc4_src, filename="gigachat4.skl2")
    compile_src(beam_src, filename="beam.skl2")

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((*DEFAULT_SKL2_HEADERS, "build/skl2_hy4_embedded.h", "build/skl2_gigachat4_embedded.h"))
    for lib_tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/sparkpipe_pack"):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    def write_st(path: pathlib.Path, meta: dict, payload: bytes):
        hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    with tempfile.TemporaryDirectory(prefix="skl2-c12-bugs-") as td:
        tdp = pathlib.Path(td)
        pack_bin = ROOT / "build" / "sparkpipe_pack"
        ck = tdp / "ck"
        ck.mkdir()
        out_dir = tdp / "out"
        out_dir.mkdir()
        write_st(ck / "model.safetensors", {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [256, 64], "data_offsets": [0, 32768]}}, b"\x00" * 32768)

        for bad_cli in (
            ["pack-keye-vl", "--source", str(ck), "--out", str(out_dir), "--tp", "8", "--rank", "8"],
            ["pack-keye-vl", "--source", str(ck), "--out", str(out_dir), "--tp", "0"],
            ["pack-beam", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "-1"],
            ["pack-beam", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "foo"],
            ["pack-hy4-flash", "--source", str(ck), "--out", str(out_dir), "--tp", "8", "--rank", "8"],
            ["pack-hy4-flash", "--source", str(ck), "--out", str(out_dir), "--tp", "8", "--rank", "-2"],
            ["pack-gigachat4", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-gigachat4", "--source", str(ck), "--out", str(out_dir), "--tp", "0"],
            ["pack-gigachat4-mtp", "--source", str(ck), "--out", str(out_dir / "mtp.sp"), "--tp", "0"],
        ):
            r_cli = subprocess.run([str(pack_bin), *bad_cli], capture_output=True, text=True)
            assert r_cli.returncode == 2, (bad_cli, r_cli.returncode, r_cli.stderr)

        (ck / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": 256, "num_hidden_layers": 2, "vocab_size": 512, "num_attention_heads": 8,
                "qk_nope_head_dim": 32, "qk_rope_head_dim": 33, "v_head_dim": 32, "kv_lora_rank": 64, "q_lora_rank": 64,
                "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64, "intermediate_size": 64,
                "rope_scaling": {"factor": 1.0, "original_max_position_embeddings": 4096, "beta_fast": 32.0, "beta_slow": 1.0},
            }
        }), encoding="utf-8")
        r_kv = subprocess.run([str(pack_bin), "pack-keye-vl", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_kv.returncode != 0 and not list(out_dir.iterdir()), r_kv.stderr

        (ck / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": 256, "num_hidden_layers": 6, "vocab_size": 512, "num_attention_heads": 8,
                "num_key_value_heads": 4, "head_dim": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32,
                "v_head_dim": 64, "kv_lora_rank": 64, "q_lora_rank": 64, "intermediate_size": 128,
                "moe_intermediate_size": 64, "num_experts": 8, "num_experts_per_tok": 2,
                "layer_types": ["full_attention"] + ["sliding_attention"] * 5,
                "mlp_layer_types": ["dense", "sparse", "dense", "sparse", "sparse", "sparse"],
            }
        }), encoding="utf-8")
        r_bm = subprocess.run([str(pack_bin), "pack-beam", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_bm.returncode != 0 and not list(out_dir.iterdir()), r_bm.stderr

        (ck / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 512, "hc_mult": 16,
                "num_attention_heads": 8, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32,
                "kv_lora_rank": 64, "q_lora_rank": 64, "num_routed_experts": 8, "moe_top_k": 2,
                "moe_intermediate_size": 128, "intermediate_size": 128,
            }
        }), encoding="utf-8")
        r_hy = subprocess.run([str(pack_bin), "pack-hy4-flash", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_hy.returncode != 0 and not list(out_dir.iterdir()), r_hy.stderr

        (ck / "config.json").write_text(json.dumps({
            "text_config": {
                "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 512, "num_attention_heads": 16,
                "linear_num_key_heads": 8, "linear_num_value_heads": 12, "n_routed_experts": 16,
                "intermediate_size": 256, "moe_intermediate_size": 256,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            }
        }), encoding="utf-8")
        r_gc = subprocess.run([str(pack_bin), "pack-gigachat4", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_gc.returncode != 0 and not list(out_dir.iterdir()), r_gc.stderr

        c_probe = tdp / "c12_stage_cfg.c"
        c_bin = tdp / "c12_stage_cfg"
        c_probe.write_text(
            '#include <assert.h>\n'
            '#include <string.h>\n'
            '#include "model-families/hy4/source/hy4_stage.h"\n'
            '#include "model-families/gigachat4/source/gigachat4_stage.h"\n'
            'int main(void) {\n'
            '    HyConfig hc; memset(&hc, 0, sizeof(hc)); hc.vocab = 1024u;\n'
            '    SparkGpuStageSpec hspec; memset(&hspec, 0, sizeof(hspec)); hspec.cfg = &hc;\n'
            '    static HyState hs; memset(&hs, 0, sizeof(hs)); hs.pack.base.spec = &hspec;\n'
            '    SparkStageRunnerConfiguration rc; memset(&rc, 0, sizeof(rc)); rc.tp_degree = 0u;\n'
            '    assert(HyConfigCheck(&hs, &rc) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(HyConfigCheck(&hs, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Gc4Variant gv; memset(&gv, 0, sizeof(gv)); gv.heads = 16u; gv.experts = 16u; gv.dense_inter = 256u; gv.moe_inter = 256u; gv.gdn_k_heads = 16u; gv.gdn_v_heads = 16u;\n'
            '    SparkGpuStageSpec gspec; memset(&gspec, 0, sizeof(gspec)); gspec.cfg = &gv;\n'
            '    static Gc4State gs; memset(&gs, 0, sizeof(gs)); gs.pack.base.spec = &gspec;\n'
            '    assert(Gc4ConfigCheck(&gs, &rc) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(Gc4ConfigCheck(&gs, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        cc_cmd = [
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
            f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            f"-I{ROOT / 'model-families' / 'hy4' / 'include'}", f"-I{ROOT / 'model-families' / 'gigachat4' / 'include'}",
            str(c_probe),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-o", str(c_bin),
        ]
        subprocess.run(cc_cmd, cwd=str(ROOT), check=True)
        subprocess.run([str(c_bin)], cwd=str(ROOT), check=True)


def test_cycle13_lop3_be_nested_if_cse_and_issue_regressions():
    secs_c13, _ = compile_src("""
kernel[32, 48] c13_u64_eq_be(global u32* out, u64 a, u64 b, u32 c32) {
    reg u32 m = 0;
    if (a == 5) { m = m | 1; }
    if (a != 5) { m = m | 2; }
    if (a == 0x200000000) { m = m | 4; }
    if (a != 0x200000000) { m = m | 8; }
    if (a == c32) { m = m | 16; }
    if (a == b) { m = m | 32; }
    if (a != b) { m = m | 64; }
    stg32(out, m);
}
kernel[32, 48] c13_cse_wide(global u32* out, global u32x4* vin, u32 idx) {
    reg u32 ln = lane_id();
    reg u32 s0 = (idx << 3);
    reg u32 s1 = ((idx + 5) << 3);
    reg u32 p0 = idx * 13;
    reg u32 p1 = (idx + 3) * 13;
    reg u32x4 v0 = ldg128_stream(ptr_add(vin, ln << 1, 16));
    reg u32x4 v1 = ldg128_stream(ptr_add(vin, (ln << 1) + 1, 16));
    stg32(ptr_add(out, ln + 1, 4), s0 + s1 + p0 + p1 + v0.x + v1.w);
}
@pdl
kernel[32, 32] c13_nested_if(global u32* out, u32 a, u32 b, u32 n) {
    acqbulk();
    reg u32 ln = lane_id();
    if (ln >= n) { if (a == 0) { preexit(); return; } }
    if (ln < 4) {
        if (b != 0) {
            membar_gpu();
            stg32(ptr_add(out, ln + 16, 4), a + b);
        }
    }
    preexit();
}
""")
    ins_eq, ins_cw, ins_nif = secs_c13[0][1], secs_c13[1][1], secs_c13[2][1]
    assert any((lo & 0xFFFF) in (0x7812, 0x7212) and ((hi >> 8) & 0xFF) == 0xBE for lo, hi in ins_eq), (
        "expected single-instruction LOP3(0xBE) for single-half/u32 u64 == / !="
    )
    assert sum(1 for lo, _ in ins_cw if (lo & 0xFFFF) in (0x7825, 0x7225)) == 2, (
        "ptr_add(vin, (ln << 1) + 1, 16) must share ptr_add(vin, ln << 1, 16) via +16B displacement (2 IMAD.WIDE total with out)"
    )
    assert sum(1 for lo, _ in ins_cw if (lo & 0xFFFF) in (0x7824, 0x7224, 0x78A4, 0x72A4)) == 1, (
        "(idx + 3) * 13 must CSE against idx * 13"
    )
    assert sum(1 for lo, _ in ins_nif if (lo & 0xFFFF) == 0x7945) == 1, (
        "nested early-return must emit 0 BSSY and nested divergent block must collapse to 1 BSSY instead of 2"
    )

    cb_eq, gm_eq = bytearray(0x400), bytearray(256)
    for av in (0, 5, 6, 0x100000005, 0x200000000, 0x200000001):
        for bv in (0, 5, 0x200000000):
            c32 = 5
            struct.pack_into("<QQQI", cb_eq, 0x380, 0, av, bv, c32)
            sim_sm121_lane(ins_eq, 0, cb_eq, gm_eq)
            exp = (
                (1 if av == 5 else 2)
                | (4 if av == 0x200000000 else 8)
                | (16 if av == c32 else 0)
                | (32 if av == bv else 64)
            )
            got = struct.unpack_from("<I", gm_eq, 0)[0]
            assert got == exp, (hex(av), hex(bv), hex(got), hex(exp))

    cb_cw, gm_cw = bytearray(0x400), bytearray(4096)
    for k in range(16):
        struct.pack_into("<IIII", gm_cw, 1024 + k * 16, 100 + k, 200 + k, 300 + k, 400 + k)
    struct.pack_into("<QQI", cb_cw, 0x380, 0, 1024, 7)
    for ln in range(4):
        sim_sm121_lane(ins_cw, ln, cb_cw, gm_cw)
        got_cw = struct.unpack_from("<I", gm_cw, (ln + 1) * 4)[0]
        exp_cw = ((7 << 3) + ((7 + 5) << 3) + (7 * 13) + ((7 + 3) * 13) + (100 + 2 * ln) + (400 + 2 * ln + 1)) & 0xFFFFFFFF
        assert got_cw == exp_cw, (ln, got_cw, exp_cw)

    # Verify >=256-basic-block CFG terminates cleanly in opt_build_cfg_dom (regression for uint8_t dp wraparound).
    compile_src(
        "kernel[32, 32] c13_cfg256(global u32* o, u32 x) {\n"
        "    reg u32 acc = 0;\n"
        "    for (reg u32 k = 0; k < 2; k += 1) { if (tid_x() < k + 1) { acc = acc + 1; } }\n"
        "    unroll (i = 0..130) { if (x == i) { membar_gpu(); acc = acc + i + 1; } }\n"
        "    stg32(o, acc);\n"
        "}\n"
    )

    # Verify 64-bit addressing in muse_spark.skl2, mma_gemm.skl2, and hyperconn.skl2.
    ms_src = (SKL2_DIR / "kernels" / "muse_spark.skl2").read_text(encoding="utf-8")
    mg_src = (SKL2_DIR / "kernels" / "mma_gemm.skl2").read_text(encoding="utf-8")
    hc_src = (SKL2_DIR / "kernels" / "hyperconn.skl2").read_text(encoding="utf-8")
    assert "* splits + sp, 264)" in ms_src and "* 66, 4)" not in ms_src
    assert "sk * rows * tc" not in mg_src and "sk * sk_stride" not in mg_src
    assert "row_ * (HIDDEN << 2)" not in hc_src

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((
        *DEFAULT_SKL2_HEADERS,
        "build/skl2_ling_embedded.h", "build/skl2_ergo_embedded.h", "build/skl2_mimo26_embedded.h",
        "build/skl2_gemma4_embedded.h", "build/skl2_qwen38_embedded.h", "build/skl2_mistral4_embedded.h",
        "build/skl2_ernie55_embedded.h", "build/skl2_motif_embedded.h",
    ))
    for lib_tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a"):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    def write_st_aligned(path: pathlib.Path, meta: dict, payload: bytes, odd_hdr: bool = False):
        hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        if odd_hdr:
            if (len(hdr) % 2) == 0:
                hdr += b" "
        else:
            hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    with tempfile.TemporaryDirectory(prefix="skl2-c13-bugs-") as td:
        tdp = pathlib.Path(td)
        cc = host_c_cc()

        # 1. ASan+UBSan C11 test for #2638 (SparkSha256Update & SparkCk128*) and #2639 (SparkJsonUtf8Sequence).
        san_c = tdp / "c13_hash_json_san.c"
        san_bin = tdp / "c13_hash_json_san"
        san_c.write_text(
            '#include <assert.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            '#include "sparkpipe/spark_sha256.h"\n'
            '#include "sparkpipe/spark_ck128.h"\n'
            '#include "sparkpipe/spark_json.h"\n'
            'int main(void) {\n'
            '    SparkSha256Context sha; char hex[SPARK_SHA256_HEX_BYTES]; uint8_t sdig[SPARK_SHA256_DIGEST_BYTES];\n'
            '    SparkSha256Initialize(&sha);\n'
            '    SparkSha256Update(&sha, "abc", 3u);\n'
            '    SparkSha256Update(&sha, 0, 0u);\n'
            '    SparkSha256Update(&sha, 0, 5u);\n'
            '    SparkSha256Finalize(&sha, sdig);\n'
            '    SparkSha256DigestToHex(sdig, hex);\n'
            '    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);\n'
            '    SparkCk128Context ck0, ck1; uint8_t d0[16], d1[16]; char chex[SPARK_CK128_HEX_BYTES];\n'
            '    SparkCk128Initialize(0);\n'
            '    SparkCk128Update(0, "abc", 3u);\n'
            '    SparkCk128Finalize(0, d0);\n'
            '    SparkCk128DigestToHex(0, chex);\n'
            '    SparkCk128Initialize(&ck0); SparkCk128Update(&ck0, "abc", 3u); SparkCk128Update(&ck0, 0, 0u); SparkCk128Finalize(&ck0, d0);\n'
            '    SparkCk128Initialize(&ck1); SparkCk128Update(&ck1, "abc", 3u); SparkCk128Finalize(&ck1, d1);\n'
            '    assert(memcmp(d0, d1, sizeof(d0)) == 0);\n'
            '    SparkCk128Finalize(&ck1, 0);\n'
            '    SparkCk128DigestToHex(d0, 0);\n'
            '    unsigned char *slab = (unsigned char *)malloc(1u);\n'
            '    uint32_t valid = 99u;\n'
            '    assert(slab != 0);\n'
            '    slab[0] = 0x78u;\n'
            '    assert(SparkJsonUtf8Sequence(slab + 1u, 0u, &valid) == 0u && valid == 0u);\n'
            '    valid = 99u;\n'
            '    assert(SparkJsonUtf8Sequence(0, 4u, &valid) == 0u && valid == 0u);\n'
            '    assert(SparkJsonUtf8Sequence(slab, 1u, 0) == 0u);\n'
            '    assert(SparkJsonUtf8Sequence(slab, 1u, &valid) == 1u && valid == 1u);\n'
            '    free(slab);\n'
            '    const unsigned char euro[3] = { 0xe2u, 0x82u, 0xacu };\n'
            '    assert(SparkJsonUtf8Sequence(euro, 3u, &valid) == 3u && valid == 1u);\n'
            '    assert(SparkJsonUtf8Sequence(euro, 2u, &valid) == 2u && valid == 0u);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            str(san_c), str(ROOT / "src" / "spark_sha256.c"), str(ROOT / "src" / "spark_ck128.c"),
            str(ROOT / "runtime" / "json.c"), str(ROOT / "build" / "libsparkpipe_core.a"), "-lm", "-o", str(san_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(san_bin)], cwd=str(ROOT), check=True)

        # 2. ASan+UBSan sparkpipe_pack binary for #2634 (pack-ergo, pack-ergo-dspark, SpQ4EmitBf16ColPad) & #2633 (pack-ling).
        pack_san = tdp / "sparkpipe_pack_san"
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'tools'}",
            f"-I{ROOT / 'model-families' / 'mistral4' / 'include'}",
            f"-I{ROOT / 'model-families' / 'ernie55' / 'include'}",
            f"-I{ROOT / 'model-families' / 'gigachat4' / 'include'}",
            f"-I{ROOT / 'model-families' / 'beam' / 'include'}",
            f"-I{ROOT / 'model-families' / 'keye_vl' / 'include'}",
            str(ROOT / "tools" / "sparkpipe_pack.c"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-o", str(pack_san),
        ], cwd=str(ROOT), check=True)

        ck = tdp / "ck"
        ck.mkdir()
        out_dir = tdp / "out"
        out_dir.mkdir()
        write_st_aligned(ck / "model.safetensors", {"tok_embeddings.weight": {"dtype": "F32", "shape": [16, 8], "data_offsets": [0, 512]}}, b"\x00" * 512)

        for bad_cli in (
            ["pack-ergo", "--source", str(ck), "--out", str(out_dir), "--tp", "-1"],
            ["pack-ergo", "--source", str(ck), "--out", str(out_dir), "--tp", "foo"],
            ["pack-ergo", "--source", str(ck), "--out", str(out_dir), "--tp", "0"],
            ["pack-ling", "--source", str(ck), "--out", str(out_dir), "--tp", "3"],
            ["pack-ling", "--source", str(ck), "--out", str(out_dir), "--tp", "0"],
            ["pack-ling", "--source", str(ck), "--out", str(out_dir), "--tp", "foo"],
            ["pack-ling", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "16"],
            ["pack-ling", "--source", str(ck), "--out", str(out_dir), "--tp", "16", "--rank", "-1"],
        ):
            r_cli = subprocess.run([str(pack_san), *bad_cli], capture_output=True, text=True)
            assert r_cli.returncode == 2, (bad_cli, r_cli.returncode, r_cli.stderr)

        # pack-ergo rejects wrong dtype, indivisible TP rows, and non-numeric layer names cleanly.
        for bad_meta, bad_bytes in (
            ({"tok_embeddings.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [0, 256]}}, b"\x00" * 256),
            ({"output.weight": {"dtype": "BF16", "shape": [15, 8], "data_offsets": [0, 240]}}, b"\x00" * 240),
            ({"layers.foo.attention.wo.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 512]}}, b"\x00" * 512),
        ):
            write_st_aligned(ck / "model.safetensors", bad_meta, bad_bytes, odd_hdr=True)
            r_bad = subprocess.run([str(pack_san), "pack-ergo", "--source", str(ck), "--out", str(out_dir), "--tp", "2"], capture_output=True, text=True)
            assert r_bad.returncode == 1 and not list(out_dir.iterdir()), (bad_meta, r_bad.returncode, r_bad.stderr)

        # pack-ergo succeeds on odd-header (1-byte misaligned shard payload) under UBSan alignment checks.
        ergo_meta = {
            "tok_embeddings.weight": {"dtype": "F32", "shape": [16, 8], "data_offsets": [0, 512]},
            "output.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [512, 768]},
            "norm.weight": {"dtype": "F32", "shape": [8], "data_offsets": [768, 800]},
            "layers.0.attention.wqkv.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [800, 1056]},
            "layers.0.attention.wo.weight": {"dtype": "BF16", "shape": [8, 16], "data_offsets": [1056, 1312]},
            "layers.0.feed_forward.gate_kernel": {"dtype": "BF16", "shape": [8, 4], "data_offsets": [1312, 1376]},
            "layers.0.feed_forward.shared_up_proj": {"dtype": "BF16", "shape": [8, 16], "data_offsets": [1376, 1632]},
            "layers.0.feed_forward.shared_down_proj": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [1632, 1888]},
            "layers.0.feed_forward.up_proj": {"dtype": "U8", "shape": [4, 8, 4], "data_offsets": [1888, 2016]},
        }
        ergo_out = tdp / "ergo_ok"
        write_st_aligned(ck / "model.safetensors", ergo_meta, b"\x3c" * 2016, odd_hdr=True)
        subprocess.run([str(pack_san), "pack-ergo", "--source", str(ck), "--out", str(ergo_out), "--tp", "2"], check=True)
        subprocess.run([str(pack_san), "verify", str(ergo_out / "ergo.mxfp4.tp2.rank0.sp")], check=True)

        # pack-ergo-dspark rejects non-object config.json & bad target, and succeeds on odd-header F32/BF16 tensors.
        dr = tdp / "dr"
        dr.mkdir()
        write_st_aligned(dr / "model.safetensors", {
            "layers.0.norm.weight": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
            "layers.0.proj.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [32, 160]},
        }, b"\x00" * 160, odd_hdr=True)
        (dr / "config.json").write_text("[1,2,3]", encoding="utf-8")
        ds_out = tdp / "ds_out"
        r_ds_bad = subprocess.run([str(pack_san), "pack-ergo-dspark", "--source", str(dr), "--target", str(ck), "--out", str(ds_out)], capture_output=True, text=True)
        assert r_ds_bad.returncode == 1 and not ds_out.exists(), r_ds_bad.stderr
        (dr / "config.json").write_text('{"hidden_size":8,"num_hidden_layers":1}', encoding="utf-8")
        subprocess.run([str(pack_san), "pack-ergo-dspark", "--source", str(dr), "--target", str(ck), "--out", str(ds_out)], check=True)
        subprocess.run([str(pack_san), "verify", str(ds_out / "ergodspark.bf16.tp1.rank0.sp")], check=True)

        # pack-ling rejects dense_inter==0 when dense_layers>0 and rejects F32-typed MXFP4 expert weights (#2633).
        ling_dir = tdp / "ling_bad"
        ling_dir.mkdir()
        (ling_dir / "config.json").write_text(json.dumps({
            "model_type": "bailing_hybrid", "hidden_size": 64, "num_hidden_layers": 2, "first_k_dense_replace": 1,
            "vocab_size": 128, "layer_group_size": 2, "num_attention_heads": 2, "head_dim": 32,
            "short_conv_kernel_size": 4, "q_lora_rank": None, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32, "v_head_dim": 32, "intermediate_size": 0, "moe_intermediate_size": 64,
            "moe_shared_expert_intermediate_size": 64, "num_experts": 2, "num_experts_per_tok": 1,
        }), encoding="utf-8")
        write_st_aligned(ling_dir / "model.safetensors", {"model.word_embeddings.weight": {"dtype": "BF16", "shape": [128, 64], "data_offsets": [0, 16384]}}, b"\x00" * 16384)
        ling_out = tdp / "ling_out"
        r_l0 = subprocess.run([str(pack_san), "pack-ling", "--source", str(ling_dir), "--out", str(ling_out), "--tp", "1"], capture_output=True, text=True)
        assert r_l0.returncode == 1 and not ling_out.exists(), r_l0.stderr
        from test_lingsante_dropins_pack import make_synthetic_ling
        ling_mxfp4 = tdp / "ling_mxfp4"
        ling_mxfp4.mkdir()
        make_synthetic_ling(ling_mxfp4, is_vl=False, expert_mode="mxfp4", linear_fp8=True)
        st_raw = (ling_mxfp4 / "model.safetensors").read_bytes()
        st_hlen = struct.unpack_from("<Q", st_raw, 0)[0]
        st_hdr = json.loads(st_raw[8 : 8 + st_hlen].decode("utf-8"))
        st_hdr["model.layers.1.mlp.experts.1.gate_proj.weight"]["dtype"] = "F32"
        st_hdr["model.layers.1.mlp.experts.1.gate_proj.weight"]["shape"] = [256, 32]
        write_st_aligned(ling_mxfp4 / "model.safetensors", st_hdr, st_raw[8 + st_hlen :])
        ling_out2 = tdp / "ling_out2"
        r_l1 = subprocess.run([str(pack_san), "pack-ling", "--source", str(ling_mxfp4), "--out", str(ling_out2), "--tp", "4", "--rank", "0"], capture_output=True, text=True)
        assert r_l1.returncode == 1 and not list(ling_out2.iterdir()), r_l1.stderr

        # 3. C11 UBSan zero-tp_degree stage checks (#2633 + repo-wide sweep).
        c13_probe = tdp / "c13_stage_cfg.c"
        c13_bin = tdp / "c13_stage_cfg"
        c13_probe.write_text(
            '#include <assert.h>\n'
            '#include <string.h>\n'
            '#include "model-families/ling/source/ling_stage.h"\n'
            "#define ERGO_TP_DEGREE 16u\n"
            "#define MISTRAL4_1T_TP_DEGREE 16u\n"
            "#define ERNIE55_FLASH_TP_DEGREE 16u\n"
            "#define MOTIF3_TP_DEGREE 16u\n"
            '#include "sparkpipe/spark_ergo_tp16_stage_model.h"\n'
            '#include "model-families/ergo/source/ergo_stage.h"\n'
            '#include "model-families/mimo26/source/mimo26_stage.h"\n'
            '#include "model-families/gemma4/source/gemma4_stage.h"\n'
            '#include "model-families/qwen38/source/qwen38_hybrid_stage.h"\n'
            '#include "model-families/mistral4/source/mistral4_stage.h"\n'
            '#include "model-families/ernie55/source/ernie55_stage.h"\n'
            '#include "model-families/motif/source/motif_stage.h"\n'
            'int main(void) {\n'
            '    SparkStageRunnerConfiguration zc; memset(&zc, 0, sizeof(zc)); zc.tp_degree = 0u;\n'
            '    SparkStageRunnerModelGeometry gm; memset(&gm, 0, sizeof(gm));\n'
            '    assert(CudaStageHeadCheckC("test", 0, 0u, 1024u, 256u, &gm, false, false, true) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    LingConfig lc; memset(&lc, 0, sizeof(lc)); lc.vocab = 1024u;\n'
            '    SparkGpuStageSpec lspec; memset(&lspec, 0, sizeof(lspec)); lspec.cfg = &lc;\n'
            '    static LingState ls; memset(&ls, 0, sizeof(ls)); ls.pack.base.spec = &lspec;\n'
            '    assert(LingConfigFn(&ls, &zc) == SPARK_STATUS_INVALID_ARGUMENT && LingConfigFn(&ls, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    static ErgoState es; memset(&es, 0, sizeof(es));\n'
            '    assert(ErgoConfigCheck(&es, &zc) == SPARK_STATUS_INVALID_ARGUMENT && ErgoConfigCheck(&es, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    MimoConfig mc; memset(&mc, 0, sizeof(mc)); mc.vocab = 1024u;\n'
            '    SparkGpuStageSpec mspec; memset(&mspec, 0, sizeof(mspec)); mspec.cfg = &mc;\n'
            '    static MimoState ms; memset(&ms, 0, sizeof(ms)); ms.pack.base.spec = &mspec;\n'
            '    assert(MimoConfigCheck(&ms, &zc) == SPARK_STATUS_INVALID_ARGUMENT && MimoConfigCheck(&ms, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    GemmaConfig gc; memset(&gc, 0, sizeof(gc)); gc.vocab = 1024u;\n'
            '    SparkGpuStageSpec gspec; memset(&gspec, 0, sizeof(gspec)); gspec.cfg = &gc;\n'
            '    static GemmaState gs; memset(&gs, 0, sizeof(gs)); gs.pack.base.spec = &gspec;\n'
            '    assert(GemmaConfigFn(&gs, &zc) == SPARK_STATUS_INVALID_ARGUMENT && GemmaConfigFn(&gs, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    QwenHybridConfig qc; memset(&qc, 0, sizeof(qc)); qc.vocab = 1024u;\n'
            '    SparkGpuStageSpec qspec; memset(&qspec, 0, sizeof(qspec)); qspec.cfg = &qc;\n'
            '    static QwenHybridState qs; memset(&qs, 0, sizeof(qs)); qs.pack.base.spec = &qspec;\n'
            '    assert(QwenConfigFn(&qs, &zc) == SPARK_STATUS_INVALID_ARGUMENT && QwenConfigFn(&qs, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    static M4State m4s; memset(&m4s, 0, sizeof(m4s));\n'
            '    assert(M4ConfigCheck(&m4s, &zc) == SPARK_STATUS_INVALID_ARGUMENT && M4ConfigCheck(&m4s, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    static E55State e5s; memset(&e5s, 0, sizeof(e5s));\n'
            '    assert(E55ConfigCheck(&e5s, &zc) == SPARK_STATUS_INVALID_ARGUMENT && E55ConfigCheck(&e5s, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    static MotifState mos; memset(&mos, 0, sizeof(mos));\n'
            '    assert(MotifConfig(&mos, &zc) == SPARK_STATUS_INVALID_ARGUMENT && MotifConfig(&mos, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        inc_fams = ["common", "ling", "ergo", "mimo26", "gemma4", "qwen38", "mistral4", "ernie55", "motif"]
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}", f"-I{ROOT / 'tests' / 'cuda_stub'}",
            f"-I{ROOT / 'modules' / 'ergo_tp16_resident_decode_stage' / 'include'}",
            *(f"-I{ROOT / 'model-families' / fam / 'include'}" for fam in inc_fams),
            str(c13_probe),
            str(ROOT / "runtime" / "device" / "device.c"), str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"), str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-o", str(c13_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(c13_bin)], cwd=str(ROOT), check=True)


def test_fadd_and_hadd2_reuse_slots_legal():
    src = """
kernel[32, 32] k_reuse_fadd_hadd2(global u32* src, global u32* dst, f32 a, f32 b, f32 c) {
    reg u32 tid = tid_x();
    reg u32 v0 = ldg32_persist(ptr_add(src, tid, 4));
    reg u32 v1 = ldg32_persist(ptr_add(src, tid + 32, 4));
    reg f32x4 q = cvt_e4m3x4_f32x4(v0);
    reg f32 y0 = bf16_lo(v1);
    reg f32 y1 = bf16_hi(v1);
    reg f32 s0 = q[0] + y0;
    reg f32 s1 = q[1] + y0;
    reg f32 s2 = a + y0;
    reg f32 s3 = b + y0;
    reg f32 s4 = c + y1;
    stg32(ptr_add(dst, tid, 4), f32_as_u32((s0 + s1) + (s2 + s3) + (q[2] + q[3]) + s4));
}
"""
    secs, _ = compile_src(src)
    ins = dict(secs)[".text.k_reuse_fadd_hadd2"]
    fadd_r = [(l, h) for l, h in ins if (l & 0xFFF) == 0x221]
    hadd2 = [(l, h) for l, h in ins if (l & 0xFFF) == 0x230]
    assert fadd_r and hadd2, f"expected both FADD_R and HADD2_F32_HALF, got {len(fadd_r)} and {len(hadd2)}"
    for l, h in fadd_r:
        rmask = (h >> 58) & 0xF
        assert (rmask & 0x2) == 0, f"illegal slot-1 reuse bit on FADD_R: rmask={hex(rmask)}"
    for l, h in hadd2:
        rmask = (h >> 58) & 0xF
        assert (rmask & 0x3) == 0, f"illegal slot-0/1 reuse bit on HADD2_F32_HALF: rmask={hex(rmask)}"
    assert any(((h >> 58) & 0xF) == 0x4 for _, h in hadd2), "expected legal slot-2 reuse (0x4) on HADD2_F32_HALF"


def test_cycle14_smem_war_ldc_narrow_and_issue_regressions():
    expect_error(
        """
kernel[256, 48] k_bad_smem_war(global f32* src, global f32* dst, u32 n) {
    shared f32 s_red[8];
    reg u32 tid = tid_x(); reg u32 wid = warp_id(); reg u32 lane = lane_id();
    reg f32 a = u32_as_f32(ldg32_persist(ptr_add(src, tid, 4)));
    if (lane == 0) { sts32(s_red, wid, a); } barrier();
    reg f32 sa = lds32(s_red, 0) + lds32(s_red, 1);
    reg f32 b = a - sa;
    if (lane == 0) { sts32(s_red, wid, b); } barrier();
    if (tid == 0) { stg32(dst, f32_as_u32(lds32(s_red, 0))); }
}
""",
        "E_SMEM_WAR",
    )

    ldc_src = """
kernel[32, 32] k_ldc_lo_only(global u32* dst, u64 count) {
    if (tid_x() == 0) { stg32(dst, u64_lo(count)); }
}
kernel[32, 32] k_ldc_hi_only(global u32* dst, u64 count) {
    if (tid_x() == 0) { stg32(dst, u64_hi(count)); }
}
"""
    ldc_secs, _ = compile_src(ldc_src)
    for kn in (".text.k_ldc_lo_only", ".text.k_ldc_hi_only"):
        ldcs = [(l, h) for l, h in dict(ldc_secs)[kn] if (l & 0xFFFF) == 0x7B82]
        assert any((h & 0x0F00) == 0x0800 and ((l >> 38) & 0xFFFF) >= 0x388 for l, h in ldcs), (kn, ldcs)

    spec_src = """
kernel[32, 32] k_if_store_param(blob[64, 4] tbl, u32 idx, global u32* out) {
    if (idx < 16) { stg32(out, param_u32(tbl, idx << 2)); }
}
kernel[32, 32] k_spec_param(blob[64, 4] tbl, u32 idx, global u32* out) {
    reg u32 v = ((idx < 16) && (param_u32(tbl, idx << 2) != 0)) ? 11 : 22;
    stg32(out, v);
}
kernel[32, 32] k_spec_stg(u32 valid, global u32* dst, global u32* out) {
    reg u32 ok = (valid != 0) && (stg32(dst, 0xDEADBEEF) == 0);
    stg32(out, ok);
}
kernel[32, 32] k_spec_ballot(u32 active, u32 x, global u32* out) {
    reg u32 m = (active != 0) && (ballot(x > 0) != 0);
    stg32(out, m);
}
"""
    spec_secs = dict(compile_src(spec_src)[0])
    for kn in (".text.k_if_store_param", ".text.k_spec_param"):
        assert not any((l & 0xFFFF) == 0x7B82 and ((h >> 23) & 7) == 7 and not any((l2 & 0xFFF) == 0x947 for l2, _ in spec_secs[kn][:i]) for i, (l, h) in enumerate(spec_secs[kn]))
    assert any((l & 0xFFF) == 0x947 for l, _ in spec_secs[".text.k_spec_stg"])
    assert any((l & 0xFFF) == 0x947 for l, _ in spec_secs[".text.k_spec_ballot"])
    gmem = bytearray(512)
    struct.pack_into("<I", gmem, 128, 0xCAFEBABE)
    cbank = bytearray(0x400)
    struct.pack_into("<IQQ", cbank, 0x380, 0, 128, 256)
    sim_sm121_lane(spec_secs[".text.k_spec_stg"], 0, cbank, gmem)
    assert struct.unpack_from("<I", gmem, 128)[0] == 0xCAFEBABE
    assert struct.unpack_from("<I", gmem, 256)[0] == 0

    for kfile, kname, min_bars in (
        ("moe_route.skl2", "route_softmax_bf16_256", 3),
        ("hyperconn.skl2", "hy4_flash_engram_gate_add_256", 7),
        ("head.skl2", "draft_topk_bf16_pass2_256", 4),
        ("head.skl2", "draft_ds41_confidence_256", 3),
        ("ernie55.skl2", "e55_dsa_idx_prep_wht_128", 5),
        ("head.skl2", "draft_markov_pick_1024", 6),
        ("mistral4.skl2", "m4_index_prep_store_128", 5),
    ):
        with tempfile.TemporaryDirectory() as td:
            cub = pathlib.Path(td) / "w.cubin"
            r = run_skl2c(["--arch", "sm_121a", "--only", kname, str(SKL2_DIR / "kernels" / kfile), *(str(p) for p in sorted((SKL2_DIR / "stdlib").glob("*.skl2"))), "-o", str(cub)])
            assert r.returncode == 0, (kname, r.stderr)
            ins = dict(cubin_code(cub.read_bytes()))[f".text.{kname}"]
            bars = sum(1 for l, _ in ins if (l & 0xFFF) == 0xB1D)
            assert bars >= min_bars, (kname, bars, min_bars)

    for kfile, kname in (
        ("hyperconn.skl2", "hc_gate_256"),
        ("hyperconn.skl2", "hc_add_256"),
        ("norm_rope.skl2", "add_elements_pdl_exact_bf16x8"),
        ("norm_rope.skl2", "lm_widen_bf16_to_f32_pdl"),
        ("norm_rope.skl2", "lm_scale_elements_bf16_pdl"),
        ("norm_rope.skl2", "lm_scale_elements_f32_pdl"),
        ("stage_mem.skl2", "glm52_tap_scatter_256"),
        ("stage_mem.skl2", "glm52_tap_scatter_add_256"),
    ):
        with tempfile.TemporaryDirectory() as td:
            cub = pathlib.Path(td) / "u64.cubin"
            r = run_skl2c(["--arch", "sm_121a", "--only", kname, str(SKL2_DIR / "kernels" / kfile), *(str(p) for p in sorted((SKL2_DIR / "stdlib").glob("*.skl2"))), "-o", str(cub)])
            assert r.returncode == 0, (kname, r.stderr)
            ins = dict(cubin_code(cub.read_bytes()))[f".text.{kname}"]
            assert any((l & 0xFFFF) == 0x7B82 and (h & 0x0F00) == 0x0A00 and ((l >> 38) & 0xFFFF) >= 0x388 for l, h in ins), f"expected live 64-bit scalar LDC.64 in {kname}"

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        subprocess.run([
            "make", "-s", "-j8",
            "build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a",
            "build/skl2_drafters_embedded.h", "build/skl2_linear_embedded.h", "build/skl2_norm_embedded.h",
            "build/skl2_route_embedded.h", "build/skl2_nemotron_sigma_embedded.h", "build/skl2_minimax_m31_embedded.h",
        ], cwd=str(ROOT), check=True)
        tel_bin = td_p / "tel_san"
        subprocess.run(["cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-I.", "-Iinclude", "tools/sparkpipe_telemetryd.c", "-lm", "-o", str(tel_bin)], cwd=str(ROOT), check=True)
        for bad_args in (["--interval", "nan"], ["--interval", "inf"], ["--interval", "-0.5"], ["--duration", "nan"], ["--duration", "-inf"], ["--duration", "-1"]):
            tr = subprocess.run([str(tel_bin), "--out", str(td_p / "t.jsonl"), *bad_args], capture_output=True, text=True)
            assert tr.returncode == 2, (bad_args, tr.returncode, tr.stderr)

        pack_probe = td_p / "c14_pack_probe.c"
        pack_bin = td_p / "c14_pack_probe"
        pack_probe.write_text(
            '#define main sparkpipe_pack_cli_main\n'
            '#include "tools/sparkpipe_pack.c"\n'
            '#undef main\n'
            '#include <assert.h>\n'
            'int main(void) {\n'
            '    SpRankWriter ws[6]; memset(ws, 0, sizeof(ws));\n'
            '    for (int i = 0; i < 6; ++i) ws[i].skip = true;\n'
            '    uint16_t raw[64] = {0};\n'
            '    SpTensorMeta tm; memset(&tm, 0, sizeof(tm));\n'
            '    snprintf(tm.name, sizeof(tm.name), "model.layers.0.self_attn.sparse_indexer_w.weight");\n'
            '    tm.dtype = SP_DTYPE_BF16; tm.ndim = 2u; tm.shape[0] = 8u; tm.shape[1] = 8u;\n'
            '    assert(!SpStep5WriteTensor(ws, 6u, &tm, (const uint8_t *)raw, 64u));\n'
            '    snprintf(tm.name, sizeof(tm.name), "model.layers.0.mlp.down_proj.weight");\n'
            '    tm.shape[0] = 4u; tm.shape[1] = 7u;\n'
            '    assert(!SpStep5WriteTensor(ws, 4u, &tm, (const uint8_t *)raw, 28u));\n'
            '    snprintf(tm.name, sizeof(tm.name), "model.norm.weight");\n'
            '    tm.ndim = 1u; tm.shape[0] = (UINT64_C(1) << 32) + 4u;\n'
            '    assert(!SpStep5WriteTensor(ws, 1u, &tm, (const uint8_t *)raw, 4u));\n'
            '    for (int i = 0; i < 6; ++i) free(ws[i].entries);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        fam_incs = [f"-I{p}" for p in sorted((ROOT / "model-families").glob("*/include"))] + [f"-I{p}" for p in sorted((ROOT / "modules").glob("*/include"))]
        subprocess.run([
            "cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'tools'}", *fam_incs,
            str(pack_probe), str(ROOT / "build" / "libsparkpipe_runtime.a"), str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-lpthread", "-o", str(pack_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(pack_bin)], check=True)

        rt_probe = td_p / "c14_rt_mod_probe.c"
        rt_bin = td_p / "c14_rt_mod_probe"
        rt_probe.write_text(
            '#include <assert.h>\n#include <limits.h>\n#include <stdio.h>\n#include <string.h>\n'
            '#include "sparkpipe/spark_named_pack.h"\n#include "sparkpipe/spark_row_file.h"\n'
            '#define spark_drafter_module_interface nsig_mod_iface\n'
            '#include "modules/nemotron_sigma_draft_stage/source/spark_nemotron_sigma_module.c"\n'
            '#undef spark_drafter_module_interface\n'
            '#define spark_drafter_module_interface ds41_mod_iface\n'
            '#include "modules/dsv41_dspark_draft_stage/source/spark_dsv41_dspark_module.c"\n'
            '#undef spark_drafter_module_interface\n'
            '#define spark_drafter_module_interface msds_mod_iface\n'
            '#include "modules/muse_spark_dspark_draft_stage/source/spark_muse_spark_dspark_module.c"\n'
            '#undef spark_drafter_module_interface\n'
            '#define spark_drafter_module_interface mm3d_mod_iface\n'
            '#include "modules/minimax_m31_flash_dflash2_draft_stage/source/spark_minimax_m31_flash_dflash2_module.c"\n'
            '#undef spark_drafter_module_interface\n'
            'static void put32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(v >> (8 * i)); }\n'
            'static void put64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (8 * i)); }\n'
            'int main(int argc, char **argv) {\n'
            '    assert(argc == 2);\n'
            '    char p1[512], p2[512], p3[512];\n'
            '    snprintf(p1, sizeof(p1), "%s/bad_hdr.sp", argv[1]);\n'
            '    snprintf(p2, sizeof(p2), "%s/bad_ent.sp", argv[1]);\n'
            '    snprintf(p3, sizeof(p3), "%s/rows.bin", argv[1]);\n'
            '    uint8_t h16[16]; put32(h16, SPARK_NAMED_PACK_MAGIC); put32(h16 + 4, 1u); put64(h16 + 8, UINT64_MAX - 8u);\n'
            '    FILE *fp = fopen(p1, "wb"); assert(fp && fwrite(h16, 1, 16, fp) == 16); fclose(fp);\n'
            '    SparkNamedPack np; assert(SparkNamedPackOpen(p1, SPARK_NAMED_PACK_MAGIC, 1u, 128u, &np) == SPARK_STATUS_VALIDATION_FAILED);\n'
            '    put64(h16 + 8, UINT64_MAX); fp = fopen(p1, "wb"); assert(fp && fwrite(h16, 1, 16, fp) == 16); fclose(fp);\n'
            '    assert(SparkNamedPackOpen(p1, SPARK_NAMED_PACK_MAGIC, 1u, 128u, &np) == SPARK_STATUS_VALIDATION_FAILED);\n'
            '    const char *man = "{\\"tensors\\":{\\"w\\":{\\"offset\\":18446744073709551488,\\"bytes\\":64,\\"kind\\":\\"bf16\\",\\"shape\\":[32]}}}";\n'
            '    uint8_t buf[256] = {0}; put32(buf, SPARK_NAMED_PACK_MAGIC); put32(buf + 4, 1u); put64(buf + 8, strlen(man)); memcpy(buf + 16, man, strlen(man));\n'
            '    fp = fopen(p2, "wb"); assert(fp && fwrite(buf, 1, sizeof(buf), fp) == sizeof(buf)); fclose(fp);\n'
            '    assert(SparkNamedPackOpen(p2, SPARK_NAMED_PACK_MAGIC, 1u, 128u, &np) == SPARK_STATUS_OK);\n'
            '    SparkNamedPackEntry ent; assert(SparkNamedPackEntryLoad(&np, "w", &ent) == SPARK_STATUS_VALIDATION_FAILED);\n'
            '    SparkNamedPackClose(&np);\n'
            '    uint8_t rbuf[4096] = {0}; fp = fopen(p3, "wb"); assert(fp && fwrite(rbuf, 1, sizeof(rbuf), fp) == sizeof(rbuf)); fclose(fp);\n'
            '    SparkRowFileOptions ro = {0, 4u, 16u, 4u, 1u, 1u}; SparkRowFile *rf = 0;\n'
            '    assert(SparkRowFileOpen(p3, &ro, &rf) == SPARK_STATUS_OK);\n'
            '    int64_t ids[2] = { INT64_MAX, -1 }; uint8_t out_r[32] = {0};\n'
            '    assert(SparkRowFileFetch(rf, ids, 2u, -1, out_r, 16u) == SPARK_STATUS_OK);\n'
            '    assert(SparkRowFileFetch(rf, ids, (uint64_t)(SIZE_MAX / 8u), 0, out_r, 16u) == SPARK_STATUS_CAPACITY_EXCEEDED);\n'
            '    SparkRowFileClose(rf);\n'
            '    const char *j_bad1 = "{\\"config\\":{\\"checkpoint_config\\":{\\"vocab_size\\":4294967297,\\"hidden_size\\":64,\\"intermediate_size\\":128,\\"num_hidden_layers\\":1,\\"num_attention_heads\\":4,\\"num_key_value_heads\\":4}}}";\n'
            '    const char *j_bad2 = "{\\"config\\":{\\"checkpoint_config\\":{\\"vocab_size\\":1024,\\"hidden_size\\":64,\\"intermediate_size\\":128,\\"num_hidden_layers\\":1,\\"num_attention_heads\\":33554432,\\"num_key_value_heads\\":33554432,\\"head_dim\\":128}}}";\n'
            '    for (int k = 0; k < 2; ++k) {\n'
            '        const char *js = k == 0 ? j_bad1 : j_bad2; SparkJsonDocument d; SparkJsonDocumentReset(&d);\n'
            '        assert(SparkJsonParseText(js, strlen(js), &d) == SPARK_STATUS_OK);\n'
            '        NsigState ns; memset(&ns, 0, sizeof(ns));\n'
            '        assert(NsigParseShape(&ns, &d) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '        SparkJsonDocumentDestroy(&d);\n'
            '    }\n'
            '    NsigState ns2; memset(&ns2, 0, sizeof(ns2)); ns2.seq_cap = 4096u;\n'
            '    uint32_t dummy_toks[4] = {1, 2, 3, 4}; SparkTapStreamReaderFrame fr; memset(&fr, 0, sizeof(fr));\n'
            '    fr.header.first_position = UINT64_MAX - 1u; fr.header.row_count = 4u; fr.tokens = dummy_toks;\n'
            '    assert(NsigIngest(&ns2, &fr) == SPARK_STATUS_CAPACITY_EXCEEDED);\n'
            '    Ds41State ds; Ds41Host dsh; DsparkRingSequence rseq; SparkRowSampling smp;\n'
            '    memset(&ds, 0, sizeof(ds)); memset(&dsh, 0, sizeof(dsh)); memset(&rseq, 0, sizeof(rseq)); memset(&smp, 0, sizeof(smp));\n'
            '    Ds41DraftReq dr = { &rseq, UINT64_MAX - 1u, 0u, 0u, 4u, &smp };\n'
            '    assert(Ds41FillDraft(&ds, &dr) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    ds.host = &dsh;\n'
            '    assert(Ds41FillDraft(&ds, &dr) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    MsDsState ms; MsDsDraft msd; memset(&ms, 0, sizeof(ms)); memset(&msd, 0, sizeof(msd)); ms.forward.host_draft = &msd;\n'
            '    assert(MsDsPrepare(&ms, &rseq, 0u, UINT64_MAX - 1u, 0u, &smp, 4u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Mm3DState mm; Mm3DDraft mmd; memset(&mm, 0, sizeof(mm)); memset(&mmd, 0, sizeof(mmd)); mm.forward.host_draft = &mmd;\n'
            '    assert(Mm3DPrepare(&mm, &rseq, 0u, UINT64_MAX - 1u, 0u, &smp, 0u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            "cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-DSPARKPIPE_SKL2_HOST_LAUNCH",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'runtime'}", f"-I{ROOT / 'build'}", f"-I{ROOT / 'tests' / 'cuda_stub'}", *fam_incs,
            str(rt_probe),
            str(ROOT / "runtime" / "named_pack.c"), str(ROOT / "runtime" / "row_file.c"), str(ROOT / "runtime" / "json.c"),
            str(ROOT / "src" / "spark_status.c"),
            str(ROOT / "runtime" / "device" / "device.c"), str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"), str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"), str(ROOT / "build" / "libsparkpipe_runtime.a"), str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-lpthread", "-o", str(rt_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(rt_bin), str(td_p)], check=True)


def test_cycle15_bssy_cfg_web_coalesce_and_issue_regressions():
    secs_c15, _ = compile_src("""
kernel[32, 32] c15_bssy_dead(global u32* out, u32 a) {
    reg u32 ln = lane_id();
    reg u32 v = a * 17 + 9;
    if (ln < 16) {
        membar_gpu();
        v = a + 3;
    } else {
        v = a + 5;
    }
    stg32(ptr_add(out, ln, 4), v);
}
kernel[32, 32] c15_lane_pack_coalesce(global u32* o1, global u32* o2, global u32* o3, u32 x) {
    reg u32 ln = lane_id();
    reg u32x4 cp;
    if (ln < 16) {
        membar_gpu();
        reg u32x4 a = pack_u32x4(x + 1, x + 2, x + 3, x + 4);
        stg128(ptr_add(o2, ln << 2, 4), a);
        cp = a;
    } else {
        reg u32x4 b = pack_u32x4(x + 10, x + 20, x + 30, x + 40);
        stg128(ptr_add(o3, ln << 2, 4), b);
        cp = b;
    }
    stg128(ptr_add(o1, ln << 2, 4), cp);
}
kernel[32, 32] c15_lane_inplace(global u32* out, global u32* inp) {
    reg u32 ln = lane_id();
    reg u32x4 sv = ldg128_stream(ptr_add(inp, ln << 2, 4));
    reg u32 s = (sv[0] ^ sv[1]) ^ (sv[2] ^ sv[3]);
    reg u32x4 ov;
    unroll (k = 0..4) { ov[k] = sv[k] + s + (k + 1); }
    stg128(ptr_add(out, ln << 2, 4), ov);
}
kernel[32, 32] c15_moe_wide_ptr(global u64* out, global u8* w1, u32 grp, u32 n_dim, u32 hid, u32 col_base, u32 ar, u32 ac0) {
    reg u32 er = grp * n_dim + col_base + ar;
    reg u64 p = ptr_add(ptr_add(w1, er, hid), ac0 << 4, 1);
    stg64(out, p);
}
""")
    ins_bssy, ins_coal, ins_inp, ins_moe = secs_c15[0][1], secs_c15[1][1], secs_c15[2][1], secs_c15[3][1]
    assert not any((lo & 0xFFFF) in (0x7824, 0x7224) for lo, _ in ins_bssy), (
        "OP_BSSY fallthrough CFG must prove dead pre-diamond write 'v = a * 17 + 9' dead across both branches"
    )
    assert not any((lo & 0xFFF) == 0x202 for lo, _ in ins_coal), (
        "quad branch copies 'cp = a / cp = b' must coalesce with 0 MOV_R instructions"
    )
    max_inp_dst = max(((lo >> 16) & 0xFF) for lo, _ in ins_inp if ((lo >> 16) & 0xFF) < 128)
    assert max_inp_dst <= 11 and not any((lo & 0xFFF) == 0x202 for lo, _ in ins_inp), (
        f"per-lane quad web compaction expected dst <= R11 and 0 MOV_R, got R{max_inp_dst}"
    )
    assert sum(1 for lo, _ in ins_moe if (lo & 0xFFFF) in (0x7825, 0x7225)) >= 2, (
        "2-level MoE ptr_add must emit 64-bit IMAD.WIDE.U32 for expert row * hid"
    )

    cb_b, gm_b = bytearray(0x400), bytearray(256)
    struct.pack_into("<QI", cb_b, 0x380, 0, 10)
    for ln in (0, 15, 16, 31):
        sim_sm121_lane(ins_bssy, ln, cb_b, gm_b)
        got = struct.unpack_from("<I", gm_b, ln * 4)[0]
        assert got == (13 if ln < 16 else 15), (ln, got)

    cb_c, gm_c = bytearray(0x400), bytearray(3072)
    struct.pack_into("<QQQI", cb_c, 0x380, 0, 1024, 2048, 100)
    for ln in (0, 3, 16, 19):
        sim_sm121_lane(ins_coal, ln, cb_c, gm_c)
        got4 = struct.unpack_from("<IIII", gm_c, ln * 16)
        exp4 = (101, 102, 103, 104) if ln < 16 else (110, 120, 130, 140)
        assert got4 == exp4, (ln, got4, exp4)

    cb_i, gm_i = bytearray(0x400), bytearray(2048)
    for ln in range(32):
        struct.pack_into("<IIII", gm_i, 512 + ln * 16, 10 + ln, 20 + ln, 30 + ln, 40 + ln)
    struct.pack_into("<QQ", cb_i, 0x380, 0, 512)
    for ln in (0, 7, 19, 31):
        sim_sm121_lane(ins_inp, ln, cb_i, gm_i)
        got_i = struct.unpack_from("<IIII", gm_i, ln * 16)
        v0, v1, v2, v3 = 10 + ln, 20 + ln, 30 + ln, 40 + ln
        s_x = (v0 ^ v1) ^ (v2 ^ v3)
        assert got_i == ((v0 + s_x + 1) & 0xFFFFFFFF, (v1 + s_x + 2) & 0xFFFFFFFF, (v2 + s_x + 3) & 0xFFFFFFFF, (v3 + s_x + 4) & 0xFFFFFFFF), (ln, got_i)

    # Verify #2651 >4 GiB offset (293 * 2048 * 7168 = 0x100600000) does not wrap modulo 2^32.
    cb_m, gm_m = bytearray(0x400), bytearray(64)
    struct.pack_into("<QQIIIIII", cb_m, 0x380, 0, 0x200000000, 293, 2048, 7168, 0, 0, 3)
    sim_sm121_lane(ins_moe, 0, cb_m, gm_m)
    full_p = struct.unpack_from("<Q", gm_m, 0)[0]
    assert full_p == 0x200000000 + 293 * 2048 * 7168 + (3 << 4), hex(full_p)

    moe_src = (SKL2_DIR / "kernels" / "moe_mma.skl2").read_text(encoding="utf-8")
    for bad_pat in (
        "(grp * n_dim + col_base + br_) * k_dim",
        "(grp * n_dim + col_base + ar_) * hid",
        "(grp * n_dim + col_base + lr) * k_dim",
        "(grp * n_dim + col_base + r) * 80",
        "(grp * output_dim + neu) * p_pitch",
        ") * s_pitch",
        "(grp * n_dim + col0) * kv",
        "((grp * n_dim + col_) << 4) + lane",
    ):
        assert bad_pat not in moe_src, f"unwidened 32-bit MoE weight offset left in moe_mma.skl2: {bad_pat}"

    from host_c_compiler import host_c_cc
    cc = host_c_cc()
    for lib_tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a"):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-c15-") as td:
        td_p = pathlib.Path(td).resolve()

        # 1. #2556 & #2652: SparkTokenizer MAX_TOKEN_ID, vocab bad-ID no-leak, and UTF-8 u32 wraparound guard.
        tok_c = td_p / "c15_tok.c"
        tok_bin = td_p / "c15_tok"
        tok_c.write_text(
            '#include <assert.h>\n'
            '#include <stdio.h>\n'
            '#include <string.h>\n'
            '#include <sys/mman.h>\n'
            '#include "text/tokenizer.c"\n'
            'int main(int argc, char **argv) {\n'
            '    assert(argc == 2);\n'
            '    char p1[512], p2[512], p3[512], p4[512];\n'
            '    snprintf(p1, sizeof(p1), "%s/over.json", argv[1]);\n'
            '    snprintf(p2, sizeof(p2), "%s/leak.json", argv[1]);\n'
            '    snprintf(p3, sizeof(p3), "%s/added.json", argv[1]);\n'
            '    snprintf(p4, sizeof(p4), "%s/over.tiktoken", argv[1]);\n'
            '    const char *j_over = "{\\"model\\":{\\"vocab\\":{\\"a\\":16777217},\\"merges\\":[]}}";\n'
            '    const char *j_leak = "{\\"model\\":{\\"vocab\\":{\\"leaked_key\\":-1},\\"merges\\":[]}}";\n'
            '    const char *j_add = "{\\"model\\":{\\"vocab\\":{\\"a\\":0},\\"merges\\":[]},\\"added_tokens\\":[{\\"id\\":16777217,\\"content\\":\\"<x>\\",\\"special\\":true}]}";\n'
            '    const char *tk_over = "YQ== 16777217\\n";\n'
            '    FILE *f;\n'
            '    f = fopen(p1, "wb"); assert(f); fwrite(j_over, 1u, strlen(j_over), f); fclose(f);\n'
            '    f = fopen(p2, "wb"); assert(f); fwrite(j_leak, 1u, strlen(j_leak), f); fclose(f);\n'
            '    f = fopen(p3, "wb"); assert(f); fwrite(j_add, 1u, strlen(j_add), f); fclose(f);\n'
            '    f = fopen(p4, "wb"); assert(f); fwrite(tk_over, 1u, strlen(tk_over), f); fclose(f);\n'
            '    SparkTokenizer tok;\n'
            '    SparkTokenizerHuggingFaceJsonConfiguration hf = {\n'
            '        .abi_version = SPARK_TOKENIZER_ABI_VERSION,\n'
            '        .descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES,\n'
            '    };\n'
            '    hf.tokenizer_json_path = p1;\n'
            '    assert(SparkTokenizerLoadHuggingFaceJson(&tok, &hf) != SPARK_STATUS_OK);\n'
            '    hf.tokenizer_json_path = p2;\n'
            '    assert(SparkTokenizerLoadHuggingFaceJson(&tok, &hf) != SPARK_STATUS_OK);\n'
            '    hf.tokenizer_json_path = p3;\n'
            '    assert(SparkTokenizerLoadHuggingFaceJson(&tok, &hf) != SPARK_STATUS_OK);\n'
            '    SparkTokenizer zero_tok; memset(&zero_tok, 0, sizeof(zero_tok));\n'
            '    SparkTokenizerTiktokenRanksConfiguration tkc = {\n'
            '        .abi_version = SPARK_TOKENIZER_ABI_VERSION,\n'
            '        .descriptor_bytes = SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES,\n'
            '        .ranks_path = p4,\n'
            '    };\n'
            '    assert(SparkTokenizerLoadTiktokenRanks(&zero_tok, &tkc) != SPARK_STATUS_OK);\n'
            '    uint32_t cp = 0u, len_out = 99u;\n'
            '    uint8_t tiny[4] = {0xF0u, 0x9Fu, 0x98u, 0x80u};\n'
            '    assert(SparkUnicodeDecodeUtf8(tiny, 2u, 2u, &cp) == 0u);\n'
            '    assert(SparkUnicodeDecodeUtf8(tiny, 3u, 0u, &cp) == 0u);\n'
            '    assert(SparkTokenizerCodepointClass((const char *)tiny, 2u, 2u, &len_out) == 0u && len_out == 0u);\n'
            '    void *arena = mmap(0, 0x100004000ULL, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);\n'
            '    if (arena != MAP_FAILED) {\n'
            '        uintptr_t pg = ((uintptr_t)arena + 0xFFFFFFFDULL) & ~(uintptr_t)0xFFFULL;\n'
            '        if (mprotect((void *)pg, 0x1000u, PROT_READ | PROT_WRITE) == 0) {\n'
            '            uint8_t *u = (uint8_t *)arena;\n'
            '            u[0xFFFFFFFDULL] = 0xF0u;\n'
            '            assert(SparkUnicodeDecodeUtf8(u, 0xFFFFFFFEu, 0xFFFFFFFDu, &cp) == 0u);\n'
            '        }\n'
            '        munmap(arena, 0x100004000ULL);\n'
            '    }\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'runtime'}", f"-I{ROOT / 'text'}",
            str(tok_c), str(ROOT / "runtime" / "json.c"), str(ROOT / "runtime" / "filesystem.c"),
            str(ROOT / "src" / "spark_status.c"), "-lm", "-lpthread", "-o", str(tok_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(tok_bin), str(td_p)], check=True)

        # 2. #2652 & #2559: SparkWeightStream 64-bit unsigned wraparound & ranks==0 guards.
        ws_c = td_p / "c15_ws.c"
        ws_bin = td_p / "c15_ws"
        ws_c.write_text(
            '#include <assert.h>\n'
            '#include <stdint.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            '#include <infiniband/verbs.h>\n'
            '#include "ring/transport/weight_stream.c"\n'
            'int spark_stub_mlx5_cq_live(const struct ibv_cq *cq) { (void)cq; return 0; }\n'
            'uint64_t spark_stub_mlx5_wr_id(const struct ibv_cq *cq, uint32_t i) { (void)cq; (void)i; return 0u; }\n'
            'static SparkStatus MockGather(void *ctx, const void *mine, void *all, uint64_t bpr) {\n'
            '    SparkWeightStreamEndpoint (*tab)[WEIGHT_STREAM_ROW] = (SparkWeightStreamEndpoint (*)[WEIGHT_STREAM_ROW])all;\n'
            '    (void)ctx; memset(all, 0, (size_t)bpr * 2u); memcpy(tab[0], mine, (size_t)bpr);\n'
            '    tab[1][0].qpn = 0x7001u; tab[1][0].rkey = 0x51u; tab[1][0].address = 0x10000u;\n'
            '    tab[1][0].gid[10] = 0xffu; tab[1][0].gid[11] = 0xffu; tab[1][0].gid[12] = 10u; tab[1][0].gid[15] = 2u;\n'
            '    return SPARK_STATUS_OK;\n'
            '}\n'
            'int main(void) {\n'
            '    uint8_t *reg = (uint8_t *)calloc(1u, 4096u);\n'
            '    SparkWeightStream *st = 0;\n'
            '    SparkWeightStreamConfig cfg;\n'
            '    memset(&cfg, 0, sizeof(cfg));\n'
            '    cfg.rank = 0u; cfg.ranks = 2u; cfg.chunk_bytes = 64u; cfg.depth = 8u;\n'
            '    cfg.fabric_gid_index = 3u; cfg.pair_gid_index = 3u; cfg.traffic_class = 106u;\n'
            '    cfg.fabric_device = "rocep1s0f1"; cfg.region = reg; cfg.region_bytes = 4096u; cfg.gather = MockGather;\n'
            '    assert(SparkWeightStreamOpen(&cfg, &st) == SPARK_STATUS_OK);\n'
            '    assert(WeightStreamWrite(st, 1u, UINT64_MAX - 63u, 0u, 64u, 0u, 1u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(WeightStreamWrite(st, 1u, 0u, UINT64_MAX - 63u, 64u, 0u, 1u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(SparkWeightStreamBroadcast(st, UINT64_MAX - 63u, 64u, 0u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(SparkWeightStreamBroadcast(st, 0u, (1ull << 63) + 32u, 0u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(SparkWeightStreamExchange(st, UINT64_MAX - 63u, 64u, 64u, 0u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(SparkWeightStreamExchange(st, 0u, UINT64_MAX, 64u, 0u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    SparkWeightStreamBlock blk; memset(&blk, 0, sizeof(blk));\n'
            '    assert(SparkWeightStreamRotate(st, 0u, UINT64_MAX - 63u, 0u, 64u, 0u, 0u, 1u, &blk) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    st->config.ranks = 0u;\n'
            '    assert(SparkWeightStreamExchange(st, 0u, 64u, 64u, 0u, 1u) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(SparkWeightStreamRotate(st, 0u, 0u, 0u, 64u, 0u, 0u, 1u, &blk) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    st->config.ranks = 2u;\n'
            '    SparkWeightStreamClose(st);\n'
            '    free(reg);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'runtime'}", f"-I{ROOT / 'tests' / 'ibv_stub'}",
            str(ws_c), str(ROOT / "tests" / "ibv_stub" / "verbs.c"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"), str(ROOT / "build" / "libsparkpipe_core.a"),
            "-lm", "-lpthread", "-o", str(ws_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(ws_bin)], check=True)

        # 3. #2567: SparkRelease cycle guard, {host} sync expansion, release_dir manifest hash, and {rank_hex} >= 16.
        rel_c = td_p / "c15_rel.c"
        rel_bin = td_p / "c15_rel"
        rel_c.write_text(
            '#include <assert.h>\n'
            '#include <stdio.h>\n'
            '#include <string.h>\n'
            '#include <sys/stat.h>\n'
            '#include <unistd.h>\n'
            '#include "sparkpipe/spark_release.h"\n'
            '#include "sparkpipe/spark_sha256.h"\n'
            'int main(int argc, char **argv) {\n'
            '    assert(argc == 2);\n'
            '    char rel_dir[512], bin_dir[512], bin_file[512], mpath[512], literal_dir[512];\n'
            '    char hex[SPARK_SHA256_HEX_BYTES], mhex[SPARK_SHA256_HEX_BYTES], mjson[2048];\n'
            '    SparkReleaseManifest manifest;\n'
            '    SparkReleaseNodeIdentity id;\n'
            '    SparkReleaseResolvedRole resolved;\n'
            '    SparkReleaseSyncResult sync_res;\n'
            '    const SparkReleaseRole *role = 0;\n'
            '    snprintf(rel_dir, sizeof(rel_dir), "%s/rel", argv[1]);\n'
            '    snprintf(bin_dir, sizeof(bin_dir), "%s/rel/bin", argv[1]);\n'
            '    mkdir(rel_dir, 0755); mkdir(bin_dir, 0755);\n'
            '    snprintf(bin_file, sizeof(bin_file), "%s/rel/bin/app", argv[1]);\n'
            '    FILE *fp = fopen(bin_file, "wb"); assert(fp); fputs("#!/bin/sh\\nexit 0\\n", fp); fclose(fp);\n'
            '    assert(SparkSha256File(bin_file, hex) == SPARK_STATUS_OK);\n'
            '    snprintf(mjson, sizeof(mjson),\n'
            '        "{\\"schema_version\\":1,\\"generation\\":7,\\"release_id\\":\\"rel-007\\",\\n"\n'
            '        "\\"install_root\\":\\"%s/inst_{host}\\",\\"state_root\\":\\"%s/state_{rank_hex}\\",\\n"\n'
            '        "\\"rank_count\\":32,\\"poll_interval_ms\\":1000,\\n"\n'
            '        "\\"files\\":[{\\"path\\":\\"bin/app\\",\\"sha256\\":\\"%s\\",\\"executable\\":true}],\\n"\n'
            '        "\\"roles\\":[{\\"name\\":\\"worker\\",\\"selector\\":\\"rank\\",\\"command\\":\\"bin/app\\"}]}",\n'
            '        argv[1], argv[1], hex);\n'
            '    snprintf(mpath, sizeof(mpath), "%s/sparkpipe.json", rel_dir);\n'
            '    fp = fopen(mpath, "wb"); assert(fp); fwrite(mjson, 1u, strlen(mjson), fp); fclose(fp);\n'
            '    assert(SparkSha256File(mpath, mhex) == SPARK_STATUS_OK);\n'
            '    assert(SparkReleaseManifestLoadFile(mpath, &manifest) == SPARK_STATUS_OK);\n'
            '    assert(SparkReleaseSyncFilesFromDirectory(&manifest, rel_dir, 0, &sync_res) == SPARK_STATUS_OK);\n'
            '    struct stat st;\n'
            '    snprintf(literal_dir, sizeof(literal_dir), "%s/inst_{host}/bin/app", argv[1]);\n'
            '    assert(stat(literal_dir, &st) != 0);\n'
            '    assert(strcmp(sync_res.manifest_sha256, mhex) == 0);\n'
            '    SparkReleaseNodeIdentityInitialize(&id);\n'
            '    strcpy(id.host, "spark10"); id.rank = 169u; id.rank_is_set = 1u; id.rank_count = 200u;\n'
            '    assert(SparkReleaseManifestFindRoleForNode(&manifest, &id, "worker", &role) == SPARK_STATUS_OK);\n'
            '    assert(SparkReleaseResolveRole(&manifest, &id, role, &resolved) == SPARK_STATUS_OK);\n'
            '    assert(strstr(resolved.pid_file, "/state_a9/run/worker.pid") != 0);\n'
            '    const char *cycle =\n'
            '        "{\\"schema_version\\":1,\\"install_root\\":\\"{state_root}/bin\\",\\n"\n'
            '        "\\"state_root\\":\\"{install_root}/state\\",\\"rank_count\\":1,\\"poll_interval_ms\\":1000,\\n"\n'
            '        "\\"files\\":[{\\"path\\":\\"bin/app\\",\\"sha256\\":\\"0000000000000000000000000000000000000000000000000000000000000000\\"}],\\n"\n'
            '        "\\"roles\\":[{\\"name\\":\\"worker\\",\\"selector\\":\\"all\\",\\"command\\":\\"bin/app\\"}]}";\n'
            '    assert(SparkReleaseManifestParseText(cycle, (uint32_t)strlen(cycle), &manifest) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    strcpy(manifest.install_root, "{state_root}/bin"); strcpy(manifest.state_root, "{install_root}/state");\n'
            '    char out_root[SPARK_RELEASE_MAX_PATH_BYTES];\n'
            '    assert(SparkReleaseResolveInstallRoot(&manifest, &id, out_root, sizeof(out_root)) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'runtime'}", f"-I{ROOT / 'deployment' / 'include'}",
            str(rel_c), str(ROOT / "deployment" / "src" / "spark_release.c"),
            str(ROOT / "runtime" / "json.c"), str(ROOT / "runtime" / "filesystem.c"),
            str(ROOT / "src" / "spark_sha256.c"), str(ROOT / "src" / "spark_status.c"),
            "-o", str(rel_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(rel_bin), str(td_p)], cwd="/tmp", check=True)

        # 4. #2568 & #2577 & #2590: sparkpipe_cli, sparkpipe_registrar, and metal_stage_run ParseOptions.
        cli_bin = td_p / "sparkpipe_cli_san"
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT / 'include'}", str(ROOT / "tools" / "sparkpipe_cli.c"),
            str(ROOT / "src" / "spark_sha256.c"), "-pthread", "-o", str(cli_bin),
        ], cwd=str(ROOT), check=True)
        aj_long = td_p / "adapter_long.json"
        aj_long.write_text(json.dumps({"chat_template": "X" * 400, "stage_pack_path": "/sparkdata/m/stage_00.pack"}), encoding="utf-8")
        r_long = subprocess.run([str(cli_bin), "pack-path", str(aj_long)], capture_output=True, text=True, check=True)
        assert r_long.stdout.strip() == "/sparkdata/m/stage_00.pack"
        aj_uesc = td_p / "adapter_uesc.json"
        aj_uesc.write_text('{"stage_pack_path": "\\u002fsparkdata\\u002f\\ud83d\\ude80\\u002fstage_00.pack"}', encoding="utf-8")
        r_uesc = subprocess.run([str(cli_bin), "pack-path", str(aj_uesc)], capture_output=True, text=True, check=True)
        assert r_uesc.stdout.strip() == "/sparkdata/\U0001f680/stage_00.pack"
        for bad_to in ("bogus", "-5", "0"):
            rc_to = subprocess.run([str(cli_bin), "status", "http://127.0.0.1:9", "--timeout", bad_to], capture_output=True)
            assert rc_to.returncode == 2

        reg_bin = td_p / "registrar_san"
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE", str(ROOT / "tools" / "sparkpipe_registrar.c"), "-o", str(reg_bin),
        ], cwd=str(ROOT), check=True)
        for bad_reg_args in (
            ["--rank", "not_a_number", "--hosts", "127.0.0.1"],
            ["--rank", "-1", "--hosts", "127.0.0.1"],
            ["--rank", "0", "--port-base", "65535", "--hosts", "127.0.0.1,127.0.0.1"],
            ["--rank", "0", "--port-base", "70000", "--hosts", "127.0.0.1"],
        ):
            rc_rg = subprocess.run([str(reg_bin), *bad_reg_args], capture_output=True)
            assert rc_rg.returncode == 2, bad_reg_args

        msr_src = (ROOT / "tools" / "metal_stage_run.c").read_text(encoding="utf-8")
        p_s = msr_src.index("typedef struct RunOptions")
        p_e = msr_src.index("\n}\n", msr_src.index("static int ParseOptions")) + 3
        msr_c = td_p / "c15_msr.c"
        msr_bin = td_p / "c15_msr"
        msr_c.write_text(
            '#include <assert.h>\n'
            '#include <errno.h>\n'
            '#include <stdint.h>\n'
            '#include <stdio.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            '#define RUN_MAX_CONTEXT 9216u\n'
            '#define RUN_LADDER_MAX 16u\n'
            '#define RUN_FRAME_SIZES 7u\n'
            '#define SPARK_DEVICE_STAGE_VERIFY_ROWS 64u\n'
            + msr_src[p_s:msr_src.index("static uint64_t NowNs")]
            + msr_src[msr_src.index("static int ParseU32Flag"):p_e]
            + '\nint main(void) {\n'
            '    RunOptions opt;\n'
            '    char *ok_argv[] = {"msr", "--pack", "p.sp", "--prompts", "q.json", "--mode", "bench", "--out", "o.json", "--prefill-rows", "512", "--batches", "1,4,8"};\n'
            '    assert(ParseOptions(13, ok_argv, &opt) == 0 && opt.prefill_rows == 512u && opt.batch_count == 3u && opt.max_batch == 8u);\n'
            '    const char *bad_cases[][2] = {\n'
            '        {"--prefill-rows", "4294967297"}, {"--repeats", "4294967297"}, {"--new-tokens", "-1"},\n'
            '        {"--rank", "foo"}, {"--tp", "bar"}, {"--tp-port", "70000"}, {"--batches", "4294967297"}, {"--batches", "1,"}\n'
            '    };\n'
            '    for (size_t i = 0u; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {\n'
            '        char *bv[] = {"msr", "--pack", "p.sp", "--prompts", "q.json", "--mode", "bench", "--out", "o.json", (char *)bad_cases[i][0], (char *)bad_cases[i][1]};\n'
            '        assert(ParseOptions(11, bv, &opt) != 0);\n'
            '    }\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            str(msr_c), "-o", str(msr_bin),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(msr_bin)], check=True)


def _assert_bssy_well_formed(insns, label):
    open_bssy = {}
    spans = []
    for idx, (lo, hi) in enumerate(insns):
        pc = idx * 16
        if (lo & 0xFFFF) == 0x7945:
            bar = (lo >> 16) & 0xF
            d = (lo >> 32) & 0xFFFFFFFF
            if d & 0x80000000:
                d -= 0x100000000
            open_bssy[bar] = (pc, pc + 16 + d)
        elif (lo & 0xFFFF) == 0x7941:
            bar = (lo >> 16) & 0xF
            assert bar in open_bssy, f"{label}: unmatched BSYNC B{bar} at pc={pc}"
            bssy_pc, reconv_pc = open_bssy.pop(bar)
            assert reconv_pc == pc + 16, f"{label}: reconv_pc={reconv_pc} != bsync+16={pc + 16}"
            spans.append((bssy_pc, pc))
    assert not open_bssy, f"{label}: unclosed BSSY {open_bssy}"
    for bssy_pc, bsync_pc in spans:
        for idx in range((bssy_pc // 16) + 1, bsync_pc // 16):
            lo, hi = insns[idx]
            if (lo & 0xFFF) in (0x947, 0x547):
                off4 = ((lo >> 16) & 0xFF) | (((lo >> 34) & 0x3FFFFFFF) << 8) | ((hi & 0x3FFFF) << 38)
                if off4 & (1 << 55):
                    off4 -= (1 << 56)
                tgt = (idx * 16 + 16) + off4 * 4
                assert bssy_pc <= tgt <= bsync_pc + 16, (
                    f"{label}: interior BRA at pc={idx * 16} escapes BSSY[{bssy_pc}..{bsync_pc}] -> {tgt}"
                )
    return spans


def test_wave1_compiler_hardening_and_reconv_regressions():
    # 1. #2674: LDGSTS 12-bit signed immediate bounds [-0x800, 0x7FF] without truncation.
    ldgsts_secs = dict(compile_src("""
kernel[32, 32] k_ldgsts_disp(global u32* src, global u32* dst) {
    shared u32 s[64];
    reg u32 ln = lane_id();
    reg u64 base = ptr_add(src, ln, 16);
    ldgsts128(s, 0, ptr_add(base, 2032, 1));
    ldgsts128(s, 4, ptr_add(base, 2048, 1));
    ldgsts128(s, 8, ptr_add(base, 4096, 1));
    ldgsts128(s, 12, ptr_add(base, 8192, 1));
    ldgdepbar(); depbar_le(0); barrier();
    stg32(ptr_add(dst, ln, 4), lds32(s, ln));
}
""")[0])
    ins_ls = ldgsts_secs[".text.k_ldgsts_disp"]
    ls_offs = []
    for lo, _ in ins_ls:
        if (lo & 0xFFF) == 0xFAE:
            o12 = (lo >> 32) & 0xFFF
            if o12 & 0x800:
                o12 -= 0x1000
            ls_offs.append(o12)
    assert len(ls_offs) == 4 and ls_offs[0] == 2032 and ls_offs[1:] == [0, 0, 0], (
        f"expected [+2032, 0, 0, 0] LDGSTS signed-12 displacements, got {ls_offs}"
    )

    # 2. #2671: BSSY/BSYNC stack unwinding on nested divergent break, inline PDL return, and single-lane BSSY elision.
    reconv_secs = dict(compile_src("""
kernel[32, 32] k_reconv_break(global u32* out, u32 lim) {
    reg u32 ln = lane_id();
    reg u32 i = ln;
    reg u32 acc = 0;
    while (i < lim) {
        if ((i & 3) == 1) {
            if (ln < 8) {
                acc = acc + 100;
                break;
            }
            acc = acc + 10;
        }
        acc = acc + 1;
        i += 4;
    }
    if (ln < 4) {
        membar_gpu();
        acc = acc + 500;
    }
    stg32(ptr_add(out, ln, 4), acc);
}
@pdl kernel[32, 32] k_pdl_div_ret(global u32* out, u32 v) {
    acqbulk();
    reg u32 ln = lane_id();
    if (ln == 0) {
        stg32(out, v);
        preexit();
        return;
    }
    stg32(ptr_add(out, ln, 4), v + ln);
    preexit();
}
kernel[128, 32] k_single_lane_elide(global u32* out, u32 a, u32 b) {
    if (tid_x() == 0) {
        reg u32 r = 1;
        if (a != 0) {
            membar_gpu();
            if (b != 0) { membar_gpu(); r = a + b; }
        }
        stg32(out, r);
    }
}
""")[0])
    for kn in (".text.k_reconv_break", ".text.k_pdl_div_ret", ".text.k_single_lane_elide"):
        _assert_bssy_well_formed(reconv_secs[kn], kn)
    assert sum(1 for lo, _ in reconv_secs[".text.k_single_lane_elide"] if (lo & 0xFFFF) == 0x7945) <= 1, (
        "inner branches inside tid_x() == 0 must elide nested BSSY/BSYNC"
    )
    cb_r, gm_r = bytearray(0x400), bytearray(256)
    struct.pack_into("<QI", cb_r, 0x380, 0, 12)
    for ln, exp in ((0, 3 + 500), (1, 100 + 500), (5, 100), (9, 10 + 1 + 5)):
        # lane 9: i=9 (9&3==1, ln>=8 -> +10, +1 -> 11, i=13>=12) => 11
        sim_sm121_lane(reconv_secs[".text.k_reconv_break"], ln, cb_r, gm_r)
        got = struct.unpack_from("<I", gm_r, ln * 4)[0]
        want = {0: 503, 1: 600, 5: 100, 9: 11}[ln]
        assert got == want, (ln, got, want)

    # 3. #2653: Sound CFG-spanning verify_smem_war (loop back-edge, cross-warp butterfly, single-warp read + all-warp write, word >= 60, raw addr).
    for bad_war_src in (
        """
kernel[128, 32] k_loop_war(global u32* out, u32 n) {
    shared u32 s[128]; reg u32 tid = tid_x();
    sts32(s, tid, tid); barrier();
    reg u32 acc = 0;
    for (reg u32 i = 0; i < n; i += 1) {
        acc = acc + lds32(s, tid ^ 32);
        sts32(s, tid, acc);
    }
    stg32(ptr_add(out, tid, 4), acc);
}
""",
        """
kernel[128, 32] k_wdiv_if_war(global u32* out) {
    shared u32 s[128]; reg u32 tid = tid_x();
    sts32(s, tid, tid); barrier();
    reg u32 x = 0;
    if (warp_id() == 0) { x = lds32(s, lane_id()); }
    sts32(s, tid, x + 1); barrier();
    stg32(ptr_add(out, tid, 4), lds32(s, tid));
}
""",
        """
kernel[128, 32] k_war_word60(global u32* out) {
    shared u32 s[64]; reg u32 tid = tid_x();
    if (tid < 64) { sts32(s, tid, tid); } barrier();
    reg u32 x = lds32(s, 61);
    if (tid == 0) { sts32(s, 61, 99); } barrier();
    stg32(ptr_add(out, tid, 4), x);
}
""",
        """
kernel[128, 32] k_raw_addr_war(global u32* out) {
    shared u32 s[128]; reg u32 tid = tid_x();
    sts32(s, tid, tid); barrier();
    reg u32 sb = smem_base(s);
    reg u32 v = lds32_addr(sb + ((tid ^ 32) << 2));
    sts32_addr(sb + (tid << 2), v); barrier();
    stg32(ptr_add(out, tid, 4), lds32(s, tid));
}
""",
    ):
        expect_error(bad_war_src, "E_SMEM_WAR")

    # 4. #2695 & #2676: Vector value params ABI/LDC.64/C99 memcpy, divergent barrier/cluster_sync/warpsync, non-@cluster DSMEM, cluster_lds32 width.
    expect_error("kernel[128, 32] k_div_bar(global u32* o) { if (tid_x() < 64) { barrier(); } stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("@cluster(2, 1, 1) kernel[128, 32] k_div_cs(global u32* o) { if (warp_id() == 0) { cluster_sync(); } stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("kernel[32, 32] k_div_ws(global u32* o) { if (lane_id() < 16) { warpsync(); } stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("kernel[32, 32] k_ret_ws(global u32* o) { if (lane_id() == 0) { return; } warpsync(); stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("kernel[128, 32] k_no_cl_sync(global u32* o) { cluster_sync(); stg32(o, 1); }", "E_ATTR")
    expect_error("kernel[128, 32] k_no_cl_lds(global u32* o) { shared u32 s[8]; stg32(o, cluster_lds32(s, 0, 0)); }", "E_ATTR")
    expect_error("@cluster(2, 1, 1) kernel[128, 32] k_cl_wide(global u32* o) { shared u32x4 s[8]; stg32(o, cluster_lds32(s, 0, 0)); }", "E_TYPE")

    # 5. #2682: f32 subnormal vs >FLT_MAX bounds, meta float overflow, and for-header E_MACRO_MULTI_EVAL.
    compile_src("""
kernel[32, 32] k_subnormal_ok(global f32* out) {
    reg f32 a = 1.0e-40f;
    reg f32 b = 1.0e-320f;
    stg32(out, f32_as_u32(a + b));
}
""")
    expect_error("kernel[32, 32] k_flt_ovf(global f32* o) { reg f32 x = 1.0e39f; stg32(o, f32_as_u32(x)); }", "E_SYNTAX")
    expect_error("const BIG = 1.0e30 * 1.0e30;\nkernel[32, 32] k_meta_ovf(global f32* o) { stg32(o, 0); }", "E_CONST")
    expect_error("""
macro for_hdr_ld(x, o) {
    for (reg u32 i = 0; i < x; i += 1) { stg32(ptr_add(o, i, 4), 1); }
}
kernel[32, 32] k_for_hdr_multi(global u32* p, global u32* o) {
    for_hdr_ld(ldg32_persist(p), o);
}
""", "E_MACRO_MULTI_EVAL")
    expect_error("""
macro for_step_ld(x, o) {
    for (reg u32 i = 0; i < 8; i += x) { stg32(ptr_add(o, i, 4), 1); }
}
kernel[32, 32] k_for_step_multi(global u32* p, global u32* o) {
    for_step_ld(ldg32_persist(p), o);
}
""", "E_MACRO_MULTI_EVAL")

    from host_c_compiler import host_c_cc
    cc = host_c_cc()
    with tempfile.TemporaryDirectory(prefix="skl2-wave1-") as td:
        td_p = pathlib.Path(td).resolve()

        # Vector value params end-to-end: IR layout, SASS sim, C99 launcher memcpy, standalone embedded header.
        vec_skl = td_p / "vec_param.skl2"
        vec_cub = td_p / "vec_param.cubin"
        vec_hdr = td_p / "vec_param.h"
        vec_emb = td_p / "vec_param_emb.h"
        vec_skl.write_text("""
kernel[32, 32] k_vec_params(u32 tag, f32x4 f4, u32x8 v8, global u32* out) {
    if (lane_id() == 0) {
        reg u32 s_f = f32_as_u32(f4.x + f4.y + f4.z + f4.w);
        reg u32 s_u = (v8[0] + v8[1] + v8[2] + v8[3]) + (v8[4] + v8[5] + v8[6] + v8[7]);
        stg32(out, tag ^ s_f ^ s_u);
    }
}
""", encoding="utf-8")
        r_vp = run_skl2c(["--arch", "sm121", str(vec_skl), "-o", str(vec_cub), "--emit-c-header", str(vec_hdr), "--emit-embedded-h", str(vec_emb)])
        assert r_vp.returncode == 0, r_vp.stderr
        ins_vp = dict(cubin_code(vec_cub.read_bytes()))[".text.k_vec_params"]
        cb_vp, gm_vp = bytearray(0x400), bytearray(64)
        # Layout: tag @ 0 (4B), pad to 16 -> f4 @ 16 (16B), u8 @ 32 (32B), out @ 64 (8B)
        struct.pack_into("<I12xffffIIIIIIIIQ", cb_vp, 0x380, 0x12345678, 1.0, 2.0, 3.0, 4.0, 10, 20, 30, 40, 50, 60, 70, 80, 16)
        sim_sm121_lane(ins_vp, 0, cb_vp, gm_vp)
        exp_f = struct.unpack("<I", struct.pack("<f", 10.0))[0]
        assert struct.unpack_from("<I", gm_vp, 16)[0] == (0x12345678 ^ exp_f ^ 360)

        # Standalone embedded C99 header + C11 vector-param memcpy harness (ASan+UBSan).
        subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-x", "c", "-fsyntax-only", str(vec_emb)], check=True)
        harness_c = td_p / "vec_harness.c"
        harness_bin = td_p / "vec_harness"
        harness_c.write_text(
            '#include <assert.h>\n'
            '#include <string.h>\n'
            f'#include "{vec_emb.name}"\n'
            f'#include "{vec_hdr.name}"\n'
            'static unsigned char g_last_params[128];\n'
            'static uint32_t g_last_bytes = 0u;\n'
            'SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **lib, const char *p, const char *o) { (void)lib; (void)p; (void)o; return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *lib) { (void)lib; return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **k, SparkDeviceLibrary *lib, const char *n) { (void)k; (void)lib; (void)n; return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *k) { (void)k; return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k, const SparkDeviceLaunch *l) {\n'
            '    (void)q; (void)k;\n'
            '    assert(l != NULL && l->constant_bytes == 72u && l->constants != NULL);\n'
            '    memcpy(g_last_params, l->constants, l->constant_bytes);\n'
            '    g_last_bytes = l->constant_bytes;\n'
            '    return SPARK_STATUS_OK;\n'
            '}\n'
            'int main(void) {\n'
            '    float f4[4] = {1.5f, 2.5f, 3.5f, 4.5f};\n'
            '    uint32_t u8[8] = {11u, 22u, 33u, 44u, 55u, 66u, 77u, 88u};\n'
            '    Skl2Module mod;\n'
            '    uint32_t pcnt = 0u, pbytes = 0u;\n'
            '    const SparkDeviceParameter *lay = Skl2KernelLayout(SKL2_ORD_k_vec_params, &pcnt, &pbytes);\n'
            '    assert(lay != NULL && pcnt == 4u && pbytes == 72u);\n'
            '    assert(lay[1].offset == 16u && lay[1].bytes == 16u && lay[1].align == 16u);\n'
            '    assert(lay[2].offset == 32u && lay[2].bytes == 32u && lay[2].align == 16u);\n'
            '    memset(&mod, 0, sizeof(mod));\n'
            '    assert(Skl2Launch_k_vec_params(NULL, &mod, 1u, 1u, 1u, 0u, 0u, 0xCAFEBABEu, f4, u8, 0x9988776655443322ull) == SPARK_STATUS_OK);\n'
            '    assert(g_last_bytes == 72u);\n'
            '    uint32_t tag_v = 0u; memcpy(&tag_v, g_last_params + 0, 4u);\n'
            '    assert(tag_v == 0xCAFEBABEu);\n'
            '    assert(memcmp(g_last_params + 16, f4, 16u) == 0);\n'
            '    assert(memcmp(g_last_params + 32, u8, 32u) == 0);\n'
            '    uint64_t out_ptr = 0u; memcpy(&out_ptr, g_last_params + 64, 8u);\n'
            '    assert(out_ptr == 0x9988776655443322ull);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{ROOT / 'include'}", f"-I{td_p}", str(harness_c), "-o", str(harness_bin),
        ], check=True)
        subprocess.run([str(harness_bin)], check=True)

        # #2682 Item 4 & #2676 Item 1: 64-bit signed/unsigned policy C99 parity, multi-header coexistence, and ASan bad-policy rejection.
        san_skl2c = td_p / "skl2c_san"
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-D_GNU_SOURCE", f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'skl2' / 'compiler_c'}",
            *(str(p) for p in sorted((ROOT / "skl2" / "compiler_c").glob("*.c"))),
            str(ROOT / "src" / "spark_sha256.c"), "-lm", "-o", str(san_skl2c),
        ], check=True)

        bad_pol = td_p / "bad_pol.skl2"
        bad_pol.write_text("""
primitive test.pol_bad @v1 {
    concept = pol_bad;
    arch = sm_121a;
    variant v_ok { kernel = k_ok; }
    policy {
        when ranks > 0 => missing_variant;
        default => v_ok;
    }
}
""", encoding="utf-8")
        r_bp = subprocess.run([str(san_skl2c), "--emit-policy-h", str(td_p / "bad.h"), str(bad_pol)], capture_output=True, text=True)
        assert r_bp.returncode != 0 and "error[E_POLICY_EXPR]:" in r_bp.stderr, r_bp.stderr
        ovf_f = td_p / "ovf_f.skl2"
        ovf_f.write_text("kernel[32, 32] k(global f32* o) { stg32(o, f32_as_u32(1e39f)); }\n", encoding="utf-8")
        r_of = subprocess.run([str(san_skl2c), "--arch", "sm121", str(ovf_f), "-o", str(td_p / "ovf.cubin")], capture_output=True, text=True)
        assert r_of.returncode != 0 and "error[E_SYNTAX]:" in r_of.stderr, r_of.stderr

        pol1 = td_p / "pol1.skl2"
        pol2 = td_p / "pol2.skl2"
        ph1 = td_p / "pol1.h"
        ph2 = td_p / "pol2.h"
        pol1.write_text("""
primitive test.alpha @v1 {
    concept = c_alpha;
    arch = sm_121a;
    variant v_small { kernel = k_small; }
    variant v_huge { kernel = k_huge; }
    variant v_u64 { kernel = k_u64; }
    policy {
        when msg_bytes >= 0x8000000000000000 => v_u64;
        when (ranks - 32) < 0 && msg_bytes >= 4294971392 && topology == "fast_mesh" => v_huge;
        default => v_small;
    }
}
""", encoding="utf-8")
        pol2.write_text("""
primitive test.beta @v1 {
    concept = c_beta;
    arch = sm_121a;
    variant v_b0 { kernel = k_b0; }
    variant v_b1 { kernel = k_b1; }
    policy {
        when topology == "fast_mesh" => v_b1;
        default => v_b0;
    }
}
""", encoding="utf-8")
        subprocess.run([str(san_skl2c), "--emit-policy-h", str(ph1), str(pol1)], check=True)
        subprocess.run([str(san_skl2c), "--emit-policy-h", str(ph2), str(pol2)], check=True)
        pol_c = td_p / "pol_coexist.c"
        pol_bin = td_p / "pol_coexist"
        pol_c.write_text(
            '#include <assert.h>\n'
            f'#include "{ph1.name}"\n'
            f'#include "{ph2.name}"\n'
            'int main(void) {\n'
            '    Skl2PolicyTag t = SKL2_TAG_FAST_MESH;\n'
            '    assert(Skl2Select_c_alpha(4294971392ll, 16, t) == SKL2_VAR_C_ALPHA_V_HUGE);\n'
            '    assert(Skl2Select_c_alpha(1024ll, 16, t) == SKL2_VAR_C_ALPHA_V_SMALL);\n'
            '    assert(Skl2Select_c_alpha(4294971392ll, 32, t) == SKL2_VAR_C_ALPHA_V_SMALL);\n'
            '    assert(Skl2Select_c_alpha((int64_t)0x9000000000000000ull, 16, SKL2_TAG_NONE) == SKL2_VAR_C_ALPHA_V_U64);\n'
            '    assert(Skl2Select_c_beta(t) == SKL2_VAR_C_BETA_V_B1);\n'
            '    assert(Skl2Select_c_beta(SKL2_TAG_NONE) == SKL2_VAR_C_BETA_V_B0);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{td_p}", str(pol_c), "-o", str(pol_bin),
        ], check=True)
        subprocess.run([str(pol_bin)], check=True)


def test_wave2_nan_cvt_u64_strides_and_alignment_regressions():
    for fn, call_expr in (
        ("cvt_e2m1x2_f32x2", "reg f32x2 v = cvt_e2m1x2_f32x2(bad); stg32(dst, f32_as_u32(v.x));"),
        ("cvt_e2m1x4_f32x4", "reg f32x4 v = cvt_e2m1x4_f32x4(bad, 0); stg32(dst, f32_as_u32(v.x));"),
        ("cvt_e4m3x4_f32x4", "reg f32x4 v = cvt_e4m3x4_f32x4(bad); stg32(dst, f32_as_u32(v.x));"),
        ("cvt_e4m3x2_bf16x2", "reg u32 v = cvt_e4m3x2_bf16x2(bad, 0); stg32(dst, v);"),
        ("cvt_e4m3x4_bf16x4", "reg u32x2 v = cvt_e4m3x4_bf16x4(bad); stg32(dst, v[0]);"),
        ("hmul2_bf16", "reg u32 v = hmul2_bf16(bad, 0x3F803F80); stg32(dst, v);"),
        ("e4m3_to_f32", "reg f32 v = e4m3_to_f32(bad); stg32(dst, f32_as_u32(v));"),
    ):
        for bad_decl in ("reg f32 bad = 1.0f;", "reg u64 bad = 1;", "reg u32x2 bad = pack_u32x2(1, 2);"):
            expect_error(f"kernel[32, 32] bad_{fn}(global u32* dst) {{ {bad_decl} {call_expr} }}", "E_TYPE")
    expect_error("kernel[32, 32] bad_hmul2_rhs(global u32* dst, u32 a) { reg f32 bad = 1.0f; stg32(dst, hmul2_bf16(a, bad)); }", "E_TYPE")

    cvt_secs, _ = compile_src(
        "kernel[32, 32] k_e4m3_bf16(global u32* dst, u32 a, u32 b) {\n"
        "    reg u32 p2 = cvt_e4m3x2_bf16x2(a, 0);\n"
        "    reg u32x2 p4 = cvt_e4m3x4_bf16x4(b);\n"
        "    stg32(dst, p2 ^ p4[0] ^ p4[1]);\n"
        "}\n"
    )
    insns = cvt_secs[0][1]
    imms_by_op = {}
    for lo, _ in insns:
        imms_by_op.setdefault(lo & 0xFFFF, []).append((lo >> 32) & 0xFFFFFFFF)
    assert imms_by_op.get(0x7810, []).count(0x00100010) == 3, f"expected 3 NaN-probe IADD3 0x00100010: {imms_by_op}"
    assert imms_by_op.get(0x7812, []).count(0x08000800) == 3, f"expected 3 NaN-detect LOP3 0x08000800: {imms_by_op}"
    assert imms_by_op.get(0x7824, []).count(15) == 3, f"expected 3 NaN-mask IMAD 15: {imms_by_op}"
    assert imms_by_op.get(0x7832, []).count(0x7B807B80) == 3, f"expected 3 HMUL2.BF16 0x7B807B80: {imms_by_op}"

    for b_in in range(256):
        sh = (b_in << 4) & 0xFFFFFFFF
        b_reg = (sh & 0x07F0) | ((b_in & 0x80) << 8)
        m = (((b_reg + 0x0010) & 0x0800) >> 11) * 0x7800
        b_nan = b_reg | m
        if (b_in & 0x7F) == 0x7F:
            assert b_nan == (0xFFF0 if (b_in & 0x80) else 0x7FF0), f"bad NaN pre-mul bits for {b_in:#x}: {b_nan:#x}"
        else:
            assert m == 0, f"spurious NaN mask for finite {b_in:#x}"
            s_bit, exp, mant = (b_in >> 7) & 1, (b_in >> 3) & 0xF, b_in & 0x7
            f_val = (-1.0 if s_bit else 1.0) * (mant * (2.0 ** -9) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
            f_bits = struct.unpack("<I", struct.pack("<f", f_val))[0]
            bf_ref = ((f_bits + 0x7FFF + ((f_bits >> 16) & 1)) >> 16) & 0xFFFF
            bf_pre = struct.unpack("<f", struct.pack("<I", b_nan << 16))[0] * (2.0 ** 120)
            bf_got = (struct.unpack("<I", struct.pack("<f", bf_pre))[0] >> 16) & 0xFFFF
            assert bf_got == bf_ref, f"finite E4M3 {b_in:#x} mismatch: {bf_got:#x} != {bf_ref:#x}"

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        dig_cubin = td / "digest.cubin"
        res_d = run_skl2c(["--arch", "sm121", "--only", "glm52_row_digest_check_32", str(SKL2_DIR / "kernels" / "stage_mem.skl2"), "-o", str(dig_cubin)])
        assert res_d.returncode == 0, res_d.stderr
        dig_insns = list(cubin_code(dig_cubin.read_bytes()))[0][1]
        wide_stg = [(pc, hex(lo), hex(hi)) for pc, (lo, hi) in enumerate(dig_insns) if (lo & 0xFFF) == 0x986 and (hi & 0x1F00) >= 0x1B00]
        assert not wide_stg, f"glm52_row_digest_check_32 emitted misaligned STG.E.64/128: {wide_stg}"

        (td / "build").mkdir()
        (td / "build" / "skl2_norm_embedded.h").write_text("", encoding="utf-8")
        lin_h = td / "build" / "skl2_linear_embedded.h"
        res_lh = run_skl2c(["--arch", "sm_121a", "--primitive", "std.linear@latest", "--prefix", "LinearSkl2", "--emit-header", str(lin_h)])
        assert res_lh.returncode == 0, res_lh.stderr
        probe_c = td / "gemm_dispatch_probe.c"
        probe_bin = td / "gemm_dispatch_probe"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            '#include "runtime/gemm.h"\n'
            '#include "inference/kernels/stream_gemm.h"\n'
            "static uint32_t g_last_id, g_last_gx, g_last_gy, g_last_n;\n"
            "static const void *g_last_gro;\n"
            "SparkGpuError SparkGpuLaunchArgs(const void *k, const uint8_t *c, uint64_t cb, const char *m, uint64_t mb,\n"
            "    const char *const *ns, uint32_t kc, uint32_t ki, uint32_t gx, uint32_t gy, uint32_t gz,\n"
            "    uint32_t bx, uint32_t by, uint32_t bz, uint32_t dep, size_t sh, SparkGpuStream s, const SparkGpuArg *a, uint32_t n) {\n"
            "    (void)k; (void)c; (void)cb; (void)m; (void)mb; (void)ns; (void)kc; (void)gz; (void)bx; (void)by; (void)bz; (void)dep; (void)sh; (void)s;\n"
            "    g_last_id = ki; g_last_gx = gx; g_last_gy = gy; g_last_n = n;\n"
            "    g_last_gro = (n == 15u || n == 21u) ? a[7].v.p : (const void *)0x1;\n"
            "    return SPARK_GPU_SUCCESS;\n"
            "}\n"
            "void *SparkGpuContextZeroBuffer(const void *k, size_t b) { (void)k; (void)b; return 0; }\n"
            "static inline int32_t ProbeCheck(uint32_t tn, uint32_t tk, uint32_t ia, uint32_t ac, uint32_t ib, uint32_t kt, LmGemmArguments *ar, const void *act, const void *wgt, uint32_t pr, uint32_t t, uint32_t tk2, uint32_t g, uint32_t k, uint32_t n, uint32_t sms, uint32_t gr) { const LmGemmReq r = { LM_FMT_BF16, LM_FMT_BF16, tn, tk, 3u, ia, ac, ib, ar, act, wgt, pr, t, tk2, g, k, n, sms, gr, 0 }; return LmGemmCheckShape(&r, kt); }\nstatic inline LmGemmGridC ProbeGrid(uint32_t pr, uint32_t g, uint32_t n, uint32_t gr) { const LmGemmReq r = { .packed_rows = pr, .groups = g, .out_dim = n, .grouped = gr }; return LmGemmGrid(&r); }\nstatic inline int32_t ProbeDisp(LmWeightFormat fb, LmFormatMeta mb, uint32_t tk, uint32_t ia, uint32_t ib, LmGemmArguments *ar, const void *act, const void *wgt, uint32_t k, uint32_t n, LmGemmGridC gd, SparkGpuStream s) { const LmGemmReq r = { LM_FMT_BF16, fb, 128u, tk, 3u, ia, 0u, ib, ar, act, wgt, gd.rows_or_groups, gd.rows_or_groups, 1u, 1u, k, n, 1u, gd.mode_flags & 1u, s }; return LmGemmDispatch(&r, mb, gd); }\nint main(void) {\n"
            "    _Alignas(16) uint8_t act[64] = {0}, wgt[64] = {0}, sc[64] = {0};\n"
            "    _Alignas(16) uint32_t out_buf[32], gro_buf[4] = { 2u, 130u, 0u, 0u }, pfx_buf[4] = { 0u };\n"
            "    LmGemmArguments a;\n"
            "    memset(&a, 0, sizeof(a));\n"
            "    a.scale_a = LmScaleTensorNone(); a.scale_b = LmScaleTensorNone();\n"
            "    a.output_bf16 = (uint16_t *)out_buf;\n"
            "    assert(ProbeCheck(128u, 64u, 0u, SPARK_ACTIVATION_CODEC_NONE, 0u, 1u, &a, act, wgt, 128u, 128u, 1u, 1u, 128u, 128u, 1u, 0u) == LM_LAUNCH_OK);\n"
            "    a.group_tile_prefix = pfx_buf;\n"
            "    assert(ProbeCheck(128u, 64u, 0u, SPARK_ACTIVATION_CODEC_NONE, 0u, 1u, &a, act, wgt, 128u, 128u, 1u, 2u, 128u, 128u, 1u, 1u) == LM_LAUNCH_ERR_SHAPE);\n"
            "    a.group_tile_prefix = 0; a.output_row_stride = 4096u;\n"
            "    LmGemmGridC g128 = ProbeGrid(128u, 1u, 4096u, 0u);\n"
            "    assert(ProbeDisp(LM_FMT_BF16, LmFormatInfo(LM_FMT_BF16), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g128, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_bf16_128x128 && g_last_n == 6u);\n"
            "    a.group_row_offset = gro_buf;\n"
            "    assert(ProbeDisp(LM_FMT_BF16, LmFormatInfo(LM_FMT_BF16), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g128, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_mma_bf16_128 && g_last_n == 21u && g_last_gro == gro_buf);\n"
            "    a.scale_b.encoding = LM_SCALE_ENCODING_F32; a.scale_b.data = sc; a.scale_b.row_group_stride_entries = 1u;\n"
            "    assert(ProbeDisp(LM_FMT_FP8, LmFormatInfo(LM_FMT_FP8), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g128, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_fp8_128x128 && g_last_n == 15u && g_last_gro == gro_buf);\n"
            "    a.output_bf16 = 0; a.output_f32 = (float *)((uint8_t *)out_buf + 4);\n"
            "    assert(ProbeDisp(LM_FMT_FP8, LmFormatInfo(LM_FMT_FP8), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g128, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_mma_fp8_128 && g_last_n == 21u);\n"
            "    a.output_f32 = (float *)out_buf; a.output_column_offset = 1u; a.output_row_stride = 4098u;\n"
            "    assert(ProbeDisp(LM_FMT_FP8, LmFormatInfo(LM_FMT_FP8), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g128, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_mma_fp8_128 && g_last_n == 21u);\n"
            "    LmGemmGridC g16 = ProbeGrid(16u, 1u, 4096u, 0u);\n"
            "    a.output_column_offset = 0u; a.output_row_stride = 4096u;\n"
            "    assert(ProbeDisp(LM_FMT_BF16, LmFormatInfo(LM_FMT_BF16), 64u, 0u, 0u, &a, act, wgt, 128u, 4096u, g16, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_b32_bf16_128 && g_last_n == 15u && g_last_gro == gro_buf);\n"
            "    a.group_row_offset = 0; a.output_f32 = 0; a.output_bf16 = (uint16_t *)out_buf;\n"
            "    LmGemmGridC ghuge = ProbeGrid(10000000u, 1u, 10000000u, 0u);\n"
            "    a.output_row_stride = 10000000u;\n"
            "    assert(ProbeDisp(LM_FMT_BF16, LmFormatInfo(LM_FMT_BF16), 64u, 0u, 0u, &a, act, wgt, 64u, 10000000u, ghuge, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_mma_bf16_128);\n"
            "    LmStreamGemmArguments sa;\n"
            "    memset(&sa, 0, sizeof(sa));\n"
            "    sa.activation = (const uint16_t *)act; sa.weight = wgt; sa.output_bf16 = (uint16_t *)out_buf;\n"
            "    sa.rows = 10000000u; sa.input_dimension = 128u; sa.output_dimension = 10000000u; sa.output_row_stride = 10000000u;\n"
            "    assert(LmStreamGemmFast128C(LM_FMT_BF16, &sa, 1u, 0) == LM_LAUNCH_ERR_SHAPE);\n"
            "    static uint32_t mx_sc[64];\n"
            "    sa.rows = 47u; sa.input_dimension = 256u; sa.output_dimension = 256u; sa.output_row_stride = 256u;\n"
            "    sa.scale.data = mx_sc; sa.scale.row_group_stride_entries = 8u;\n"
            "    assert(LmStreamGemmFast128C(LM_FMT_MXFP8, &sa, 48u, 0) == LM_LAUNCH_OK);\n"
            "    assert(g_last_id == LINEARSKL2_std_gemm_multi_mxfp8_128x128);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        cc = os.environ.get("CC", "cc")
        subprocess.run([
            cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            f"-I{td}", f"-I{ROOT}", f"-I{ROOT / 'include'}",
            str(probe_c), "-o", str(probe_bin),
        ], check=True)
        subprocess.run([str(probe_bin)], check=True)


def test_wave3_cta_ret_div_policy_tags_and_mcp_regressions():
    expect_error("kernel[64, 32] kb1(global u32* o) { if (tid_x() == 0) { return; } barrier(); stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("kernel[64, 32] kb2(global u32* o) { if (warp_id() == 0) { return; } barrier(); stg32(o, 1); }", "E_SYNC_DEPTH")
    expect_error("@cluster(2, 1, 1) kernel[64, 32] kcl(global u32* o) { if (warp_id() == 0) { return; } cluster_sync(); stg32(o, 1); }", "E_SYNC_DEPTH")
    compile_src("kernel[64, 32] kb_ok(global u32* o, u32 n) { if (ctaid_x() >= n) { return; } barrier(); stg32(o, 1); }")

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        p1 = td / "pol_a.skl2"
        p2 = td / "pol_b.skl2"
        h1 = td / "pol_a.h"
        h2 = td / "pol_b.h"
        p1.write_text(
            "primitive p.alpha @v1 {\n"
            "    concept = alpha_pol;\n"
            "    arch = sm_121a;\n"
            "    variant v0 { kernel = k0; }\n"
            "    variant v1 { kernel = k1; }\n"
            "    variant v2 { kernel = k2; }\n"
            "    policy {\n"
            '        when topology == "fast_mesh" => v1;\n'
            '        when topology == "mla_sparse" => v2;\n'
            "        default => v0;\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        p2.write_text(
            "primitive p.beta @v1 {\n"
            "    concept = beta_pol;\n"
            "    arch = sm_121a;\n"
            "    variant b0 { kernel = kb0; }\n"
            "    variant b1 { kernel = kb1; }\n"
            "    policy {\n"
            '        when topology == "mla_sparse" => b1;\n'
            "        default => b0;\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        assert run_skl2c(["--emit-policy-h", str(h1), str(p1)]).returncode == 0
        assert run_skl2c(["--emit-policy-h", str(h2), str(p2)]).returncode == 0
        t1 = h1.read_text(encoding="utf-8")
        t2 = h2.read_text(encoding="utf-8")
        for tname in ("SKL2_TAG_FAST_MESH", "SKL2_TAG_MLA_SPARSE"):
            exp_v = (int(hashlib.sha256(tname.encode("utf-8")).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF) or 1
            assert f"#define {tname} {exp_v}ll\n" in t1
            if tname == "SKL2_TAG_MLA_SPARSE":
                assert f"#define {tname} {exp_v}ll\n" in t2
        assert "#define SKL2_TAG_NONE 0ll\n" in t1 and "#define SKL2_TAG_NONE 0ll\n" in t2
        cc = os.environ.get("CC", "cc")
        for idx, (first_h, second_h) in enumerate(((h1.name, h2.name), (h2.name, h1.name))):
            pc = td / f"coexist_{idx}.c"
            pb = td / f"coexist_{idx}"
            pc.write_text(
                "#include <assert.h>\n"
                f'#include "{first_h}"\n'
                f'#include "{second_h}"\n'
                "int main(void) {\n"
                "    assert(SKL2_TAG_FAST_MESH != SKL2_TAG_MLA_SPARSE && SKL2_TAG_FAST_MESH != SKL2_TAG_NONE && SKL2_TAG_MLA_SPARSE != SKL2_TAG_NONE);\n"
                "    assert(Skl2Select_alpha_pol(SKL2_TAG_MLA_SPARSE) == SKL2_VAR_ALPHA_POL_V2);\n"
                "    assert(Skl2Select_beta_pol(SKL2_TAG_MLA_SPARSE) == SKL2_VAR_BETA_POL_B1);\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{td}", str(pc), "-o", str(pb)], check=True)
            subprocess.run([str(pb)], check=True)

        srm_txt = (ROOT / "include" / "sparkpipe" / "spark_stage_runner_model.h").read_text(encoding="utf-8")
        d41_txt = (ROOT / "model-families" / "dsv41_flash" / "source" / "dsv41_flash_stage_kernels.h").read_text(encoding="utf-8")
        qm = re.search(r"static inline uint32_t SparkStageGatherParts\(.*?\n\}", srm_txt, re.S)
        dm = re.search(r"static inline float D41Powf\(.*?return SparkGpuMemcpy\(table, host, sizeof\(host\), SPARK_GPU_COPY_HOST_TO_DEVICE\);\n\}", d41_txt, re.S)
        assert qm and dm
        ub_c = td / "wave3_c_probe.c"
        ub_b = td / "wave3_c_probe"
        ub_c.write_text(
            "#include <assert.h>\n"
            "#include <math.h>\n"
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            "#define D41K_ROPE_PAIRS 32u\n"
            "#define SPARK_GPU_SUCCESS 0\n"
            "#define SPARK_GPU_ERROR_INVALID_VALUE 1\n"
            "#define SPARK_GPU_COPY_HOST_TO_DEVICE 1\n"
            "typedef int SparkGpuError;\n"
            "static SparkGpuError SparkGpuMemcpy(void *dst, const void *src, size_t n, int k) { (void)k; memcpy(dst, src, n); return SPARK_GPU_SUCCESS; }\n"
            f"{qm.group(0)}\n"
            "#define QwenHybridGatherParts SparkStageGatherParts\n"
            f"{dm.group(0)}\n"
            "int main(void) {\n"
            "    float tbl[64];\n"
            "    assert(QwenHybridGatherParts(1u, 0u, 0u) == 1u);\n"
            "    assert(QwenHybridGatherParts(2u, 0u, 128u) == 1u);\n"
            "    assert(QwenHybridGatherParts(2u, 128u, 0u) == 1u);\n"
            "    uint32_t gp = QwenHybridGatherParts(2u, 0xFFFFFF80u, 0x100u);\n"
            "    assert(gp >= 0x1000000u && (0xFFFFFF80u % gp) == 0u);\n"
            "    assert(QwenHybridGatherParts(2u, 5120u, 2048u) == 4u);\n"
            "    assert(D41Powf(0.0f, 0.0f) == 1.0f && D41Powf(-3.0f, 0.0f) == 1.0f && D41Powf(0.0f, 2.0f) == 0.0f);\n"
            "    assert(isnan(D41Powf(-2.0f, 0.5f)) && isinf(D41Powf(2.0f, 1000.0f)) && D41Powf(2.0f, -1000.0f) == 0.0f);\n"
            "    assert(D41LaunchFrequencies(tbl, 10000.0, 1.0, 4.0, 4096.0, 32.0, 1.0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(D41LaunchFrequencies(tbl, 0.0, 10000.0, 4.0, 4096.0, 32.0, 1.0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(D41LaunchFrequencies(tbl, 10000.0, 10000.0, 0.0, 4096.0, 32.0, 1.0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(D41LaunchFrequencies(tbl, 10000.0, 10000.0, 4.0, 4096.0, 32.0, 1.0) == SPARK_GPU_SUCCESS);\n"
            "    assert(tbl[0] == 1.0f && isfinite(tbl[63]));\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", str(ub_c), "-lm", "-o", str(ub_b)], check=True)
        subprocess.run([str(ub_b)], check=True)

    py_check = subprocess.run(
        [
            "python3", "-c",
            "import http.client, importlib.util, io, json, pathlib, socket, tempfile, threading, urllib.request\n"
            f"root = pathlib.Path({str(ROOT)!r})\n"
            "mcp_txt = (root / 'tools/agy-plugin-sparkpipe/bin/sparkpipe_mcp.py').read_text()\n"
            "assert 'resp.fp.readline()' not in mcp_txt and 'resp.readline()' in mcp_txt\n"
            "ev = json.dumps({'choices': [{'delta': {'content': 'CRITICAL_TOKEN_PAYLOAD'}}]})\n"
            "sse = f'data: {ev}\\n\\n'.encode()\n"
            "p1, p2, done = sse[:18], sse[18:], b'data: [DONE]\\n\\n'\n"
            "raw = (b'HTTP/1.1 200 OK\\r\\nContent-Type: text/event-stream\\r\\nTransfer-Encoding: chunked\\r\\n\\r\\n'\n"
            "       + f'{len(p1):x}\\r\\n'.encode() + p1 + b'\\r\\n' + f'{len(p2):x}\\r\\n'.encode() + p2 + b'\\r\\n'\n"
            "       + f'{len(done):x}\\r\\n'.encode() + done + b'\\r\\n0\\r\\n\\r\\n')\n"
            "class S:\n"
            "    def __init__(self, b): self.f = io.BufferedReader(io.BytesIO(b))\n"
            "    def makefile(self, m): return self.f\n"
            "resp = http.client.HTTPResponse(S(raw))\n"
            "resp.begin()\n"
            "got = []\n"
            "while True:\n"
            "    rl = resp.readline()\n"
            "    if not rl: break\n"
            "    ln = rl.decode().rstrip('\\r\\n')\n"
            "    if ln.startswith('data:') and ln[5:].strip() != '[DONE]':\n"
            "        got.append(json.loads(ln[5:].strip())['choices'][0]['delta']['content'])\n"
            "assert got == ['CRITICAL_TOKEN_PAYLOAD'], got\n"
            "spec = importlib.util.spec_from_file_location('pfr', root / 'tools/serving/pinned_fleet_router.py')\n"
            "pfr = importlib.util.module_from_spec(spec); spec.loader.exec_module(pfr)\n"
            "s_dead = socket.socket(); s_dead.bind(('127.0.0.1', 0)); s_dead.listen(4); p_dead = s_dead.getsockname()[1]\n"
            "s_ok = socket.socket(); s_ok.bind(('127.0.0.1', 0)); s_ok.listen(4); p_ok = s_ok.getsockname()[1]\n"
            "def read_http_req(c):\n"
            "    buf = b''\n"
            "    while b'\\r\\n\\r\\n' not in buf:\n"
            "        ch = c.recv(4096)\n"
            "        if not ch: break\n"
            "        buf += ch\n"
            "    hdr, _, rest = buf.partition(b'\\r\\n\\r\\n')\n"
            "    cl = next((int(l.split(b':', 1)[1]) for l in hdr.split(b'\\r\\n')[1:] if l.lower().startswith(b'content-length:')), 0)\n"
            "    while len(rest) < cl:\n"
            "        ch = c.recv(4096)\n"
            "        if not ch: break\n"
            "        rest += ch\n"
            "    return hdr.decode('utf-8', 'replace')\n"
            "def dead_srv():\n"
            "    c, _ = s_dead.accept(); read_http_req(c); c.close(); s_dead.close()\n"
            "seen_conn_hdr = []\n"
            "def ok_srv():\n"
            "    c, _ = s_ok.accept(); seen_conn_hdr.append(read_http_req(c))\n"
            "    body = b'{\"id\":\"ok1\",\"choices\":[{\"message\":{\"content\":\"hi\"}}]}'\n"
            "    c.sendall(b'HTTP/1.1 200 OK\\r\\nContent-Type: application/json\\r\\n\\r\\n' + body); c.shutdown(socket.SHUT_WR); c.close(); s_ok.close()\n"
            "threading.Thread(target=dead_srv, daemon=True).start()\n"
            "threading.Thread(target=ok_srv, daemon=True).start()\n"
            "u_dead, u_ok = f'http://127.0.0.1:{p_dead}', f'http://127.0.0.1:{p_ok}'\n"
            "cfg_p = pathlib.Path(tempfile.mkdtemp()) / 'pool.json'\n"
            "cfg_p.write_text(json.dumps({'fleet': 'F2', 'default_model': 'm1', 'models': [{'id': 'm1', 'upstream_model': 'm1', 'upstreams': [u_dead, u_ok]}]}))\n"
            "pool = pfr.PoolState(cfg_p, health_interval=9999.0)\n"
            "pool.health[u_dead] = (True, 1); pool.health[u_ok] = (True, 1)\n"
            "srv = pfr.ThreadedHTTPServer(('127.0.0.1', 0), pfr.make_handler(pool))\n"
            "threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
            "r_port = srv.server_address[1]\n"
            "req = urllib.request.Request(f'http://127.0.0.1:{r_port}/v1/chat/completions', data=b'{\"model\":\"m1\",\"stream\":false}', headers={'Content-Type': 'application/json'})\n"
            "with urllib.request.urlopen(req, timeout=5.0) as r:\n"
            "    out = json.loads(r.read().decode())\n"
            "srv.shutdown(); srv.server_close()\n"
            "assert out['id'] == 'ok1' and pool.health[u_dead] == (False, 0) and 'connection: close' in seen_conn_hdr[0].lower()\n",
        ],
        capture_output=True, text=True, check=False,
    )
    assert py_check.returncode == 0, f"Wave 3 MCP/router regression failed:\n{py_check.stderr}\n{py_check.stdout}"


def test_wave4_sass_peepholes_and_issue_regressions():
    # 1. sklc_codegen.c SASS peepholes: dead prologue LDCU elimination, ATOMG.CAS.64 disp fold,
    #    disjoint (x << 1) | 1 -> IADD3 fusion, and shared MOV R_one, 1 across constant ptr_add ops.
    sec_smem, _ = compile_src(
        "kernel[64, 32] pure_smem_no_gmem(u32 scale) {\n"
        "    shared u32 sm0[64];\n"
        "    shared u32 sm1[64];\n"
        "    reg u32 tid = tid_x();\n"
        "    sts32(sm0, tid, (tid << 1) | 1);\n"
        "    barrier();\n"
        "    reg u32 v = lds32(sm0, tid ^ 1) * scale;\n"
        "    sts32(sm1, tid, v);\n"
        "}\n"
    )
    smem_ins = sec_smem[0][1]
    assert not any((lo & 0xFFF) == 0x7AC and ((lo >> 16) & 0xFF) == 4 for lo, _ in smem_ins), "dead LDCU UR4 should be eliminated in pure-SMEM kernel"
    assert any((lo & 0xFFF) == 0x810 and ((lo >> 32) & 0xFFFFFFFF) == 1 for lo, _ in smem_ins), "expected (tid << 1) | 1 -> IADD3 tid, 1, tid"

    sec_cas, _ = compile_src(
        "kernel[32, 32] cas64_fold_disp(global u64* buf, u64 cmp_v, u64 swp_v, global u64* out_p) {\n"
        "    if (tid_x() == 0) {\n"
        "        reg u64 p = ptr_add(buf, 5, 8);\n"
        "        reg u64 old = atomg_cas_u64(p, cmp_v, swp_v);\n"
        "        stg64(out_p, pack_u32x2(u64_lo(old), u64_hi(old)));\n"
        "    }\n"
        "}\n"
    )
    cas_ins = sec_cas[0][1]
    cas_ops = [(lo, hi) for lo, hi in cas_ins if (lo & 0xFFF) == 0x3A9]
    assert len(cas_ops) == 1 and ((cas_ops[0][0] >> 40) & 0xFFFF) == 40, f"expected +40 folded into ATOMG.CAS.64 disp: {cas_ops}"
    assert all((lo & 0xFFF) != 0x825 for lo, _ in cas_ins), "IMAD.WIDE should be completely folded away for ATOMG.CAS.64 +40"

    sec_ptr, _ = compile_src(
        "kernel[32, 48] multi_const_ptr_add(global u32* p0, global u32* p1, global u32* p2, global u32* dst) {\n"
        "    reg u32 a = atomg_add_u32(ptr_add(p0, 3, 4), 5);\n"
        "    reg u32 b = atomg_add_u32(ptr_add(p1, 7, 4), 6);\n"
        "    reg u32 c = atomg_add_u32(ptr_add(p2, 11, 4), 7);\n"
        "    stg32(dst, a + b + c);\n"
        "}\n"
    )
    ptr_ins = sec_ptr[0][1]
    mov_imms = [((lo >> 32) & 0xFFFFFFFF) for lo, _ in ptr_ins if (lo & 0xFFF) == 0x802]
    assert mov_imms.count(1) == 1 and 12 not in mov_imms and 28 not in mov_imms and 44 not in mov_imms, f"expected single shared MOV R_one, 1: {mov_imms}"

    # 2. C11 + ASan/UBSan harness for #2673, #2686, and #2704.
    attn_txt = (ROOT / "inference" / "kernels" / "attn.h").read_text(encoding="utf-8")
    proj_txt = (ROOT / "inference" / "kernels" / "project.h").read_text(encoding="utf-8")
    lin_txt = (ROOT / "inference" / "kernels" / "linear_attn.h").read_text(encoding="utf-8")
    dsp_txt = (ROOT / "inference" / "kernels" / "dspark_draft_stage_common.h").read_text(encoding="utf-8")
    glm_txt = (ROOT / "model-families" / "glm52" / "source" / "glm52_row_shard.h").read_text(encoding="utf-8")
    gc4m_txt = (ROOT / "modules" / "gigachat4_mtp_draft_stage" / "source" / "spark_gigachat4_mtp_module.c").read_text(encoding="utf-8")
    nem_txt = (ROOT / "model-families" / "nemotron_h" / "source" / "nemotron_h_stage.h").read_text(encoding="utf-8")
    nsig_txt = (ROOT / "modules" / "nemotron_sigma_draft_stage" / "source" / "spark_nemotron_sigma_module.c").read_text(encoding="utf-8")

    m_rope_e = re.search(r"typedef enum LmRopePairing.*?\n\} LmRopeRounding;", attn_txt, re.S)
    m_rope = re.search(r"typedef struct LmRopeLaunchReq\b.*?#define LmRopeLaunchC\(.*?\(sm\)\)", attn_txt, re.S)
    m_proj = re.search(r"#define LM_RHD_P\b.*?#define LmExtractRopePerHeadLaunchC lm_extract_rope_head", proj_txt, re.S)
    m_lin = re.search(r"#define LM_DCD_P\b.*?#define LmDeltaRuleLaunchC lm_delta_run", lin_txt, re.S)
    m_yarn = re.search(r"static inline uint32_t dspark_pos_double\(.*?\nstatic inline SparkStatus DsparkUploadYarnTable\(.*?\n\}", dsp_txt, re.S)
    m_split = re.search(r"#define DSPARK_SPLIT_CALC_PARAMS.*?\nstatic inline void DsparkPagedComputeSplits\(.*?\n\}", dsp_txt, re.S)
    m_glm = re.search(r"typedef struct GlmRowShare.*?\nstatic inline GlmRowShare GlmRowShareOf\(.*?\n\}", glm_txt, re.S)
    m_gc4_cp = re.search(r"static SparkStatus Gc4mCopySlots\(.*?\n\}", gc4m_txt, re.S)
    assert m_rope_e and m_rope and m_proj and m_lin and m_yarn and m_split and m_glm and m_gc4_cp
    assert "st->hidden == 0u || (st->hidden & 7u) != 0u || st->heads == 0u || st->dense_inter == 0u || (st->dense_inter & 7u) != 0u" in gc4m_txt
    assert "st->host_tokens[0] = tok; st->host_positions[0] = pos;" in gc4m_txt
    assert "seq->positions[(req->position + k) % GC4M_WINDOW] = -1;" in gc4m_txt
    assert "if ( count == 0u ) return SPARK_STATUS_OK;" in nem_txt and "&s->h_mtp_seq" in nem_txt and "&s->h_mtp_tok" in nem_txt
    assert "next_ar_valid" not in nsig_txt and "count > st->seq_cap || seq->context_len > st->seq_cap - count" in nsig_txt
    assert "st->block_size > st->seq_cap || prompt_len > st->seq_cap - st->block_size" in nsig_txt

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        cc = os.environ.get("CC", "cc")
        c_src = td / "wave4_probe.c"
        c_bin = td / "wave4_probe"
        c_src.write_text(
            "#include <assert.h>\n"
            "#include <math.h>\n"
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            '#include "runtime/device/nvrm/nvrm_occupancy.c"\n'
            '#include "model-families/common/include/sparkpipe/spark_rope_plan.h"\n'
            "#define LM_WARP_LANES 32u\n"
            "#define LM_DELTA_CHUNK 16u\n"
            "#define DSPARK_PI 3.14159265358979323846\n"
            "#define SPARK_GPU_SUCCESS 0\n"
            "#define SPARK_GPU_ERROR_INVALID_VALUE 1\n"
            "#define SPARK_GPU_COPY_HOST_TO_DEVICE 1\n"
            "#define SPARK_GPU_COPY_DEVICE_TO_DEVICE 3\n"
            "#define SPARK_STATUS_OK 0\n"
            "#define SPARK_STATUS_INVALID_ARGUMENT 2\n"
            "#define SPARK_STATUS_IO_ERROR 5\n"
            "#define SPARK_FAIL(code) return (code)\n"
            "#define GC4M_SLOT 8u\n"
            "#define GC4M_WINDOW 8u\n"
            "#define GC4M_SEQ_MAX 4u\n"
            "typedef int SparkGpuError;\n"
            "typedef int SparkStatus;\n"
            "typedef void *SparkGpuStream;\n"
            "static uint32_t last_gx, last_gy, last_gz, last_cs;\n"
            "static float last_l2t, last_inv;\n"
            "static SparkGpuError SparkGpuMemcpyAsync(void *d, const void *s, size_t n, int k, SparkGpuStream sm) { (void)k; (void)sm; memcpy(d, s, n); return SPARK_GPU_SUCCESS; }\n"
            "static SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream sm) { (void)sm; return SPARK_GPU_SUCCESS; }\n"
            "static SparkGpuError AttnSharedSkl2_sh_attn_rope_row_256(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sh, uint32_t dep, SparkGpuStream sm, uint16_t *r, const uint32_t *p, uint32_t rs, uint32_t ro, uint32_t rd, float l2t, float n2d, const float *t, uint32_t fl) {\n"
            "    (void)sh; (void)dep; (void)sm; (void)r; (void)p; (void)rs; (void)ro; (void)rd; (void)t; (void)fl;\n"
            "    last_gx = gx; last_gy = gy; last_gz = gz; last_l2t = l2t; last_inv = n2d; return SPARK_GPU_SUCCESS;\n"
            "}\n"
            "#define STUB_PROJ_ROPE(name) static SparkGpuError name(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sh, uint32_t dep, SparkGpuStream sm, const uint16_t *in, uint16_t *out, const uint32_t *p, const float *t, uint32_t h, uint32_t ih, uint32_t io, uint32_t oh, uint32_t oo, uint32_t rd, float l2t, float inv, float sc) { \\\n"
            "    (void)sh;(void)dep;(void)sm;(void)in;(void)out;(void)p;(void)t;(void)h;(void)ih;(void)io;(void)oh;(void)oo;(void)rd;(void)sc; last_gx=gx; last_gy=gy; last_gz=gz; last_l2t=l2t; last_inv=inv; return SPARK_GPU_SUCCESS; }\n"
            "STUB_PROJ_ROPE(LinearSkl2_std_proj_rope_inter_rt_256)\n"
            "STUB_PROJ_ROPE(LinearSkl2_std_proj_rope_inter_fp32_256)\n"
            "STUB_PROJ_ROPE(LinearSkl2_std_proj_rope_half_rt_256)\n"
            "STUB_PROJ_ROPE(LinearSkl2_std_proj_rope_half_fp32_256)\n"
            "#define STUB_CHUNK(name, tag) static SparkGpuError name(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sh, uint32_t dep, SparkGpuStream sm, uint8_t *sp, uint32_t sb, const uint32_t *si, const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt, const uint32_t *sri) { \\\n"
            "    (void)sh;(void)dep;(void)sm;(void)sp;(void)sb;(void)si;(void)srb;(void)src;(void)q;(void)k;(void)v;(void)fg;(void)wg;(void)o;(void)kh;(void)vhk;(void)seq;(void)cmt;(void)sri; last_gx=gx; last_gy=gy; last_gz=gz; last_cs=(tag); return SPARK_GPU_SUCCESS; }\n"
            "STUB_CHUNK(AttnSharedSkl2_sh_delta_rule_chunk_16, 16u)\n"
            "STUB_CHUNK(AttnSharedSkl2_sh_delta_rule_chunk_32, 32u)\n"
            "STUB_CHUNK(AttnSharedSkl2_sh_delta_rule_chunk_64, 64u)\n"
            "STUB_CHUNK(AttnSharedSkl2_sh_delta_rule_chunk_128, 128u)\n"
            "static SparkGpuError AttnSharedSkl2_sh_delta_rule_column_128(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sh, uint32_t dep, SparkGpuStream sm, uint8_t *sp, uint32_t sb, const uint32_t *si, const uint32_t *srb, const uint32_t *src, const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *fg, const float *wg, uint16_t *o, uint32_t kh, uint32_t vhk, uint32_t seq, uint32_t cmt, const uint32_t *sri, const uint32_t *sl, const uint32_t *ss, float *sn) {\n"
            "    (void)sh;(void)dep;(void)sm;(void)sp;(void)sb;(void)si;(void)srb;(void)src;(void)q;(void)k;(void)v;(void)fg;(void)wg;(void)o;(void)kh;(void)vhk;(void)seq;(void)cmt;(void)sri;(void)sl;(void)ss;(void)sn;\n"
            "    last_gx = gx; last_gy = gy; last_gz = gz; last_cs = 1u; return SPARK_GPU_SUCCESS;\n"
            "}\n"
            "typedef struct SparkGpuArg { const void *ptr; uint32_t size, align; } SparkGpuArg;\n"
            "static inline SparkGpuArg SparkGpuArgBuf(const void *p, uint32_t s, uint32_t a) { SparkGpuArg r = {p, s, a}; return r; }\n"
            "#define ATTNSHAREDSKL2_sh_delta_reg_128 1u\n"
            "static SparkGpuError AttnSharedSkl2LaunchArgs(uint32_t kid, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t dep, uint32_t sh, SparkGpuStream sm, const SparkGpuArg *ga, uint32_t n) {\n"
            "    (void)kid;(void)bx;(void)dep;(void)sh;(void)sm;(void)ga;(void)n;\n"
            "    last_gx = gx; last_gy = gy; last_gz = gz; last_cs = 256u; return SPARK_GPU_SUCCESS;\n"
            "}\n"
            f"{m_rope_e.group(0)}\n"
            f"{m_rope.group(0)}\n"
            f"{m_proj.group(0)}\n"
            f"{m_lin.group(0)}\n"
            f"{m_yarn.group(0)}\n"
            f"{m_split.group(0)}\n"
            f"{m_glm.group(0)}\n"
            "typedef struct DsparkRingSequence { int64_t positions[GC4M_WINDOW]; uint16_t cache[GC4M_WINDOW * GC4M_SLOT]; } DsparkRingSequence;\n"
            "typedef struct DsparkRingPool { DsparkRingSequence sequences[GC4M_SEQ_MAX]; } DsparkRingPool;\n"
            "typedef struct Gc4mState { SparkGpuStream stream; uint32_t hidden; uint16_t seq_last_h[GC4M_SEQ_MAX * 4u]; DsparkRingPool ring; int64_t seq_last_pos[GC4M_SEQ_MAX]; } Gc4mState;\n"
            f"{m_gc4_cp.group(0)}\n"
            "int main(void) {\n"
            "    uint16_t rb[128] = {0};\n"
            "    uint32_t pos[4] = {0};\n"
            "    float tbl[64] = {1.0f};\n"
            "    assert(LmRopeLaunchC(LM_ROPE_HALF_SPLIT, 0u, LM_ROPE_FP32, rb, pos, 1u, 64u, 0u, 64u, 0.0f, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmRopeLaunchC(LM_ROPE_HALF_SPLIT, 0u, LM_ROPE_FP32, rb, pos, 1u, 64u, 0u, 0u, 10000.0f, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmRopeLaunchC(LM_ROPE_HALF_SPLIT, 1u, LM_ROPE_FP32, rb, pos, 1u, 64u, 0u, 64u, 0.0f, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmRopeLaunchC(LM_ROPE_HALF_SPLIT, 1u, LM_ROPE_FP32, rb, pos, 1u, 64u, 0u, 64u, 0.0f, tbl, 0) == SPARK_GPU_SUCCESS && last_l2t == 0.0f);\n"
            "    assert(LmRopePerHeadDispatchC(LM_ROPE_HALF_SPLIT, LM_ROPE_FP32, rb, rb, pos, 0, 2u, 64u, 0u, 64u, 0u, 0u, -1.0f, 1.0f, 1u, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmRopePerHeadLaunchC(LM_ROPE_HALF_SPLIT, LM_ROPE_FP32, rb, pos, 2u, 32u, 64u, 10000.0f, 0, 1.0f, 0xffffffffu, 1u, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmExtractRopePerHeadLaunchC(LM_ROPE_HALF_SPLIT, 1u, LM_ROPE_FP32, rb, rb, pos, 2u, 64u, 0u, 64u, 0.0f, tbl, 64u, 0u, 1u, 0) == SPARK_GPU_SUCCESS && last_l2t == 0.0f);\n"
            "    DsparkFillYarnHost(tbl, 32u, 64u, 1.0, 4.0, 4096.0, 32.0, 1.0);\n"
            "    assert(tbl[0] == 0.0f && tbl[31] == 0.0f);\n"
            "    assert(DsparkUploadRopeTable(tbl, 32u, 64u, 0.0f, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(DsparkUploadYarnTable(tbl, 32u, 64u, 1.0, 4.0, 4096.0, 32.0, 1.0, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(LmDeltaRuleChunkLaunchC(64u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32u, 1u, 4u, 1u, 0, 0) == SPARK_GPU_SUCCESS && last_cs == 64u && last_gz == 1u);\n"
            "    assert(LmDeltaRuleChunkLaunchC(96u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32u, 1u, 4u, 1u, 0, 0) == SPARK_GPU_SUCCESS && last_cs == 32u && last_gz == 3u);\n"
            "    assert(LmDeltaRuleChunkLaunchC(100u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32u, 1u, 4u, 1u, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmDeltaRuleColumnLaunchC(128u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0u, 1u, 1u, 1u, 0, 0, 0, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmDeltaRuleColumnLaunchC(48u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4u, 1u, 1u, 1u, 0, 0, 0, 0, 0) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    assert(LmDeltaRuleLaunchC(64u, 1u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 48u, 1u, 1u, 1u, 0, 0, 0, 0, 0) == SPARK_GPU_SUCCESS && last_cs == 1u && last_gz == 2u);\n"
            "    assert(LmDeltaRuleLaunchC(128u, 1u, 0, 0u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 48u, 1u, 1u, 1u, 0, 0, 0, 0, 0) == SPARK_GPU_SUCCESS && last_cs == 256u && last_gz == 8u);\n"
            "    uint32_t spl = 99u, sr = 99u;\n"
            "    DsparkPagedComputeSplits(128u, 64u, 0u, 16u, &spl, &sr); assert(spl == 0u && sr == 0u);\n"
            "    DsparkPagedComputeSplits(128u, 0u, 8u, 16u, &spl, &sr); assert(spl == 0u && sr == 0u);\n"
            "    DsparkPagedComputeSplits(0xFFFFFFFEu, 64u, 8u, 64u, &spl, &sr); assert(spl >= 1u && sr >= 0x20000000u);\n"
            "    GlmRowShare zdeg = GlmRowShareOf(100u, 0u, 0u); assert(zdeg.share == 0u && zdeg.first == 100u && zdeg.count == 0u);\n"
            "    GlmRowShare big0 = GlmRowShareOf(0xFFFFFFFFu, 2u, 0u), big1 = GlmRowShareOf(0xFFFFFFFFu, 2u, 1u);\n"
            "    assert(big0.share == 0x80000000u && big0.count == 0x80000000u && big1.first == 0x80000000u && big1.count == 0x7FFFFFFFu);\n"
            "    const SparkNvrmOccupancyLimits u512 = {48u, 65536u, 32u, 100u * 1024u, 256u, 512u};\n"
            "    assert(SparkNvrmOccupancy(&u512, 0xFFFFFFE1u, 16u, 0u) == 0u);\n"
            "    assert(SparkNvrmOccupancy(&u512, 128u, 0x08000000u, 0u) == 0u);\n"
            "    assert(SparkNvrmOccupancy(&u512, 128u, 16u, 0xFFFFFF01u) == 0u);\n"
            "    SparkRopePlanDomain yd = {1.0f, 2.0f, 4.0f, 32.0f, 1.0f, 1.0f, 64u};\n"
            "    tbl[0] = -9.0f; SparkRopePlanBuildYarnInvFrequency(&yd, tbl); assert(tbl[0] == -9.0f);\n"
            "    tbl[0] = 1.0f; for (uint32_t i = 1u; i < 32u; ++i) tbl[i] = 0.5f;\n"
            "    assert(SparkRopePlanYarnTableIsValid(&yd, tbl) == 0u);\n"
            "    yd.theta = 10000.0f; assert(SparkRopePlanYarnTableIsValid(&yd, tbl) == 0u);\n"
            "    Gc4mState gst; memset(&gst, 0, sizeof(gst)); gst.hidden = 4u;\n"
            "    for (uint32_t i = 0u; i < GC4M_SEQ_MAX; ++i) gst.seq_last_pos[i] = -1;\n"
            "    gst.ring.sequences[0].positions[3] = 3; gst.seq_last_pos[0] = 3;\n"
            "    for (uint32_t i = 0u; i < 4u; ++i) { gst.seq_last_h[i] = (uint16_t)(0x4200u + i); gst.seq_last_h[4u + i] = 0xDEADu; }\n"
            "    assert(Gc4mCopySlots(&gst.ring.sequences[1], &gst.ring.sequences[0], 0u, 4u, &gst) == SPARK_STATUS_OK);\n"
            "    assert(gst.seq_last_pos[1] == 3 && gst.seq_last_h[4] == 0x4200u && gst.seq_last_h[7] == 0x4203u);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{ROOT}", f"-I{ROOT}/runtime/include", f"-I{ROOT}/model-families/common/include", str(c_src), "-lm", "-o", str(c_bin)],
            check=True,
        )
        subprocess.run([str(c_bin)], check=True)


def test_wave5_wide_sass_and_issue_regressions():
    # 1. sklc_codegen.c wide-pointer SASS optimizations:
    #    - ptr_add(base, mul_wide_u32(row, hidden), 2) -> 2x IMAD.WIDE.R (0x7225), 0x IADD64 (0x7235), 0x SHF (0x819)
    #    - mul_wide_u32(128, row) + u32_to_u64(tid_x()) -> commuted 1x IMAD.WIDE.I (0x7825), 0x IADD64 (0x7235)
    #    - ptr_add(base, (u32_to_u64(row) * stride + u32_to_u64(col)) << 1, 1) -> pure IMAD.WIDE, 0x IADD64/SHF
    sec_bf16, _ = compile_src(
        "kernel[32, 32] wide_bf16_row(global u16* base, global u32* dst, u32 row, u32 hidden) {\n"
        "    reg u64 p = ptr_add(base, mul_wide_u32(row, hidden), 2);\n"
        "    stg32(dst, ldg16_stream(p));\n"
        "}\n"
    )
    bf16_ins = sec_bf16[0][1]
    assert sum(1 for lo, _ in bf16_ins if (lo & 0xFFFF) == 0x7225) == 2, bf16_ins
    assert all((lo & 0xFFFF) != 0x7235 and (lo & 0xFFF) != 0x819 for lo, _ in bf16_ins), bf16_ins

    sec_comm, _ = compile_src(
        "kernel[64, 32] wide_comm_add(global u64* out64, global u32* base, u32 row) {\n"
        "    reg u64 idx = mul_wide_u32(128, row) + u32_to_u64(tid_x());\n"
        "    stg64(out64, idx);\n"
        "    stg32(ptr_add(base, mul_wide_u32(128, row) + u32_to_u64(tid_x()), 4), row);\n"
        "}\n"
    )
    comm_ins = sec_comm[0][1]
    assert all((lo & 0xFFFF) != 0x7235 and (lo & 0xFFFF) != 0x7225 and (lo & 0xFFF) != 0x819 for lo, _ in comm_ins), comm_ins
    comm_imms = {((lo >> 32) & 0xFFFFFFFF) for lo, _ in comm_ins if (lo & 0xFFFF) == 0x7825}
    assert {4, 128, 512}.issubset(comm_imms), comm_imms

    sec_u2w, _ = compile_src(
        "kernel[32, 32] wide_u32_mul_shl(global u16* base, global u32* dst, u32 row, u32 stride, u32 col) {\n"
        "    reg u64 p = ptr_add(base, (u32_to_u64(row) * stride + u32_to_u64(col)) << 1, 1);\n"
        "    stg32(dst, ldg16_stream(p));\n"
        "}\n"
    )
    u2w_ins = sec_u2w[0][1]
    assert all((lo & 0xFFFF) not in (0x7235, 0x7224) and (lo & 0xFFF) != 0x819 for lo, _ in u2w_ins), u2w_ins

    # 2. Source & C11 ASan/UBSan verification for #2716, #2714, and #2685.
    glm52_txt = (ROOT / "model-families" / "glm52" / "source" / "glm52_stage.h").read_text(encoding="utf-8")
    g5n_txt = (ROOT / "model-families" / "glm5_next" / "source" / "glm5_next_stage.h").read_text(encoding="utf-8")
    motif_txt = (ROOT / "model-families" / "motif" / "source" / "motif_stage.h").read_text(encoding="utf-8")
    q38_txt = (ROOT / "modules" / "qwen38_dspine_draft_stage" / "source" / "spark_qwen38_dspine_module.c").read_text(encoding="utf-8")
    ds41_txt = (ROOT / "modules" / "dsv41_dspark_draft_stage" / "source" / "spark_dsv41_dspark_module.c").read_text(encoding="utf-8") + "\n" + (ROOT / "modules" / "dsv41_dspark_draft_stage" / "source" / "dsv41_dspark_pack.h").read_text(encoding="utf-8")
    msds_txt = (ROOT / "modules" / "muse_spark_dspark_draft_stage" / "source" / "spark_muse_spark_dspark_module.c").read_text(encoding="utf-8")
    mm3d_txt = (ROOT / "modules" / "minimax_m31_flash_dflash2_draft_stage" / "source" / "spark_minimax_m31_flash_dflash2_module.c").read_text(encoding="utf-8")
    dfl_txt = (ROOT / "inference" / "kernels" / "dflash2_stage_common.h").read_text(encoding="utf-8")
    dsp_txt = (ROOT / "inference" / "kernels" / "dspark_draft_stage_common.h").read_text(encoding="utf-8")

    assert glm52_txt.count("LmIsAligned32(") >= 5
    assert "LmIsAligned32(b->w->shared_gate_up)" in g5n_txt and "LmIsAligned32(b->normed_bf16)" in g5n_txt
    assert "LmIsAligned32(nw)" in motif_txt
    assert q38_txt.count('DsparkGetFloatReq(doc, ') == 3 and 'false)' not in q38_txt.split("Q38Weights")[0]
    assert 'DsparkGetFloatReq(doc, ckpt, flt[i].n, flt[i].v, true)' in ds41_txt
    assert "!isfinite(prf) || prf <= 0.0f || prf > 1.0f" in mm3d_txt and 'DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true)' in mm3d_txt
    assert "!isfinite(1.0f / st->softcap)" in dfl_txt and 'DsparkGetFloatReq(doc, ckpt, "rms_norm_eps", &st->epsilon, true)' in dfl_txt
    gc4p_txt = (ROOT / "tools" / "sparkpipe_pack_gigachat4.h").read_text(encoding="utf-8")
    assert "(uint64_t)c->heads * qk > UINT32_MAX" in gc4p_txt and "(uint64_t)sp->nr > UINT32_MAX / 2u" in gc4p_txt

    m_msds = re.search(r"static float MsDsBf16ToF32\(.*?\nstatic SparkStatus MsDsPrecomputeGate\(.*?\n\}", msds_txt, re.S)
    m_span = re.search(r"static inline uint32_t DsparkPagedSpanHeld\(.*?\n\}", dsp_txt, re.S)
    assert m_msds and m_span

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        cc = os.environ.get("CC", "cc")
        c_src = td / "wave5_probe.c"
        c_bin = td / "wave5_probe"
        c_src.write_text(
            "#define _DEFAULT_SOURCE\n"
            "#include <assert.h>\n"
            "#include <math.h>\n"
            "#include <pthread.h>\n"
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <unistd.h>\n"
            '#include "inference/kernels/topk_exact_plan.h"\n'
            "#define SPARK_GPU_SUCCESS 0\n"
            "#define SPARK_GPU_COPY_DEVICE_TO_HOST 2\n"
            "#define SPARK_GPU_COPY_HOST_TO_DEVICE 1\n"
            "#define SPARK_STATUS_OK 0\n"
            "#define SPARK_STATUS_INVALID_ARGUMENT 2\n"
            "#define SPARK_STATUS_NOT_FOUND 3\n"
            "#define SPARK_STATUS_IO_ERROR 5\n"
            "#define SPARK_STATUS_CAPACITY_EXCEEDED 6\n"
            "#define SPARK_STATUS_SCHEMA_ERROR 7\n"
            "#define SPARK_STATUS_TARGET_MISMATCH 8\n"
            "#define SPARK_FAIL(code) return (code)\n"
            "#define MSDS_HIDDEN 128u\n"
            "#define MSDS_RES_TEMP 1.0\n"
            "#define MSDS_RES_EPS 1e-6\n"
            "#define MM3D_HEAD_DIM 128u\n"
            "#define SP_FP8_E4M3_GROUP 128u\n"
            "#define SPARK_NAMED_PACK_MAX_NAME_BYTES 128\n"
            "#define CUDA_STAGE_MAX_TENSORS 8u\n"
            "typedef int SparkGpuError;\n"
            "typedef int SparkStatus;\n"
            "typedef void *SparkGpuStream;\n"
            "typedef struct { const void *src; void *dst; size_t n; pthread_t th; int active; } AsyncH2D;\n"
            "static AsyncH2D g_dma;\n"
            "static void *dma_worker(void *arg) { AsyncH2D *d = (AsyncH2D *)arg; usleep(15000); memcpy(d->dst, d->src, d->n); return 0; }\n"
            "static SparkGpuError SparkGpuMemcpyAsync(void *dst, const void *src, size_t n, int kind, SparkGpuStream sm) {\n"
            "    (void)sm;\n"
            "    if (kind == SPARK_GPU_COPY_DEVICE_TO_HOST) { memcpy(dst, src, n); return SPARK_GPU_SUCCESS; }\n"
            "    g_dma.src = src; g_dma.dst = dst; g_dma.n = n; g_dma.active = 1;\n"
            "    pthread_create(&g_dma.th, 0, dma_worker, &g_dma);\n"
            "    return SPARK_GPU_SUCCESS;\n"
            "}\n"
            "static SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream sm) {\n"
            "    (void)sm;\n"
            "    if (g_dma.active) { pthread_join(g_dma.th, 0); g_dma.active = 0; }\n"
            "    return SPARK_GPU_SUCCESS;\n"
            "}\n"
            f"{m_msds.group(0)}\n"
            "typedef struct { uint64_t id, control_generation, request_id, held_end, verified, last_used; uint32_t retired, page_count; uint16_t **pages; uint8_t *held; uint32_t *tokens; } DsparkPagedSequence;\n"
            "typedef struct { uint64_t context_bytes, page_bytes, pages_used, clock; uint32_t page_positions, pages_max, sequences_max, runs_max; } DsparkPagedPool;\n"
            f"{m_span.group(0)}\n"
            "typedef struct { char name[SPARK_NAMED_PACK_MAX_NAME_BYTES]; const char *kind; uint64_t bytes; const void **field; uint32_t rows; } CudaStageTensor;\n"
            "typedef struct { CudaStageTensor entries[CUDA_STAGE_MAX_TENSORS]; uint32_t count, overflow; } CudaStageTensors;\n"
            "static inline void CudaStageTensorsAdd(CudaStageTensors *t, const char *name, const char *kind, uint64_t bytes, const void **field, uint32_t rows) {\n"
            "    if (t->count == CUDA_STAGE_MAX_TENSORS) { t->overflow = 1u; return; }\n"
            "    CudaStageTensor *e = &t->entries[t->count++]; snprintf(e->name, sizeof(e->name), \"%s\", name); e->kind = kind; e->bytes = bytes; e->field = field; e->rows = rows;\n"
            "}\n"
            "static inline void CudaStageTensorsAddScaled(CudaStageTensors *t, const char *name, const char *suffix, const char *kind, uint64_t bytes, const void **field, uint32_t rows) {\n"
            "    char sc[SPARK_NAMED_PACK_MAX_NAME_BYTES]; snprintf(sc, sizeof(sc), \"%s%s\", name, suffix); CudaStageTensorsAdd(t, sc, kind, bytes, field, rows);\n"
            "}\n"
            "static inline void CudaStageTensorsAddFp8Block(CudaStageTensors *t, const char *name, uint64_t rows, uint32_t columns, uint32_t block, const void **weight, const void **scale, uint32_t check_rows) {\n"
            "    if ( block == 0u ) { t->overflow = 1u; return; }\n"
            "    CudaStageTensorsAdd(t, name, \"fp8_e4m3\", rows * columns, weight, check_rows);\n"
            "    CudaStageTensorsAddScaled(t, name, \".scale\", \"f32\", rows * (((uint64_t)columns + block - 1u) / block) * sizeof(float), scale, check_rows);\n"
            "}\n"
            "static SparkStatus CheckPrf(float prf, float theta, uint32_t *out_r) {\n"
            "    if (!isfinite(prf) || prf <= 0.0f || prf > 1.0f || !isfinite(theta) || theta <= 0.0f) return SPARK_STATUS_SCHEMA_ERROR;\n"
            "    *out_r = (uint32_t)(prf * (float)MM3D_HEAD_DIM + 0.5f);\n"
            "    return (*out_r == 0u || *out_r > MM3D_HEAD_DIM || (*out_r & 1u) != 0u) ? SPARK_STATUS_SCHEMA_ERROR : SPARK_STATUS_OK;\n"
            "}\n"
            "static SparkStatus CheckSoftcap(float mult, float cap) {\n"
            "    if (!isfinite(mult) || mult <= 0.0f || !isfinite(cap) || cap < 0.0f || (cap > 0.0f && (!isfinite(1.0f / cap) || !isfinite(mult / cap)))) return SPARK_STATUS_SCHEMA_ERROR;\n"
            "    return SPARK_STATUS_OK;\n"
            "}\n"
            "int main(void) {\n"
            "    assert(LmTopkExactGatherSelectionRows(0xFFFFFFFEu, 1048576u, 16u) == 268435456u);\n"
            "    assert(LmTopkExactCandidateEntries(0xFFFFFFFCu, 2048u, 16384u) == 536870912ull);\n"
            "    const void *w = 0, *s = 0; CudaStageTensors ts; memset(&ts, 0, sizeof(ts));\n"
            "    CudaStageTensorsAddFp8Block(&ts, \"x\", 4096ull, 0xFFFFFF81u, 128u, &w, &s, 0u);\n"
            "    assert(ts.overflow == 0u && ts.count == 2u && ts.entries[1].bytes == 549755813888ull);\n"
            "    CudaStageTensorsAddFp8Block(&ts, \"z\", 16ull, 128u, 0u, &w, &s, 0u);\n"
            "    assert(ts.overflow == 1u);\n"
            "    uint16_t raw_g[MSDS_HIDDEN]; float dev_ab[2u * MSDS_HIDDEN];\n"
            "    for (uint32_t i = 0u; i < MSDS_HIDDEN; ++i) raw_g[i] = 0x3F80u;\n"
            "    assert(MsDsPrecomputeGate(raw_g, dev_ab, 0) == SPARK_STATUS_OK);\n"
            "    assert(dev_ab[0] > 0.0f && dev_ab[MSDS_HIDDEN] > 0.5f);\n"
            "    DsparkPagedPool pool = {0}; pool.page_positions = 64u;\n"
            "    uint16_t page0[64] = {0}; uint16_t *pages[2] = { page0, 0 }; uint8_t held[128] = {0};\n"
            "    for (uint32_t i = 4u; i < 12u; ++i) held[i] = 1u;\n"
            "    DsparkPagedSequence seq = {0}; seq.held_end = 12u; seq.page_count = 2u; seq.pages = pages; seq.held = held;\n"
            "    assert(DsparkPagedSpanHeld(&pool, &seq, UINT64_MAX, 2u) == 0u);\n"
            "    assert(DsparkPagedSpanHeld(&pool, &seq, 0u, 8u) == 0u);\n"
            "    assert(DsparkPagedSpanHeld(&pool, &seq, 4u, 8u) == 1u);\n"
            "    seq.held_end = 70u; for (uint32_t i = 60u; i < 70u; ++i) held[i] = 1u;\n"
            "    assert(DsparkPagedSpanHeld(&pool, &seq, 60u, 10u) == 0u);\n"
            "    uint32_t rdim = 0u;\n"
            "    assert(CheckPrf(-0.5f, 10000.0f, &rdim) == SPARK_STATUS_SCHEMA_ERROR);\n"
            "    assert(CheckPrf(NAN, 10000.0f, &rdim) == SPARK_STATUS_SCHEMA_ERROR);\n"
            "    assert(CheckPrf(1e20f, 10000.0f, &rdim) == SPARK_STATUS_SCHEMA_ERROR);\n"
            "    assert(CheckPrf(0.5f, 10000.0f, &rdim) == SPARK_STATUS_OK && rdim == 64u);\n"
            "    assert(CheckSoftcap(1.0f, INFINITY) == SPARK_STATUS_SCHEMA_ERROR);\n"
            "    assert(CheckSoftcap(1.0f, 1e-39f) == SPARK_STATUS_SCHEMA_ERROR);\n"
            "    assert(CheckSoftcap(1.0f, 30.0f) == SPARK_STATUS_OK && CheckSoftcap(1.0f, 0.0f) == SPARK_STATUS_OK);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{ROOT}", str(c_src), "-lpthread", "-lm", "-o", str(c_bin)],
            check=True,
        )
        subprocess.run([str(c_bin)], check=True)


def test_wave6_sass_cse_nvrm_prefill_and_pack_regressions():
    # 1. Wave 6 SM121 SASS codegen optimizations:
    #    - wide displacement chaining across OP_IMAD_WIDE_R (p1 folds +16 into LDG offset, 1x IMAD.WIDE.R)
    #    - commutative integer & wide CSE (x*y+z == y*x+z, mul_wide_u32(x,y) == mul_wide_u32(y,x))
    #    - rd_sub live-after SHF_L_I -> IMAD.WIDE.I -> ISETP_I cascade (0x SHF.L emitted)
    sec_wdisp, _ = compile_src(
        "kernel[32, 32] wide_disp_imad_r(global u32* base, global u32* out0, global u32* out1, u32 row, u32 stride, u32 col) {\n"
        "    reg u64 p0 = ptr_add(base, mul_wide_u32(row, stride) + u32_to_u64(col), 4);\n"
        "    reg u64 p1 = ptr_add(base, mul_wide_u32(row, stride) + u32_to_u64(col + 4), 4);\n"
        "    stg32(out0, ldg32_stream(p0));\n"
        "    stg32(out1, ldg32_stream(p1));\n"
        "}\n"
    )
    wdisp_ins = sec_wdisp[0][1]
    assert sum(1 for lo, _ in wdisp_ins if (lo & 0xFFFF) == 0x7225) == 1, wdisp_ins

    sec_cse, _ = compile_src(
        "kernel[32, 32] comm_int_wide_cse(global u64* out64, global u32* out32, u32 x, u32 y, u32 z) {\n"
        "    reg u32 a = x * y + z;\n"
        "    reg u32 b = y * x + z;\n"
        "    reg u64 w0 = mul_wide_u32(x, y);\n"
        "    reg u64 w1 = mul_wide_u32(y, x);\n"
        "    stg32(out32, a ^ b);\n"
        "    stg64(out64, w0 + w1);\n"
        "}\n"
    )
    cse_ins = sec_cse[0][1]
    assert sum(1 for lo, _ in cse_ins if (lo & 0xFFFF) == 0x7224) <= 1, cse_ins
    assert sum(1 for lo, _ in cse_ins if (lo & 0xFFFF) == 0x7225) == 1, cse_ins

    sec_la, _ = compile_src(
        "kernel[64, 32] wide_live_after_shf(global u32* src, global u32* dst) {\n"
        "    reg u32 idx = tid_x() << 2;\n"
        "    stg32(ptr_add(dst, u32_to_u64(idx), 4), ldg32_stream(ptr_add(src, u32_to_u64(idx), 4)) + tid_x());\n"
        "}\n"
    )
    la_ins = sec_la[0][1]
    assert all((lo & 0xFFF) != 0x819 for lo, _ in la_ins), la_ins
    assert sum(1 for lo, _ in la_ins if (lo & 0xFFFF) == 0x7825 and ((lo >> 32) & 0xFFFFFFFF) == 16) == 2, la_ins

    # 2. C11 ASan/UBSan verification for #2669, #2668, and #2672.
    if not (ROOT / "build" / "skl2_allreduce_embedded.h").is_file():
        subprocess.run(["make", "-j4", "build/skl2_allreduce_embedded.h"], cwd=str(ROOT), check=True)
    nvl_txt = (ROOT / "runtime" / "device" / "nvrm" / "nvrm_launch.c").read_text(encoding="utf-8")
    nvc_txt = (ROOT / "runtime" / "device" / "nvrm" / "nvrm_channel.c").read_text(encoding="utf-8")
    assert "request->dynamic_shared_bytes > UINT32_MAX - request->kernel->shared_bytes" in nvl_txt
    assert "stack > UINT32_MAX - SPARK_NVRM_LOCAL_EXTRA_BYTES" in nvl_txt
    assert "if ( per_thread > UINT32_MAX )" in nvc_txt

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        cc = os.environ.get("CC", "cc")
        # Probe A: pass_prefill.h (#2668) + NVRM LaunchDescribe (#2669)
        pref_src = td / "wave6_prefill_nvrm.c"
        pref_bin = td / "wave6_prefill_nvrm"
        pref_src.write_text(
            "#include <fcntl.h>\n"
            "#include <sys/mman.h>\n"
            "#include <unistd.h>\n"
            "#ifndef O_DIRECT\n"
            "#define O_DIRECT 0\n"
            "#endif\n"
            "#ifndef MADV_HUGEPAGE\n"
            "#define MADV_HUGEPAGE 0\n"
            "#endif\n"
            "#ifndef POSIX_FADV_DONTNEED\n"
            "#define POSIX_FADV_DONTNEED 0\n"
            "static inline int posix_fadvise(int fd, off_t o, off_t l, int a) { (void)fd; (void)o; (void)l; (void)a; return 0; }\n"
            "#endif\n"
            '#include "inference/runner/pass_prefill.h"\n'
            '#include "runtime/device/nvrm/nvrm_launch.h"\n'
            '#include "runtime/device/device_backend.h"\n'
            "SparkStatus SparkDeviceRecordError(SparkStatus s, const char *op, const char *own, int32_t d, const char *t) {\n"
            "    (void)op; (void)own; (void)d; (void)t; return s;\n"
            "}\n"
            "SparkStatus SparkNvrmMemoryAllocate(SparkNvrmGpu *g, uint64_t b, SparkNvrmMemoryKind k, SparkNvrmMemory *m, const char *o) {\n"
            "    (void)g; (void)b; (void)k; (void)m; (void)o; return SPARK_STATUS_OK;\n"
            "}\n"
            "void SparkNvrmMemoryRelease(SparkNvrmGpu *g, SparkNvrmMemory *m) { (void)g; (void)m; }\n"
            "SparkStatus SparkNvrmEnsureLocalMemory(SparkNvrmGpu *g, uint32_t b, const char *o) { (void)g; (void)b; (void)o; return SPARK_STATUS_OK; }\n"
            "SparkStatus SparkNvrmBindLocalMemory(SparkNvrmGpu *g, SparkNvrmChannel *c, const char *o) { (void)g; (void)c; (void)o; return SPARK_STATUS_OK; }\n"
            "uint32_t SparkNvrmMethodHeader(uint32_t s, uint32_t m, uint32_t c) { return (s << 13) | (c << 16) | (m >> 2); }\n"
            "void SparkNvrmWaitIdleWords(uint32_t *w) { w[0] = 0; w[1] = 0; }\n"
            "SparkStatus SparkNvrmPushWords(SparkNvrmChannel *c, const uint32_t *w, uint32_t n, const char *o) { (void)c; (void)w; (void)n; (void)o; return SPARK_STATUS_OK; }\n"
            "SparkStatus SparkNvrmOpBegin(SparkNvrmChannel *c, SparkNvrmEngine e, const char *o) { (void)c; (void)e; (void)o; return SPARK_STATUS_OK; }\n"
            "SparkStatus SparkNvrmOpBeginLatched(SparkNvrmChannel *c, const char *o) { (void)c; (void)o; return SPARK_STATUS_OK; }\n"
            "SparkStatus SparkNvrmOpEnd(SparkNvrmGpu *g, SparkNvrmChannel *c, SparkNvrmEngine e, uint64_t *v, const char *o) { (void)g; (void)c; (void)e; (void)v; (void)o; return SPARK_STATUS_OK; }\n"
            "void SparkNvrmOpAbandon(SparkNvrmChannel *c) { (void)c; }\n"
            "SparkStatus SparkWeightdLazyPackSlice(const SparkWeightdLazyPack *lp, uint64_t s, uint64_t b, const void **o) {\n"
            "    (void)lp; (void)s; (void)b; *o = 0; return SPARK_STATUS_IO_ERROR;\n"
            "}\n"
            "SparkGpuError SparkGpuLaunchArgs(const void *bk, const uint8_t *cb, uint64_t cbb, const char *mf, uint64_t mfb, const char *const *nm, uint32_t kc,\n"
            "    uint32_t ki, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t dep, size_t sh, SparkGpuStream sm, const SparkGpuArg *a, uint32_t ac) {\n"
            "    (void)bk; (void)cb; (void)cbb; (void)mf; (void)mfb; (void)nm; (void)kc; (void)ki; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)dep; (void)sh; (void)sm; (void)a; (void)ac;\n"
            "    return SPARK_GPU_SUCCESS;\n"
            "}\n"
            "SparkGpuError SparkGpuMalloc(void **p, size_t b) { *p = calloc(1, b ? b : 1); return *p ? SPARK_GPU_SUCCESS : SPARK_GPU_ERROR_UNKNOWN; }\n"
            "SparkGpuError SparkGpuFree(void *p) { free(p); return SPARK_GPU_SUCCESS; }\n"
            "SparkGpuError SparkGpuMemset(void *p, int v, size_t b) { memset(p, v, b); return SPARK_GPU_SUCCESS; }\n"
            "SparkGpuError SparkGpuMemcpyAsync(void *d, const void *s, size_t b, SparkGpuCopyKind k, SparkGpuStream sm) { (void)k; (void)sm; memcpy(d, s, b); return SPARK_GPU_SUCCESS; }\n"
            "SparkGpuError SparkGpuMemcpy2DAsync(void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h, SparkGpuCopyKind k, SparkGpuStream sm) { (void)d; (void)dp; (void)s; (void)sp; (void)w; (void)h; (void)k; (void)sm; return SPARK_GPU_SUCCESS; }\n"
            "SparkGpuError SparkGpuStreamSynchronize(SparkGpuStream s) { (void)s; return SPARK_GPU_SUCCESS; }\n"
            "static SparkStatus DummyRound(void *c, SparkDeviceQueue *s, uint32_t op, uint32_t who, uint32_t cnt, uint32_t re, const void *snd, void *rcv) {\n"
            "    (void)c; (void)s; (void)op; (void)who; (void)cnt; (void)re; (void)snd; (void)rcv; return SPARK_STATUS_OK;\n"
            "}\n"
            "int main(void) {\n"
            "    (void)SPARK_WEIGHTD_ATTACH_TIMEOUT_DEFAULT_NS;\n"
            "    SparkStageRunnerServices sv = {0}; sv.round = DummyRound;\n"
            "    LmPassRoundContext rd = {0}; rd.services = &sv; rd.status = SPARK_STATUS_OK; rd.row_elements = 64u; rd.max_rows = 4u;\n"
            "    LmPassRound(&rd, 0, 0u, 2u, 0u, 0, 0); assert(rd.status == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    rd.status = SPARK_STATUS_OK; rd.row_elements = 0u;\n"
            "    LmPassRound(&rd, 0, 0u, 2u, 64u, 0, 0); assert(rd.status == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    LmPass p = {0}; p.pack_file_bytes = 8192u; p.tag = \"w6\";\n"
            "    uint32_t hbuf[4] = {0}; p.health = hbuf; p.layers = 1u;\n"
            "    assert(LmPassHealth(&p, 0u) == SPARK_STATUS_OK);\n"
            "    assert(LmPassAllocBytes(&p, (UINT64_MAX / 4u) + 1u, 4u) == 0);\n"
            "    assert(LmPassReadOwn(&p, 4096u, UINT64_MAX - 2047u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(LmPassCopyTensor(&p, 4096u, UINT64_MAX - 100u, 0u, 16u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(LmPassPreadSpan(-1, UINT64_MAX - 8u, 16u, 0, 4096u) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    LmPassTensor bad_t = { 4096u, UINT64_MAX - 100u, 0u, 0u }, exp_t = { 4096u, 8192u, 1u, 0u };\n"
            "    SparkPackWindowLayer rg;\n"
            "    assert(LmPassLayerRanges(&bad_t, 1u, &rg) == -1);\n"
            "    assert(LmPassLayerRanges(&exp_t, 1u, &rg) == 0 && rg.dense_count == 0u && rg.experts.bytes == 8192u);\n"
            "    SparkNvrmGpu gpu; memset(&gpu, 0, sizeof(gpu)); gpu.warps_per_sm = 48u; gpu.sass_version = 0x121u; gpu.local_bytes_per_thread = 1024u;\n"
            "    SparkNvrmProgram prog; memset(&prog, 0, sizeof(prog)); prog.code.address = 0x100000ull;\n"
            "    SparkNvrmCubinKernel ker; memset(&ker, 0, sizeof(ker)); snprintf(ker.name, sizeof(ker.name), \"k\");\n"
            "    ker.code_bytes = 64u; ker.registers = 32u; ker.shared_bytes = 4096u;\n"
            "    alignas(256) uint8_t slot[1024]; memset(slot, 0, sizeof(slot));\n"
            "    SparkNvrmLaunchRequest req; memset(&req, 0, sizeof(req));\n"
            "    req.kernel = &ker; req.grid[0] = req.grid[1] = req.grid[2] = 1u; req.block[0] = 32u; req.block[1] = req.block[2] = 1u;\n"
            "    req.slot = slot; req.slot_address = 0x200000ull; req.slot_bytes = sizeof(slot);\n"
            "    req.dynamic_shared_bytes = 0xFFFFF800u;\n"
            "    assert(SparkNvrmLaunchDescribe(&gpu, &prog, &req, \"t\") == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    req.dynamic_shared_bytes = 0u; ker.stack_bytes = UINT32_MAX - 4u; ker.frame_bytes = ker.stack_bytes;\n"
            "    assert(SparkNvrmLaunchDescribe(&gpu, &prog, &req, \"t\") == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{ROOT}", f"-I{ROOT}/include", f"-I{ROOT}/src", f"-I{ROOT}/build",
                f"-I{ROOT}/runtime/device/nvrm/vendor/open-gpu-doc",
                f"-I{ROOT}/runtime/device/nvrm/vendor/open-gpu-kernel-modules/595.84",
                f"-I{ROOT}/runtime/device/nvrm/release",
                str(pref_src),
                str(ROOT / "runtime/device/nvrm/nvrm_launch.c"),
                str(ROOT / "runtime/device/nvrm/nvrm_qmd.c"),
                str(ROOT / "runtime/device/nvrm/nvrm_occupancy.c"),
                str(ROOT / "runtime/device/nvrm/nvrm_cubin.c"),
                str(ROOT / "runtime/device/nvrm/nvrm_manifest.c"),
                str(ROOT / "runtime/device/nvrm/nvrm_names.c"),
                str(ROOT / "runtime/json.c"),
                str(ROOT / "runtime/filesystem.c"),
                str(ROOT / "src/spark_sha256.c"),
                str(ROOT / "src/spark_status.c"),
                "-lpthread", "-lm", "-o", str(pref_bin),
            ],
            check=True,
        )
        subprocess.run([str(pref_bin)], check=True)

        # Probe B: sparkpipe_pack.c (#2672) under ASan + UBSan
        pack_src = td / "wave6_pack.c"
        pack_bin = td / "wave6_pack"
        pack_src.write_text(
            "#define main sp_pack_cli_main\n"
            '#include "tools/sparkpipe_pack.c"\n'
            "#undef main\n"
            "#include <assert.h>\n"
            "int main(int argc, char **argv) {\n"
            "    assert(argc >= 2);\n"
            "    uint8_t odd_buf[64]; memset(odd_buf, 0, sizeof(odd_buf));\n"
            "    for (size_t i = 0; i < 16; ++i) { uint16_t v = (uint16_t)(0x3F80u + i); memcpy(odd_buf + 1 + i * 2, &v, 2); }\n"
            "    SpMappedFile shd; memset(&shd, 0, sizeof(shd)); shd.base = odd_buf; shd.file_size = sizeof(odd_buf);\n"
            "    SpTensorMeta tm; memset(&tm, 0, sizeof(tm)); snprintf(tm.name, sizeof(tm.name), \"w\");\n"
            "    tm.dtype = SP_DTYPE_BF16; tm.ndim = 2u; tm.shape[0] = 4u; tm.shape[1] = 4u; tm.data_begin = 1u; tm.data_end = 33u;\n"
            "    SpCheckpoint ck; memset(&ck, 0, sizeof(ck)); ck.shards = &shd; ck.shard_count = 1u; ck.tensors = &tm; ck.tensor_count = 1u;\n"
            "    SpRankWriter rw[2]; memset(rw, 0, sizeof(rw)); rw[0].skip = true; rw[1].skip = true;\n"
            "    assert(SpNemEmitBf16Tensor(rw, 2u, &ck, &tm, \"d\", 2u, 4u, 4u, 0u));\n"
            "    assert(!SpNemEmitBf16Tensor(rw, 1u, &ck, &tm, \"d\", 1u, 2u, 8u, 0u));\n"
            "    SpTensorMeta th; memset(&th, 0, sizeof(th)); snprintf(th.name, sizeof(th.name), \"lm_head.weight\");\n"
            "    th.dtype = SP_DTYPE_F8_E4M3; th.ndim = 2u; th.shape[0] = 4u; th.shape[1] = 8u; th.data_begin = 0u; th.data_end = 32u;\n"
            "    ck.tensors = &th;\n"
            "    SpNemCfg nc; memset(&nc, 0, sizeof(nc)); nc.vocab = 8u; nc.hidden = 4u; snprintf(nc.head_base, sizeof(nc.head_base), \"lm_head\");\n"
            "    assert(!SpNemEmitHead(rw, 1u, &ck, &nc));\n"
            "    SpTensorMeta tf16 = tm; tf16.dtype = SP_DTYPE_F16; ck.tensors = &tf16;\n"
            "    assert(!SpMm3EmitRep(rw, 1u, &ck, \"w\", \"o\", \"bf16\", 4u, 4u, 2u));\n"
            "    char cfgp[1024]; snprintf(cfgp, sizeof(cfgp), \"%s/config.json\", argv[1]);\n"
            "    FILE *fp = fopen(cfgp, \"wb\"); assert(fp != 0);\n"
            "    fputs(\"{\\\"hidden_size\\\":64,\\\"num_hidden_layers\\\":2,\\\"vocab_size\\\":128,\\\"hybrid_override_pattern\\\":\\\"*E\\\",\\\"mamba_num_heads\\\":4,\\\"mamba_head_dim\\\":16,\\\"ssm_state_size\\\":16,\\\"n_groups\\\":4,\\\"conv_kernel\\\":4,\\\"num_attention_heads\\\":4,\\\"num_key_value_heads\\\":2,\\\"head_dim\\\":16,\\\"layer_norm_epsilon\\\":1e-5}\", fp);\n"
            "    fclose(fp);\n"
            "    SpNemCfg badc; assert(!SpNemLoadConfig(argv[1], &badc));\n"
            "    unlink(cfgp);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{ROOT}", f"-I{ROOT}/include", f"-I{ROOT}/src",
                f"-I{ROOT}/model-families/mistral4/include", f"-I{ROOT}/model-families/ernie55/include",
                f"-I{ROOT}/model-families/gigachat4/include", f"-I{ROOT}/model-families/beam/include", f"-I{ROOT}/model-families/keye_vl/include",
                str(pack_src),
                str(ROOT / "runtime/named_pack.c"),
                str(ROOT / "runtime/stagepack_format.c"),
                str(ROOT / "runtime/json.c"),
                str(ROOT / "runtime/filesystem.c"),
                str(ROOT / "src/spark_sha256.c"),
                str(ROOT / "src/spark_status.c"),
                str(ROOT / "src/spark_io.c"),
                "-ldl", "-lpthread", "-lm", "-o", str(pack_bin),
            ],
            check=True,
        )
        subprocess.run([str(pack_bin), str(td)], check=True)


def test_wave7_sass_fsetp_dom_lanes_weightd_and_pack_window_regressions():
    # 1. SM121 SASS codegen wins: FSETP_I folding + fneg commutation, IADD3_R b==d cancel, IMAD_I c==b, dom CSE into exit arm, post-shift wide offset.
    sec_fs, _ = compile_src(
        "kernel[64, 32] fsetp_imm_and_fneg(global u32* src, global u32* dst) {\n"
        "    reg f32 x = u32_as_f32(ldg32_stream(ptr_add(src, u32_to_u64(tid_x()), 4)));\n"
        "    reg f32 ninf = u32_as_f32(0xFF800000);\n"
        "    reg u32 a = (x == ninf) ? 1 : 0;\n"
        "    reg u32 b = ((0.0f - x) < u32_as_f32(0x40000000)) ? 2 : 0;\n"
        "    stg32(ptr_add(dst, u32_to_u64(tid_x()), 4), a | b);\n"
        "}\n"
    )
    fs_ins = sec_fs[0][1]
    assert sum(1 for lo, _ in fs_ins if (lo & 0xFFFF) == 0x720B) == 0, fs_ins
    assert sum(1 for lo, _ in fs_ins if (lo & 0xFFFF) == 0x780B) == 2, fs_ins

    sec_int, _ = compile_src(
        "kernel[64, 32] int_cancel_and_imad5(global u32* dst, u32 x, u32 y) {\n"
        "    reg u32 z = (x + y) - x;\n"
        "    reg u32 m = (x * 4) + x;\n"
        "    stg32(ptr_add(dst, u32_to_u64(tid_x()), 4), z + m);\n"
        "}\n"
    )
    int_ins = sec_int[0][1]
    assert sum(1 for lo, _ in int_ins if (lo & 0xFFF) in (0x210, 0x290)) <= 1, int_ins
    assert any((lo & 0xFFFF) in (0x7824, 0x78A4) and ((lo >> 32) & 0xFFFFFFFF) == 5 for lo, _ in int_ins), int_ins

    sec_dom, _ = compile_src(
        "kernel[64, 32] dom_cse_last_use_if_arm(global u32* buf, u32 n) {\n"
        "    reg u32 col = tid_x();\n"
        "    reg u32 k = col * 7;\n"
        "    reg u32 v0 = ldg32_stream(ptr_add(buf, u32_to_u64(col << 2), 4));\n"
        "    reg u32 v4 = ldg32_stream(ptr_add(buf, u32_to_u64((col + 4) << 2), 4));\n"
        "    if (col < n) {\n"
        "        stg32(ptr_add(buf, u32_to_u64(k), 4), v0 + (col * 7));\n"
        "        stg32(ptr_add(buf, u32_to_u64(k + 1), 4), v4 + 1);\n"
        "    }\n"
        "}\n"
    )
    dom_ins = sec_dom[0][1]
    assert sum(1 for lo, _ in dom_ins if (lo & 0xFFFF) == 0x7825 and ((lo >> 32) & 0xFFFFFFFF) == 16) == 1, dom_ins
    assert sum(1 for lo, _ in dom_ins if (lo & 0xFFFF) == 0x7824 and ((lo >> 32) & 0xFFFFFFFF) == 7) == 1, dom_ins

    sec_fcse, _ = compile_src(
        "kernel[64, 32] comm_ffma_sel_cse(global u32* src, global u32* dst, f32 c, u32 n) {\n"
        "    reg f32 a = u32_as_f32(ldg32_stream(ptr_add(src, u32_to_u64(tid_x()), 4)));\n"
        "    reg f32 b = u32_as_f32(ldg32_stream(ptr_add(src, u32_to_u64(tid_x() + 32), 4)));\n"
        "    reg f32 p0 = fma(a, b, c) + (a * b);\n"
        "    reg f32 p1 = fma(b, a, c) + (b * a);\n"
        "    reg f32 s0 = (tid_x() < n) ? a : b;\n"
        "    reg f32 s1 = (tid_x() >= n) ? b : a;\n"
        "    stg32(ptr_add(dst, u32_to_u64(tid_x()), 4), f32_as_u32((p0 + p1) + (s0 + s1)));\n"
        "}\n"
    )
    fcse_ins = sec_fcse[0][1]
    assert sum(1 for lo, _ in fcse_ins if (lo & 0xFFF) == 0x223) == 1, fcse_ins
    assert sum(1 for lo, _ in fcse_ins if (lo & 0xFFF) == 0x220) == 1, fcse_ins
    assert sum(1 for lo, _ in fcse_ins if (lo & 0xFFFF) == 0x7207) == 1, fcse_ins

    # 2. C11 ASan/UBSan verification for #2718, #2670, #2675, and #2680.
    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((
        *DEFAULT_SKL2_HEADERS,
        "build/skl2_qwen38_embedded.h",
        "build/skl2_glm5next_embedded.h",
    ))
    for tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/test_weightd_fd_frames"):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)
    subprocess.run(["make", "-j4", "build/test_weightd_fd_frames"], cwd=str(ROOT), check=True)
    subprocess.run([str(ROOT / "build" / "test_weightd_fd_frames")], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-wave7-") as tmp:
        td = pathlib.Path(tmp)
        probe_c = td / "wave7_probe.c"
        probe_bin = td / "wave7_probe"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <string.h>\n"
            '#include "sparkpipe/spark_pack_window.h"\n'
            '#include "sparkpipe/spark_chat_template.h"\n'
            '#include "model-families/qwen38/source/qwen38_hybrid_stage.h"\n'
            '#include "model-families/glm5_next/source/glm5_next_stage.h"\n'
            "SparkStatus SparkWeightStreamBroadcast(SparkWeightStream *s, uint64_t so, uint64_t b, uint64_t lo, uint32_t t) {\n"
            "    (void)s; (void)so; (void)b; (void)lo; (void)t; return SPARK_STATUS_OK;\n"
            "}\n"
            "SparkStatus SparkWeightStreamRotateReq(SparkWeightStream *s, const SparkWeightStreamRot *r, SparkWeightStreamBlock *blk) {\n"
            "    (void)s; (void)r; memset(blk, 0, sizeof(*blk)); return SPARK_STATUS_OK;\n"
            "}\n"
            "int main(void) {\n"
            "    assert(SparkPackWindowRegionBytes(2u, 2u, UINT64_C(1) << 62, 0u, 0u) == UINT64_MAX);\n"
            "    assert(SparkPackWindowRegionBytes(2u, 1u, 1024u, 4u, UINT64_MAX / 4u) == UINT64_MAX);\n"
            "    SparkPackWindow pw; memset(&pw, 0, sizeof(pw));\n"
            "    SparkPackWindowLayer pl; memset(&pl, 0, sizeof(pl));\n"
            "    SparkPackWindowUseStage(0, &pl, 0u);\n"
            "    SparkPackWindowUseStage(&pw, 0, 0u);\n"
            "    SparkPackWindowUseStage(&pw, &pl, SPARK_PACK_WINDOW_STAGES);\n"
            "    assert(pw.staged == 0u);\n"
            "    pl.dense_count = 2u; pl.dense[0].bytes = UINT64_MAX - 7u; pl.dense[1].bytes = 16u;\n"
            "    assert(SparkPackWindowDenseBytes(&pl) == UINT64_MAX);\n"
            "    pw.config.dense_buffers = 1u; pw.config.dense_capacity = UINT64_MAX;\n"
            "    uint8_t *rb[2] = {0};\n"
            "    assert(SparkPackWindowDense(&pw, &pl, 0u, 0u, rb) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    pw.config.expert_slots = 2u; pw.config.expert_capacity = 4096u;\n"
            "    pl.experts.offset = UINT64_MAX - 63u; pl.experts.bytes = 128u;\n"
            "    uint32_t src = 0u; const uint8_t *blk = 0;\n"
            "    assert(SparkPackWindowExpertStep(&pw, &pl, 0u, 0u, 0u, &src, &blk) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    SparkModelResidentChatTemplate ct; memset(&ct, 0, sizeof(ct));\n"
            "    ct.declared = 1u; ct.user = \"<U>\"; ct.user_suffix = \"</U>\"; ct.generation = \"<A>\";\n"
            "    SparkJsonDocument doc = {0};\n"
            "    const char *bad_role = \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\\u0000x\\\",\\\"content\\\":\\\"hi\\\"}]}\";\n"
            "    assert(SparkJsonParseText(bad_role, strlen(bad_role), &doc) == SPARK_STATUS_OK);\n"
            "    char *rendered = 0; uint32_t rbytes = 0u, soff = 0u;\n"
            "    assert(SparkChatTemplateRenderWithSuffix(&ct, &doc, 0, false, &rendered, &rbytes, &soff) == SPARK_CHAT_TEMPLATE_ROLE_UNSUPPORTED);\n"
            "    SparkJsonDocumentDestroy(&doc);\n"
            "    const char *nul_msg = \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"AB\\\\u0000CD\\\"}]}\";\n"
            "    assert(SparkJsonParseText(nul_msg, strlen(nul_msg), &doc) == SPARK_STATUS_OK);\n"
            "    assert(SparkChatTemplateRenderWithSuffix(&ct, &doc, 0, false, &rendered, &rbytes, &soff) == SPARK_CHAT_TEMPLATE_RENDERED);\n"
            "    assert(rbytes == 15u && memcmp(rendered, \"<U>AB\\0CD</U><A>\", 15u) == 0);\n"
            "    free(rendered); SparkJsonDocumentDestroy(&doc);\n"
            "    CudaStageKvViewDesc qkv[2]; SparkGpuStageSpec qspec; QwenHybridConfig qcfg; memset(&qcfg, 0, sizeof(qcfg));\n"
            "    qcfg.layers = 2u; qcfg.period = 2u; qcfg.ple_layer = 99u; qcfg.verify_rows = 8u; qcfg.vocab = 256u;\n"
            "    QwenInitSpec(qkv, &qspec, &qcfg);\n"
            "    assert(qspec.lane_admit == 0);\n"
            "    static QwenHybridState qs, ql0, ql1; uint8_t qarena[256] = {0};\n"
            "    memset(&qs, 0, sizeof(qs)); memset(&ql0, 0, sizeof(ql0)); memset(&ql1, 0, sizeof(ql1));\n"
            "    qs.pack.base.spec = &qspec; qs.pack.base.lane_arena = qarena;\n"
            "    qs.pack.base.lane_states[0] = &ql0.pack.base; qs.pack.base.lane_states[1] = &ql1.pack.base;\n"
            "    qs.pack.base.max_rows = 16u; qs.pack.base.slots = 4u;\n"
            "    SparkStageRunnerStep vstep; memset(&vstep, 0, sizeof(vstep)); vstep.rows = 4u; vstep.sequences = 1u; vstep.commit = 0u;\n"
            "    SparkStageRunnerServices sv; memset(&sv, 0, sizeof(sv)); void *out_lane = 0;\n"
            "    assert(SparkGpuStageLane(&qs, 1u, &vstep, &sv, &out_lane) == SPARK_STATUS_UNSUPPORTED);\n"
            "    QwenHybridFrame qfwd; memset(&qfwd, 0, sizeof(qfwd));\n"
            "    assert(QwenStepBegin(&qs, &vstep, &qfwd, 0) == SPARK_STATUS_UNSUPPORTED);\n"
            "    static Glm5NextModelState gs, gl1, gscr; memset(&gs, 0, sizeof(gs)); memset(&gl1, 0, sizeof(gl1)); memset(&gscr, 0, sizeof(gscr));\n"
            "    gs.base.max_rows = 16u; gs.base.lane_states[1] = &gl1.base; gs.lane_scratch = &gscr;\n"
            "    uint16_t dummy_rep = 1u; gs.replay_inputs = &dummy_rep;\n"
            "    assert(Glm5NextLane(&gs, 1u, &vstep, &sv, &out_lane) == SPARK_STATUS_UNSUPPORTED);\n"
            "    vstep.commit = 1u;\n"
            "    assert(Glm5NextLane(&gs, 1u, &vstep, &sv, &out_lane) == SPARK_STATUS_OK);\n"
            "    assert(gl1.replay_inputs == 0 && gl1.replay_retention == 0 && gl1.replay_write_gate == 0 && gl1.kda_snapshots == 0);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
                f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                f"-I{ROOT / 'model-families' / 'qwen38' / 'include'}",
                f"-I{ROOT / 'model-families' / 'glm5_next' / 'include'}",
                f"-I{ROOT / 'modules' / 'glm53_flash_tp16_resident_decode_stage' / 'include'}",
                str(probe_c),
                str(ROOT / "ring" / "transport" / "pack_window.c"),
                str(ROOT / "runtime" / "chat_template.c"),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-lm", "-o", str(probe_bin),
            ],
            cwd=str(ROOT),
            check=True,
        )
        subprocess.run([str(probe_bin)], cwd=str(ROOT), check=True)


def test_wave8_sass_dedup_prmt_shf_and_issue_regressions():
    src = """
kernel[32, 32] k_w8_peepholes(global u32* out, u32 x, f32 fx, f32 fy, f32 fz) {
    reg u32 idp = prmt_i(x, 0u, 0x3210u);
    reg u32 shp = prmt_i(x << 8u, 0u, 0x1230u);
    reg u32 msh = ((x << 5u) & 0xFFE0u) >> 5u;
    reg u32 cst = prmt_i(0x11223344u, 0x55667788u, 0x4051u);
    reg f32 p1 = (-fx) * (-fy);
    reg f32 p2 = fma(-fx, -fy, fz);
    if (lane_id() == 0u) {
        stg32(ptr_add(out, 0, 4), idp ^ shp ^ msh ^ cst);
        stg32(ptr_add(out, 1, 4), f32_as_u32(p1 + p2));
    }
}
"""
    secs, _ = compile_src(src)
    ins = dict(secs)[".text.k_w8_peepholes"]
    prmts = [((lo >> 32) & 0xFFFF) for lo, _ in ins if (lo & 0xFFFF) == 0x7816]
    assert prmts == [0x0124], f"expected single folded PRMT_I 0x0124, got {[hex(p) for p in prmts]}"
    assert not any((lo & 0xFFFF) == 0x7819 for lo, _ in ins), "expected zero SHF_L_I / SHF_R_I after PRMT + LOP3 folds"
    assert not any((lo & 0xFFFF) == 0x7812 and ((lo >> 32) & 0xFFFFFFFF) == 0x80000000 for lo, _ in ins), (
        "(-fx)*(-fy) and fma(-fx,-fy,fz) must cancel fneg signs without LOP3_I ^0x80000000"
    )
    gw8 = bytearray(64)
    cbw8 = bytearray(0x400)
    xv = 0xA1B2C3D4
    struct.pack_into("<QIfff", cbw8, 0x380, 0, xv, 2.5, -1.5, 0.75)
    sim_sm121_lane(ins, 0, cbw8, gw8)
    b_sh = [(xv << 8) & 0xFF, ((xv << 8) >> 8) & 0xFF, ((xv << 8) >> 16) & 0xFF, ((xv << 8) >> 24) & 0xFF, 0, 0, 0, 0]
    exp_shp = b_sh[0] | (b_sh[3] << 8) | (b_sh[2] << 16) | (b_sh[1] << 24)
    exp_cst = 0x33 | (0x77 << 8) | (0x44 << 16) | (0x88 << 24)
    exp_u = xv ^ exp_shp ^ (xv & 0x7FF) ^ exp_cst
    assert struct.unpack_from("<I", gw8, 0)[0] == exp_u
    got_f = struct.unpack_from("<f", gw8, 4)[0]
    assert abs(got_f - ((2.5 * -1.5) + (2.5 * -1.5 + 0.75))) < 1e-5

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded([*DEFAULT_SKL2_HEADERS, "build/skl2_allreduce_embedded.h"])
    for tgt in (
        "build/libsparkpipe_core.a",
        "build/libsparkpipe_runtime.a",
        "build/libsparkpipe_model_common.a",
        "build/sparkpipe_telemetryd",
        "build/sparkpipe_tokenize_prompt",
    ):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-wave8-") as td:
        tdp = pathlib.Path(td).resolve()
        r_tel_ok = subprocess.run(
            [str(ROOT / "build" / "sparkpipe_telemetryd"), "--once", "--interval", "1e-320", "--duration", "1e-9999"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        assert r_tel_ok.returncode == 0, r_tel_ok.stderr
        for bad_args in (["--once", "--duration", "-1e-9999"], ["--once", "--interval", "1e9999"]):
            r_tel_bad = subprocess.run(
                [str(ROOT / "build" / "sparkpipe_telemetryd"), *bad_args],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            assert r_tel_bad.returncode == 2, (bad_args, r_tel_bad.returncode)

        tok_json = tdp / "mini_tok.json"
        tok_json.write_text(
            '{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}',
            encoding="utf-8",
        )
        for bad_id in ("-1", "\t-1", "4294967296", "999999999999999999999999", "1,2x"):
            r_tok_bad = subprocess.run(
                [str(ROOT / "build" / "sparkpipe_tokenize_prompt"), "--tokenizer-json", str(tok_json), "--decode-ids", bad_id],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            assert r_tok_bad.returncode == 1 and "invalid_decode_id" in r_tok_bad.stderr, (bad_id, r_tok_bad.returncode, r_tok_bad.stderr)
        r_tok_ok = subprocess.run(
            [str(ROOT / "build" / "sparkpipe_tokenize_prompt"), "--tokenizer-json", str(tok_json), "--decode-ids", "0, 2, 1"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        assert r_tok_ok.returncode == 0 and r_tok_ok.stdout == "acb", (r_tok_ok.returncode, r_tok_ok.stdout, r_tok_ok.stderr)

        cc_base = [
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
            f"-I{ROOT / 'deployment' / 'include'}", f"-I{ROOT / 'deployment' / 'src'}",
            f"-I{ROOT / 'model-families' / 'common' / 'include'}",
        ]

        probe_host = tdp / "probe_host.c"
        probe_host_bin = tdp / "probe_host"
        probe_host.write_text(
            '#include "runtime/device/host/device_host.c"\n'
            "#include <assert.h>\n"
            "SparkStatus SparkDeviceRecordError(SparkStatus s, const char *op, const char *own, int err, const char *msg) {\n"
            "    (void)op; (void)own; (void)err; (void)msg; return s;\n"
            "}\n"
            "int main(void) {\n"
            "    uint64_t gran = 0u;\n"
            "    assert(SparkDeviceBackendMemoryGranularity(0u, &gran) == SPARK_STATUS_OK && gran == 4096u);\n"
            "    assert(HostRound(1u) == 4096u && HostAligned(4096u) == 1u && HostAligned(17u) == 0u);\n"
            "    HostRanges hr = {0, 0x80000000u, 0x80000000u};\n"
            "    assert(HostRangeAdd(&hr, 4096u, 4096u) == 0u);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run([*cc_base, str(probe_host), "-o", str(probe_host_bin)], cwd=str(ROOT), check=True)
        subprocess.run([str(probe_host_bin)], cwd=str(ROOT), check=True)

        probe_main = tdp / "probe_w8.c"
        probe_main_bin = tdp / "probe_w8"
        probe_main.write_text(
            "#include <assert.h>\n"
            "#include <fcntl.h>\n"
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            "#include <sys/socket.h>\n"
            "#include <unistd.h>\n"
            '#include "spark_filesystem.h"\n'
            '#include "sparkpipe/spark_release.h"\n'
            '#include "sparkpipe/spark_score_dump.h"\n'
            '#include "sparkpipe/spark_sha256.h"\n'
            "#define SparkTpLaunchMeshRoundLoop W8_MeshRoundLoop\n"
            "#define SparkTpLaunchMeshCopyDown W8_MeshCopyDown\n"
            "#define SparkTpLaunchMeshTree W8_MeshTree\n"
            "#define SparkTpLaunchMeshSeqPad W8_MeshSeqPad\n"
            "#define SparkTpLaunchMeshPublish W8_MeshPublish\n"
            "#define SparkTpLaunchMeshWait W8_MeshWait\n"
            "#define SparkTpMeshHardwarePrepare W8_MeshHwPrep\n"
            "#define SparkTpLaunchMeshHardware W8_MeshHw\n"
            "#define SparkTpLaunchMeshGuard W8_MeshGuard\n"
            '#include "sparkpipe/spark_tp_mesh_kernels.h"\n'
            '#define SPARK_FAMILY(name) W8Test_##name\n'
            '#define SPARK_FAMILY_CONST(name) W8TEST_##name\n'
            'static const char W8TEST_MODULE_TAG[] = "w8test";\n'
            "static SparkStatus SparkStageModuleCudaStatus(const char *t, SparkGpuError e, const char *w) {\n"
            "    (void)t; (void)w; return e == SPARK_GPU_SUCCESS ? SPARK_STATUS_OK : SPARK_STATUS_INTERNAL_ERROR;\n"
            "}\n"
            '#include "sparkpipe/family/module/spark_module_combine.h"\n'
            "#define main draftd_unused_main\n"
            '#include "node/draftd.c"\n'
            "#undef main\n"
            "int main(int argc, char **argv) {\n"
            "    assert(argc == 2);\n"
            "    const char *dir = argv[1];\n"
            "    assert(SparkTpGrid256(0xFFFFFF80u) == 65535u);\n"
            "    uint64_t a0 = 0, a1 = 0; const void *bad_srcs[2] = { &a0, 0 };\n"
            "    assert(SparkTpLaunchSumRanksF32(0, &a1, bad_srcs, 2u, 4u) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    const void *mis_srcs[2] = { (const void *)(uintptr_t)4u, (const void *)(uintptr_t)6u };\n"
            "    assert(SparkTpLaunchSumRanksF32(0, (void *)(uintptr_t)3u, mis_srcs, 2u, 4u) == SPARK_GPU_ERROR_INVALID_VALUE);\n"
            "    const void *ok_srcs[2] = { &a0, &a0 };\n"
            "    assert(W8Test_ModuleCombineFusedBf16(0, &a1, ok_srcs, 2u, 524288u, 8192u, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "\n"
            "    char sd_dir[512], t2_in[512], t2_blk[512], sc_p[512];\n"
            "    snprintf(sd_dir, sizeof(sd_dir), \"%s/sd\", dir);\n"
            "    snprintf(t2_in, sizeof(t2_in), \"%s/tier2_table.bin\", dir);\n"
            "    snprintf(t2_blk, sizeof(t2_blk), \"%s/tier2.r00.bin\", sd_dir);\n"
            "    snprintf(sc_p, sizeof(sc_p), \"%s/score.r00.bin\", sd_dir);\n"
            "    assert(SparkCreateDirectories(sd_dir) == SPARK_STATUS_OK);\n"
            "    SparkScoreDumpProbeHeader th = { {'S','P','T','I','E','R','2','1'}, 1u, 0u, 0u };\n"
            "    assert(SparkWriteEntireFile(t2_in, (const char *)&th, sizeof(th)) == SPARK_STATUS_OK);\n"
            "    assert(SparkWriteEntireFile(t2_blk, \"x\", 1u) == SPARK_STATUS_OK);\n"
            "    SparkScoreDumpConfig sdc = {0};\n"
            "    sdc.directory = sd_dir; sdc.tier2_path = t2_in; sdc.tp_degree = 1u;\n"
            "    sdc.vocabulary = 128u; sdc.hidden_dimension = 16u; sdc.slot_count = 2u; sdc.position_count = 8u;\n"
            "    SparkScoreDumpWriter sdw;\n"
            "    assert(SparkScoreDumpOpen(&sdc, &sdw) == SPARK_STATUS_DUPLICATE);\n"
            "    assert(!SparkPathExists(sc_p));\n"
            "    assert(unlink(t2_blk) == 0);\n"
            "    assert(SparkScoreDumpOpen(&sdc, &sdw) == SPARK_STATUS_OK);\n"
            "    assert(SparkScoreDumpClose(&sdw) == SPARK_STATUS_OK);\n"
            "\n"
            "    char r_src[512], r_dst[512], f_bin[512], f_pack[512], h_bin[SPARK_SHA256_HEX_BYTES], h_pack[SPARK_SHA256_HEX_BYTES];\n"
            "    snprintf(r_src, sizeof(r_src), \"%s/rel_src\", dir);\n"
            "    snprintf(r_dst, sizeof(r_dst), \"%s/rel_dst\", dir);\n"
            "    snprintf(f_bin, sizeof(f_bin), \"%s/bin/residentd\", r_src);\n"
            "    snprintf(f_pack, sizeof(f_pack), \"%s/pack/m.pack\", r_src);\n"
            "    assert(SparkCreateDirectories(r_src) == SPARK_STATUS_OK);\n"
            "    assert(SparkReleaseEnsureParentDirectory(f_bin) == SPARK_STATUS_OK);\n"
            "    assert(SparkReleaseEnsureParentDirectory(f_pack) == SPARK_STATUS_OK);\n"
            "    assert(SparkWriteEntireFile(f_bin, \"v1\", 2u) == SPARK_STATUS_OK);\n"
            "    assert(SparkWriteEntireFile(f_pack, \"packdata\", 8u) == SPARK_STATUS_OK);\n"
            "    assert(SparkSha256File(f_bin, h_bin) == SPARK_STATUS_OK);\n"
            "    assert(SparkSha256File(f_pack, h_pack) == SPARK_STATUS_OK);\n"
            "    SparkReleaseManifest man;\n"
            "    SparkReleaseManifestInitialize(&man);\n"
            "    snprintf(man.install_root, sizeof(man.install_root), \"%s/{host}\", r_dst);\n"
            "    man.file_count = 2u;\n"
            "    snprintf(man.files[0].path, sizeof(man.files[0].path), \"bin/residentd\");\n"
            "    memcpy(man.files[0].sha256, h_bin, sizeof(h_bin));\n"
            "    man.files[0].bytes = 2u;\n"
            "    man.files[0].flags = SPARK_RELEASE_FILE_FLAG_EXECUTABLE | SPARK_RELEASE_FILE_FLAG_RESTART_ON_CHANGE | SPARK_RELEASE_FILE_FLAG_RESIDENT_RELOAD_BOUNDARY;\n"
            "    snprintf(man.files[1].path, sizeof(man.files[1].path), \"pack/m.pack\");\n"
            "    memcpy(man.files[1].sha256, h_pack, sizeof(h_pack));\n"
            "    man.files[1].bytes = 999u;\n"
            "    man.files[1].flags = SPARK_RELEASE_FILE_FLAG_CUDA_PACK;\n"
            "    man.role_count = 1u;\n"
            "    snprintf(man.roles[0].name, sizeof(man.roles[0].name), \"svc_{host}\");\n"
            "    snprintf(man.roles[0].command, sizeof(man.roles[0].command), \"bin/{role}\");\n"
            "    SparkReleaseNodeIdentity id;\n"
            "    SparkReleaseNodeIdentityInitialize(&id);\n"
            "    snprintf(id.host, sizeof(id.host), \"node7\");\n"
            "    SparkReleaseResolvedRole rrole;\n"
            "    assert(SparkReleaseResolveRole(&man, &id, &man.roles[0], &rrole) == SPARK_STATUS_OK);\n"
            "    assert(strstr(rrole.command, \"/node7/bin/svc_{host}\") != 0);\n"
            "    SparkReleaseSyncResult sres;\n"
            "    assert(SparkReleaseSyncFilesFromDirectory(&man, r_src, r_dst, &sres) == SPARK_STATUS_HASH_MISMATCH);\n"
            "    man.files[1].bytes = 8u;\n"
            "    assert(SparkReleaseSyncFilesFromDirectory(&man, r_src, r_dst, &sres) == SPARK_STATUS_OK);\n"
            "    assert((sres.action_flags & SPARK_RELEASE_ACTION_FLAG_RESTART_REQUIRED) != 0u);\n"
            "    assert((sres.action_flags & SPARK_RELEASE_ACTION_FLAG_RESIDENT_CACHE_REUSE_ALLOWED) == 0u);\n"
            "    assert(SparkReleaseSyncFilesFromDirectory(&man, r_src, r_dst, &sres) == SPARK_STATUS_OK);\n"
            "    assert((sres.action_flags & SPARK_RELEASE_ACTION_FLAG_RESTART_REQUIRED) == 0u);\n"
            "    assert((sres.action_flags & SPARK_RELEASE_ACTION_FLAG_RESIDENT_CACHE_REUSE_ALLOWED) != 0u);\n"
            "\n"
            "    assert(DraftdStartsWith(0, 0u, 0, 0u) == 1u);\n"
            "    DraftdReplay rep = {0}; DraftdStream st_buf[4] = {0}; SparkDraftBridgeNode ans_buf[3] = {0};\n"
            "    rep.streams = st_buf; rep.capacity = 4u; rep.confidence = 0.5f;\n"
            "    assert(DraftdLearn(&rep, 7u, 0, 0u) == SPARK_STATUS_OK);\n"
            "    uint32_t seq3[3] = {10u, 20u, 30u};\n"
            "    assert(DraftdLearn(&rep, 7u, seq3, 3u) == SPARK_STATUS_OK);\n"
            "    DraftdLane dlane = {0}; dlane.replay = rep; dlane.answer_nodes = ans_buf; dlane.max_nodes = 3u;\n"
            "    SparkDraftServerRequest dreq = {0}; dreq.anchor_token_id = 99u; dreq.depth = 8u; dreq.node_capacity = 0u;\n"
            "    DraftdPropose(&dlane, &dreq);\n"
            "    assert(dlane.answer_status == SPARK_DRAFT_BRIDGE_SERVER_STATUS_BAD_REQUEST && dlane.answer_count == 0u);\n"
            "    dreq.sampling = (SparkRowSampling){0};\n"
            "    uint64_t rkey = DraftdRuleKey(&dreq.sampling);\n"
            "    assert(DraftdLearn(&dlane.replay, rkey, seq3, 3u) == SPARK_STATUS_OK);\n"
            "    dreq.node_capacity = 100u;\n"
            "    DraftdPropose(&dlane, &dreq);\n"
            "    assert(dlane.answer_status == SPARK_DRAFT_BRIDGE_SERVER_STATUS_OK && dlane.answer_count == 3u);\n"
            "    for (uint32_t i = 0u; i < dlane.replay.count; ++i) free(dlane.replay.streams[i].tokens);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                *cc_base, f"-I{ROOT / 'tests' / 'cuda_stub'}",
                "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                str(probe_main),
                str(ROOT / "src" / "spark_score_dump.c"),
                str(ROOT / "deployment" / "src" / "spark_release.c"),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(probe_main_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(probe_main_bin), str(tdp)], cwd=str(ROOT), check=True)

        probe_api = tdp / "probe_api.c"
        probe_api_bin = tdp / "probe_api"
        probe_api.write_text(
            "#include <assert.h>\n"
            "#include <string.h>\n"
            "#include <sys/socket.h>\n"
            "#include <unistd.h>\n"
            "#define main model_api_unused_main\n"
            '#include "node/model_api.c"\n'
            "#undef main\n"
            "int main(void) {\n"
            "    int sv[2]; char m[16], p[64], *body = 0, *base = 0; uint32_t blen = 0u; char rbuf[1024];\n"
            "    const char *te_req = \"POST /v1/completions HTTP/1.1\\r\\nTransfer-Encoding: chunked\\r\\n\\r\\n0\\r\\n\\r\\n\";\n"
            "    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n"
            "    assert(write(sv[0], te_req, strlen(te_req)) == (ssize_t)strlen(te_req));\n"
            "    close(sv[0]);\n"
            "    assert(read_http_request(sv[1], m, sizeof(m), p, sizeof(p), &body, &base, &blen) == 0);\n"
            "    close(sv[1]);\n"
            "\n"
            "    const char *dup_cl = \"POST /v1/completions HTTP/1.1\\r\\nContent-Length: 2\\r\\nContent-Length: 2\\r\\n\\r\\n{}\";\n"
            "    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n"
            "    assert(write(sv[0], dup_cl, strlen(dup_cl)) == (ssize_t)strlen(dup_cl));\n"
            "    close(sv[0]);\n"
            "    assert(read_http_request(sv[1], m, sizeof(m), p, sizeof(p), &body, &base, &blen) == 0);\n"
            "    close(sv[1]);\n"
            "\n"
            "    ApiOutputVocabulary = 1024u;\n"
            "    char bad_pti[] = \"{\\\"prompt\\\":\\\"hello\\\",\\\"prompt_token_ids\\\":\\\"bad\\\"}\";\n"
            "    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n"
            "    handle_completion(sv[1], bad_pti, (uint32_t)strlen(bad_pti), 0);\n"
            "    close(sv[1]);\n"
            "    ssize_t rn = read(sv[0], rbuf, sizeof(rbuf) - 1u);\n"
            "    assert(rn > 0); rbuf[rn] = '\\0'; close(sv[0]);\n"
            "    assert(strstr(rbuf, \"HTTP/1.1 400 Error\") != 0 && strstr(rbuf, \"invalid_prompt_token_ids\") != 0);\n"
            "\n"
            "    HaveSidecar = 1; Sidecar.maximum_token_text_bytes = 65536u;\n"
            "    ApiRequest oreq; memset(&oreq, 0, sizeof(oreq));\n"
            "    oreq.output_token_count = 65536u; oreq.tokens_json = \"\"; oreq.tokens_json_len = 0u;\n"
            "    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n"
            "    api_send_completion(sv[1], &oreq, 0);\n"
            "    close(sv[1]);\n"
            "    rn = read(sv[0], rbuf, sizeof(rbuf) - 1u);\n"
            "    assert(rn > 0); rbuf[rn] = '\\0'; close(sv[0]);\n"
            "    assert(strstr(rbuf, \"HTTP/1.1 500 Error\") != 0);\n"
            "\n"
            "    Sidecar.maximum_token_text_bytes = 0x20000000u;\n"
            "    ApiStream ast;\n"
            "    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n"
            "    assert(api_stream_open(sv[1], &ast, &oreq) == 0);\n"
            "    close(sv[0]); close(sv[1]);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                *cc_base,
                "-DSPARK_BUILD_COMMIT=\"test\"", "-DSPARK_BUILD_BACKEND=\"nvrm\"", "-DSPARK_BUILD_KERNEL_PROVIDER=\"skl2\"",
                str(probe_api),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lpthread", "-lm", "-o", str(probe_api_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(probe_api_bin)], cwd=str(ROOT), check=True)


def test_wave9_sass_speed_ernie55_serving_and_stage_regressions():
    src = """
kernel[32, 32] k_w9_peepholes(global u32* out, u32 x, u32 y) {
    reg u64 p1 = ptr_add(out, 1, 0x80);
    reg u64 p2 = ptr_add(p1, 1, 0x800000);
    reg u32 a = ((x < 1u) ? x : 7u) * 5u;
    reg u32 b = (y == 9u) ? y : 0u;
    if (lane_id() == 0u) {
        stg32(out, a ^ b);
        stg32(p1, a);
        stg32(p2, b);
    }
}
"""
    secs, _ = compile_src(src)
    ins = dict(secs)[".text.k_w9_peepholes"]
    imad_wides = [(lo >> 32) & 0xFFFFFFFF for lo, _ in ins if (lo & 0xFFFF) == 0x7825]
    assert imad_wides == [0x800080], f"expected single folded IMAD_WIDE_I +0x800080, got {[hex(v) for v in imad_wides]}"
    assert not any((lo & 0xFFFF) == 0x7824 for lo, _ in ins), "expected (x < 1 ? x : 7) * 5 to fold into SEL_I RZ, 35 without IMAD_I"
    sels = [(((lo >> 24) & 0xFF), ((lo >> 32) & 0xFFFFFFFF)) for lo, _ in ins if (lo & 0xFFFF) == 0x7807]
    assert sorted(sels) == [(255, 9), (255, 35)], f"expected both SEL_I arms to read RZ (255), got {sels}"
    for xv, yv, ea, eb in ((0, 9, 0, 9), (1, 9, 35, 9), (42, 0, 35, 0), (0, 10, 0, 0)):
        gw9 = bytearray(0x800100)
        cbw9 = bytearray(0x400)
        struct.pack_into("<QII", cbw9, 0x380, 0, xv, yv)
        sim_sm121_lane(ins, 0, cbw9, gw9)
        assert struct.unpack_from("<I", gw9, 0)[0] == (ea ^ eb)
        assert struct.unpack_from("<I", gw9, 0x80)[0] == ea, (xv, yv, struct.unpack_from("<I", gw9, 0x80)[0], ea)
        assert struct.unpack_from("<I", gw9, 0x800080)[0] == eb, (xv, yv, struct.unpack_from("<I", gw9, 0x800080)[0], eb)

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded([
        *DEFAULT_SKL2_HEADERS,
        "build/skl2_beam_embedded.h",
        "build/skl2_ergo_embedded.h",
        "build/skl2_muse_spark_embedded.h",
    ])
    for tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a"):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-wave9-") as td:
        tdp = pathlib.Path(td).resolve()
        probe_c = tdp / "probe_w9.c"
        probe_bin = tdp / "probe_w9"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            '#include "sparkpipe/spark_tokenizer.h"\n'
            '#include "inference/runner/stage_model_gpu.h"\n'
            "#define BEAM_TP_DEGREE 16u\n"
            "#define ERGO_TP_DEGREE 16u\n"
            "#define MUSE_SPARK_TP_DEGREE 16u\n"
            '#include "sparkpipe/spark_beam_tp16_stage_model.h"\n'
            '#include "model-families/beam/source/beam_stage.h"\n'
            '#include "sparkpipe/spark_ergo_tp16_stage_model.h"\n'
            "#define ERGO_TP_DEGREE 16u\n"
            "#define MISTRAL4_1T_TP_DEGREE 16u\n"
            "#define ERNIE55_FLASH_TP_DEGREE 16u\n"
            "#define MOTIF3_TP_DEGREE 16u\n"
            '#include "model-families/ergo/source/ergo_stage.h"\n'
            '#include "sparkpipe/spark_muse_spark_tp16_stage_model.h"\n'
            '#include "model-families/muse_spark/source/muse_spark_stage.h"\n'
            '#include "sparkpipe/spark_stage_serving_adapter.h"\n'
            '#define SparkStageServingAdapterInterface CapGc4Iface\n'
            '#define SparkModelServingAdapterGetInterface GetGc4Iface\n'
            '#define GIGACHAT4_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#define GIGACHAT4_MODEL_REVISION "rev"\n'
            '#define GIGACHAT4_WEIGHT_CODEC SPARK_WEIGHT_CODEC_FP8_E4M3\n'
            '#define GIGACHAT4_ADAPTER_ID "gc4-37b"\n'
            '#define GIGACHAT4_MODEL_ID "ai-forever/GigaChat4-37B"\n'
            '#define GIGACHAT4_MODULE_TAG "gc4_37b"\n'
            '#define GIGACHAT4_PROGRAM "gigachat4"\n'
            '#define GIGACHAT4_TP_DEGREE 16u\n'
            '#define GIGACHAT4_VARIANT_HIDDEN SPARK_GIGACHAT4_37B_HIDDEN\n'
            '#define GIGACHAT4_VARIANT_LAYERS SPARK_GIGACHAT4_37B_LAYERS\n'
            '#define GIGACHAT4_VARIANT_FULL_LAYERS SPARK_GIGACHAT4_37B_FULL_LAYERS\n'
            '#define GIGACHAT4_VARIANT_RUNNER SparkGigaChat437bTp16StageModel\n'
            "static const SparkStageServingModel *g_cap_srv;\n"
            "static const SparkModelServingAdapterInterface *CapGc4Iface(const SparkStageServingModel *m) { g_cap_srv = m; return 0; }\n"
            '#include "modules/gigachat4_tp16_resident_decode_stage/source/spark_gigachat4_tp16_stage_serving.c"\n'
            "#undef SparkModelServingAdapterGetInterface\n"
            "#define SparkModelServingAdapterGetInterface GetM4Iface\n"
            '#define MISTRAL4_1T_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#define MISTRAL4_1T_MODEL_REVISION "rev"\n'
            '#define MISTRAL4_1T_EXPERT_CODEC SPARK_WEIGHT_CODEC_NVFP4_E2M1\n'
            '#define MISTRAL4_1T_ADAPTER_ID "m4-1t"\n'
            '#define MISTRAL4_1T_MODEL_ID "mistralai/Mistral-4"\n'
            '#define MISTRAL4_1T_MODULE_TAG "m4_1t"\n'
            '#define MISTRAL4_1T_TP_DEGREE 16u\n'
            '#include "modules/mistral4_tp16_resident_decode_stage/source/spark_mistral4_tp16_stage_serving.c"\n'
            "#undef SparkModelServingAdapterGetInterface\n"
            "#define SparkModelServingAdapterGetInterface GetGlmFullIface\n"
            '#define GLM53_FULL_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#define GLM53_FULL_MODEL_REVISION "rev"\n'
            '#define GLM53_FULL_LINEAR_CODEC SPARK_WEIGHT_CODEC_FP8_E4M3\n'
            '#define GLM53_FULL_EXPERT_CODEC SPARK_WEIGHT_CODEC_FP8_E4M3\n'
            '#define GLM53_FULL_ADAPTER_ID "glm53-full"\n'
            '#define GLM53_FULL_MODEL_ID "THUDM/GLM-5.3"\n'
            '#define GLM53_FULL_MODULE_TAG "glm53_full"\n'
            '#include "modules/glm53_full_tp16_resident_decode_stage/source/spark_glm53_full_tp16_stage_serving.c"\n'
            "#undef SparkModelServingAdapterGetInterface\n"
            "#define SparkModelServingAdapterGetInterface GetAxk2Iface\n"
            '#define AXK2_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#define AXK2_MODEL_REVISION "rev"\n'
            '#include "modules/axk2_tp16_resident_decode_stage/source/spark_axk2_tp16_stage_serving.c"\n'
            "#undef SparkModelServingAdapterGetInterface\n"
            "#define SparkModelServingAdapterGetInterface GetKeyeIface\n"
            '#define KEYE_VL_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#define KEYE_VL_TP_DEGREE 16u\n'
            '#define KEYE_VL_ADAPTER_ID "keye_vl-tp16"\n'
            '#define KEYE_VL_MODULE_TAG "keye_vl_tp16_stage"\n'
            '#include "modules/keye_vl_tp16_resident_decode_stage/source/spark_keye_vl_tp16_stage_serving.c"\n'
            "static uint32_t g_last_seq = 999u, g_last_old = 999u;\n"
            "static void RecRun(void *ctx, uint32_t idx, uint32_t seq_id, uint32_t row0, uint32_t cnt, uint32_t old_ctx) {\n"
            "    (void)ctx; (void)idx; (void)row0; (void)cnt; g_last_seq = seq_id; g_last_old = old_ctx;\n"
            "}\n"
            "int main(int argc, char **argv) {\n"
            "    assert(argc == 2);\n"
            "    char tpath[512];\n"
            "    snprintf(tpath, sizeof(tpath), \"%s/ernie55_w9.json\", argv[1]);\n"
            "    FILE *f = fopen(tpath, \"wb\"); assert(f != 0);\n"
            "    assert(fputs(\n"
            "        \"{\\\"normalizer\\\":null,\\\"pre_tokenizer\\\":{\\\"type\\\":\\\"Sequence\\\",\\\"pretokenizers\\\":[\"\n"
            "        \"{\\\"type\\\":\\\"Digits\\\",\\\"individual_digits\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"Split\\\",\\\"pattern\\\":{\\\"Regex\\\":\\\"\\\\\\\\p{Nd}{1,510}(?=(?>\\\\\\\\p{Nd}{510})*(?:\\\\\\\\P{Nd}|$))|\\\\\\\\G\\\\\\\\p{Nd}{510}\\\"},\\\"behavior\\\":\\\"Isolated\\\",\\\"invert\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"Split\\\",\\\"pattern\\\":{\\\"Regex\\\":\\\"\\\\\\\\A\\\\\\\\p{Nd}{1,2}(?=\\\\\\\\p{Nd}{3}+\\\\\\\\z)\\\"},\\\"behavior\\\":\\\"Isolated\\\",\\\"invert\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"Split\\\",\\\"pattern\\\":{\\\"Regex\\\":\\\"\\\\\\\\A\\\\\\\\p{Nd}{3}|\\\\\\\\G\\\\\\\\p{Nd}{3}\\\"},\\\"behavior\\\":\\\"Isolated\\\",\\\"invert\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"Split\\\",\\\"pattern\\\":{\\\"Regex\\\":\\\"[\\xE4\\xB8\\x80-\\xE9\\xBE\\xA5\\xE3\\x81\\x80-\\xE3\\x82\\x9F\\xE3\\x82\\xA0-\\xE3\\x83\\xBF]+\\\"},\\\"behavior\\\":\\\"Isolated\\\",\\\"invert\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"Split\\\",\\\"pattern\\\":{\\\"Regex\\\":\\\"[!\\\\\\\"#$%&'()*+,\\\\\\\\-./:;<=>?@\\\\\\\\[\\\\\\\\\\\\\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\\\r\\\\n\\\\\\\\p{L}\\\\\\\\p{P}\\\\\\\\p{S}]?[\\\\\\\\p{L}\\\\\\\\p{M}]+| ?[\\\\\\\\p{P}\\\\\\\\p{S}]+[\\\\r\\\\n]*|\\\\\\\\s*[\\\\r\\\\n]+|\\\\\\\\s+(?!\\\\\\\\S)|\\\\\\\\s+\\\"},\\\"behavior\\\":\\\"Isolated\\\",\\\"invert\\\":false},\"\n"
            "        \"{\\\"type\\\":\\\"ByteLevel\\\",\\\"add_prefix_space\\\":false,\\\"trim_offsets\\\":true,\\\"use_regex\\\":false}]},\"\n"
            "        \"\\\"added_tokens\\\":[],\\\"model\\\":{\\\"type\\\":\\\"BPE\\\",\\\"vocab\\\":{\\\"<unk>\\\":0,\\\"0\\\":1,\\\"1\\\":2},\\\"merges\\\":[]}}\", f) >= 0);\n"
            "    assert(fclose(f) == 0);\n"
            "    SparkTokenizer tok; SparkTokenizerReset(&tok);\n"
            "    SparkTokenizerHuggingFaceJsonConfiguration cfg; memset(&cfg, 0, sizeof(cfg));\n"
            "    cfg.abi_version = SPARK_TOKENIZER_ABI_VERSION;\n"
            "    cfg.descriptor_bytes = SPARK_TOKENIZER_HF_JSON_CONFIGURATION_DESCRIPTOR_BYTES;\n"
            "    cfg.tokenizer_json_path = tpath;\n"
            "    assert(SparkTokenizerLoadHuggingFaceJson(&tok, &cfg) == SPARK_STATUS_OK);\n"
            "    uint32_t ends[16], n = 0u;\n"
            "    assert(SparkTokenizerSplitUtf8(&tok, \"100\\xC2\\xB2\", 5u, ends, 16u, &n) == SPARK_STATUS_OK);\n"
            "    assert(n == 2u && ends[0] == 3u && ends[1] == 5u);\n"
            "    assert(SparkTokenizerSplitUtf8(&tok, \"\\xC2\\xB2\" \"1000\", 6u, ends, 16u, &n) == SPARK_STATUS_OK);\n"
            "    assert(n == 3u && ends[0] == 2u && ends[1] == 3u && ends[2] == 6u);\n"
            "    assert(SparkTokenizerSplitUtf8(&tok, \"\\xE2\\x91\\xA0\\xE2\\x91\\xA1\\xE2\\x91\\xA2\\xE2\\x91\\xA3\", 12u, ends, 16u, &n) == SPARK_STATUS_OK);\n"
            "    assert(n == 1u && ends[0] == 12u);\n"
            "    assert(SparkTokenizerSplitUtf8(&tok, \"\\xF0\\x90\\xB5\\x80\\xF0\\x90\\xB5\\x81\\xF0\\x90\\xB5\\x82\\xF0\\x90\\xB5\\x83\", 16u, ends, 16u, &n) == SPARK_STATUS_OK);\n"
            "    assert(n == 2u && ends[0] == 4u && ends[1] == 16u);\n"
            "    SparkTokenizerDestroy(&tok);\n"
            "\n"
            "    (void)GetGc4Iface(); assert(g_cap_srv->collective_sequences(1u, 16u) >= 4u && g_cap_srv->collective_sequences(256u, 16u) >= 935u);\n"
            "    (void)GetM4Iface(); assert(g_cap_srv->cache_checkpoint_token_count == 16384u && g_cap_srv->collective_sequences(256u, 16u) >= 512u);\n"
            "    (void)GetGlmFullIface(); assert(g_cap_srv->cache_checkpoint_token_count == 16384u && g_cap_srv->collective_sequences(1u, 16u) >= 16u && g_cap_srv->collective_sequences(256u, 16u) >= 512u);\n"
            "    (void)GetAxk2Iface(); assert(g_cap_srv->cache_checkpoint_token_count == 16384u && g_cap_srv->collective_sequences(1u, 16u) >= 16u && g_cap_srv->collective_sequences(256u, 16u) >= 512u);\n"
            "    (void)GetKeyeIface(); assert(g_cap_srv->cache_checkpoint_token_count == 16384u);\n"
            "\n"
            "    uint32_t hseq[3] = { 7u, 7u, 7u }, hpos_bad[3] = { 10u, 12u, 13u }, hpos_ok[3] = { 10u, 11u, 12u }, rc = 0u;\n"
            "    SparkStageRunnerStep stp; memset(&stp, 0, sizeof(stp));\n"
            "    stp.rows = 3u; stp.sequences = 1u; stp.gather_context = 13u; stp.host_sequence_of_row = hseq; stp.host_positions = hpos_bad;\n"
            "    assert(!CudaStageScanPrefillRunsC(&stp, 64u, &rc, RecRun, 0));\n"
            "    stp.host_positions = hpos_ok;\n"
            "    assert(CudaStageScanPrefillRunsC(&stp, 64u, &rc, RecRun, 0) && rc == 1u && g_last_seq == 7u && g_last_old == 10u);\n"
            "\n"
            "    BeamState bs, bl; memset(&bs, 0, sizeof(bs)); memset(&bl, 0, sizeof(bl));\n"
            "    assert(SparkGpuMalloc((void **)&bs.rope_turns, sizeof(bs.rope_host)) == SPARK_GPU_SUCCESS);\n"
            "    assert(BeamArrange(&bs) == SPARK_STATUS_OK && BeamUpload(&bs) == SPARK_STATUS_OK && bs.rope_uploaded == 1u);\n"
            "    BeamLaneSharedCopy(&bl, &bs); assert(bl.rope_uploaded == 1u);\n"
            "    (void)SparkGpuFree(bs.rope_turns);\n"
            "\n"
            "    ErgoState es, el; memset(&es, 0, sizeof(es)); memset(&el, 0, sizeof(el));\n"
            "    assert(SparkGpuMalloc((void **)&es.rope_turns, sizeof(es.rope_host)) == SPARK_GPU_SUCCESS);\n"
            "    assert(ErgoArrange(&es) == SPARK_STATUS_OK && ErgoUpload(&es) == SPARK_STATUS_OK && es.rope_uploaded == 1u);\n"
            "    ErgoLaneSharedCopy(&el, &es); assert(el.rope_uploaded == 1u);\n"
            "    (void)SparkGpuFree(es.rope_turns);\n"
            "\n"
            "    MuseSparkState ms, ml; memset(&ms, 0, sizeof(ms)); memset(&ml, 0, sizeof(ml));\n"
            "    ms.pack_state.base.max_rows = 4u; ms.pack_state.base.tp_degree = 16u;\n"
            "    assert(SparkGpuMalloc((void **)&ms.inv_freq, sizeof(ms.inv_freq_host)) == SPARK_GPU_SUCCESS);\n"
            "    assert(SparkGpuMalloc((void **)&ms.ones_f32, 4u * MS_TOP_K * sizeof(float)) == SPARK_GPU_SUCCESS);\n"
            "    assert(MsArrangeFn(&ms) == SPARK_STATUS_OK && MsUploadFn(&ms) == SPARK_STATUS_OK && ms.tables_uploaded == 1u);\n"
            "    MsLaneSharedCopy(&ml, &ms); assert(ml.tables_uploaded == 1u);\n"
            "    (void)SparkGpuFree(ms.inv_freq); (void)SparkGpuFree(ms.ones_f32);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
                f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                f"-I{ROOT / 'model-families' / 'beam' / 'include'}", f"-I{ROOT / 'model-families' / 'ergo' / 'include'}",
                f"-I{ROOT / 'model-families' / 'muse_spark' / 'include'}",
                f"-I{ROOT / 'modules' / 'beam_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'ergo_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'muse_spark_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'model-families' / 'gigachat4' / 'include'}", f"-I{ROOT / 'model-families' / 'mistral4' / 'include'}",
                f"-I{ROOT / 'model-families' / 'glm52' / 'include'}", f"-I{ROOT / 'model-families' / 'keye_vl' / 'include'}",
                f"-I{ROOT / 'modules' / 'gigachat4_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'mistral4_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'glm53_full_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'axk2_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'keye_vl_tp16_resident_decode_stage' / 'include'}",
                str(probe_c),
                str(ROOT / "text" / "tokenizer_test_shim.c") if (ROOT / "text" / "tokenizer_test_shim.c").is_file() else str(ROOT / "runtime" / "device" / "device.c"),
                *([] if not (ROOT / "text" / "tokenizer_test_shim.c").is_file() else [str(ROOT / "runtime" / "device" / "device.c")]),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(probe_bin), str(tdp)], cwd=str(ROOT), check=True)


def test_wave10_sass_peepholes_hy4_ernie55_and_2505_regressions():
    src = """
kernel[32, 32] k_w10_smem_const_and_pred_mov(global u32* out, u32 x, u32 cond) {
    shared u32 sm[32];
    reg u32 ln = lane_id();
    reg u32 zero_idx = (ln >> 5) << 4;
    if (ln == 0) {
        sts32_addr(smem_base(sm) + zero_idx + 12, x + 7u);
    }
    barrier();
    reg u32 v = lds32_addr(smem_base(sm) + zero_idx + 12);
    reg u32 z = 0u;
    reg u32 k = 0x12345678u;
    reg u32 r0 = x;
    reg u32 r1 = x;
    if (cond != 0u) {
        r0 = z;
        r1 = k;
    }
    stg32(ptr_add(out, ln, 4), v + r0 + r1);
}
"""
    secs, _ = compile_src(src)
    by_nm = {nm: ins for nm, ins in secs}
    ins_k = by_nm[".text.k_w10_smem_const_and_pred_mov"]
    lds_ops = [(lo, hi) for lo, hi in ins_k if (lo & 0xFFFF) == 0x7984]
    assert len(lds_ops) == 1 and ((lds_ops[0][0] >> 24) & 0xFF) == 0xFF and ((lds_ops[0][0] >> 40) & 0xFFFFFF) == 12, (
        f"LDS with kz-folded zero_idx must fold into [RZ+12], got {[(hex(lo), hex(hi)) for lo, hi in lds_ops]}"
    )
    pred_mov_r = [(lo, hi) for lo, hi in ins_k if (lo & 0xFFF) == 0x202 and ((lo >> 12) & 0x7) != 7]
    assert all(((lo >> 32) & 0xFF) == 0xFF for lo, _ in pred_mov_r), (
        f"predicated MOV_R from 0 must use RZ directly, got {[(hex(lo), hex(hi)) for lo, hi in pred_mov_r]}"
    )
    for cond_v in (0, 1):
        gk = bytearray(256)
        cbk = bytearray(0x400)
        struct.pack_into("<QII", cbk, 0x380, 0, 100, cond_v)
        smem = bytearray(256)
        for ln in range(32):
            sim_sm121_lane(ins_k, ln, cbk, gk, smem=smem)
        exp_v = 107 + (0 + 0x12345678 if cond_v else 200)
        assert struct.unpack_from("<I", gk, 0)[0] == (exp_v & 0xFFFFFFFF)

    skinny_txt = (ROOT / "inference" / "kernels" / "skinny.h").read_text(encoding="utf-8")
    assert "LmSkinnyFrameShape" not in skinny_txt and "LmSkinnyLaunchRows" not in skinny_txt

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded([
        *DEFAULT_SKL2_HEADERS,
        "build/skl2_hy4_embedded.h",
        "build/skl2_ernie55_embedded.h",
        "build/skl2_gigachat4_embedded.h",
        "build/skl2_keye_vl_embedded.h",
    ])
    for tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a"):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-wave10-") as td:
        tdp = pathlib.Path(td).resolve()
        probe_c = tdp / "probe_w10.c"
        probe_bin = tdp / "probe_w10"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <string.h>\n"
            '#include "inference/kernels/skinny.h"\n'
            '#include "model-families/hy4/source/hy4_stage.h"\n'
            "#define ERNIE55_FLASH_TP_DEGREE 16u\n"
            "#define KEYE_VL_TP_DEGREE 16u\n"
            '#include "model-families/ernie55/source/ernie55_stage.h"\n'
            '#include "model-families/gigachat4/source/gigachat4_stage.h"\n'
            '#include "model-families/keye_vl/source/keye_vl_stage.h"\n'
            '#include "sparkpipe/spark_stage_serving_adapter.h"\n'
            "static const SparkStageServingModel *g_w10_srv;\n"
            "static const SparkModelServingAdapterInterface *CapW10Iface(const SparkStageServingModel *m) { g_w10_srv = m; return 0; }\n"
            "#define SparkStageServingAdapterInterface CapW10Iface\n"
            "#define SparkModelServingAdapterGetInterface GetHy4FlashIface\n"
            '#define HY4_TP16_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            "#define HY4_FLASH 1\n"
            '#include "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c"\n'
            "#undef HY4_FLASH\n"
            "#undef SPARK_HY4_TP16_ADAPTER_ID\n"
            "#undef SPARK_HY4_TP16_MODEL_ID\n"
            "#undef SPARK_HY4_TP16_MODEL_REVISION\n"
            "#undef SPARK_HY4_TP16_PROGRAM\n"
            "#undef SPARK_HY4_TP16_MODULE_TAG\n"
            "#undef SPARK_HY4_TP16_CODEC\n"
            "#undef SPARK_HY4_SERVING_HIDDEN\n"
            "#undef SPARK_HY4_SERVING_LAYERS\n"
            "#undef SPARK_HY4_SERVING_INDEX_LAYERS\n"
            "#undef SPARK_HY4_SERVING_TREE_GRAIN\n"
            "#undef SparkModelServingAdapterGetInterface\n"
            "#define SparkModelServingAdapterGetInterface GetHy4BaseIface\n"
            "#define Hy4Tp16ServingCollectiveSequences Hy4BaseCollectiveSequences\n"
            "#define Hy4Tp16ServingKvLayout Hy4BaseKvLayout\n"
            "#define Hy4Tp16StageServing Hy4BaseStageServing\n"
            '#include "modules/hy4_tp16_resident_decode_stage/source/spark_hy4_tp16_stage_serving.c"\n'
            "int main(void) {\n"
            "    (void)GetHy4FlashIface();\n"
            "    assert(g_w10_srv->collective_sequences(2048u, 16u) == 6998u);\n"
            "    assert(g_w10_srv->collective_sequences(256u, 16u) == 875u);\n"
            "    assert(g_w10_srv->collective_sequences(512u, 16u) == 1750u);\n"
            "    (void)GetHy4BaseIface();\n"
            "    assert(g_w10_srv->collective_sequences(2048u, 16u) == 4097u);\n"
            "    assert(g_w10_srv->collective_sequences(2048u, 8u) == 4267u);\n"
            "\n"
            "    SparkTpDeviceCollectiveConfig coll; memset(&coll, 0, sizeof(coll)); coll.max_active_sequence_count = 4096u;\n"
            "    SparkStageRunnerConfiguration conf; memset(&conf, 0, sizeof(conf));\n"
            "    conf.kv_pages_per_sequence = 16u; conf.device_collective = &coll;\n"
            "    const HyConfig hcfg = { .page_slots = 64u };\n"
            "    const SparkGpuStageSpec hspec = { .cfg = &hcfg };\n"
            "    HyState hs; memset(&hs, 0, sizeof(hs)); hs.pack.base.spec = &hspec;\n"
            "    assert(HyPrepare(&hs, &conf) == SPARK_STATUS_OK && hs.collective_capacity == 4096u);\n"
            "    Gc4State gs; memset(&gs, 0, sizeof(gs));\n"
            "    assert(Gc4Prepare(&gs, &conf) == SPARK_STATUS_OK && gs.collective_capacity == 4096u);\n"
            "    KeyeState ks; memset(&ks, 0, sizeof(ks));\n"
            "    assert(KeyePrepare(&ks, &conf) == SPARK_STATUS_OK && ks.collective_capacity == 4096u);\n"
            "\n"
            "    E55State e5; memset(&e5, 0, sizeof(e5)); e5.pack.base.max_rows = 16u; e5.pack.base.slots = 4u; e5.pack.base.tp_degree = 1u;\n"
            "    E55Layer el; memset(&el, 0, sizeof(el));\n"
            "    E55Frame ef; memset(&ef, 0, sizeof(ef));\n"
            "    uint16_t hid[16]; uint32_t seq[2] = {0u, 0u}, ctx[2] = {4u, 4u}, kept[2] = {1u, 1u};\n"
            "    SparkStageRunnerStep st; memset(&st, 0, sizeof(st));\n"
            "    st.rows = 2u; st.sequences = 1u; st.hidden_bf16 = hid; st.sequence_of_row = seq; st.context_length = ctx; st.positions = 0;\n"
            "    assert(E55StepBegin(&e5, &st, &ef, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(E55KeepRows(&e5, &st, kept, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(E55RunVha(&e5, &el, hid, 2u, E55_HCA_DIM, E55_HCA_NOPE, 1u, &st, 0) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
                f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                f"-I{ROOT / 'model-families' / 'hy4' / 'include'}", f"-I{ROOT / 'model-families' / 'ernie55' / 'include'}",
                f"-I{ROOT / 'model-families' / 'gigachat4' / 'include'}", f"-I{ROOT / 'model-families' / 'keye_vl' / 'include'}",
                f"-I{ROOT / 'modules' / 'hy4_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'ernie55_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'gigachat4_tp16_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'modules' / 'keye_vl_tp16_resident_decode_stage' / 'include'}",
                str(probe_c),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(probe_bin)], cwd=str(ROOT), check=True)


def test_wave11_cmetric_udp_and_2736_regressions():
    import cmetric_lib
    assert abs(sum(cmetric_lib.FLEET_MODEL_WEIGHTS.values()) - 1.0) < 1e-9
    assert abs(sum(cmetric_lib.CATEGORY_WEIGHTS.values()) - 1.0) < 1e-9
    assert all(abs(sum(v) - 1.0) < 1e-9 for v in cmetric_lib.CATEGORY_ASPECT_WEIGHTS.values())

    secs_udp, _ = compile_src("""
macro w11_vec_add4(v, bias, out_sum) {
    reg u32x4 _s_v = v;
    out_sum = (_s_v[0] + _s_v[1]) + (_s_v[2] + _s_v[3]) + bias;
}
kernel[64, 64] k_w11_udp_and_immut(global u32* out, global u32x4* src, u32 alpha, u32 beta, u32 gamma) {
    reg u32 tid = tid_x();
    reg u32 bx = ctaid_x();
    reg u32 gx = grid_x();
    reg u32x4 q = ldg128_stream(ptr_add(src, tid, 16));
    reg u32 acc = 0;
    w11_vec_add4(q, alpha + beta + gamma + bx * 7 + gx * 11, acc);
    stg32(ptr_add(out, tid, 4), acc);
}
""")
    ins_u = secs_udp[0][1]
    has_ldcu = any((lo & 0xFFFF) == 0x77AC for lo, _ in ins_u)
    has_s2ur = any((lo & 0xFFFF) == 0x79C3 for lo, _ in ins_u)
    has_movu = any((lo & 0xFFF) == 0xC02 for lo, _ in ins_u)
    mov_r_cnt = sum(1 for lo, _ in ins_u if (lo & 0xFFF) == 0x202)
    assert has_ldcu and has_s2ur and has_movu, f"expected LDCU+S2UR+MOV_U on >=64-reg kernel: ldcu={has_ldcu} s2ur={has_s2ur} movu={has_movu}"
    assert mov_r_cnt == 0, f"expected zero MOV_R for short-span _s_v macro hygiene, got {mov_r_cnt}"

    meta_u = {"threads": 64, "registers": 24, "smem": 0, "stack": 0, "pdl": 0}
    st_clean = cmetric_lib.score_kernel_sass("k_w11_udp_and_immut", "norm_hc_route_epilogue", meta_u, ins_u)
    mov_u_nop = next((lo, hi) for lo, hi in ins_u if (lo & 0xFFF) == 0xC02)
    st_spammed = cmetric_lib.score_kernel_sass("k_w11_udp_and_immut", "norm_hc_route_epilogue", meta_u, list(ins_u[:-1]) + [mov_u_nop] * 24 + [ins_u[-1]])
    assert st_spammed["cmetric"] <= st_clean["cmetric"], f"cmetric anti-gaming violated on MOV_U spam: {st_spammed['cmetric']} > {st_clean['cmetric']}"

    cb_u = bytearray(0x400)
    gm_u = bytearray(4096)
    struct.pack_into("<I", cb_u, 0x360, 64)
    struct.pack_into("<I", cb_u, 0x370, 5)
    for ln in range(8):
        struct.pack_into("<IIII", gm_u, 1024 + ln * 16, 10 + ln, 20 + ln, 30 + ln, 40 + ln)
    struct.pack_into("<QQIII", cb_u, 0x380, 0, 1024, 3, 5, 9)
    for ln in range(8):
        sim_sm121_lane(ins_u, ln, cb_u, gm_u)
        got = struct.unpack_from("<I", gm_u, ln * 4)[0]
        exp = (10 + ln) + (20 + ln) + (30 + ln) + (40 + ln) + 3 + 5 + 9 + 5 * 11
        assert got == exp, f"lane {ln}: got {got}, expected {exp}"

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((*DEFAULT_SKL2_HEADERS, "build/skl2_dsv41_embedded.h", "build/skl2_allreduce_policy.h", "build/skl2_allreduce_embedded.h"))
    for tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a", "build/sparkpipe_pack"):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)

    def write_st(path: pathlib.Path, meta: dict, payload: bytes):
        hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    with tempfile.TemporaryDirectory(prefix="skl2-wave11-") as td:
        tdp = pathlib.Path(td).resolve()
        pack_bin = ROOT / "build" / "sparkpipe_pack"
        ck = tdp / "ck"
        ck.mkdir()
        out_dir = tdp / "out"
        out_dir.mkdir()
        (ck / "config.json").write_text(json.dumps({
            "hidden_size": 128, "num_hidden_layers": 1, "vocab_size": 256,
            "hybrid_override_pattern": "M", "mamba_num_heads": 16, "mamba_head_dim": 8,
            "ssm_state_size": 16, "n_groups": 8, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 64,
        }), encoding="utf-8")
        write_st(ck / "model.safetensors", {"lm_head.weight": {"dtype": "F8_E4M3", "shape": [256, 128], "data_offsets": [0, 32768]}}, b"\x00" * 16)
        r_tp0 = subprocess.run([str(pack_bin), "pack-nemotron", "--source", str(ck), "--out", str(out_dir), "--tp", "0"], capture_output=True, text=True)
        assert r_tp0.returncode != 0, r_tp0.stderr
        r_oob = subprocess.run([str(pack_bin), "pack-nemotron", "--source", str(ck), "--out", str(out_dir), "--tp", "1"], capture_output=True, text=True)
        assert r_oob.returncode != 0, r_oob.stderr

        probe_c = tdp / "probe_w11.c"
        probe_bin = tdp / "probe_w11"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <string.h>\n"
            '#define DSV41_FLASH_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#include "sparkpipe/spark_dsv41_flash_stage_model.h"\n'
            '#include "model-families/dsv41_flash/source/dsv41_flash_stage.h"\n'
            '#include "runtime/stage_kv_binding.c"\n'
            "int main(void) {\n"
            "    static D41ModelState ms;\n"
            "    SparkStageRunnerStep step;\n"
            "    D41Frame fr;\n"
            "    memset(&ms, 0, sizeof(ms)); memset(&step, 0, sizeof(step)); memset(&fr, 0, sizeof(fr));\n"
            "    ms.post_mode = 2u; step.rows = 0u; fr.current = &step;\n"
            "    assert(D41StageHyperPost(&ms, &fr, D41_FFN_PART) == SPARK_STATUS_INTERNAL_ERROR);\n"
            "\n"
            "    uint64_t gran = 0u, reg_off[SPARK_STAGE_KV_MAX_REGIONS] = {0}, *offs = 0;\n"
            "    assert(SparkWeightdKvPoolGranularity(&gran) == SPARK_STATUS_OK && gran > 0u);\n"
            "    static SparkStageKvBinding kb;\n"
            "    SparkWeightdKvPoolRequest req;\n"
            "    memset(&kb, 0, sizeof(kb)); memset(&req, 0, sizeof(req));\n"
            "    kb.module_tag = \"w11_test\";\n"
            "    kb.physical_page_count = 64u;\n"
            "    kb.shared_alignment_pages = 33u;\n"
            "    kb.pages_per_sequence = 33u;\n"
            "    kb.region_count = 1u;\n"
            "    kb.region_packed_page_bytes[0] = ((1ull << 32) / 33ull + 2ull) * gran;\n"
            "    kb.page_bytes = kb.region_packed_page_bytes[0];\n"
            "    assert(SparkStageKvBindingPoolLayoutWindowed(&kb, 64u, &req, reg_off, &offs) == SPARK_STATUS_CAPACITY_EXCEEDED);\n"
            "    assert(offs == 0 && kb.kv_pool_chunk_need == 0);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH", "-DDSV41_FLASH_TP_DEGREE=16u",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
                f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                f"-I{ROOT / 'modules' / 'dsv41_flash_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'model-families' / 'dsv41_flash' / 'source'}",
                f"-I{ROOT / 'model-families' / 'dsv41_flash' / 'include'}",
                str(probe_c),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(probe_bin)], cwd=str(ROOT), check=True)


def test_wave12_mov_u_hoist_tp_gather_stage_and_cache_regressions():
    # 1. sklc_codegen.c: 64-bit pair & 32-bit MOV_U hoisting across branches + EntryDom MOV_U CSE.
    mov_u_src = """
kernel[32, 32] k_w12_mov_u_hoist(global u32* base_a, global u32* base_b, global u32* out, u32 n, u32 bias) {
    reg u32 ln = lane_id();
    reg u32 acc = 0;
    for (reg u32 i = 0; i < n; i += 1) {
        if (((i + ln) & 1) == 0) {
            acc += ldg32_stream(ptr_add(base_a, i * 32 + ln, 4)) + bias;
        } else {
            acc += ldg32_stream(ptr_add(base_a, i * 32 + ln, 4)) + ldg32_stream(ptr_add(base_b, ln, 4)) + bias;
        }
    }
    stg32(ptr_add(out, ln, 4), acc);
}
"""
    secs, _ = compile_src(mov_u_src)
    ins_mu = secs[0][1]
    mov_u_urs = [((lo >> 32) & 0xFF) for lo, _ in ins_mu if (lo & 0xFFF) == 0xC02]
    assert len(mov_u_urs) == len(set(mov_u_urs)), f"expected zero duplicate MOV_U per UR, got {mov_u_urs}"
    g_mu = bytearray(2048)
    cb_mu = bytearray(0x400)
    oa, ob, oo = 128, 1024, 1536
    struct.pack_into("<QQQII", cb_mu, 0x380, oa, ob, oo, 4, 7)
    for idx in range(128):
        struct.pack_into("<I", g_mu, oa + idx * 4, idx + 1)
    for ln in range(32):
        struct.pack_into("<I", g_mu, ob + ln * 4, 100 + ln)
    for ln in range(32):
        sim_sm121_lane(ins_mu, ln, cb_mu, g_mu)
        exp = 0
        for i in range(4):
            av = (i * 32 + ln) + 1
            if ((i + ln) & 1) == 0:
                exp += av + 7
            else:
                exp += av + (100 + ln) + 7
        assert struct.unpack_from("<I", g_mu, oo + ln * 4)[0] == exp

    from host_c_compiler import DEFAULT_SKL2_HEADERS, ensure_skl2_embedded, host_c_cc
    ensure_skl2_embedded((*DEFAULT_SKL2_HEADERS, "build/skl2_dsv41_embedded.h", "build/skl2_allreduce_policy.h", "build/skl2_allreduce_embedded.h"))
    for tgt in ("build/libsparkpipe_core.a", "build/libsparkpipe_runtime.a", "build/libsparkpipe_model_common.a"):
        if not (ROOT / tgt).is_file():
            subprocess.run(["make", "-j4", tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-wave12-") as td:
        tdp = pathlib.Path(td).resolve()

        # 2. C11 ASan/UBSan probe A: #2742 SparkStageGatherParts / CudaStageAllGather & D41StageWave error check.
        p1_c = tdp / "probe_w12_tp_d41.c"
        p1_bin = tdp / "probe_w12_tp_d41"
        p1_c.write_text(
            "#include <assert.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            '#define DSV41_FLASH_CONTRACT_SHA256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"\n'
            '#include "inference/kernels/route.h"\n'
            "#define LmDenseRowOffsetsLaunch(o, r, st) SPARK_GPU_SUCCESS\n"
            '#include "sparkpipe/spark_dsv41_flash_stage_model.h"\n'
            '#include "model-families/dsv41_flash/source/dsv41_flash_stage.h"\n'
            "typedef struct MockGatherCtx { uint32_t tp_degree, last_rows, last_elems; const uint16_t *ranks[4]; } MockGatherCtx;\n"
            "static SparkStatus MockGatherRound(void *ctx, SparkDeviceQueue *q, uint32_t op, uint32_t stg, uint32_t rows, uint32_t elems, const void *loc, void *full) {\n"
            "    MockGatherCtx *mc = (MockGatherCtx *)ctx;\n"
            "    (void)q; (void)loc;\n"
            "    assert(op == SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER && stg == SPARK_STAGE_RUNNER_ROUND_ALL);\n"
            "    mc->last_rows = rows; mc->last_elems = elems;\n"
            "    uint16_t *dst = (uint16_t *)full;\n"
            "    for (uint32_t r = 0u; r < mc->tp_degree; ++r) {\n"
            "        memcpy(dst + (size_t)r * rows * elems, mc->ranks[r], (size_t)rows * elems * sizeof(uint16_t));\n"
            "    }\n"
            "    return SPARK_STATUS_OK;\n"
            "}\n"
            "int main(void) {\n"
            "    const struct { uint32_t tp, width, hidden, exp_parts; } cases[] = {\n"
            "        {4u, 18432u, 7168u, 3u}, {4u, 10240u, 7168u, 2u},\n"
            "        {4u, 8192u, 2048u, 4u}, {2u, 16384u, 2048u, 8u},\n"
            "        {4u, 8192u, 4096u, 2u}, {2u, 16384u, 4096u, 4u},\n"
            "        {2u, 8192u, 5376u, 2u}, {2u, 4096u, 2816u, 2u},\n"
            "        {2u, 6144u, 5120u, 2u}, {1u, 18432u, 7168u, 1u},\n"
            "    };\n"
            "    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i) {\n"
            "        const uint32_t p = SparkStageGatherParts(cases[i].tp, cases[i].width, cases[i].hidden);\n"
            "        assert(p == cases[i].exp_parts && cases[i].width % p == 0u);\n"
            "        if (cases[i].tp > 1u) { assert(cases[i].width / p <= cases[i].hidden); }\n"
            "    }\n"
            "    MockGatherCtx mc; memset(&mc, 0, sizeof(mc)); mc.tp_degree = 4u;\n"
            "    const uint32_t rows = 3u, width = 12u, limit = 5u;\n"
            "    uint16_t src[4][36], full[144];\n"
            "    for (uint32_t r = 0u; r < 4u; ++r) {\n"
            "        for (uint32_t j = 0u; j < rows * width; ++j) { src[r][j] = (uint16_t)(r * 1000u + j + 1u); }\n"
            "        mc.ranks[r] = src[r];\n"
            "    }\n"
            "    SparkStageRunnerServices svc; memset(&svc, 0, sizeof(svc)); svc.context = &mc; svc.round = MockGatherRound;\n"
            "    CudaStageState cs; memset(&cs, 0, sizeof(cs)); cs.services = &svc; cs.tp_degree = 4u;\n"
            "    assert(CudaStageAllGather(&cs, 0, rows, width, limit, src[0], full) == SPARK_STATUS_OK);\n"
            "    assert(mc.last_rows == 9u && mc.last_elems == 4u);\n"
            "    for (uint32_t r = 0u; r < 4u; ++r) {\n"
            "        assert(memcmp(full + r * rows * width, src[r], rows * width * sizeof(uint16_t)) == 0);\n"
            "    }\n"
            "    static D41ModelState ms; static D41Frame fr; SparkStageRunnerStep root;\n"
            "    uint32_t hseq[2] = {0u, 0u}, trb[4] = {0}, more = 0u;\n"
            "    memset(&ms, 0, sizeof(ms)); memset(&fr, 0, sizeof(fr)); memset(&root, 0, sizeof(root));\n"
            "    ms.tail_row_begin = trb; root.rows = 2u; root.host_sequence_of_row = hseq;\n"
            "    fr.root = &root; fr.wave_split = 1u;\n"
            "    assert(D41StageWave(&ms, &fr, &more) == SPARK_STATUS_INTERNAL_ERROR && fr.wave_seq == 0u);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        cc_common = [
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            "-DLM_GPU_LAUNCH_ACTIVE", "-DSPARKPIPE_SKL2_HOST_LAUNCH",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'build'}",
            f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
        ]
        subprocess.run(
            cc_common + [
                "-DDSV41_FLASH_TP_DEGREE=16u",
                f"-I{ROOT / 'modules' / 'dsv41_flash_resident_decode_stage' / 'include'}",
                f"-I{ROOT / 'model-families' / 'dsv41_flash' / 'source'}",
                f"-I{ROOT / 'model-families' / 'dsv41_flash' / 'include'}",
                str(p1_c),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(p1_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(p1_bin)], cwd=str(ROOT), check=True)

        # 3. C11 ASan/UBSan probe B: #2742 cache/ fixes + #2746 StageRunnerMeshRound VERIFY guard & 2-lane row_state/round order.
        p2_c = tdp / "probe_w12_cache_runner.c"
        p2_bin = tdp / "probe_w12_cache_runner"
        snap_dir = tdp / "snap"
        snap_dir.mkdir()
        p2_c.write_text(
            "#include <assert.h>\n"
            "#include <fcntl.h>\n"
            "#include <pthread.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <unistd.h>\n"
            '#include "sparkpipe/spark_kv_cache.h"\n'
            '#include "cache/kv_page_store.c"\n'
            '#include "cache/kv_snapshot.c"\n'
            "static uint32_t g_finish_wire = 99u, g_finish_2d = 99u, g_finish_calls = 0u;\n"
            "static uint32_t g_begin_calls = 0u, g_enq_calls = 0u;\n"
            '#include "sparkpipe/spark_tp_device_collective.h"\n'
            "static SparkStatus MockTpFinish(SparkTpDeviceCollective *c);\n"
            "static SparkStatus MockTpBegin(SparkTpDeviceCollective *c, const SparkTpDeviceCollectiveSubmission *s, uint32_t op);\n"
            "static SparkStatus MockTpEnqueue(SparkTpDeviceCollective *c, const SparkTpDeviceCollectiveSubmission *s, uint32_t op);\n"
            "#define SparkTpDeviceCollectiveFinish MockTpFinish\n"
            "#define SparkTpDeviceCollectiveBegin MockTpBegin\n"
            "#define SparkTpDeviceCollectiveEnqueue MockTpEnqueue\n"
            "#define SparkTpLaunchMeshRoundLoop W12MeshRoundLoop\n"
            "#define SparkTpLaunchMeshCopyDown W12MeshCopyDown\n"
            "#define SparkTpLaunchMeshTree W12MeshTree\n"
            "#define SparkTpLaunchMeshSeqPad W12MeshSeqPad\n"
            "#define SparkTpLaunchMeshPublish W12MeshPublish\n"
            "#define SparkTpLaunchMeshWait W12MeshWait\n"
            "#define SparkTpMeshHardwarePrepare W12MeshHwPrep\n"
            "#define SparkTpLaunchMeshHardware W12MeshHw\n"
            "#define SparkTpLaunchMeshGuard W12MeshGuard\n"
            '#include "inference/runner/stage_runner.c"\n'
            "static SparkStatus MockTpFinish(SparkTpDeviceCollective *c) {\n"
            "    (void)c; g_finish_wire = SparkTpMeshFastWireCodecAllowed(); g_finish_2d = SparkTpMeshFastTwoDAllowed();\n"
            "    g_finish_calls++; return SPARK_STATUS_OK;\n"
            "}\n"
            "static SparkStatus MockTpBegin(SparkTpDeviceCollective *c, const SparkTpDeviceCollectiveSubmission *s, uint32_t op) {\n"
            "    (void)c; (void)s; (void)op; g_begin_calls++; return SPARK_STATUS_OK;\n"
            "}\n"
            "static SparkStatus MockTpEnqueue(SparkTpDeviceCollective *c, const SparkTpDeviceCollectiveSubmission *s, uint32_t op) {\n"
            "    (void)c; (void)s; (void)op; g_enq_calls++; return SPARK_STATUS_OK;\n"
            "}\n"
            "static void *Lane0Thread(void *arg) {\n"
            "    StageRunnerLane *l0 = (StageRunnerLane *)arg;\n"
            "    uint16_t buf[8] = {0};\n"
            "    StageRunnerLaneRowState(l0, 0u, SPARK_STAGE_RUNNER_ROW_STATE_READ);\n"
            "    assert(StageRunnerLaneRound(l0, l0->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    assert(StageRunnerLaneRound(l0, l0->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    assert(StageRunnerLaneRound(l0, l0->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_ALL, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    StageRunnerLaneRowState(l0, 0u, SPARK_STAGE_RUNNER_ROW_STATE_WRITTEN);\n"
            "    assert(StageRunnerLaneRound(l0, l0->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_TO_ALL, SPARK_STAGE_RUNNER_ROUND_ALL, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    return 0;\n"
            "}\n"
            "static void *Lane1Thread(void *arg) {\n"
            "    StageRunnerLane *l1 = (StageRunnerLane *)arg;\n"
            "    uint16_t buf[8] = {0};\n"
            "    StageRunnerLaneRowState(l1, 0u, SPARK_STAGE_RUNNER_ROW_STATE_READ);\n"
            "    assert(StageRunnerLaneRound(l1, l1->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_BEGIN, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    assert(StageRunnerLaneRound(l1, l1->stream, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH, 1u, 8u, buf, buf) == SPARK_STATUS_OK);\n"
            "    return 0;\n"
            "}\n"
            "int main(int argc, char **argv) {\n"
            "    assert(argc == 2);\n"
            "    /* A. #2742: SparkKvCacheArena shared-block BlockIsParkable & RecycleBlock guards. */\n"
            "    SparkKvCacheArena arena; SparkKvCacheBlock blocks[4]; uint32_t owners[2]; uint8_t dev[64];\n"
            "    SparkKvCacheConfiguration cfg;\n"
            "    memset(&arena, 0, sizeof(arena)); memset(blocks, 0, sizeof(blocks)); memset(owners, 0, sizeof(owners)); memset(dev, 0, sizeof(dev)); memset(&cfg, 0, sizeof(cfg));\n"
            "    cfg.abi_version = SPARK_KV_CACHE_ABI_VERSION; cfg.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;\n"
            "    cfg.logical_block_count = 4u; cfg.block_token_count = 4u; cfg.resident_block_capacity = 2u;\n"
            "    cfg.layer_count = 1u; cfg.kv_head_count = 1u; cfg.head_dim = 8u; cfg.bytes_per_scalar = 1u;\n"
            "    cfg.key_block_stride_bytes = 32u; cfg.key_device_base = dev; cfg.blocks = blocks; cfg.resident_slot_logical_block_indices = owners;\n"
            "    assert(SparkKvCacheArenaInitialize(&arena, &cfg) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaSetSharedWindow(&arena, 2u, 2u) == SPARK_STATUS_OK);\n"
            "    uint32_t sh_blk = 0u;\n"
            "    assert(SparkKvCacheArenaAdoptSharedBlock(&arena, 1u, &sh_blk) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaBlockIsParkable(&arena, sh_blk) == 0u);\n"
            "    assert(SparkKvCacheArenaRecycleBlock(&arena, sh_blk) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert((blocks[sh_blk].flags & SPARK_KV_CACHE_BLOCK_FLAG_SHARED) != 0u);\n"
            "    assert(SparkKvCacheArenaFreeBlock(&arena, sh_blk) == SPARK_STATUS_OK && arena.shared_block_count == 0u);\n"
            "\n"
            "    /* B. #2742: SparkKvPageStoreListValidPages skips RESERVED (2) and WRITE_FAILED (3). */\n"
            "    SparkKvPageStore ps; SparkKvPageStoreWorker pw; uint64_t gens[10] = {0}; uint8_t vpages[10] = {0}, stg[64] = {0};\n"
            "    memset(&ps, 0, sizeof(ps)); memset(&pw, 0, sizeof(pw)); pthread_mutex_init(&pw.mutex, 0);\n"
            "    ps.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION; ps.descriptor_bytes = SPARK_KV_PAGE_STORE_BYTES;\n"
            "    ps.logical_page_capacity = 10u; ps.transfer_capacity = 2u; ps.page_bytes = 64u; ps.maximum_backing_bytes = 640u;\n"
            "    ps.file_descriptor = 0; ps.staging_address = stg; ps.staging_bytes = 64u; ps.worker_state = &pw;\n"
            "    ps.generations = gens; ps.valid_pages = vpages;\n"
            "    vpages[1] = SPARK_KV_PAGE_STORE_PAGE_VALID; vpages[2] = SPARK_KV_PAGE_STORE_PAGE_RESERVED;\n"
            "    vpages[5] = SPARK_KV_PAGE_STORE_PAGE_WRITE_FAILED; vpages[8] = SPARK_KV_PAGE_STORE_PAGE_VALID;\n"
            "    uint32_t stack_p[4] = {0}, *out_p = 0, out_cnt = 0u;\n"
            "    assert(SparkKvPageStoreListValidPages(&ps, 10u, stack_p, 4u, &out_p, &out_cnt) == SPARK_STATUS_OK);\n"
            "    assert(out_cnt == 2u && out_p[0] == 1u && out_p[1] == 8u);\n"
            "    pthread_mutex_destroy(&pw.mutex);\n"
            "\n"
            "    /* C. #2742: SparkKvSnapshotDiscard preserves pinned entry (pins > 0) and unlinks unpinned entry. */\n"
            "    SparkKvSnapshotStore ss; SparkKvLedger led; char led_path[1024];\n"
            "    memset(&ss, 0, sizeof(ss)); memset(&led, 0, sizeof(led));\n"
            "    (void)snprintf(led_path, sizeof(led_path), \"%s/ledger.bin\", argv[1]);\n"
            "    assert(SparkKvLedgerOpen(&led, led_path, 16ull << 20) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotStoreOpen(&ss, argv[1], &led, 4ull << 20) == SPARK_STATUS_OK);\n"
            "    SparkKvSnapshotKey k_pin, k_free, k_zero; uint8_t pay[16] = {1, 2, 3, 4};\n"
            "    SparkKvSnapshotSegment seg; memset(&seg, 0, sizeof(seg)); seg.kind = 1u; seg.data = pay; seg.bytes = sizeof(pay);\n"
            "    memset(&k_pin, 0, sizeof(k_pin)); memset(&k_free, 0, sizeof(k_free)); memset(&k_zero, 0, sizeof(k_zero));\n"
            "    k_pin.identity_sha256[0] = 0x11u; k_pin.token_count = 4u; k_pin.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    k_free.identity_sha256[0] = 0x22u; k_free.token_count = 8u; k_free.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    assert(SparkKvSnapshotStoreFile(&ss, &k_pin, &k_zero, &seg, 1u, 100u) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotStoreFile(&ss, &k_free, &k_zero, &seg, 1u, 100u) == SPARK_STATUS_OK);\n"
            "    SparkKvSnapshotRuntime *rt = SparkKvSnapshotRuntimeOf(&ss);\n"
            "    uint32_t idx_pin = SparkKvSnapshotIndexFind(rt, &k_pin);\n"
            "    assert(idx_pin != SPARK_KV_SNAPSHOT_NO_ENTRY);\n"
            "    rt->entries[idx_pin].pins = 1u;\n"
            "    SparkKvSnapshotDiscard(&ss, &k_pin);\n"
            "    SparkKvSnapshotDiscard(&ss, &k_free);\n"
            "    assert(SparkKvSnapshotContains(&ss, &k_pin) == 1u && SparkKvSnapshotContains(&ss, &k_free) == 0u);\n"
            "    rt->entries[idx_pin].pins = 0u;\n"
            "    SparkKvSnapshotStoreClose(&ss);\n"
            "    SparkKvLedgerClose(&led);\n"
            "\n"
            "    /* D. #2746 item 1: StageRunnerMeshRound ROUND_FINISH enforces allow_wire=0 & allow_2d=0 under VERIFY. */\n"
            "    static SparkStageRunnerState srs; uint16_t dbuf[8] = {0};\n"
            "    memset(&srs, 0, sizeof(srs)); srs.device_collective_created = 1; srs.tp_degree = 4u; srs.geometry.hidden = 128u;\n"
            "    (void)SparkTpMeshFastSetWireCodecAllowed(1u); (void)SparkTpMeshFastSetTwoDAllowed(1u);\n"
            "    assert(StageRunnerMeshRound(&srs, SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL | SPARK_STAGE_RUNNER_DISPATCH_FLAG_VERIFY,\n"
            "        0, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_GATHER, SPARK_STAGE_RUNNER_ROUND_FINISH, 2u, 128u, dbuf, dbuf) == SPARK_STATUS_OK);\n"
            "    assert(g_finish_calls == 1u && g_finish_wire == 0u && g_finish_2d == 0u);\n"
            "    assert(SparkTpMeshFastWireCodecAllowed() == 1u && SparkTpMeshFastTwoDAllowed() == 1u);\n"
            "    assert(StageRunnerMeshRound(&srs, SPARK_STAGE_RUNNER_DISPATCH_FLAG_PREFILL,\n"
            "        0, SPARK_TP_DEVICE_COLLECTIVE_OPERATION_ALL_REDUCE_SUM_BF16, SPARK_STAGE_RUNNER_ROUND_FINISH, 2u, 128u, dbuf, dbuf) == SPARK_STATUS_OK);\n"
            "    assert(g_finish_calls == 2u && g_finish_2d == 0u && SparkTpMeshFastTwoDAllowed() == 1u);\n"
            "    SparkStageRunner r_elig; SparkStageRunnerModelInterface mi_elig; memset(&r_elig, 0, sizeof(r_elig)); memset(&mi_elig, 0, sizeof(mi_elig));\n"
            "    r_elig.owns_embedding = 1u; r_elig.owns_final_head = 1u;\n"
            "    srs.programs = 1u; srs.graph_max_active = 4u; srs.resident = 1u; srs.device_collective_deferred = 1u; srs.head_weight = dbuf; srs.model_interface = &mi_elig;\n"
            "    assert(StageRunnerGraphEligible(&srs, &r_elig, 1u, 1u, 1u, 1u, 0u, 0u) == 1u);\n"
            "    assert(StageRunnerGraphEligible(&srs, &r_elig, 1u, 1u, 1u, 1u, 0u, 1u) == 0u);\n"
            "    assert(StageRunnerGraphEligible(&srs, &r_elig, 1u, 8u, 8u, 1u, 0u, 1u) == 0u);\n"
            "\n"
            "    /* E. #2746 item 2: 2-lane StageRunnerLaneRowState(READ) before ROUND_BEGIN completes without deadlock. */\n"
            "    pthread_mutex_init(&srs.lanes.lock, 0); pthread_cond_init(&srs.lanes.wake, 0);\n"
            "    assert(SparkGpuStreamCreateWithPriority(&srs.stream, SPARK_GPU_STREAM_NON_BLOCKING, 0) == SPARK_GPU_SUCCESS);\n"
            "    for (uint32_t li = 0u; li < 2u; ++li) {\n"
            "        srs.lanes.lane[li].state = &srs; srs.lanes.lane[li].index = li;\n"
            "        assert(SparkGpuStreamCreateWithPriority(&srs.lanes.lane[li].stream, SPARK_GPU_STREAM_NON_BLOCKING, 0) == SPARK_GPU_SUCCESS);\n"
            "        assert(SparkGpuEventCreateWithFlags(&srs.lanes.lane[li].ready, SPARK_GPU_EVENT_DISABLE_TIMING) == SPARK_GPU_SUCCESS);\n"
            "        assert(SparkGpuEventCreateWithFlags(&srs.lanes.lane[li].landed, SPARK_GPU_EVENT_DISABLE_TIMING) == SPARK_GPU_SUCCESS);\n"
            "        for (uint32_t ei = 0u; ei < STAGE_RUNNER_LANE_EPOCH_EVENTS; ++ei) {\n"
            "            assert(SparkGpuEventCreateWithFlags(&srs.lanes.lane[li].epoch_event[ei], SPARK_GPU_EVENT_DISABLE_TIMING) == SPARK_GPU_SUCCESS);\n"
            "        }\n"
            "    }\n"
            "    pthread_t t0, t1;\n"
            "    assert(pthread_create(&t1, 0, Lane1Thread, &srs.lanes.lane[1]) == 0);\n"
            "    assert(pthread_create(&t0, 0, Lane0Thread, &srs.lanes.lane[0]) == 0);\n"
            "    assert(pthread_join(t0, 0) == 0 && pthread_join(t1, 0) == 0);\n"
            "    assert(srs.lanes.failed == 0u && srs.lanes.lane[0].epoch == 1u && srs.lanes.lane[1].epoch == 1u && srs.lanes.lane[1].holding == 0u);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            cc_common + [
                str(p2_c),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_runtime.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(p2_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(p2_bin), str(snap_dir)], cwd=str(ROOT), check=True)


def test_dedup_phys_bwd_pdef_and_trans_alias_regressions():
    secs_a, _ = compile_src("""
kernel[32, 32] k_trans_alias_reg(global u32* o, u32 x) {
    reg u32 c = x;
    reg u32 b = c;
    reg u32 a = b;
    c = x + 99;
    stg32(ptr_add(o, 0, 4), a);
    stg32(ptr_add(o, 1, 4), c);
}
""")
    cb_a = bytearray(0x400)
    gm_a = bytearray(256)
    struct.pack_into("<QI", cb_a, 0x380, 0, 17)
    sim_sm121_lane(secs_a[0][1], 0, cb_a, gm_a)
    got_a, got_c = struct.unpack_from("<II", gm_a, 0)
    assert (got_a, got_c) == (17, 116), f"transitive mutable alias clobbered a: got={(got_a, got_c)}"

    with tempfile.TemporaryDirectory(prefix="skl2-bwd-pdef-") as td:
        cubin = pathlib.Path(td) / "allreduce.cubin"
        res = run_skl2c([
            "--arch", "sm_121", "-o", str(cubin),
            str(SKL2_DIR / "stdlib" / "allreduce.skl2"),
            str(SKL2_DIR / "kernels" / "collective.skl2"),
            str(SKL2_DIR / "kernels" / "stage_mem.skl2"),
        ])
        assert res.returncode == 0, res.stderr
        ins = dict(cubin_code(cubin.read_bytes()))[".text.mesh_fast_2d_stage"]
        found = 0
        for idx, (lo, _) in enumerate(ins):
            if (lo & 0xFFF) == 0x986 and ((lo >> 40) & 0xFFFF) == 0x30:
                prev_offs = [((ins[j][0] >> 40) & 0xFFFF) for j in range(max(0, idx - 12), idx) if (ins[j][0] & 0xFFF) == 0x986]
                if 0x18 in prev_offs and 0x20 in prev_offs and 0x28 in prev_offs:
                    found += 1
                    cur = (lo >> 32) & 0xFF
                    got_imm1 = False
                    no_rd_12 = {0x986, 0x97F, 0x388, 0x988, 0xFAE}
                    no_rd_16 = {0x720C, 0x780C, 0x720B, 0x780B, 0x7992, 0x7918, 0x791A, 0x79AF, 0x7948, 0x798F}
                    for j in range(idx - 1, -1, -1):
                        jlo = ins[j][0]
                        if (jlo & 0xFFF) == 0x947 or (jlo & 0xFFFF) in (0x7941, 0x7B1D):
                            break
                        if (jlo & 0xFFF) in no_rd_12 or (jlo & 0xFFFF) in no_rd_16:
                            continue
                        if ((jlo >> 16) & 0xFF) == cur:
                            if (jlo & 0xFFF) == 0x802 and ((jlo >> 32) & 0xFFFFFFFF) == 1:
                                got_imm1 = True
                                break
                            if (jlo & 0xFFF) == 0x202:
                                cur = (jlo >> 32) & 0xFF
                            else:
                                break
                    assert got_imm1, f"stale pdef in opt_dedup_phys dropped MOV R{cur}, 1 before gate+0x30 STG at pc=0x{idx * 16:x}"
        assert found >= 1, "expected mesh_gate_submit_ship gate+0x30 store in mesh_fast_2d_stage"


def test_wave13_2749_2661_2678_and_slack_hoist_regressions():
    # 1. #2749 Item 2: reorder_ops must preserve WARPSYNC.ALL (0x7948) after predicated @P0 EXIT (0x94D) before SHFL.IDX (0x7589).
    secs_ws, _ = compile_src("""
kernel[32, 32] bug_exit_warpsync(u32 n, global u32* src, global u32* dst) {
    reg u32 lane = lane_id();
    reg u32 x = ldg32_persist(ptr_add(src, lane, 4));
    if (lane >= n) { return; }
    reg u32 y = shfl_idx(x, 0);
    reg u32 m = ballot(x > 0);
    stg32(ptr_add(dst, lane, 4), y ^ m);
}
""")
    ins_ws = dict(secs_ws)[".text.bug_exit_warpsync"]
    exit_pcs = [i for i, (lo, _) in enumerate(ins_ws) if (lo & 0xFFF) == 0x94D and ((lo >> 12) & 7) != 7]
    shfl_pcs = [i for i, (lo, _) in enumerate(ins_ws) if (lo & 0xFFFF) == 0x7589]
    assert exit_pcs and shfl_pcs, f"expected @P0 EXIT and SHFL.IDX, got {exit_pcs}, {shfl_pcs}"
    ws_between = [i for i in range(exit_pcs[0] + 1, shfl_pcs[0]) if (ins_ws[i][0] & 0xFFFF) == 0x7948]
    assert ws_between, "reorder_ops stripped WARPSYNC.ALL after predicated @P0 EXIT before SHFL.IDX"

    # 2. #2749 Item 4 SASS check: hy4_multi_linear_fp8_16x64 emits 64-bit IMAD.WIDE for activation row*k_dim address.
    with tempfile.TemporaryDirectory(prefix="skl2-w13-mlin-") as td:
        cub = pathlib.Path(td) / "mlin.cubin"
        res = run_skl2c([
            "--arch", "sm_121a", "--only", "hy4_multi_linear_fp8_16x64",
            str(SKL2_DIR / "kernels" / "mma_gemm.skl2"),
            *(str(p) for p in sorted((SKL2_DIR / "stdlib").glob("*.skl2"))),
            "-o", str(cub),
        ])
        assert res.returncode == 0, res.stderr
        ins_ml = dict(cubin_code(cub.read_bytes()))[".text.hy4_multi_linear_fp8_16x64"]
        assert any((lo & 0xFFF) in (0x225, 0x825) for lo, _ in ins_ml), "expected 64-bit IMAD.WIDE in hy4_multi_linear_fp8_16x64"

    # 3. Compound fast-ALU branch folding (emit_branch_cond) + post-phys UR slack hoisting (opt_hoist_phys_slack) via SM121 SASS sim.
    secs_sh, _ = compile_src("""
kernel[32, 64] k_w13_branch_and_slack(global u32* src, global u32* dst, u32 a, u32 b, u32 c, u32 lim) {
    reg u32 acc = 0;
    if ((a < b && b < c) || (a == 7 && c > 10)) {
        for (reg u32 i = 0; i < lim; i += 1) {
            reg u32 v = ldg32_persist(ptr_add(src, i, 4));
            acc = acc + v + a + b + (c ^ 3);
        }
    } else {
        acc = 999;
    }
    stg32(dst, acc);
}
""")
    ins_sh = dict(secs_sh)[".text.k_w13_branch_and_slack"]
    gmem = bytearray(256)
    for k in range(4):
        struct.pack_into("<I", gmem, k * 4, 10 * (k + 1))
    cbank = bytearray(0x400)
    struct.pack_into("<QQIIII", cbank, 0x380, 0, 128, 7, 5, 12, 4)
    sim_sm121_lane(ins_sh, 0, cbank, gmem)
    got_t = struct.unpack_from("<I", gmem, 128)[0]
    assert got_t == sum(10 * (k + 1) + 7 + 5 + (12 ^ 3) for k in range(4)), f"compound branch true path mismatch: {got_t}"
    struct.pack_into("<QQIIII", cbank, 0x380, 0, 128, 8, 5, 9, 4)
    sim_sm121_lane(ins_sh, 0, cbank, gmem)
    assert struct.unpack_from("<I", gmem, 128)[0] == 999

    # 4. C11 ASan + UBSan probe covering #2661 (kv_cache.c) & #2678 (kv_page_store.c, kv_page_cache.c, kv_snapshot.c, prefix_cache.c).
    from host_c_compiler import host_c_cc
    with tempfile.TemporaryDirectory(prefix="skl2-w13-cache-") as td:
        tdp = pathlib.Path(td)
        snap_dir = tdp / "snap"
        snap_dir.mkdir()
        subprocess.run(
            ["make", "-s", "-j8", "build/libsparkpipe_core.a", "build/libsparkpipe_model_common.a"],
            cwd=str(ROOT), check=True,
        )
        p_c = tdp / "probe_w13_cache.c"
        p_bin = tdp / "probe_w13_cache"
        p_c.write_text(
            "#include <assert.h>\n"
            "#include <fcntl.h>\n"
            "#include <pthread.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <unistd.h>\n"
            '#include "sparkpipe/spark_kv_cache.h"\n'
            '#include "sparkpipe/spark_prefix_cache.h"\n'
            '#include "cache/kv_page_store.c"\n'
            '#include "cache/kv_page_cache.c"\n'
            '#include "cache/kv_snapshot.c"\n'
            "int main(int argc, char **argv) {\n"
            "    assert(argc == 2);\n"
            "    /* A. #2661 Items 1 & 2: MarkBlockDirty rejects SHARED; BlockIsParkable rejects retained block when evict_function == NULL. */\n"
            "    SparkKvCacheArena arena; SparkKvCacheBlock blocks[4]; uint32_t owners[2]; uint8_t dev[128];\n"
            "    SparkKvCacheConfiguration cfg;\n"
            "    memset(&arena, 0, sizeof(arena)); memset(blocks, 0, sizeof(blocks)); memset(owners, 0, sizeof(owners)); memset(dev, 0, sizeof(dev)); memset(&cfg, 0, sizeof(cfg));\n"
            "    cfg.abi_version = SPARK_KV_CACHE_ABI_VERSION; cfg.descriptor_bytes = SPARK_KV_CACHE_CONFIGURATION_DESCRIPTOR_BYTES;\n"
            "    cfg.logical_block_count = 4u; cfg.block_token_count = 4u; cfg.resident_block_capacity = 2u;\n"
            "    cfg.layer_count = 1u; cfg.kv_head_count = 1u; cfg.head_dim = 8u; cfg.bytes_per_scalar = 1u;\n"
            "    cfg.key_block_stride_bytes = 32u; cfg.key_device_base = dev; cfg.blocks = blocks; cfg.resident_slot_logical_block_indices = owners;\n"
            "    assert(SparkKvCacheArenaInitialize(&arena, &cfg) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaSetSharedWindow(&arena, 2u, 2u) == SPARK_STATUS_OK);\n"
            "    uint32_t sh_blk = 0u, r_blk = 0u;\n"
            "    assert(SparkKvCacheArenaAdoptSharedBlock(&arena, 1u, &sh_blk) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaMarkBlockDirty(&arena, sh_blk) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert((blocks[sh_blk].flags & SPARK_KV_CACHE_BLOCK_FLAG_DIRTY) == 0u);\n"
            "    assert(SparkKvCacheArenaAcquireBlock(&arena, &r_blk) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaRetainBlock(&arena, r_blk) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaMarkBlockResident(&arena, r_blk) == SPARK_STATUS_OK);\n"
            "    assert(arena.evict_function == 0 && blocks[r_blk].reference_count == 1u);\n"
            "    assert(SparkKvCacheArenaParkResidentBlock(&arena, r_blk) == SPARK_STATUS_BUSY);\n"
            "    assert(SparkKvCacheArenaBlockIsParkable(&arena, r_blk) == 0u);\n"
            "    assert(SparkKvCacheArenaReleaseBlockReference(&arena, r_blk) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvCacheArenaBlockIsParkable(&arena, r_blk) == 1u);\n"
            "\n"
            "    /* B. #2661 Item 3: EstimateCapacity clamps contexts_per_rank >= 2^32 to UINT32_MAX & catches overflow; ArenaInitialize rejects 2^64->0 stride wrap. */\n"
            "    SparkKvCacheCapacityRequest creq; SparkKvCacheCapacityEstimate cest;\n"
            "    memset(&creq, 0, sizeof(creq)); memset(&cest, 0, sizeof(cest));\n"
            "    creq.abi_version = SPARK_KV_CACHE_ABI_VERSION; creq.descriptor_bytes = SPARK_KV_CACHE_CAPACITY_REQUEST_DESCRIPTOR_BYTES;\n"
            "    creq.layout = SPARK_KV_CACHE_LAYOUT_COMPRESSED_KEY_VALUE;\n"
            "    creq.context_token_count = 1u; creq.block_token_count = 1u; creq.layer_count = 1u; creq.compressed_dimension = 6u; creq.position_dimension = 2u; creq.bytes_per_scalar = 2u;\n"
            "    creq.cache_bytes_per_rank = 64ull << 30;\n"
            "    assert(SparkKvCacheEstimateCapacity(&creq, &cest) == SPARK_STATUS_OK);\n"
            "    assert(cest.contexts_per_rank == UINT32_MAX && cest.unused_cache_bytes_per_rank == 16ull);\n"
            "    creq.layout = SPARK_KV_CACHE_LAYOUT_FULL_KEY_VALUE; creq.head_count = UINT32_MAX; creq.query_key_head_dimension = UINT32_MAX; creq.value_head_dimension = 1u; creq.bytes_per_scalar = UINT32_MAX;\n"
            "    assert(SparkKvCacheEstimateCapacity(&creq, &cest) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    SparkKvCacheConfiguration bad_cfg = cfg; SparkKvCacheArena bad_arena;\n"
            "    bad_cfg.key_block_stride_bytes = 0u; bad_cfg.value_block_stride_bytes = 0u;\n"
            "    bad_cfg.block_token_count = 256u; bad_cfg.layer_count = 256u; bad_cfg.kv_head_count = 1u << 24; bad_cfg.head_dim = 1u << 23; bad_cfg.bytes_per_scalar = 2u;\n"
            "    assert(SparkKvCacheArenaInitialize(&bad_arena, &bad_cfg) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "\n"
            "    /* C. #2678 Items 1 & 3: ListValidPages rejects NULL/unvalidated store; Supersede checks generation & clears READ_BUFFER jobs. */\n"
            "    uint32_t sp_buf[4] = {0}, *sp_out = 0, sp_cnt = 99u;\n"
            "    SparkKvPageStore zps; memset(&zps, 0, sizeof(zps));\n"
            "    assert(SparkKvPageStoreListValidPages(0, 4u, sp_buf, 4u, &sp_out, &sp_cnt) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    assert(SparkKvPageStoreListValidPages(&zps, 4u, sp_buf, 4u, &sp_out, &sp_cnt) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    SparkKvPageStore ps; SparkKvPageStoreWorker pw; SparkKvPageStoreJob jobs[2];\n"
            "    uint64_t gens[4] = {0}; uint8_t vpages[4] = {0}, stg[64] = {0}, recl[4] = {0};\n"
            "    uint32_t bslots[4] = {0u, 1u, SPARK_KV_CACHE_NO_BLOCK, SPARK_KV_CACHE_NO_BLOCK}, lpages[4] = {0u, 1u, SPARK_KV_CACHE_NO_BLOCK, SPARK_KV_CACHE_NO_BLOCK};\n"
            "    memset(&ps, 0, sizeof(ps)); memset(&pw, 0, sizeof(pw)); memset(jobs, 0, sizeof(jobs));\n"
            "    pthread_mutex_init(&pw.mutex, 0); pthread_cond_init(&pw.condition, 0);\n"
            "    pw.jobs = jobs; pw.backing_slot_capacity = 4u; pw.backing_slots_by_logical_page = bslots; pw.logical_pages_by_backing_slot = lpages; pw.slot_reclaim_pending = recl;\n"
            "    ps.abi_version = SPARK_KV_PAGE_STORE_ABI_VERSION; ps.descriptor_bytes = SPARK_KV_PAGE_STORE_BYTES;\n"
            "    ps.logical_page_capacity = 4u; ps.transfer_capacity = 2u; ps.page_bytes = 64u; ps.maximum_backing_bytes = 256u;\n"
            "    ps.file_descriptor = 0; ps.flags = 0u; ps.backing_page_count = 2u;\n"
            "    ps.staging_address = stg; ps.staging_bytes = 64u; ps.worker_state = &pw; ps.generations = gens; ps.valid_pages = vpages; pw.store = &ps;\n"
            "    pw.mapped_base = stg; pw.mapped_bytes = 256u;\n"
            "    vpages[1] = SPARK_KV_PAGE_STORE_PAGE_VALID; gens[1] = 2u;\n"
            "    jobs[0].state = SPARK_KV_PAGE_STORE_JOB_QUEUED; jobs[0].direction = SPARK_KV_PAGE_STORE_COPY_HOST_TO_DEVICE;\n"
            "    jobs[0].read_kind = SPARK_KV_PAGE_STORE_READ_BUFFER; jobs[0].logical_page_index = 1u; jobs[0].generation = 2u;\n"
            "    assert(SparkKvPageStoreSupersede(&ps, 1u, 1u) == SPARK_STATUS_OK && jobs[0].state == SPARK_KV_PAGE_STORE_JOB_QUEUED);\n"
            "    assert(SparkKvPageStoreInvalidate(&ps, 1u, 2u) == SPARK_STATUS_BUSY);\n"
            "    assert(SparkKvPageStoreSupersede(&ps, 1u, 2u) == SPARK_STATUS_OK && jobs[0].state == SPARK_KV_PAGE_STORE_JOB_FREE);\n"
            "    assert(SparkKvPageStoreInvalidate(&ps, 1u, 2u) == SPARK_STATUS_OK && SparkKvPageStoreReleaseIdle(&ps, 1u, 2u) == SPARK_STATUS_NOT_FOUND);\n"
            "    pthread_cond_destroy(&pw.condition); pthread_mutex_destroy(&pw.mutex);\n"
            "\n"
            "    /* D. #2678 Item 2: SparkKvPageCacheAppendStateEntry handles *capacity == 0 without ASan overflow & rejects >UINT32_MAX growth. */\n"
            "    uint32_t *se_ptr = 0, se_cnt = 0u, se_cap = 0u;\n"
            "    assert(SparkKvPageCacheAppendStateEntry(&se_ptr, &se_cnt, &se_cap, 0, 77u) == SPARK_STATUS_OK);\n"
            "    assert(se_ptr != 0 && se_cap == 256u && se_cnt == 1u && se_ptr[0] == 77u);\n"
            "    free(se_ptr);\n"
            "    uint32_t se_stk[1] = {0}; se_ptr = se_stk; se_cnt = 0x80000001u; se_cap = 0x80000001u;\n"
            "    assert(SparkKvPageCacheAppendStateEntry(&se_ptr, &se_cnt, &se_cap, se_stk, 1u) == SPARK_STATUS_CAPACITY_EXCEEDED);\n"
            "\n"
            "    /* E. #2678 Item 4: SparkKvSnapshotDiscard publishes updated bytes to SparkKvLedger; ScanShard deduplicates crash-window duplicate key. */\n"
            "    SparkKvSnapshotStore ss; SparkKvLedger led; SparkKvLedgerUsage luse; char led_path[1024], p_a[1024], p_b[1024];\n"
            "    memset(&ss, 0, sizeof(ss)); memset(&led, 0, sizeof(led)); memset(&luse, 0, sizeof(luse));\n"
            "    (void)snprintf(led_path, sizeof(led_path), \"%s/ledger.bin\", argv[1]);\n"
            "    assert(SparkKvLedgerOpen(&led, led_path, 16ull << 20) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotStoreOpen(&ss, argv[1], &led, 4ull << 20) == SPARK_STATUS_OK);\n"
            "    SparkKvSnapshotKey k_cor, k_dup, p_zero, p_alt; uint8_t pay[32] = {9, 8, 7, 6};\n"
            "    SparkKvSnapshotSegment seg; memset(&seg, 0, sizeof(seg)); seg.kind = 1u; seg.data = pay; seg.bytes = sizeof(pay);\n"
            "    memset(&k_cor, 0, sizeof(k_cor)); memset(&k_dup, 0, sizeof(k_dup)); memset(&p_zero, 0, sizeof(p_zero)); memset(&p_alt, 0, sizeof(p_alt));\n"
            "    k_cor.identity_sha256[0] = 0x41u; k_cor.token_count = 4u; k_cor.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    assert(SparkKvSnapshotStoreFile(&ss, &k_cor, &p_zero, &seg, 1u, 100u) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvLedgerSample(&led, &luse) == SPARK_STATUS_OK && luse.snapshot_bytes > 0u && luse.snapshot_bytes == ss.used_bytes);\n"
            "    SparkKvSnapshotDiscard(&ss, &k_cor);\n"
            "    assert(SparkKvLedgerSample(&led, &luse) == SPARK_STATUS_OK && ss.used_bytes == 0u && luse.snapshot_bytes == 0u);\n"
            "    k_dup.identity_sha256[0] = 0x52u; k_dup.token_count = 8u; k_dup.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    p_alt.identity_sha256[0] = 0x11u; p_alt.token_count = 4u; p_alt.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    assert(SparkKvSnapshotStoreFile(&ss, &k_dup, &p_zero, &seg, 1u, 100u) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotPath(&ss, &k_dup, &p_zero, p_a, sizeof(p_a)) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotPath(&ss, &k_dup, &p_alt, p_b, sizeof(p_b)) == SPARK_STATUS_OK);\n"
            "    FILE *fa = fopen(p_a, \"rb\"), *fb = fopen(p_b, \"wb\"); uint8_t fbuf[4096]; size_t fn;\n"
            "    assert(fa != 0 && fb != 0);\n"
            "    while ((fn = fread(fbuf, 1u, sizeof(fbuf), fa)) > 0u) { assert(fwrite(fbuf, 1u, fn, fb) == fn); }\n"
            "    fclose(fa); fclose(fb);\n"
            "    SparkKvSnapshotStoreClose(&ss);\n"
            "    memset(&ss, 0, sizeof(ss));\n"
            "    assert(SparkKvSnapshotStoreOpen(&ss, argv[1], &led, 4ull << 20) == SPARK_STATUS_OK);\n"
            "    assert(ss.file_count == 1u && SparkKvSnapshotStored(&ss, &k_dup) == 1u);\n"
            "    assert(SparkKvSnapshotRemove(&ss, &k_dup) == SPARK_STATUS_OK && SparkKvSnapshotStored(&ss, &k_dup) == 0u);\n"
            "    SparkKvSnapshotStoreClose(&ss);\n"
            "    SparkKvLedgerClose(&led);\n"
            "\n"
            "    /* F. #2678 Item 5: SparkPrefixCacheExportCommitted rejects unvalidated zeroed SparkPrefixCache without dereferencing NULL entries. */\n"
            "    SparkPrefixCache zpc; SparkPrefixCacheCommittedRecord precs[4]; uint32_t pcnt = 99u;\n"
            "    memset(&zpc, 0, sizeof(zpc)); zpc.entry_count = 16u; zpc.inserted_block_count = 4u;\n"
            "    assert(SparkPrefixCacheExportCommitted(&zpc, precs, 4u, &pcnt) == SPARK_STATUS_INVALID_ARGUMENT);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'tests' / 'cuda_stub'}",
                f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                str(p_c),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(p_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(p_bin), str(snap_dir)], cwd=str(ROOT), check=True)


def test_wave14_2753_2654_2657_and_codegen_regressions():
    # 1. #2753 Item 1: verify_smem_war catches dynamic unbounded cross-warp SMEM reads followed by STS / LDGSTS without barrier().
    expect_error("""
kernel[64, 32] bug_dyn_war_sts(global u32* idx, global u32* out) {
    shared u32 s[64];
    reg u32 tid = tid_x();
    sts32(s, tid, tid + 1);
    barrier();
    reg u32 v = lds32(s, ldg32_persist(ptr_add(idx, tid, 4)));
    sts32(s, tid, 99);
    stg32(ptr_add(out, tid, 4), v);
}
""", "E_SMEM_WAR")

    expect_error("""
kernel[64, 32] bug_dyn_war_ldgsts(global u32* idx, global u32* src, global u32* out) {
    shared u32 s[256];
    reg u32 tid = tid_x();
    sts32(s, tid, tid + 1);
    barrier();
    reg u32 v = lds32(s, ldg32_persist(ptr_add(idx, tid, 4)));
    ldgsts128_z(smem_base(s) + (tid << 4), ptr_add(src, tid, 16), 1);
    stg32(ptr_add(out, tid, 4), v);
}
""", "E_SMEM_WAR")

    # 2. opt_hoist_before_acqbulk (<64-reg @pdl LDC/S2R hoist) + nested-if && try_pred_load_if (@Pn LDG without BSSY) + op_commute_reuse.
    secs_pl, _ = compile_src("""
@pdl kernel[64, 48] k_w14_pdl_pred_load_reuse(global u32* src, global f32* dst, u32 lim, u32 flag, f32 bias) {
    acqbulk();
    reg u32 tid = tid_x();
    reg u32 v = 77;
    if (tid < lim) {
        if (flag != 0) {
            v = ldg32_persist(ptr_add(src, tid, 4));
        }
    }
    reg f32 fv = u32_to_f32(v);
    reg f32 a = bias + fv;
    reg f32 b = maxf(bias, fv);
    stg32(ptr_add(dst, tid, 4), f32_as_u32(a + b));
    preexit();
}
""")
    ins_pl = dict(secs_pl)[".text.k_w14_pdl_pred_load_reuse"]
    acq_pcs = [i for i, (lo, _) in enumerate(ins_pl) if (lo & 0xFFFF) == 0x782E]
    assert acq_pcs and acq_pcs[0] >= 2, f"expected LDC/S2R hoisted before ACQBULK in <64-reg @pdl kernel, acq_pcs={acq_pcs}"
    bssy_pcs = [i for i, (lo, _) in enumerate(ins_pl) if (lo & 0xFFF) == 0x945]
    pred_ldg_pcs = [i for i, (lo, _) in enumerate(ins_pl) if (lo & 0xFFF) == 0x981 and ((lo >> 12) & 7) != 7]
    assert not bssy_pcs and len(pred_ldg_pcs) == 1, f"expected predicated @Pn LDG without BSSY, got bssy={bssy_pcs}, pred_ldg={pred_ldg_pcs}"

    gmem_pl = bytearray(128)
    for k in range(3):
        struct.pack_into("<I", gmem_pl, k * 4, 100 + k * 10)
    cb_pl = bytearray(0x400)
    struct.pack_into("<QQIIf", cb_pl, 0x380, 0, 64, 3, 1, 5.0)
    for ln in (0, 2, 3, 15):
        sim_sm121_lane(ins_pl, ln, cb_pl, gmem_pl)
    for ln, exp_v in ((0, 100.0), (2, 120.0), (3, 77.0), (15, 77.0)):
        got_f = struct.unpack_from("<f", gmem_pl, 64 + ln * 4)[0]
        assert abs(got_f - ((5.0 + exp_v) + max(5.0, exp_v))) < 1e-5, f"lane {ln} mismatch: {got_f}"

    # 3. C11 ASan + UBSan probe covering #2657 (kv_snapshot_purge.c & kv_ledger.c) and #2654 (stage_kv_binding.c).
    from host_c_compiler import host_c_cc
    with tempfile.TemporaryDirectory(prefix="skl2-w14-c11-") as td:
        tdp = pathlib.Path(td)
        snap_dir = tdp / "snap"
        snap_dir.mkdir()
        subprocess.run(
            ["make", "-s", "-j8", "build/libsparkpipe_core.a", "build/libsparkpipe_model_common.a"],
            cwd=str(ROOT), check=True,
        )
        p_c = tdp / "probe_w14_c11.c"
        p_bin = tdp / "probe_w14_c11"
        p_c.write_text(
            "#include <assert.h>\n"
            "#include <limits.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <sys/stat.h>\n"
            "#include <unistd.h>\n"
            '#include "cache/kv_ledger.c"\n'
            '#include "cache/kv_snapshot.c"\n'
            '#include "cache/kv_snapshot_purge.c"\n'
            '#include "runtime/stage_kv_binding.c"\n'
            "static uint64_t stub_own_bytes(void *ctx) { return *(uint64_t *)ctx; }\n"
            "static uint64_t stub_own_oldest(void *ctx) { (void)ctx; return SPARK_KV_LEDGER_NO_OLDEST; }\n"
            "static uint32_t *g_pub_held_p = 0; static uint32_t g_pub_copy_calls = 0u;\n"
            "static SparkStatus stub_rec_copy(void *ctx, uint32_t dir, uint32_t slot, void *buf, uint64_t bytes, SparkDeviceQueue *q) {\n"
            "    (void)ctx; (void)q; assert(dir == SPARK_STAGE_KV_RECURRENT_TO_BUFFER && slot == 0u);\n"
            "    assert(g_pub_held_p != 0 && g_pub_held_p[0] == SPARK_KV_CACHE_NO_BLOCK);\n"
            "    memset(buf, 0xBB, (size_t)bytes); g_pub_copy_calls++; return SPARK_STATUS_OK;\n"
            "}\n"
            "int main(int argc, char **argv) {\n"
            "    assert(argc == 2);\n"
            "    /* A. #2657: ProcessStart sign-wrap guard, PurgeOldest oldest_used_seconds preservation when freed==0, and MakeRoom deadline/no-spin. */\n"
            "    assert(SparkKvLedgerProcessStart(0u) == 0u);\n"
            "    assert(SparkKvLedgerProcessStart(0xFFFFFFFFu) == 0u);\n"
            "    assert(SparkKvLedgerProcessStart((uint32_t)INT_MAX + 1u) == 0u);\n"
            "    assert(SparkKvLedgerProcessStart((uint32_t)getpid()) != 0u);\n"
            "    SparkKvLedger led; SparkKvSnapshotStore ss; char led_p[1024], back_p[1024], f_p[1024], sh_p[1024];\n"
            "    memset(&led, 0, sizeof(led)); memset(&ss, 0, sizeof(ss));\n"
            "    (void)snprintf(led_p, sizeof(led_p), \"%s/ledger.bin\", argv[1]);\n"
            "    (void)snprintf(back_p, sizeof(back_p), \"%s/backing\", argv[1]);\n"
            "    assert(mkdir(back_p, 0700) == 0);\n"
            "    assert(SparkKvLedgerOpen(&led, led_p, 16384u) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotStoreOpen(&ss, argv[1], &led, 16384u) == SPARK_STATUS_OK);\n"
            "    SparkKvSnapshotKey k0, pz; uint8_t pay[64] = {1, 2, 3, 4};\n"
            "    SparkKvSnapshotSegment seg; memset(&seg, 0, sizeof(seg)); seg.kind = 1u; seg.data = pay; seg.bytes = sizeof(pay);\n"
            "    memset(&k0, 0, sizeof(k0)); memset(&pz, 0, sizeof(pz));\n"
            "    k0.identity_sha256[0] = 0xABu; k0.token_count = 4u; k0.file_kind = SPARK_KV_SNAPSHOT_FILE_PAGES;\n"
            "    assert(SparkKvSnapshotStoreFile(&ss, &k0, &pz, &seg, 1u, 100u) == SPARK_STATUS_OK);\n"
            "    assert(SparkKvSnapshotPath(&ss, &k0, &pz, f_p, sizeof(f_p)) == SPARK_STATUS_OK);\n"
            "    SparkKvSnapshotStoreClose(&ss);\n"
            "    uint64_t freed = 99u;\n"
            "    assert(SparkKvSnapshotPurgeOldest(&led, argv[1], 0u, &freed) == SPARK_STATUS_OK && freed == 0u);\n"
            "    uint32_t snap_slot = SparkKvLedgerFind(led.file, SPARK_KV_LEDGER_KIND_SNAPSHOT, argv[1]);\n"
            "    assert(snap_slot != SPARK_KV_LEDGER_NO_SLOT);\n"
            "    assert(led.file->slots[snap_slot].bytes > 0u && led.file->slots[snap_slot].oldest_used_seconds != SPARK_KV_LEDGER_NO_OLDEST);\n"
            "    if (geteuid() != 0) {\n"
            "        char *slash = strrchr(f_p, '/'); assert(slash != 0);\n"
            "        size_t sh_len = (size_t)(slash - f_p); memcpy(sh_p, f_p, sh_len); sh_p[sh_len] = '\\0';\n"
            "        assert(chmod(sh_p, 0500) == 0);\n"
            "        uint32_t bslot = 0u; uint64_t own_b = 0u;\n"
            "        assert(SparkKvLedgerJoin(&led, SPARK_KV_LEDGER_KIND_BACKING, back_p, &bslot) == SPARK_STATUS_OK);\n"
            "        assert(SparkKvLedgerMakeRoom(&led, bslot, 12288u, 1000ull, 0, &own_b, stub_own_bytes, stub_own_oldest) == SPARK_STATUS_CAPACITY_EXCEEDED);\n"
            "        assert(led.file->slots[snap_slot].oldest_used_seconds != SPARK_KV_LEDGER_NO_OLDEST);\n"
            "        assert(SparkKvLedgerMakeRoom(&led, bslot, 32768u, UINT64_MAX, 0, &own_b, stub_own_bytes, stub_own_oldest) == SPARK_STATUS_CAPACITY_EXCEEDED);\n"
            "        SparkKvLedgerLeave(&led, bslot);\n"
            "        assert(chmod(sh_p, 0700) == 0);\n"
            "    }\n"
            "    SparkKvLedgerClose(&led);\n"
            "\n"
            "    /* B. #2654: SparkStageKvReclaimAllStaged preserves in-use staged_map slots & FinishCaptureLocked rejects raced reset_generation. */\n"
            "    SparkStageKvBinding bnd; memset(&bnd, 0, sizeof(bnd));\n"
            "    size_t stride = 4096u;\n"
            "    uint8_t *smap = (uint8_t *)mmap(0, stride * 2u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);\n"
            "    assert(smap != MAP_FAILED);\n"
            "    memset(smap, 0xA5, stride); memset(smap + stride, 0x5A, stride);\n"
            "    uint32_t in_use[2] = {1u, 0u}, held_p[2] = {7u, 9u};\n"
            "    uint8_t in_map[2] = {1u, 1u}, sflags[2] = {SPARK_STAGE_KV_LANE_STATE_CAPTURED, 0u};\n"
            "    bnd.resident_sequence_capacity = 2u; bnd.staged_map = smap; bnd.staged_slot_stride = stride; bnd.staged_map_bytes = stride * 2u;\n"
            "    bnd.lane_state_in_use = in_use; bnd.lane_staged_in_map = in_map; bnd.lane_held_pages = held_p; bnd.lane_state_flags = sflags;\n"
            "    SparkStageKvReclaimAllStaged(&bnd);\n"
            "    assert(in_map[0] == 1u && held_p[0] == 7u && smap[0] == 0xA5u && smap[stride - 1u] == 0xA5u);\n"
            "    assert(in_map[1] == 0u && held_p[1] == SPARK_KV_CACHE_NO_BLOCK);\n"
            "    bnd.reset_generation = 2u;\n"
            "    uint32_t dslots[1] = {0u}; SparkStatus cstat = SPARK_STATUS_OK;\n"
            "    SparkStageKvFinishCaptureLocked(&bnd, 1u, dslots, 1u, 1u, 0, 0u, 0u, &cstat);\n"
            "    assert(cstat == SPARK_STATUS_VALIDATION_FAILED && in_use[0] == 0u && in_map[0] == 0u && held_p[0] == SPARK_KV_CACHE_NO_BLOCK && sflags[0] == 0u);\n"
            "    /* C. P0-A: SparkStageKvBindingPublishStates forgets held lane before TO_BUFFER overwrites lane_state_slots on STATELESS|STAGED publish. */\n"
            "    uint8_t lbuf[64]; memset(lbuf, 0x74, sizeof(lbuf));\n"
            "    SparkDeviceBuffer lslots[2]; memset(lslots, 0, sizeof(lslots));\n"
            "    lslots[0].host = lbuf; lslots[0].device = (uintptr_t)lbuf;\n"
            "    uint64_t use_ep[2] = {0u, 0u}, stg_gen[2] = {0u, 0u}, stg_seq[2] = {0u, 0u};\n"
            "    uint32_t stg_pg[2] = {SPARK_KV_CACHE_NO_BLOCK, SPARK_KV_CACHE_NO_BLOCK};\n"
            "    SparkKvLaneTransaction tx_lanes[2]; memset(tx_lanes, 0, sizeof(tx_lanes));\n"
            "    tx_lanes[0].lane.flags = SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_PUBLISH | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STATELESS | SPARK_MODEL_DRIVER_CACHE_LANE_FLAG_STAGED;\n"
            "    SparkKvPageCacheSequence pc_seqs[2]; memset(pc_seqs, 0, sizeof(pc_seqs));\n"
            "    bnd.lane_state_slots = lslots; bnd.lane_state_use_epoch = use_ep; bnd.lane_staged_pages = stg_pg;\n"
            "    bnd.lane_staged_generations = stg_gen; bnd.lane_staged_sequences = stg_seq;\n"
            "    bnd.lanes = tx_lanes; bnd.page_cache.sequences = pc_seqs;\n"
            "    bnd.recurrent.lane_bytes = sizeof(lbuf); bnd.recurrent.copy = stub_rec_copy;\n"
            "    assert(pthread_mutex_init(&bnd.mutex, 0) == 0); bnd.mutex_initialized = 1u;\n"
            "    held_p[0] = 7u; in_map[0] = 1u; g_pub_held_p = held_p; g_pub_copy_calls = 0u;\n"
            "    uint64_t lock_held = 0u; assert(SparkStageKvBindingLock(&bnd, &lock_held) == SPARK_STATUS_OK);\n"
            "    (void)SparkStageKvBindingPublishStates(&bnd, dslots, 1u, &lock_held);\n"
            "    SparkStageKvBindingUnlock(&bnd, SPARK_STAGE_KV_LOCK_SITE_PUBLISH, lock_held);\n"
            "    assert(g_pub_copy_calls == 1u && lbuf[0] == 0xBBu && held_p[0] == SPARK_KV_CACHE_NO_BLOCK && in_map[0] == 0u);\n"
            "    (void)pthread_mutex_destroy(&bnd.mutex);\n"
            "    munmap(smap, stride * 2u);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
                f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'tests' / 'cuda_stub'}",
                f"-I{ROOT / 'model-families' / 'common' / 'include'}",
                str(p_c),
                str(ROOT / "runtime" / "kv_device_copy.c"),
                str(ROOT / "runtime" / "stage_module_claims.c"),
                str(ROOT / "runtime" / "device" / "device.c"),
                str(ROOT / "runtime" / "device" / "program.c"),
                str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
                str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
                str(ROOT / "build" / "libsparkpipe_model_common.a"),
                str(ROOT / "build" / "libsparkpipe_core.a"),
                "-ldl", "-lm", "-o", str(p_bin),
            ],
            cwd=str(ROOT), check=True,
        )
        subprocess.run([str(p_bin), str(snap_dir)], cwd=str(ROOT), check=True)


def test_fmnmx_pipe_stall_and_fadd_abs_commute_regressions():
    src = """
kernel[32, 32] fmnmx_cross_pipe(global f32* dst, f32 a, f32 b, f32 c) {
    reg f32 m = maxf(a, b);
    reg f32 s = m + c;
    reg f32 n = minf(s, c);
    reg f32 p = fma(n, a, b);
    reg f32 w = warp_max(p);
    stg32(dst, f32_as_u32(w - c));
}
kernel[32, 32] fadd_abs_no_commute(global f32* dst, f32 a, f32 b, f32 c) {
    reg f32 x = b * c;
    reg f32 y = fabsf(a) + b;
    stg32(dst, f32_as_u32(x + y + c));
}
"""
    secs, _ = compile_src(src)
    by_name = {k.replace(".text.", ""): v for k, v in secs}
    insns = by_name["fmnmx_cross_pipe"]
    fmnmx_idxs = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFFF) == 0x7209]
    assert len(fmnmx_idxs) >= 3, f"expected >=3 FMNMX ops, got {len(fmnmx_idxs)}"
    fp_opcs = {0x220, 0x820, 0x221, 0x421, 0x223, 0x823}
    checked = 0
    for fi in fmnmx_idxs:
        rd = (insns[fi][0] >> 16) & 0xFF
        cyc = (insns[fi][1] >> 41) & 0xF
        for j in range(fi + 1, len(insns)):
            lo, hi = insns[j]
            opc12 = lo & 0xFFF
            if opc12 in fp_opcs:
                ra = (lo >> 24) & 0xFF
                rb = (lo >> 32) & 0xFF if opc12 in {0x220, 0x221, 0x223} else 255
                rc = hi & 0xFF if opc12 in {0x223, 0x823} else 255
                if rd in (ra, rb, rc):
                    assert cyc >= 5, f"FMNMX->{hex(opc12)} cross-pipe RAW stall must be >=5 cycles, got {cyc} at insns {fi}->{j}"
                    checked += 1
                    break
            if ((lo >> 16) & 0xFF) == rd and (lo & 0xFFF) not in {0x986, 0x97F, 0x947, 0x94D}:
                break
            cyc += (hi >> 41) & 0xF
    assert checked >= 3, f"expected >=3 checked FMNMX->FP32 edges, got {checked}"

    insns2 = by_name["fadd_abs_no_commute"]
    fadd_abs = [(lo, hi) for lo, hi in insns2 if (lo & 0xFFF) == 0x221 and ((hi >> 9) & 1) == 1]
    assert len(fadd_abs) == 1, f"expected 1 FADD with abs_a bit, got {len(fadd_abs)}"
    lo_a, _ = fadd_abs[0]
    ra_a, rb_a = (lo_a >> 24) & 0xFF, (lo_a >> 32) & 0xFF
    fmul_r = [(lo, hi) for lo, hi in insns2 if (lo & 0xFFF) == 0x220]
    assert fmul_r, "expected FMUL_R for b * c"
    b_or_c = {(fmul_r[0][0] >> 24) & 0xFF, (fmul_r[0][0] >> 32) & 0xFF}
    assert ra_a not in b_or_c and rb_a in b_or_c, f"fabsf(a)+b must keep a in ra (abs slot), got ra=R{ra_a} rb=R{rb_a} vs b*c={b_or_c}"


def test_wave15_2756_2757_2758_2761_2763_regressions():
    # 1. #2756 Item 1: f32 != and if (x) must emit IEEE-754 unordered-true FSETP.NEU (cmp_op == 13).
    secs_nan, _ = compile_src("""
kernel[32, 32] k_w15_f32_neu(global u32* out, f32 x, f32 y) {
    if (lane_id() == 0) {
        reg u32 m = 0;
        if (x != y) { m = m | 1u; }
        if (x != x) { m = m | 2u; }
        if (x != 0.0f) { m = m | 4u; }
        if (x) { m = m | 8u; }
        reg u32 s = (x != y) ? 16u : 0u;
        stg32(out, m | s);
    }
}
""")
    ins_nan = dict(secs_nan)[".text.k_w15_f32_neu"]
    fsetp_cmps = [((hi >> 12) & 0xF) for lo, hi in ins_nan if (lo & 0xFFFF) in (0x780B, 0x720B)]
    assert fsetp_cmps and all(c == 13 for c in fsetp_cmps), f"expected all FSETP.NEU (13), got {fsetp_cmps}"
    for xv_u, yv_u, exp_m in (
        (0x7FC00000, 0x3F800000, 0x1F),
        (0x3F800000, 0x7FC00000, 0x1D),
        (0x00000000, 0x00000000, 0x00),
        (0x40000000, 0x40000000, 0x0C),
    ):
        gm_n, cb_n = bytearray(64), bytearray(0x400)
        struct.pack_into("<QII", cb_n, 0x380, 0, xv_u, yv_u)
        sim_sm121_lane(ins_nan, 0, cb_n, gm_n)
        got_m = struct.unpack_from("<I", gm_n, 0)[0]
        assert got_m == exp_m, f"x={xv_u:#x} y={yv_u:#x}: got {got_m:#x}, expected {exp_m:#x}"

    # 2. #2757 Item 1: mixed u32/i32 identity-constant fold preserves i32 signedness; mul_wide_u32 rejects wide/neg consts while u64 + wide succeeds.
    expect_error("""
kernel[32, 32] k_bad_mw_wide(global u64* out, u32 a) { stg64(out, mul_wide_u32(a, 0x100000005)); }
""", "E_TYPE")
    expect_error("""
kernel[32, 32] k_bad_mw_neg(global u64* out, u32 a) { stg64(out, mul_wide_u32(a, -1)); }
""", "E_TYPE")
    secs_id, _ = compile_src("""
const Z_U = 0u;
const ONE_U = 1u;
kernel[32, 32] k_w15_i32_id_and_u64(global u32* out, global u64* out64, i32 a, u32 b) {
    if (lane_id() == 0) {
        reg u32 m = 0;
        if ((a + Z_U) < 0) { m = m | 1u; }
        if ((Z_U + a) < 0) { m = m | 2u; }
        if ((a * ONE_U) < 0) { m = m | 4u; }
        if ((ONE_U * a) < 0) { m = m | 8u; }
        reg i32 sh = (a + Z_U) >> 4;
        stg32(out, m);
        stg32(ptr_add(out, 1, 4), sh);
        stg64(out64, u32_to_u64(b) + 0x100000005);
    }
}
""")
    ins_id = dict(secs_id)[".text.k_w15_i32_id_and_u64"]
    gm_id, cb_id = bytearray(64), bytearray(0x400)
    struct.pack_into("<QQiI", cb_id, 0x380, 0, 16, -32, 3)
    sim_sm121_lane(ins_id, 0, cb_id, gm_id)
    assert struct.unpack_from("<Ii", gm_id, 0) == (0xF, -2)
    assert struct.unpack_from("<Q", gm_id, 16)[0] == 0x100000008

    # 3. #2758 Item 1 & #2763 Item 1: 64-bit ((x64 >> sh) & neg_mask) != 0 keeps hi word; runtime if(!x) rejected even with dead inner if(0); target-typed 32-bit const shifts/cmps.
    expect_error("""
kernel[32, 32] k_bad_bang_dead(global u32* out, u32 x) {
    if (!x) { if (0) { stg32(out, 1u); } }
}
""", "E_UNSUPPORTED_OP")
    expect_error("""
const BAD_ORD = (0x80000000 < 0) ? 1 : 0;
kernel[32, 32] k_bad_ord(global u32* out) { stg32(out, BAD_ORD); }
""", "E_CONST")
    secs_c64, _ = compile_src("""
const M_NEG2 = -2;
const H_BIT31 = 0x80000000;
kernel[32, 32] k_w15_u64_mask_and_fold(global u32* out, u64 x64) {
    if (lane_id() == 0) {
        reg u32 hit = (((x64 >> 4) & ~1) != 0) ? 1u : 0u;
        reg u32 c_ushr = M_NEG2 >> 1;
        reg i32 c_ishr = H_BIT31 >> 1;
        reg i32 c_icmp = (0x80000000 < 0) ? 1 : 0;
        reg u32 c_ucmp = (0x80000000 < 0) ? 1 : 0;
        stg32(out, hit);
        stg32(ptr_add(out, 1, 4), c_ushr);
        stg32(ptr_add(out, 2, 4), c_ishr);
        stg32(ptr_add(out, 3, 4), (c_icmp << 4) | c_ucmp);
    }
}
""")
    ins_c64 = dict(secs_c64)[".text.k_w15_u64_mask_and_fold"]
    gm_c64, cb_c64 = bytearray(64), bytearray(0x400)
    struct.pack_into("<QQ", cb_c64, 0x380, 0, 0x1000000000)
    sim_sm121_lane(ins_c64, 0, cb_c64, gm_c64)
    got_hit, got_ushr, got_ishr, got_cmps = struct.unpack_from("<IIiI", gm_c64, 0)
    assert (got_hit, got_ushr, got_ishr, got_cmps) == (1, 0x7FFFFFFF, -1073741824, 0x10)

    # 4. #2758 Items 2.1, 3 & #2761 Item 2 & #2763 Item 2: no divergent WARPSYNC.ALL (0x7948) after warp-divergent early exit or inside BSSY..BSYNC; MEMBAR ordering.
    secs_ws, _ = compile_src("""
@pdl kernel[32, 32] k_w15_div_exit_shfl(global f32* out, f32 x) {
    acqbulk();
    reg u32 ln = lane_id();
    if (ln >= 16u) { preexit(); return; }
    reg f32 v = x + shfl_xor(x, 1);
    reg u32 b = ballot(v > 0.0f);
    if (ln == 0u) { stg32(out, f32_as_u32(v) ^ b); }
    preexit();
}
kernel[32, 32] k_w15_bssy_shfl(global f32* out, f32 x) {
    reg u32 ln = lane_id();
    if (ln < 16u) {
        reg f32 v = x + shfl_down(x, 2);
        reg u32 b = ballot(v > 0.0f);
        if (ln == 0u) { stg32(out, f32_as_u32(v) ^ b); }
    }
}
""")
    for kn_ws in (".text.k_w15_div_exit_shfl", ".text.k_w15_bssy_shfl"):
        ins_ws = dict(secs_ws)[kn_ws]
        assert not any((lo & 0xFFFF) == 0x7948 for lo, _ in ins_ws), f"{kn_ws} emitted divergent WARPSYNC.ALL"

    stdlib_paths = [str(p) for p in sorted((SKL2_DIR / "stdlib").glob("*.skl2"))]
    for kfile, kname in (
        ("head.skl2", "draft_g53f_walk_32"),
        ("head.skl2", "draft_q38_chain_32"),
        ("norm_rope.skl2", "g5n_kda_norm_gate_prefill_256"),
        ("linear.skl2", "g4_exact_smallk_l16_r4"),
        ("step5.skl2", "step5_moe_fp8_b128_w1w3"),
    ):
        with tempfile.TemporaryDirectory() as td:
            cub = pathlib.Path(td) / "ws.cubin"
            r = run_skl2c(["--arch", "sm_121a", "--only", kname, str(SKL2_DIR / "kernels" / kfile), *stdlib_paths, "-o", str(cub)])
            assert r.returncode == 0, (kname, r.stderr)
            ins = dict(cubin_code(cub.read_bytes()))[f".text.{kname}"]
            bssy_d = 0
            for idx_i, (lo, _) in enumerate(ins):
                if (lo & 0xFFF) == 0x945:
                    bssy_d += 1
                elif (lo & 0xFFF) == 0x941:
                    bssy_d = max(0, bssy_d - 1)
                elif (lo & 0xFFFF) == 0x7948:
                    assert bssy_d == 0, f"{kname} emitted WARPSYNC.ALL inside BSSY at {idx_i}"

    with tempfile.TemporaryDirectory() as td:
        cub_c = pathlib.Path(td) / "col.cubin"
        r = run_skl2c(["--arch", "sm_121a", "--only", "mesh_fast_peer_stage_wide", "--only", "tp_piece_stream_gather", str(SKL2_DIR / "kernels" / "collective.skl2"), *stdlib_paths, "-o", str(cub_c)])
        assert r.returncode == 0, r.stderr
        c_map = dict(cubin_code(cub_c.read_bytes()))
        ins_wqe = c_map[".text.mesh_fast_peer_stage_wide"]
        mem_pcs = [i for i, (lo, _) in enumerate(ins_wqe) if (lo & 0xFFFF) == 0x7992]
        bar_pcs = [i for i, (lo, _) in enumerate(ins_wqe) if (lo & 0xFFF) == 0xB1D]
        assert mem_pcs and bar_pcs and mem_pcs[0] < bar_pcs[-1], (mem_pcs, bar_pcs)

        ins_sg = c_map[".text.tp_piece_stream_gather"]
        sg_mem = [i for i, (lo, _) in enumerate(ins_sg) if (lo & 0xFFFF) == 0x7992]
        sg_bar = [i for i, (lo, _) in enumerate(ins_sg) if (lo & 0xFFF) == 0xB1D]
        assert sg_bar and any(m < sg_bar[-1] for m in sg_mem) and any(m > sg_bar[-1] for m in sg_mem), (sg_mem, sg_bar)


def test_wave16_2766_2768_and_cmetric_regressions():
    for bad_war in (
        """
kernel[64, 32] k_w16_if1_tidx(global u32* out, u32 flag) {
    shared u32 s[64];
    reg u32 idx = tid_x();
    sts32(s, tid_x(), tid_x());
    barrier();
    if (flag != 0) { stg32(out, 1); idx = 0; }
    reg u32 v = lds32(s, idx);
    sts32(s, tid_x(), v + 1);
}
""",
        """
kernel[64, 32] k_w16_ifconv_tidx(global u32* out, u32 flag) {
    shared u32 s[64];
    reg u32 idx = tid_x();
    sts32(s, tid_x(), tid_x());
    barrier();
    if (flag != 0) { idx = 0; }
    reg u32 v = lds32(s, idx);
    sts32(s, tid_x(), v + 1);
    if (tid_x() == 0) { stg32(out, v); }
}
""",
        """
kernel[64, 32] k_w16_predload_tidx(global u32* src, global u32* out, u32 flag) {
    shared u32 s[64];
    reg u32 idx = tid_x();
    sts32(s, tid_x(), tid_x());
    barrier();
    if (flag != 0) { idx = ldg32_persist(src); }
    reg u32 v = lds32(s, idx & 63);
    sts32(s, tid_x(), v + 1);
    if (tid_x() == 0) { stg32(out, v); }
}
""",
        """
kernel[64, 32] k_w16_bad_pp_xor(global u32* out, u32 n) {
    shared u32 s[128];
    sts32(s, tid_x(), tid_x());
    barrier();
    for (reg u32 p = 0; p < n; p += 1) {
        reg u32 a = lds32(s, (p & 1) * 64 + tid_x());
        sts32(s, (p ^ 1) * 64 + ((tid_x() + 1) & 63), a);
        barrier();
    }
    if (tid_x() == 0) { stg32(out, lds32(s, 0)); }
}
""",
        """
kernel[64, 32] k_w16_bad_pp_mut(global u32* out, u32 n) {
    shared u32 s[128];
    reg u32 ph = 0;
    sts32(s, tid_x(), tid_x());
    barrier();
    for (reg u32 i = 0; i < n; i += 1) {
        reg u32 a = lds32(s, (ph & 1) * 64 + tid_x());
        ph = ph + 1;
        sts32(s, ((ph & 1) ^ 1) * 64 + ((tid_x() + 1) & 63), a);
        barrier();
    }
    if (tid_x() == 0) { stg32(out, lds32(s, 0)); }
}
""",
    ):
        expect_error(bad_war, "E_SMEM_WAR")

    for bad_sync in (
        """
kernel[64, 32] k_w16_ifconv_wdiv_bar(u32 x) {
    reg u32 u = x;
    if (tid_x() < 32) { u = 1; }
    if (u != 0) { barrier(); }
}
""",
        """
kernel[32, 32] k_w16_ifconv_ldiv_ws(u32 x) {
    reg u32 u = x;
    if (lane_id() == 0) { u = 1; }
    if (u != 0) { warpsync(); }
}
""",
    ):
        expect_error(bad_sync, "E_SYNC_DEPTH")

    w16_src = """
kernel[32, 32] k_w16_zero_trip_bounds(global u32* src, global u64* out, u32 n) {
    reg u32 b0 = 0x80000000;
    for (reg u32 i = 0; i < n; i += 1) { b0 = 3; }
    reg u32 b1 = 0x80000000;
    pipeline(2) for (reg u32 j = 0; j < n; j += 1) { reg u32 ld = ldg32_persist(ptr_add(src, j, 4)); b1 = ld & 3; }
    stg64(out, mul_wide_u32(b0, 4) * 16);
    stg64(ptr_add(out, 1, 8), mul_wide_u32(b1, 4) * 16);
}
kernel[32, 32] k_w16_signed_i32_wide(global u64* out, i32 x, u32 s) {
    reg u64 p0 = mul_wide_u32((x < 10) ? x : 0, s) * 16;
    reg i32 m = (x < 10) ? x : 10;
    reg u64 p1 = mul_wide_u32(m, s) * 16;
    reg i32 y = x;
    reg u64 p2 = 0;
    if (y < 10) { p2 = mul_wide_u32(y, s) * 16; }
    stg64(out, p0);
    stg64(ptr_add(out, 1, 8), p1);
    stg64(ptr_add(out, 2, 8), p2);
}
kernel[32, 32] k_w16_fadd_neg_both(global f32* out, f32 a, f32 b, f32 c) {
    reg f32 x = (-a) + (-b);
    reg f32 y = c + (-a);
    stg32(out, f32_as_u32(x + y));
}
"""
    w16_secs = dict(compile_src(w16_src)[0])

    gmem0 = bytearray(64)
    cb0 = bytearray(0x400)
    struct.pack_into("<QQI", cb0, 0x380, 0, 16, 0)
    sim_sm121_lane(w16_secs[".text.k_w16_zero_trip_bounds"], 0, cb0, gmem0)
    assert struct.unpack_from("<QQ", gmem0, 16) == (0x80000000 * 64, 0x80000000 * 64), struct.unpack_from("<QQ", gmem0, 16)

    gmem1 = bytearray(64)
    cb1 = bytearray(0x400)
    struct.pack_into("<QiI", cb1, 0x380, 16, -5, 3)
    sim_sm121_lane(w16_secs[".text.k_w16_signed_i32_wide"], 0, cb1, gmem1)
    exp_u64 = (0xFFFFFFFB * 3) * 16
    assert struct.unpack_from("<QQQ", gmem1, 16) == (exp_u64, exp_u64, exp_u64), struct.unpack_from("<QQQ", gmem1, 16)

    fadd_ins = w16_secs[".text.k_w16_fadd_neg_both"]
    for lo, hi in fadd_ins:
        if (lo & 0xFFF) == 0x221:
            assert (((hi >> 58) & 0xF) & 0x2) == 0, f"illegal slot-1 reuse bit on FADD_R: {hex((hi >> 58) & 0xF)}"
    gmem2 = bytearray(64)
    cb2 = bytearray(0x400)
    struct.pack_into("<Qfff", cb2, 0x380, 16, 1.5, 2.25, 10.0)
    sim_sm121_lane(fadd_ins, 0, cb2, gmem2)
    got_f = struct.unpack_from("<f", gmem2, 16)[0]
    assert abs(got_f - ((-1.5 + -2.25) + (10.0 - 1.5))) < 1e-6, got_f

    pc_txt = (ROOT / "inference" / "kernels" / "project_chain.h").read_text(encoding="utf-8")
    assert "(((uintptr_t)input_bf16 | (uintptr_t)weight_bf16) & 15u) == 0u" in pc_txt
    glm_txt = (ROOT / "model-families" / "glm52" / "source" / "glm52_stage.h").read_text(encoding="utf-8")
    assert "c->nope <= 256u" in glm_txt and "c->nope <= 200u" in glm_txt

    for bad_w16_type in (
        "kernel[32, 32] bt0(global u32* o, u64 h) { stg32(o, popc(h)); }",
        "kernel[32, 32] bt1(global u32* o, u64 h) { stg32(o, ctz(h)); }",
        "kernel[32, 32] bt2(global u32* o, f32 f) { stg32(o, f32_as_u32(u32_to_f32(f))); }",
        "kernel[32, 32] bt3(global u32* o, u32 u) { stg32(o, f32_as_u32(fabsf(u))); }",
        "kernel[32, 32] bt4(global u32* o, u64 h) { stg32(o, f32_as_u32(ue4m3_to_f32(h))); }",
        "kernel[32, 32] bt5(global u32* o, u32 u) { stg32(o, pow2_ceil_e8m0_bits(u)); }",
        "kernel[32, 32] bt6(global u32* o, u32 u, f32 f) { stg32(o, f32_as_u32(maxf(u, f))); }",
    ):
        with tempfile.TemporaryDirectory() as td:
            src_p = pathlib.Path(td) / "bt.skl2"
            src_p.write_text(bad_w16_type, encoding="utf-8")
            rr = run_skl2c(["--arch", "sm121", str(src_p), "-o", str(pathlib.Path(td) / "bt.cubin")])
            assert rr.returncode != 0 and ("E_TYPE" in rr.stderr or "E_WIDTH" in rr.stderr), (bad_w16_type, rr.stderr)

    for bad_pdl_brk in (
        """
@pdl
kernel[32, 32] k_w16_pdl_brk1(global u32* out, u32 n) {
    acqbulk();
    for (reg u32 i = 0; i < n; i += 1) {
        if (tid_x() != 0) {
            if (n > 0) { break; }
            preexit();
            return;
        } else {
            preexit();
            return;
        }
    }
    stg32(ptr_add(out, tid_x(), 4), 99);
    preexit();
}
""",
        """
@pdl
kernel[32, 32] k_w16_pdl_brk2(global u32* out, u32 n) {
    acqbulk();
    for (reg u32 i = 0; i < n; i += 1) {
        if (i == 0) { preexit(); break; }
    }
    stg32(out, 1);
    preexit();
}
""",
    ):
        expect_error(bad_pdl_brk, "E_PDL_HAZARD")

    tern_secs = dict(compile_src("""
kernel[32, 32] k_w16_tern_const_i32(global u64* out_p, global u32* out_u, u64 base, u32 cond, u32 u, i32 neg_rt) {
    reg i32 neg_c = -5;
    reg i32 rt_ref = (cond != 0) ? neg_rt : u;
    stg64(out_p, ptr_add(base, rt_ref, 4));
    stg64(ptr_add(out_p, 1, 8), ptr_add(base, (cond != 0) ? neg_c : u, 4));
    stg64(ptr_add(out_p, 2, 8), ptr_add(base, (cond == 0) ? u : -5, 4));
    stg32(out_u, ((cond != 0) ? neg_rt : u) < 0 ? 1 : 0);
    stg32(ptr_add(out_u, 1, 4), ((cond != 0) ? neg_c : u) < 0 ? 1 : 0);
    stg32(ptr_add(out_u, 2, 4), ((cond == 0) ? u : -5) >> 1);
}
""")[0])
    gmem_t = bytearray(128)
    cb_t = bytearray(0x400)
    struct.pack_into("<QQQIIi", cb_t, 0x380, 16, 64, 0x1000, 1, 7, -5)
    sim_sm121_lane(tern_secs[".text.k_w16_tern_const_i32"], 0, cb_t, gmem_t)
    assert struct.unpack_from("<QQQ", gmem_t, 16) == (0x0FEC, 0x0FEC, 0x0FEC), struct.unpack_from("<QQQ", gmem_t, 16)
    assert struct.unpack_from("<III", gmem_t, 64) == (1, 1, 0xFFFFFFFD), struct.unpack_from("<III", gmem_t, 64)

    stdlib_paths = [str(p) for p in sorted((SKL2_DIR / "stdlib").glob("*.skl2"))]
    with tempfile.TemporaryDirectory() as td:
        cub_g = pathlib.Path(td) / "grp.cubin"
        r = run_skl2c(["--arch", "sm_121a", "--only", "std_gemm_grp_fp8_128x128", str(SKL2_DIR / "kernels" / "mma_gemm.skl2"), *stdlib_paths, "-o", str(cub_g)])
        assert r.returncode == 0, r.stderr
        ins_g = dict(cubin_code(cub_g.read_bytes()))[".text.std_gemm_grp_fp8_128x128"]
        assert len(ins_g) < 2400, f"expected compact predicated store_bf16_pair_tail in std_gemm_grp_fp8_128x128, got {len(ins_g)} insns"


def test_wave17_skl2c13_train_and_2771_regressions():
    # 1. #2771 Defect 1: negative signed constant `/` and `>>` in u32 decl/assign + unscoped ctx_sgn leakage into calls & cmps.
    secs_cs, _ = compile_src("""
kernel[32, 32] repro_ctx_sgn(global u32* out_u, global u64* out_p, u64 base) {
    reg u32 u_div_decl = (-16) / 2;
    reg u32 u_shr_decl = (-16) >> 2;
    reg u32 u_div_asn = 0; u_div_asn = (-16) / 2;
    reg u32 u_shr_asn = 0; u_shr_asn = (-16) >> 2;
    stg32(out_u, u_div_decl);
    stg32(ptr_add(out_u, 1, 4), (-16) / 2);
    stg32(ptr_add(out_u, 2, 4), u_shr_decl);
    stg32(ptr_add(out_u, 3, 4), (-16) >> 2);
    stg32(ptr_add(out_u, 4, 4), (u_div_asn == 0xFFFFFFF8 && u_shr_asn == 0xFFFFFFFC) ? 1 : 0);
    reg u64 p_u64 = ptr_add(base, 0x80000000 >> 1, 4);
    reg i32 cmp_leak = (ptr_add(base, 0x80000000 >> 1, 4) < base) ? 1 : 0;
    reg u32 cmp_ref = (ptr_add(base, 0x80000000 >> 1, 4) < base) ? 1 : 0;
    reg i32 cmp_sub = ((0x80000000 >> 1) < 0) ? 1 : 0;
    stg64(out_p, p_u64);
    stg32(ptr_add(out_u, 5, 4), cmp_leak);
    stg32(ptr_add(out_u, 6, 4), cmp_ref);
    stg32(ptr_add(out_u, 7, 4), cmp_sub);
}
""")
    gmem_cs, cb_cs = bytearray(256), bytearray(0x400)
    struct.pack_into("<QQQ", cb_cs, 0x380, 16, 128, 0x200000000)
    sim_sm121_lane(dict(secs_cs)[".text.repro_ctx_sgn"], 0, cb_cs, gmem_cs)
    got_u = struct.unpack_from("<8I", gmem_cs, 16)
    got_p = struct.unpack_from("<Q", gmem_cs, 128)[0]
    assert got_u == (0xFFFFFFF8, 0xFFFFFFF8, 0xFFFFFFFC, 0xFFFFFFFC, 1, 0, 0, 0), got_u
    assert got_p == 0x300000000, hex(got_p)

    # 2. #2771 Defect 2A & 2B: macro write-before-read aliasing, 0-use / if-constexpr side-effect elision, kv_shard_slot_index_page alias safety, and wdiv BAR.SYNC rejection.
    for bad_me in (
        """
macro drop_unused_arg(unused_x, out_v) { out_v = 77; }
kernel[32, 32] k_drop0(global u32* cnt, global u32* out_u) {
    reg u32 r1 = 0; drop_unused_arg(atomg_add_u32(cnt, 1), r1); stg32(out_u, r1);
}
""",
        """
macro drop_constexpr_arg(FLAG, side_x, out_v) {
    if constexpr (FLAG == 1) { out_v = side_x; } else { out_v = 88; }
}
kernel[32, 32] k_drop_ce(global u32* cnt, global u32* out_u) {
    reg u32 r2 = 0; drop_constexpr_arg(0, atomg_add_u32(cnt, 10), r2); stg32(out_u, r2);
}
""",
    ):
        expect_error(bad_me, "E_MACRO_MULTI_EVAL")

    expect_error("""
macro clobber_first(in_x, out_y) { out_y = 0; out_y = in_x + 1; }
kernel[32, 32] k_alias_bad(global u32* out_u, u32 v) {
    reg u32 a = v; clobber_first(a, a); stg32(out_u, a);
}
""", "E_MACRO_ALIAS")

    for bad_wdiv in (
        """
kernel[64, 32] repro_wdiv_barsync(global u32* out_u) {
    reg u32 lim = 3;
    if (warp_id() == 0) { nanosleep(1); lim = 1; }
    for (reg u32 i = 0; i < lim; i += 1) { barrier(); }
    if (tid_x() == 0) { stg32(out_u, lim); }
}
""",
        """
kernel[64, 32] repro_wdiv_pack_alias(global u32* out_u) {
    reg u32x2 p = pack_u32x2(warp_id(), 0);
    if (p[0] == 0) { barrier(); }
    if (tid_x() == 0) { stg32(out_u, p[0]); }
}
""",
    ):
        expect_error(bad_wdiv, "E_SYNC_DEPTH")

    with tempfile.TemporaryDirectory() as td:
        kv_src = pathlib.Path(td) / "kv_alias.skl2"
        kv_src.write_text(f"""
import "{(SKL2_DIR / 'stdlib' / 'math.skl2').as_posix()}";
kernel[32, 48] k_kv_alias(global u32* out_u, blob[64, 16] kv_view) {{
    reg u32 idx_or_pos = 5; reg u32 ok1 = 0;
    kv_shard_slot_index_page(kv_view, 0, idx_or_pos, 0, idx_or_pos, 16, idx_or_pos, ok1);
    stg32(out_u, idx_or_pos); stg32(ptr_add(out_u, 1, 4), ok1);
}}
""", encoding="utf-8")
        cub_kv = pathlib.Path(td) / "kv.cubin"
        r_kv = run_skl2c(["--arch", "sm_121a", str(kv_src), "-o", str(cub_kv)])
        assert r_kv.returncode == 0, r_kv.stderr
        ins_kv = dict(cubin_code(cub_kv.read_bytes()))[".text.k_kv_alias"]
        gm_kv, cb_kv = bytearray(256), bytearray(0x400)
        struct.pack_into("<I", gm_kv, 64, 0)
        struct.pack_into("<Q", cb_kv, 0x380, 16)
        # kv_view aligned to 16 at offset 0x390: pool_ptr=128, pt_ptr=64, pt_stride=4, seq_cnt=2, pool_pages=8, ..., degree=1 at +40
        struct.pack_into("<QQIIIIIII", cb_kv, 0x390, 128, 64, 4, 2, 8, 0, 0, 0, 1)
        sim_sm121_lane(ins_kv, 0, cb_kv, gm_kv)
        assert struct.unpack_from("<II", gm_kv, 16) == (5, 1), struct.unpack_from("<II", gm_kv, 16)

    # 3. skl2c-1.3 SM121a hardware ISA encoders (UIADD3/UIMAD/USHF, ATOMG.FP, REDG.FP, F2FP.E2M1, UTMALDG.2D + SYNCS mbarrier).
    secs_isa, _ = compile_src("""
kernel[32, 64] k_c13_isa_probe(
    global f32* pf, global u32* pbf, global u32* pout, u64 tmap_ptr,
    u32 a, u32 b, f32 x0, f32 x1, f32 x2, f32 x3) {
    shared u32 s_buf[64]; shared u64 s_mb[2];
    reg u32 u_expr = ((a + b * 3) >> 2) + (a << 1);
    reg u32 mb_off = smem_base(s_mb);
    if (lane_id() == 0) {
        mbar_init(mb_off, 1);
        mbar_arrive_tx(mb_off, 64);
        tma_load_2d(smem_base(s_buf), tmap_ptr, a, b, mb_off);
    }
    mbar_wait_parity(mb_off, 0);
    reg f32 old_f = atomg_add_f32(pf, x0);
    reg u32 old_bf = atomg_add_bf16x2(pbf, pack_bf16x2(x1, x2));
    redg_add_f32(ptr_add(pf, 1, 4), old_f + x3);
    redg_add_bf16x2(ptr_add(pbf, 1, 4), old_bf);
    reg u32 e4 = cvt_f32x4_e2m1x4(pack_f32x4(x0, x1, x2, x3));
    stg32(pout, u_expr ^ e4 ^ lds32(s_buf, 0));
}
""")
    ins_isa = dict(secs_isa)[".text.k_c13_isa_probe"]
    op12 = {lo & 0xFFF for lo, _ in ins_isa}
    op16 = {lo & 0xFFFF for lo, _ in ins_isa}
    assert 0x9A3 in op12, "missing ATOMG.E.ADD.{F32,BF16x2} (0x9A3)"
    assert 0x9A6 in op12, "missing REDG.E.ADD.{F32,BF16x2} (0x9A6)"
    assert 0x5B4 in op12, "missing UTMALDG.2D (0x5B4)"
    assert 0x9A7 in op12, "missing SYNCS.ARRIVE.TRANS64 (0x9A7)"
    assert 0x75B2 in op16, "missing SYNCS.EXCH.64 (0x75B2)"
    assert 0x75A7 in op16, "missing SYNCS.PHASECHK.TRANS64.TRYWAIT (0x75A7)"
    assert 0x2CA in op12, "missing R2UR.BROADCAST (0x2CA)"
    assert any((lo & 0xFFFF) == 0x723E and (hi & 0x0FFFFFFF) == 0x042070FF for lo, hi in ins_isa), "missing F2FP.E2M1.PACK_AB_MERGE_C"
    assert (0x290 in op12 or 0x890 in op12) and (0x72A4 in op16 or 0x78A4 in op16) and (0x7899 in op16), "missing uniform ALU lowering (UIADD3/UIMAD/USHF)"

    # 4. kLLM 0.1 skl2/train/*.skl2 compilation (sm_121a & sm_120a) + spark_megatron_skl2_bridge.c C11 build.
    train_files = sorted((SKL2_DIR / "train").glob("train_*.skl2"))
    assert len(train_files) == 8, train_files
    expected_train_kernels = {
        "swiglu_bwd_bf16", "rope_bwd_exact", "fused_residual_rmsnorm_bwd_f32",
        "fused_chunked_vocab_ce_kl_bwd", "adamw_master_f32_repack_mxfp",
        "moe_combine_unpermute_bwd", "moe_expert_count_hist_256", "moe_router_bias_update_auxfree",
        "flash_mla_fwd_train", "flash_mla_bwd_dkv_dq", "recurrent_gdn_kda_bwd",
        "mxfp8_transpose_quant_k128", "grouped_moe_bwd_dx_mxfp8", "grouped_moe_bwd_dw_splitk",
        "mesh_allreduce_sum_f32", "mesh_reduce_scatter_sum_f32",
        "embed_ktok_engram_fwd", "embed_ktok_engram_bwd",
        "grad_norm_sq_f32", "adamw_step_bf16_shadow",
        "gqa_spectree_fwd", "gqa_spectree_bwd_dq", "gqa_spectree_bwd_dkv",
        "bf16_pack_pad64", "f32_trans_pack_pad64_bf16", "bf16_trans_pad64", "qmma_nt_bf16_f32",
        "graft_gemm_fp8_e4m3_nt_fwd", "graft_gemm_int4_group_nt_fwd",
        "ar_pack_f32_to_bf16_sys", "ar_accum_bf16_sys", "ar_unpack_bf16_sys_to_f32",
    }
    with tempfile.TemporaryDirectory() as td:
        for arch in ("sm_121a", "sm_120a"):
            cub_tr = pathlib.Path(td) / f"train_{arch}.cubin"
            man_tr = pathlib.Path(td) / f"train_{arch}.json"
            r_tr = run_skl2c(["--arch", arch, *[str(p) for p in train_files], "-o", str(cub_tr), "--manifest", str(man_tr)])
            assert r_tr.returncode == 0, (arch, r_tr.stderr)
            tr_secs = cubin_code(cub_tr.read_bytes())
            got_k = {s[len(".text."):] for s, _ in tr_secs}
            assert got_k == expected_train_kernels, (arch, got_k ^ expected_train_kernels)
            for sname, ins in tr_secs:
                self_movs = [idx for idx, (lo, _) in enumerate(ins) if (lo & 0xFFF) == 0x202 and ((lo >> 16) & 0xFF) == ((lo >> 32) & 0xFF)]
                assert not self_movs, (arch, sname, self_movs[:8])
        bridge_o = pathlib.Path(td) / "bridge.o"
        rc_b = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
             "-I", str(ROOT / "include"), "-I", str(SKL2_DIR / "train"),
             "-c", str(SKL2_DIR / "train" / "spark_megatron_skl2_bridge.c"), "-o", str(bridge_o)],
            capture_output=True, text=True,
        )
        assert rc_b.returncode == 0, rc_b.stderr


def test_wave18_self_mov_dom_pdef_and_epilogue_regressions():
    # 1. Zero MOV Rk, Rk self-moves across all predicates (@PT, @P0..@P6, wait!=0) in production MoE/GEMM/Attention cubins.
    with tempfile.TemporaryDirectory(prefix="skl2-w18-") as td:
        tdp = pathlib.Path(td)
        for rel in ("kernels/moe_mma.skl2", "kernels/mma_gemm.skl2", "kernels/attention.skl2"):
            cub = tdp / (pathlib.Path(rel).stem + ".cubin")
            r = run_skl2c(["--arch", "sm_121a", str(SKL2_DIR / rel), "-o", str(cub)])
            assert r.returncode == 0, (rel, r.stderr)
            for sname, ins in cubin_code(cub.read_bytes()):
                self_movs = [idx for idx, (lo, _) in enumerate(ins) if (lo & 0xFFF) == 0x202 and ((lo >> 16) & 0xFF) == ((lo >> 32) & 0xFF)]
                assert not self_movs, (rel, sname, self_movs[:8])

        # 2. runtime/device/host/device_host.c compiles cleanly with -std=c11 -Wall -Wextra -Werror -Wtype-limits.
        from host_c_compiler import host_c_cc
        dh_obj = tdp / "device_host.o"
        rc_dh = subprocess.run(
            [host_c_cc(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wtype-limits", "-O2",
             "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
             f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'runtime'}",
             "-c", str(ROOT / "runtime" / "device" / "host" / "device_host.c"), "-o", str(dh_obj)],
            capture_output=True, text=True,
        )
        assert rc_dh.returncode == 0, rc_dh.stderr

    # 3. OP_FMUL_I x * 1.0f and (-x) * (-1.0f) fold to exact register identity (preserving -0.0f sign and +/-Inf).
    secs_fm, _ = compile_src("""
kernel[32, 32] k_w18_fmul1(global u32* dst, global u32* src) {
    reg u32 tid = tid_x();
    reg f32 x = u32_as_f32(ldg32_stream(ptr_add(src, tid, 4)));
    reg f32 a = x * 1.0f;
    reg f32 b = (-x) * -1.0f;
    stg32(ptr_add(dst, tid * 2, 4), f32_as_u32(a));
    stg32(ptr_add(dst, tid * 2 + 1, 4), f32_as_u32(b));
}
""")
    ins_fm = secs_fm[0][1]
    assert not [lo for lo, _ in ins_fm if (lo & 0xFFF) in (0x220, 0x420, 0x820)], "FMUL by 1.0f / (-x)*-1.0f must fold away"
    test_bits = [0x00000000, 0x80000000, 0x40600000, 0xC0E80000, 0x7F800000, 0xFF800000]
    g_fm = bytearray(1024)
    for ln, b in enumerate(test_bits):
        struct.pack_into("<I", g_fm, 256 + ln * 4, b)
    cb_fm = bytearray(0x400)
    struct.pack_into("<QQ", cb_fm, 0x380, 512, 256)
    for ln, b in enumerate(test_bits):
        sim_sm121_lane(ins_fm, ln, cb_fm, g_fm)
        g0, g1 = struct.unpack_from("<II", g_fm, 512 + ln * 8)
        assert g0 == b and g1 == b, (ln, hex(b), hex(g0), hex(g1))

    # 4. Cross-BB dominator MOV_U deduplication (seed_phys_dom_pdef) + kz-backed HMMA RZ accumulator fold + QMMA UR6..UR23 reclamation.
    secs_dom, _ = compile_src("""
kernel[32, 48] k_w18_dom_ur(global u32* dst, blob[32, 4] cfg, u32 cond) {
    reg u32 v0 = param_u32(cfg, 4);
    reg u32 v1 = param_u32(cfg, 8);
    reg u32 acc = v0 + 1;
    if (cond != 0) {
        acc = acc ^ (v1 << 1);
    } else {
        acc = acc + (v1 * 3);
    }
    stg32(ptr_add(dst, tid_x(), 4), acc + (v0 ^ v1));
}
""")
    ins_dom = secs_dom[0][1]
    mov_u_urs = [(lo >> 32) & 0xFF for lo, _ in ins_dom if (lo & 0xFFFF) == 0x7C02]
    assert len(mov_u_urs) == len(set(mov_u_urs)), f"expected each UR materialized at most once across diamond, got {mov_u_urs}"
    for cond_v, exp_v in ((0, (10 + 1 + 20 * 3) + (10 ^ 20)), (1, ((10 + 1) ^ (20 << 1)) + (10 ^ 20))):
        g_d = bytearray(512)
        cb_d = bytearray(0x400)
        struct.pack_into("<QIIIIIIIII", cb_d, 0x380, 128, 0, 10, 20, 0, 0, 0, 0, 0, cond_v)
        sim_sm121_lane(ins_dom, 0, cb_d, g_d)
        assert struct.unpack_from("<I", g_d, 128)[0] == exp_v

    secs_hm, _ = compile_src("""
kernel[32, 64] k_w18_hmma_kz(global u32* dst, u32 flag, u32 a0, u32 b0) {
    reg f32x4 acc = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
    if (flag != 0) {
        acc = hmma16816_bf16(pack_u32x4(a0, a0, a0, a0), pack_u32x2(b0, b0), acc);
        stg32(ptr_add(dst, tid_x(), 4), f32_as_u32(acc[0]));
    }
}
""")
    hm_ops = [(lo, hi) for lo, hi in secs_hm[0][1] if (lo & 0xFFF) == 0x23C]
    assert len(hm_ops) == 1 and (hm_ops[0][1] & 0xFF) == 255, f"expected HMMA src3 == RZ (255), got {hm_ops}"

    u_params = ", ".join(f"u32 p{i}" for i in range(44))
    u_sum = " + ".join(f"p{i}" for i in range(44))
    secs_qm, _ = compile_src(
        f"kernel[32, 64] k_w18_qmma_ur(global u32* dst, {u_params}) {{\n"
        f"    reg f32x4 c = qmma_mxf8_e4m3(pack_u32x4(p0, p1, p2, p3), pack_u32x2(p4, p5), pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f), p6, p7);\n"
        f"    stg32(ptr_add(dst, tid_x(), 4), f32_as_u32(c[0]) ^ ({u_sum}));\n"
        f"}}\n"
    )
    assert len(secs_qm[0][1]) > 0


def test_wave19_udp16_pred_sched_and_2656_2665_2679_regressions():
    # 1. regs >= 16 (< 40) UDP LDCU + S2UR + uniform ALU lowering while preserving <56-reg non-ptr u64 scalar LDC narrowing.
    secs_u16, _ = compile_src("""
kernel[32, 32] k_w19_udp16(global u32* dst, global u32* src, blob[16, 4] cfg, u32 scale, u32 bias, u64 raw_count) {
    reg u32 tid = tid_x();
    reg u32 u_comb = scale * 7 + bias + param_u32(cfg, 4) + ctaid_x() * 3 + grid_x() * 5;
    reg u32 v = ldg32_stream(ptr_add(src, tid, 4));
    stg32(ptr_add(dst, tid, 4), v + u_comb + u64_lo(raw_count));
}
""")
    ins_u16 = secs_u16[0][1]
    op16_u16 = {lo & 0xFFFF for lo, _ in ins_u16}
    op12_u16 = {lo & 0xFFF for lo, _ in ins_u16}
    assert 0x77AC in op16_u16 and 0x79C3 in op16_u16, f"expected LDCU (0x77AC) + S2UR (0x79C3) on 32-reg kernel, got {[hex(x) for x in op16_u16]}"
    assert (0x290 in op12_u16 or 0x890 in op12_u16) and (0x72A4 in op16_u16 or 0x78A4 in op16_u16), "expected UIADD3 + UIMAD on 32-reg kernel"
    assert any((lo & 0xFFFF) == 0x7B82 and (hi & 0x0F00) == 0x0800 for lo, hi in ins_u16), "expected narrowed 32-bit LDC for non-ptr u64 raw_count"
    cb_u16, gm_u16 = bytearray(0x400), bytearray(1024)
    struct.pack_into("<I", cb_u16, 0x360, 32)
    struct.pack_into("<I", cb_u16, 0x370, 4)
    for ln in range(8):
        struct.pack_into("<I", gm_u16, 256 + ln * 4, 100 + ln)
    struct.pack_into("<QQIIIIIIQ", cb_u16, 0x380, 512, 256, 11, 22, 33, 44, 9, 17, 0x1234567800000055)
    for ln in range(8):
        sim_sm121_lane(ins_u16, ln, cb_u16, gm_u16)
        got = struct.unpack_from("<I", gm_u16, 512 + ln * 4)[0]
        exp = ((100 + ln) + (9 * 7 + 17 + 22 + 4 * 5) + 0x55) & 0xFFFFFFFF
        assert got == exp, (ln, got, exp)

    # 2. op_fast_pred_read (5-cycle ISETP -> unpredicated SEL/ISETP only; >=13-cycle for VOTE.ANY & @P guard), OP_BSSY stall == 5, and post_phys ISETP hoisting.
    secs_ps, _ = compile_src("""
kernel[32, 32] k_w19_pred_sel(global u32* dst, global u32* src, u32 a, u32 b) {
    reg u32 tid = tid_x();
    reg u32 x = ldg32_stream(ptr_add(src, tid, 4));
    reg u32 v = (x > 5) ? a : b;
    stg32(ptr_add(dst, tid, 4), v);
}
kernel[32, 32] k_w19_pred_bssy(global u32* dst, global u32* src, u32 y, u32 z, u32 w) {
    reg u32 tid = tid_x();
    reg u32 x = ldg32_stream(ptr_add(src, tid, 4));
    reg u32 a0 = (tid * 3 + y);
    reg u32 a1 = (tid * 5 + z);
    reg u32 a2 = (tid * 7 + w);
    reg u32 a3 = (a0 ^ a1) + a2 + x;
    if ((tid & 1) == 0) {
        membar_gpu();
        stg32(ptr_add(dst, tid, 4), a3 + 100);
    } else {
        stg32(ptr_add(dst, tid, 4), a3 + 200);
    }
}
kernel[32, 32] k_w19_pred_vote(global u32* dst, global u32* src) {
    reg u32 tid = tid_x();
    reg u32 x = ldg32_stream(ptr_add(src, tid, 4));
    reg u32 m = ballot(x != 0);
    stg32(ptr_add(dst, tid, 4), m);
}
""")
    ins_psel, ins_pbssy, ins_pvote = secs_ps[0][1], secs_ps[1][1], secs_ps[2][1]
    isetp_sel = [((hi >> 41) & 0xF) for lo, hi in ins_psel if (lo & 0xFFFF) in (0x780C, 0x720C)]
    assert isetp_sel and min(isetp_sel) <= 5, f"expected <=5-cycle fast ALU predicate stall on ISETP->SEL, got {isetp_sel}"
    bssy_stalls = [((hi >> 41) & 0xF) for lo, hi in ins_pbssy if (lo & 0xFFFF) == 0x7945]
    isetp_pcs = [idx for idx, (lo, _) in enumerate(ins_pbssy) if (lo & 0xFFFF) in (0x780C, 0x720C)]
    ldg_pcs = [idx for idx, (lo, _) in enumerate(ins_pbssy) if (lo & 0xFFF) == 0x981]
    isetp_br = [((ins_pbssy[idx][1] >> 41) & 0xF) for idx in isetp_pcs]
    assert bssy_stalls == [5], f"expected OP_BSSY base stall 5, got {bssy_stalls}"
    assert isetp_pcs and ldg_pcs and isetp_pcs[0] < ldg_pcs[0] and isetp_br[0] <= 4, (
        f"expected terminator ISETP hoisted ahead of independent LDG+ALU, got pcs={isetp_pcs} ldg={ldg_pcs} stalls={isetp_br}"
    )
    vote_idx = [idx for idx, (lo, _) in enumerate(ins_pvote) if (lo & 0xFFFF) == 0x7806]
    assert vote_idx, "expected VOTE.ANY in k_w19_pred_vote"
    isetp_idx = [idx for idx, (lo, _) in enumerate(ins_pvote[:vote_idx[0]]) if (lo & 0xFFFF) in (0x780C, 0x720C)]
    assert isetp_idx, "expected ISETP before VOTE.ANY"
    vote_gap = sum(((ins_pvote[k][1] >> 41) & 0xF) for k in range(isetp_idx[-1], vote_idx[0]))
    assert vote_gap >= 13, f"expected >=13 cycles between ISETP and VOTE.ANY on SM121, got {vote_gap}"
    cb_pb, gm_pb = bytearray(0x400), bytearray(1024)
    for ln in range(4):
        struct.pack_into("<I", gm_pb, 512 + ln * 4, 1000 + ln * 9)
    struct.pack_into("<QQIII", cb_pb, 0x380, 128, 512, 13, 29, 41)
    for ln in (0, 1, 2, 3):
        sim_sm121_lane(ins_pbssy, ln, cb_pb, gm_pb)
        a0 = (ln * 3 + 13) & 0xFFFFFFFF
        a1 = (ln * 5 + 29) & 0xFFFFFFFF
        a2 = (ln * 7 + 41) & 0xFFFFFFFF
        a3 = ((a0 ^ a1) + a2 + (1000 + ln * 9)) & 0xFFFFFFFF
        exp = (a3 + (100 if (ln & 1) == 0 else 200)) & 0xFFFFFFFF
        assert struct.unpack_from("<I", gm_pb, 128 + ln * 4)[0] == exp

    # 3. ASan+UBSan C11 regression harnesses for #2679, #2665, and #2656.
    from host_c_compiler import host_c_cc
    cc = host_c_cc()
    for lib_tgt in (
        "build/libsparkpipe_core.a",
        "build/libsparkpipe_runtime.a",
        "build/libsparkpipe_model_common.a",
        "build/libsparkpipe_deployment.a",
    ):
        if not (ROOT / lib_tgt).is_file():
            subprocess.run(["make", "-j4", lib_tgt], cwd=str(ROOT), check=True)

    with tempfile.TemporaryDirectory(prefix="skl2-w19-c11-") as td:
        tdp = pathlib.Path(td)
        # 3a. #2679 (tokenizer workspace digest, v2 tiktoken rank_ordered_merges & schema guards, overlong/surrogate UTF-8)
        #   + #2665 (prefix_index_file LP64 PID truncation, named_pack pread, nvrm_pages EINTR/missing buddyinfo).
        san_a = tdp / "w19_tok_runtime_san.c"
        bin_a = tdp / "w19_tok_runtime_san"
        san_a.write_text(
            '#include <assert.h>\n'
            '#include <fcntl.h>\n'
            '#include <stdint.h>\n'
            '#include <stdio.h>\n'
            '#include <string.h>\n'
            '#include <unistd.h>\n'
            '#include "sparkpipe/spark_tokenizer.h"\n'
            '#include "sparkpipe/spark_prefix_index_file.h"\n'
            '#include "sparkpipe/spark_named_pack.h"\n'
            '#include "runtime/device/nvrm/nvrm_gpu.h"\n'
            'static void write_u32(FILE *f, uint32_t v) { assert(fwrite(&v, sizeof(v), 1u, f) == 1u); }\n'
            'static void write_u64(FILE *f, uint64_t v) { assert(fwrite(&v, sizeof(v), 1u, f) == 1u); }\n'
            'static void write_v2_sptok(const char *path, uint32_t model_kind, uint32_t has_unk, uint32_t vocab_cnt) {\n'
            '    FILE *f = fopen(path, "wb"); assert(f != 0);\n'
            '    write_u64(f, SPARK_TOKENIZER_COMPILED_FILE_MAGIC);\n'
            '    write_u32(f, SPARK_TOKENIZER_COMPILED_FILE_TIKTOKEN_VERSION);\n'
            '    write_u32(f, model_kind); write_u32(f, 0u); write_u32(f, 0u); write_u32(f, has_unk);\n'
            '    write_u32(f, 0u); write_u32(f, 10u); write_u32(f, 1u);\n'
            '    write_u32(f, vocab_cnt); write_u32(f, 0u); write_u32(f, 0u);\n'
            '    if (vocab_cnt >= 1u) { write_u32(f, 0u); write_u32(f, 1u); assert(fwrite("a", 1u, 1u, f) == 1u); }\n'
            '    if (vocab_cnt >= 2u) { write_u32(f, 1u); write_u32(f, 1u); assert(fwrite("b", 1u, 1u, f) == 1u); }\n'
            '    if (vocab_cnt >= 3u) { write_u32(f, 2u); write_u32(f, 2u); assert(fwrite("ab", 1u, 2u, f) == 2u); }\n'
            '    fclose(f);\n'
            '}\n'
            'int main(int argc, char **argv) {\n'
            '    assert(argc == 2);\n'
            '    const char *dir = argv[1];\n'
            '    char pa[512], pb[512], pv2[512], pmeta[512], pbase[512], ptmp1[512], ptmp2[512], ppack[512], pbud[512], pres[512];\n'
            '    snprintf(pa, sizeof(pa), "%s/a.tiktoken", dir);\n'
            '    snprintf(pb, sizeof(pb), "%s/b.tiktoken", dir);\n'
            '    FILE *fa = fopen(pa, "wb"); assert(fa != 0);\n'
            '    fputs("aA== 0\\naQ== 1\\naGk= 7\\n", fa); fclose(fa);\n'
            '    FILE *fb = fopen(pb, "wb"); assert(fb != 0);\n'
            '    fputs("aA== 0\\naQ== 1\\naGk= 42\\n", fb); fclose(fb);\n'
            '    SparkTokenizer ta, tb; SparkTokenizerReset(&ta); SparkTokenizerReset(&tb);\n'
            '    SparkTokenizerTiktokenRanksConfiguration rca = { SPARK_TOKENIZER_ABI_VERSION, SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES, pa, 0u, 0u };\n'
            '    SparkTokenizerTiktokenRanksConfiguration rcb = { SPARK_TOKENIZER_ABI_VERSION, SPARK_TOKENIZER_TIKTOKEN_RANKS_CONFIGURATION_DESCRIPTOR_BYTES, pb, 0u, 0u };\n'
            '    assert(SparkTokenizerLoadTiktokenRanks(&ta, &rca) == SPARK_STATUS_OK);\n'
            '    assert(SparkTokenizerLoadTiktokenRanks(&tb, &rcb) == SPARK_STATUS_OK);\n'
            '    assert(ta.cache_digest != 0u && tb.cache_digest != 0u && ta.cache_digest != tb.cache_digest);\n'
            '    SparkTokenizerWorkspace ws; SparkTokenizerWorkspaceReset(&ws);\n'
            '    assert(SparkTokenizerWorkspaceInitialize(&ws, 64u) == SPARK_STATUS_OK);\n'
            '    uint32_t ids[16]; SparkTokenizerEncoding enc;\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8WithWorkspace(&ta, "hi", 2u, 0u, &ws, &enc) == SPARK_STATUS_OK);\n'
            '    assert(enc.token_count == 1u && ids[0] == 7u);\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8WithWorkspace(&tb, "hi", 2u, 0u, &ws, &enc) == SPARK_STATUS_OK);\n'
            '    assert(enc.token_count == 1u && ids[0] == 42u);\n'
            '    SparkTokenizerWorkspaceDestroy(&ws); SparkTokenizerDestroy(&ta); SparkTokenizerDestroy(&tb);\n'
            '    snprintf(pv2, sizeof(pv2), "%s/v2.sptok", dir);\n'
            '    SparkTokenizerCompiledFileConfiguration cc = { SPARK_TOKENIZER_ABI_VERSION, SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES, pv2, 0u, 0u };\n'
            '    SparkTokenizer tv2; SparkTokenizerReset(&tv2);\n'
            '    write_v2_sptok(pv2, SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL, 0u, 3u);\n'
            '    assert(SparkTokenizerLoadCompiledFile(&tv2, &cc) == SPARK_STATUS_OK);\n'
            '    assert(tv2.rank_ordered_merges == 1u);\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8(&tv2, "ab", 2u, 0u, &enc) == SPARK_STATUS_OK && enc.token_count == 1u && ids[0] == 2u);\n'
            '    SparkTokenizerDestroy(&tv2);\n'
            '    write_v2_sptok(pv2, 99u, 0u, 3u); assert(SparkTokenizerLoadCompiledFile(&tv2, &cc) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    write_v2_sptok(pv2, SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL, 7u, 3u); assert(SparkTokenizerLoadCompiledFile(&tv2, &cc) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    write_v2_sptok(pv2, SPARK_TOKENIZER_BPE_MODEL_KIND_BYTE_LEVEL, 0u, 0u); assert(SparkTokenizerLoadCompiledFile(&tv2, &cc) == SPARK_STATUS_SCHEMA_ERROR);\n'
            '    snprintf(pmeta, sizeof(pmeta), "%s/meta.sptok", dir);\n'
            '    write_v2_sptok(pmeta, SPARK_TOKENIZER_BPE_MODEL_KIND_METASPACE, 0u, 2u);\n'
            '    SparkTokenizerCompiledFileConfiguration ccm = { SPARK_TOKENIZER_ABI_VERSION, SPARK_TOKENIZER_COMPILED_FILE_CONFIGURATION_DESCRIPTOR_BYTES, pmeta, 0u, 0u };\n'
            '    SparkTokenizer tm; SparkTokenizerReset(&tm);\n'
            '    assert(SparkTokenizerLoadCompiledFile(&tm, &ccm) == SPARK_STATUS_OK);\n'
            '    const char bad_overlong[2] = { (char)0xC0, (char)0xA0 };\n'
            '    const char bad_surr[3] = { (char)0xED, (char)0xA0, (char)0x80 };\n'
            '    const char bad_hi[4] = { (char)0xF4, (char)0x90, (char)0x80, (char)0x80 };\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8(&tm, bad_overlong, 2u, 0u, &enc) == SPARK_STATUS_PARSE_ERROR);\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8(&tm, bad_surr, 3u, 0u, &enc) == SPARK_STATUS_PARSE_ERROR);\n'
            '    SparkTokenizerEncodingReset(&enc); enc.token_ids = ids; enc.token_capacity = 16u;\n'
            '    assert(SparkTokenizerEncodeUtf8(&tm, bad_hi, 4u, 0u, &enc) == SPARK_STATUS_PARSE_ERROR);\n'
            '    SparkTokenizerDestroy(&tm);\n'
            '    snprintf(pbase, sizeof(pbase), "%s/pidx.bin", dir);\n'
            '    snprintf(ptmp1, sizeof(ptmp1), "%s/pidx.bin.tmp-4294967295-1", dir);\n'
            '    snprintf(ptmp2, sizeof(ptmp2), "%s/pidx.bin.tmp-4294967296-1", dir);\n'
            '    FILE *ft1 = fopen(ptmp1, "wb"); assert(ft1 != 0); fclose(ft1);\n'
            '    FILE *ft2 = fopen(ptmp2, "wb"); assert(ft2 != 0); fclose(ft2);\n'
            '    uint32_t removed = 0u;\n'
            '    assert(SparkPrefixIndexFileRemoveStale(pbase, &removed) == SPARK_STATUS_OK && removed == 2u);\n'
            '    assert(access(ptmp1, F_OK) != 0 && access(ptmp2, F_OK) != 0);\n'
            '    snprintf(ppack, sizeof(ppack), "%s/tiny.pack", dir);\n'
            '    const char *jtxt = "{\\"format\\":\\"bf16\\",\\"config\\":{},\\"tensors\\":{\\"w\\":{\\"kind\\":\\"f32\\",\\"shape\\":[2],\\"offset\\":0,\\"bytes\\":8}}}";\n'
            '    uint64_t jb = strlen(jtxt); uint64_t pad_end = ((16ull + jb + 127ull) & ~127ull);\n'
            '    uint8_t pimg[512]; memset(pimg, 0, sizeof(pimg));\n'
            '    uint32_t pm = SPARK_NAMED_PACK_MAGIC, pv = SPARK_NAMED_PACK_VERSION;\n'
            '    memcpy(pimg, &pm, sizeof(pm)); memcpy(pimg + 4u, &pv, sizeof(pv)); memcpy(pimg + 8u, &jb, sizeof(jb));\n'
            '    memcpy(pimg + 16u, jtxt, jb);\n'
            '    FILE *fpk = fopen(ppack, "wb"); assert(fpk != 0); assert(fwrite(pimg, 1u, pad_end + 128u, fpk) == pad_end + 128u); fclose(fpk);\n'
            '    SparkNamedPack np; memset(&np, 0, sizeof(np));\n'
            '    assert(SparkNamedPackOpen(ppack, SPARK_NAMED_PACK_MAGIC, SPARK_NAMED_PACK_VERSION, SPARK_NAMED_PACK_ALIGNMENT, &np) == SPARK_STATUS_OK);\n'
            '    SparkNamedPackEntry nt; memset(&nt, 0, sizeof(nt));\n'
            '    assert(SparkNamedPackEntryLoad(&np, "w", &nt) == SPARK_STATUS_OK && nt.bytes == 8u && nt.shape[0] == 2u);\n'
            '    SparkNamedPackClose(&np);\n'
            '    snprintf(pbud, sizeof(pbud), "%s/buddyinfo", dir);\n'
            '    snprintf(pres, sizeof(pres), "%s/min_free_kbytes", dir);\n'
            '    FILE *fres = fopen(pres, "wb"); assert(fres != 0); fputs("4096\\n", fres); fclose(fres);\n'
            '    SparkNvrmHugeSource hs; memset(&hs, 0, sizeof(hs));\n'
            '    hs.buddyinfo = pbud; hs.min_free_kbytes = pres; hs.page_bytes = 4096u; hs.poll_ns = 1000000u;\n'
            '    assert(SparkNvrmHugePagesWait(&hs, 2u << 20, "w19") == SPARK_STATUS_OK);\n'
            '    FILE *fbud = fopen(pbud, "wb"); assert(fbud != 0);\n'
            '    fputs("Node 0, zone   Normal      0      0      0      0      0      0      0      0      0     64      0\\n", fbud); fclose(fbud);\n'
            '    assert(SparkNvrmHugePagesWait(&hs, 4u << 20, "w19") == SPARK_STATUS_OK);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}", f"-I{ROOT / 'text'}",
            f"-I{ROOT / 'tests' / 'cuda_stub'}", f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            f"-I{ROOT / 'runtime' / 'device' / 'nvrm' / 'release' / '580.178.04'}",
            f"-I{ROOT / 'runtime' / 'device' / 'nvrm' / 'vendor' / 'open-gpu-kernel-modules' / '580.178.04'}",
            f"-I{ROOT / 'runtime' / 'device' / 'nvrm' / 'vendor' / 'open-gpu-doc'}",
            str(san_a),
            str(ROOT / "text" / "tokenizer.c"),
            str(ROOT / "runtime" / "prefix_index_file.c"),
            str(ROOT / "runtime" / "named_pack.c"),
            str(ROOT / "runtime" / "device" / "nvrm" / "nvrm_pages.c"),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "build" / "libsparkpipe_model_common.a"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-o", str(bin_a),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(bin_a), str(tdp)], cwd=str(ROOT), check=True)

        # 3b. #2656 (sparkpipe_release_manager.c fd > STDERR_FILENO, ReadPidFile LP64/trailing validation, HTTP Content-Length truncation, RunAgentOnce guards).
        san_b = tdp / "w19_relmgr_san.c"
        bin_b = tdp / "w19_relmgr_san"
        san_b.write_text(
            '#define main SparkReleaseManagerToolMain\n'
            '#include "deployment/tools/sparkpipe_release_manager.c"\n'
            '#undef main\n'
            '#include <assert.h>\n'
            '#include <sys/socket.h>\n'
            'int main(int argc, char **argv) {\n'
            '    assert(argc == 2);\n'
            '    const char *dir = argv[1];\n'
            '    SparkReleaseResolvedRole role; memset(&role, 0, sizeof(role));\n'
            '    snprintf(role.pid_file, sizeof(role.pid_file), "%s/role.pid", dir);\n'
            '    int saved_in = dup(STDIN_FILENO), saved_out = dup(STDOUT_FILENO);\n'
            '    assert(saved_in > STDERR_FILENO && saved_out > STDERR_FILENO);\n'
            '    close(STDIN_FILENO); close(STDOUT_FILENO);\n'
            '    int nfd = -1, lfd = -1;\n'
            '    SparkStatus st_fd = SparkReleaseManagerOpenRoleDescriptors(&role, &nfd, &lfd);\n'
            '    assert(dup2(saved_in, STDIN_FILENO) == STDIN_FILENO && dup2(saved_out, STDOUT_FILENO) == STDOUT_FILENO);\n'
            '    close(saved_in); close(saved_out);\n'
            '    assert(st_fd == SPARK_STATUS_OK && nfd > STDERR_FILENO && lfd > STDERR_FILENO);\n'
            '    close(nfd); close(lfd);\n'
            '    char pidf[512]; snprintf(pidf, sizeof(pidf), "%s/test.pid", dir);\n'
            '    const char *bad_pids[] = { "4294967338\\n", "-7\\n", "0\\n", "123garbage\\n", "   \\n" };\n'
            '    for (size_t i = 0u; i < sizeof(bad_pids) / sizeof(bad_pids[0]); ++i) {\n'
            '        FILE *fp = fopen(pidf, "wb"); assert(fp != 0); fputs(bad_pids[i], fp); fclose(fp);\n'
            '        pid_t p_out = 0;\n'
            '        assert(SparkReleaseManagerReadPidFile(pidf, &p_out) == SPARK_STATUS_PARSE_ERROR);\n'
            '    }\n'
            '    FILE *fp_ok = fopen(pidf, "wb"); assert(fp_ok != 0); fputs(" 12345 \\n", fp_ok); fclose(fp_ok);\n'
            '    pid_t pid_ok = 0;\n'
            '    assert(SparkReleaseManagerReadPidFile(pidf, &pid_ok) == SPARK_STATUS_OK && pid_ok == (pid_t)12345);\n'
            '    char outf[512]; snprintf(outf, sizeof(outf), "%s/http.out", dir);\n'
            '    int sv[2];\n'
            '    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n'
            '    const char *resp_trunc = "HTTP/1.1 200 OK\\r\\nContent-Length: 100\\r\\n\\r\\nshort";\n'
            '    assert(send(sv[1], resp_trunc, strlen(resp_trunc), 0) == (ssize_t)strlen(resp_trunc));\n'
            '    close(sv[1]);\n'
            '    assert(SparkReleaseManagerReadHttpResponseToFile(sv[0], outf) == SPARK_STATUS_IO_ERROR);\n'
            '    close(sv[0]); assert(access(outf, F_OK) != 0);\n'
            '    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n'
            '    const char *resp_badcl = "HTTP/1.1 200 OK\\r\\nContent-Length: nope\\r\\n\\r\\nhello";\n'
            '    assert(send(sv[1], resp_badcl, strlen(resp_badcl), 0) == (ssize_t)strlen(resp_badcl));\n'
            '    close(sv[1]);\n'
            '    assert(SparkReleaseManagerReadHttpResponseToFile(sv[0], outf) == SPARK_STATUS_PARSE_ERROR);\n'
            '    close(sv[0]); assert(access(outf, F_OK) != 0);\n'
            '    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);\n'
            '    const char *resp_ok = "HTTP/1.1 200 OK\\r\\nContent-Length: 5\\r\\n\\r\\nhello";\n'
            '    assert(send(sv[1], resp_ok, strlen(resp_ok), 0) == (ssize_t)strlen(resp_ok));\n'
            '    close(sv[1]);\n'
            '    assert(SparkReleaseManagerReadHttpResponseToFile(sv[0], outf) == SPARK_STATUS_OK);\n'
            '    close(sv[0]);\n'
            '    char buf[16] = {0}; FILE *fo = fopen(outf, "rb"); assert(fo != 0 && fread(buf, 1u, sizeof(buf), fo) == 5u); fclose(fo);\n'
            '    assert(memcmp(buf, "hello", 5u) == 0);\n'
            '    SparkReleaseManagerAgentConfig acfg; memset(&acfg, 0, sizeof(acfg));\n'
            '    assert(SparkReleaseManagerRunAgentOnce(&acfg) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    char huge_dir[SPARK_RELEASE_MAX_PATH_BYTES + 16u]; memset(huge_dir, \'a\', SPARK_RELEASE_MAX_PATH_BYTES); huge_dir[SPARK_RELEASE_MAX_PATH_BYTES] = \'\\0\';\n'
            '    acfg.release_directory = huge_dir;\n'
            '    assert(SparkReleaseManagerRunAgentOnce(&acfg) == SPARK_STATUS_CAPACITY_EXCEEDED);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE", "-D_DARWIN_C_SOURCE",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            f"-I{ROOT / 'model-families' / 'glm52' / 'include'}",
            f"-I{ROOT / 'model-families' / 'k3' / 'include'}",
            f"-I{ROOT / 'deployment' / 'include'}", f"-I{ROOT / 'deployment' / 'src'}",
            str(san_b),
            str(ROOT / "build" / "libsparkpipe_deployment.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-o", str(bin_b),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(bin_b), str(tdp)], cwd=str(ROOT), check=True)

        # 3c. #2665 weightd_mesh.c FormatRecordPath truncation check (preventing rank 0/1 collision) + WriteAll/ReadAll chunked I/O.
        san_c = tdp / "w19_wmesh_san.c"
        bin_c = tdp / "w19_wmesh_san"
        san_c.write_text(
            '#include "node/weightd_mesh.c"\n'
            '#include <assert.h>\n'
            '#if defined(__APPLE__)\n'
            'int memfd_create(const char *name, unsigned int flags) { (void)name; (void)flags; return -1; }\n'
            '#endif\n'
            'uint64_t spark_stub_mlx5_wr_id(uint32_t qpn, uint32_t idx) { (void)qpn; (void)idx; return UINT64_MAX; }\n'
            'int spark_stub_mlx5_cq_live(const struct ibv_cq *cq) { (void)cq; return 0; }\n'
            'int main(void) {\n'
            '    char long_dir[252]; memset(long_dir, \'x\', 250u); long_dir[0] = \'/\'; long_dir[250] = \'\\0\';\n'
            '    weightd_mesh_dir = long_dir;\n'
            '    char p0[256], p1[256];\n'
            '    assert(SparkWeightdMeshFormatRecordPath(p0, sizeof(p0), 0u) == 0);\n'
            '    assert(SparkWeightdMeshFormatRecordPath(p1, sizeof(p1), 1u) == 0);\n'
            '    weightd_mesh_dir = "/tmp/w19-mesh";\n'
            '    assert(SparkWeightdMeshFormatRecordPath(p0, sizeof(p0), 0u) == 1);\n'
            '    assert(SparkWeightdMeshFormatRecordPath(p1, sizeof(p1), 1u) == 1);\n'
            '    assert(strcmp(p0, p1) != 0);\n'
            '    int pfd[2]; assert(pipe(pfd) == 0);\n'
            '    static const char payload[] = "meshdata!";\n'
            '    assert(SparkWeightdMeshWriteAll(pfd[1], payload, 4u) == 0);\n'
            '    assert(SparkWeightdMeshWriteAll(pfd[1], payload + 4u, 5u) == 0);\n'
            '    close(pfd[1]);\n'
            '    char rbuf[9] = {0};\n'
            '    assert(SparkWeightdMeshReadAll(pfd[0], rbuf, sizeof(rbuf)) == 0);\n'
            '    assert(memcmp(rbuf, payload, sizeof(rbuf)) == 0);\n'
            '    assert(SparkWeightdMeshReadAll(pfd[0], rbuf, 1u) == -1);\n'
            '    close(pfd[0]);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror", "-pthread", "-D_GNU_SOURCE",
            f"-I{ROOT / 'tests' / 'ibv_stub'}", f"-I{ROOT / 'tests' / 'cuda_stub'}",
            f"-I{ROOT}", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'model-families' / 'common' / 'include'}",
            str(san_c),
            str(ROOT / "tests" / "ibv_stub" / "verbs.c"),
            str(ROOT / "tests" / "cuda_stub" / "cuda_runtime_stub.c"),
            str(ROOT / "runtime" / "device" / "device.c"),
            str(ROOT / "runtime" / "device" / "program.c"),
            str(ROOT / "tests" / "cuda_stub" / "device_stub.c"),
            str(ROOT / "build" / "libsparkpipe_runtime.a"),
            str(ROOT / "build" / "libsparkpipe_core.a"),
            "-ldl", "-lm", "-o", str(bin_c),
        ], cwd=str(ROOT), check=True)
        subprocess.run([str(bin_c)], cwd=str(ROOT), check=True)


def test_wave20_reuse_stall_delta_and_16_train_bridge_regressions():
    from host_c_compiler import host_c_cc

    # 1. Multi-op intra-block .reuse across zero-GPR-read UDP MOV_U / MOV_I + boolean round-trip elimination.
    w20_src = """
kernel[32, 48] k_w20_reuse_and_bool(global f32* out, f32 u0, f32 u1, f32 u2, u32 n) {
    reg u32 ln = lane_id();
    reg u32 ok = (ln < n) ? 1 : 0;
    reg u32 t1 = (ln < 4) ? 10 : 20;
    reg u32 t2 = (ln < 8) ? 30 : 40;
    reg u32 t3 = (ln < 12) ? 50 : 60;
    reg u32 t4 = (ln < 16) ? 70 : 80;
    reg u32 t5 = (ln < 20) ? 90 : 100;
    reg u32 t6 = (ln < 24) ? 110 : 120;
    reg f32 x = u32_to_f32(ln + t1 + t2 + t3 + t4 + t5 + t6);
    reg f32 a = fma(x, u0, 1.5f);
    reg f32 b = fma(x, u1, a);
    reg f32 c = fma(x, u2, b);
    if (ok == 0) { c = -u32_to_f32(n); }
    stg32(ptr_add(out, ln, 4), f32_as_u32(c));
}
kernel[32, 48] k_w20_bool_clobber_safe(global f32* out, f32 u0, f32 u1, f32 u2, u32 n) {
    reg u32 ln = lane_id();
    reg u32 ok = (ln < n) ? 1 : 0;
    reg f32 x = u32_to_f32(ln + 1);
    reg f32 c = fma(x, u2, fma(x, u1, fma(x, u0, 1.5f)));
    if (ok == 0) { c = -1.0f; }
    stg32(ptr_add(out, ln, 4), f32_as_u32(c));
}
kernel[32, 48] k_w20_ldgdepbar_stalls(global u32* src, global u32* dst, u32 a, u32 b) {
    shared u32 sm[64];
    reg u32 ln = lane_id();
    reg u32 p0 = a + ln;
    reg u32 p1 = b ^ (ln << 1);
    ldgsts32(smem_base(sm) + (ln << 2), ptr_add(src, ln, 4));
    ldgdepbar();
    reg u32 s = (p0 + 3) ^ (p1 + 5);
    s = (s + p0) * 5;
    depbar_le(0);
    ldgsts32(smem_base(sm) + ((ln + 32) << 2), ptr_add(src, ln + 32, 4));
    ldgdepbar();
    depbar_le(0);
    warpsync();
    stg32(ptr_add(dst, ln, 4), lds32(sm, ln) + lds32(sm, ln + 32) + s);
}
"""
    secs_w20, _ = compile_src(w20_src)
    by_w20 = dict(secs_w20)
    ins_rb = by_w20[".text.k_w20_reuse_and_bool"]
    ffma_reuse = [((hi >> 58) & 0x7) for lo, hi in ins_rb if (lo & 0xFFF) in (0x223, 0x823)]
    assert sum(1 for rm in ffma_reuse if (rm & 0x1) != 0) >= 2, f"expected >=2 slot-0 .reuse hits across UDP MOV_U/FFMA chain: {ffma_reuse}"
    # Dead boolean temp `ok = (ln < n) ? 1 : 0` used only in `if (ok == 0)` after 6 predicate clobbers must fold to direct ISETP without SEL_I(_, RZ, 1).
    sel_one = [
        idx for idx, (lo, _) in enumerate(ins_rb)
        if (lo & 0xFFFF) == 0x7807 and ((lo >> 24) & 0xFF) == 0xFF and ((lo >> 32) & 0xFFFFFFFF) == 1
    ]
    assert not sel_one, f"boolean round-trip ok=(ln<n)?1:0 -> if(ok==0) must fold away SEL_I 1: {sel_one}"
    g_rb = bytearray(256)
    cb_rb = bytearray(0x400)
    struct.pack_into("<QfffI", cb_rb, 0x380, 64, 2.0, 3.0, 0.5, 10)
    for ln in (0, 5, 9, 10, 25, 31):
        sim_sm121_lane(ins_rb, ln, cb_rb, g_rb)
        got = struct.unpack_from("<f", g_rb, 64 + ln * 4)[0]
        if ln >= 10:
            assert got == -10.0, (ln, got)
        else:
            tsum = (
                (10 if ln < 4 else 20) + (30 if ln < 8 else 40) + (50 if ln < 12 else 60)
                + (70 if ln < 16 else 80) + (90 if ln < 20 else 100) + (110 if ln < 24 else 120)
            )
            xv = float(ln + tsum)
            exp = xv * 0.5 + (xv * 3.0 + (xv * 2.0 + 1.5))
            assert abs(got - exp) < 1e-4, (ln, got, exp)
        sim_sm121_lane(by_w20[".text.k_w20_bool_clobber_safe"], ln, cb_rb, g_rb)
        got2 = struct.unpack_from("<f", g_rb, 64 + ln * 4)[0]
        exp2 = -1.0 if ln >= 10 else ((ln + 1) * 5.5 + 1.5)
        assert abs(got2 - exp2) < 1e-4, (ln, got2, exp2)

    # 2. LDGDEPBAR stall == 1 when followed by independent ALU, and >=5 cycles before immediate DEPBAR.LE SB0.
    ins_ld = by_w20[".text.k_w20_ldgdepbar_stalls"]
    ldbars = [i for i, (lo, _) in enumerate(ins_ld) if (lo & 0xFFFF) == 0x79AF]
    depbars = [i for i, (lo, _) in enumerate(ins_ld) if (lo & 0xFFFF) == 0x791A]
    assert len(ldbars) == 2 and len(depbars) == 2, (ldbars, depbars)
    st_ld0 = (ins_ld[ldbars[0]][1] >> 41) & 0xF
    assert st_ld0 == 1, f"LDGDEPBAR followed by ALU should issue with 1-cycle stall, got {st_ld0}"
    cyc_ld1_to_dep1 = sum((ins_ld[k][1] >> 41) & 0xF for k in range(ldbars[1], depbars[1]))
    assert cyc_ld1_to_dep1 >= 5, f"LDGDEPBAR -> DEPBAR.LE SB0 must preserve >=5-cycle SB0 propagation, got {cyc_ld1_to_dep1}"

    # 2b. Wave 6F.1: .reuse must never cross GPR-collector clobbers (IMAD.WIDE 64-bit Rc, SHF.R Ra=RZ, HADD2) or scoreboard waits, and dynamic SMEM pads static smem_bytes to 16B.
    w6f_src = """
kernel[32, 48] k_w6f_reuse_hazards_and_dyn_smem(global u32* src, global u32* dst, u64 base, u32 a, u32 b) {
    shared u32 s_odd[13];
    reg u32 ln = lane_id();
    reg u32 v = ldg32_persist(ptr_add(src, ln, 4));
    reg u32 m0 = a & 0xFF;
    reg u64 p = ptr_add(base, ln + m0, 4);
    reg u32 m1 = (a ^ u64_lo(p)) + (b >> 3) + (a * 7);
    if (ln == 0) { sts32(s_odd, 0, a); }
    dyn_sts128(ln << 2, pack_u32x4(v + a, m1, u64_hi(p), b));
    warpsync();
    reg u32x4 q = dyn_lds128(ln << 2);
    stg32(ptr_add(dst, ln, 4), q.x + q.y + lds32(s_odd, 0));
}
"""
    with tempfile.TemporaryDirectory(prefix="skl2-w6f-") as td6:
        td6p = pathlib.Path(td6)
        cub6 = td6p / "w6f.cubin"
        man6 = td6p / "w6f.manifest"
        src6 = td6p / "w6f.skl2"
        src6.write_text(w6f_src, encoding="utf-8")
        r6 = run_skl2c(["--arch", "sm_121a", str(src6), "-o", str(cub6), "--manifest", str(man6)])
        assert r6.returncode == 0, r6.stderr
        m6_txt = man6.read_text(encoding="utf-8")
        assert "smem 64" in m6_txt, f"expected 52B static SMEM + dyn_sts128/dyn_lds128 to round manifest smem to 64B: {m6_txt}"
        ins6 = dict(cubin_code(cub6.read_bytes()))[".text.k_w6f_reuse_hazards_and_dyn_smem"]
        for idx6, (lo6, hi6) in enumerate(ins6[:-1]):
            rm6 = (hi6 >> 58) & 0x7
            if rm6 == 0:
                continue
            j6 = idx6 + 1
            while j6 < len(ins6) and (ins6[j6][0] & 0xFFF) in (0x802, 0xC02):
                j6 += 1
            assert j6 < len(ins6), f"dangling .reuse at {idx6}"
            nlo6, nhi6 = ins6[j6]
            assert (nlo6 & 0xFFFF) not in (0x7918, 0x7B82, 0x7919), f".reuse crossed non-collector op {hex(nlo6 & 0xFFFF)} at {idx6}->{j6}"
            if rm6 & 0x4:
                assert (nlo6 & 0xFFFF) not in (0x7825, 0x7225), f"slot-2 .reuse crossed IMAD.WIDE 64-bit Rc at {idx6}->{j6}"
                assert (lo6 & 0xFFF) == 0x221 or (lo6 & 0xFFFF) == 0x7230 or (nhi6 & 0xFF) == (hi6 & 0xFF) != 0xFF, (
                    f"slot-2 .reuse mismatched Rc at {idx6}->{j6}: {hex(hi6 & 0xFF)} vs {hex(nhi6 & 0xFF)}"
                )

    # 3. Verify all 32 typed C11 launchers in skl2/train/spark_megatron_skl2_bridge.{h,c} against skl2c --manifest ABI.
    train_files = sorted((SKL2_DIR / "train").glob("train_*.skl2"))
    with tempfile.TemporaryDirectory(prefix="skl2-w20-tr-") as td:
        tdp = pathlib.Path(td)
        cub_tr = tdp / "train.cubin"
        man_tr = tdp / "train.manifest"
        r_tr = run_skl2c(["--arch", "sm_121a", *[str(p) for p in train_files], "-o", str(cub_tr), "--manifest", str(man_tr)])
        assert r_tr.returncode == 0, r_tr.stderr
        k_threads: dict[str, int] = {}
        k_pbytes: dict[str, int] = {}
        for mline in man_tr.read_text(encoding="utf-8").splitlines():
            toks = mline.split()
            if len(toks) >= 6 and toks[0] == "bound" and toks[2] == "maxntid":
                k_threads[toks[1]] = int(toks[3])
            elif len(toks) >= 10 and toks[0] == "param":
                end_b = int(toks[9]) + int(toks[7])
                k_pbytes[toks[1]] = max(k_pbytes.get(toks[1], 0), end_b)
        assert len(k_threads) == 32 and len(k_pbytes) == 32, (sorted(k_threads), sorted(k_pbytes))

        harness_c = tdp / "bridge_abi_test.c"
        harness_bin = tdp / "bridge_abi_test"
        harness_c.write_text(
            '#include "spark_megatron_skl2_bridge.h"\n'
            '#include <assert.h>\n'
            '#include <stdio.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            'struct SparkDeviceLibrary { int tag; };\n'
            'struct SparkDeviceKernel { char name[64]; };\n'
            'struct SparkDeviceQueue { int q; };\n'
            'static struct SparkDeviceLibrary g_lib = { 1 };\n'
            'static struct SparkDeviceKernel g_kerns[64];\n'
            'static uint32_t g_kern_n = 0u;\n'
            'SparkStatus SparkDeviceLibraryLoad(SparkDeviceLibrary **lib, const char *path, const char *owner) {\n'
            '    (void)owner; if (!lib || !path || !path[0]) return SPARK_STATUS_INVALID_ARGUMENT;\n'
            '    *lib = &g_lib; g_kern_n = 0u; return SPARK_STATUS_OK;\n'
            '}\n'
            'SparkStatus SparkDeviceLibraryUnload(SparkDeviceLibrary *lib) { assert(lib == &g_lib); return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceKernelCreate(SparkDeviceKernel **k, SparkDeviceLibrary *lib, const char *name) {\n'
            '    assert(lib == &g_lib && g_kern_n < 64u);\n'
            '    snprintf(g_kerns[g_kern_n].name, sizeof(g_kerns[g_kern_n].name), "%s", name);\n'
            '    *k = &g_kerns[g_kern_n++]; return SPARK_STATUS_OK;\n'
            '}\n'
            'SparkStatus SparkDeviceKernelDestroy(SparkDeviceKernel *k) { assert(k != NULL); return SPARK_STATUS_OK; }\n'
            'SparkStatus SparkDeviceKernelLaunch(SparkDeviceQueue *q, const SparkDeviceKernel *k, const SparkDeviceLaunch *l) {\n'
            '    assert(q != NULL && k != NULL && l != NULL && l->constants != NULL && l->dependent == 1u);\n'
            '    printf("%s %u %u %u %u %u\\n", k->name, l->threads.x, l->groups.x, l->groups.y, l->groups.z, l->constant_bytes);\n'
            '    return SPARK_STATUS_OK;\n'
            '}\n'
            'int main(void) {\n'
            '    Skl2TrainBridge br; struct SparkDeviceQueue q = { 7 };\n'
            '    assert(Skl2TrainBridgeOpen(&br, "/tmp/skl2_train.cubin") == SPARK_STATUS_OK);\n'
            '    Skl2SwigluBwdArgs sw = { 0x1000u, 0x2000u, 0x3000u, 4u, 512u };\n'
            '    assert(Skl2TrainLaunchSwigluBwd(&br, &q, &sw) == SPARK_STATUS_OK);\n'
            '    Skl2SwigluBwdArgs sw_bad = sw; sw_bad.rows = 0u;\n'
            '    assert(Skl2TrainLaunchSwigluBwd(&br, &q, &sw_bad) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Skl2RopeBwdArgs rp = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 8u, 16u, 64u };\n'
            '    assert(Skl2TrainLaunchRopeBwd(&br, &q, &rp) == SPARK_STATUS_OK);\n'
            '    Skl2RopeBwdArgs rp_odd = rp; rp_odd.head_dim = 63u;\n'
            '    assert(Skl2TrainLaunchRopeBwd(&br, &q, &rp_odd) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Skl2RmsnormBwdArgs rn = { 0x1000u, 0x2000u, 0x3000u, 0u, 0x5000u, 0x6000u, 12u, 1024u, 1e-6f };\n'
            '    assert(Skl2TrainLaunchRmsnormBwd(&br, &q, &rn) == SPARK_STATUS_OK);\n'
            '    Skl2VocabCeKlArgs vc = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 6u, 32000u, 8u, 1.0f, 0.5f, 1.0f };\n'
            '    assert(Skl2TrainLaunchVocabCeKlBwd(&br, &q, &vc) == SPARK_STATUS_OK);\n'
            '    Skl2AdamwStepArgs ad = { { 0x1000u, 0x2000u, 0x3000u, 1024ull, SPARK_WEIGHTD_ARENA_TRAINABLE, SKL2_TRAIN_REPACK_MXFP8_E4M3 },\n'
            '                             0x4000u, 0x5000u, 0x6000u, 1e-4f, 0.9f, 0.95f, 1.1f, 1.05f, 1e-8f, 0.01f, 1.0f };\n'
            '    assert(Skl2TrainLaunchAdamwRepack(&br, &q, &ad) == SPARK_STATUS_OK);\n'
            '    Skl2MoeCombineBwdArgs mc = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 10u, 8u, 2048u };\n'
            '    assert(Skl2TrainLaunchMoeCombineBwd(&br, &q, &mc) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchMoeExpertHist(&br, &q, 0x1000u, 0x2000u, 600u, 256u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchMoeRouterBiasAuxfree(&br, &q, 0x2000u, 0x3000u, 600u, 256u, 1e-3f, 0.1f) == SPARK_STATUS_OK);\n'
            '    Skl2FlashMlaBwdArgs fm = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 16u, 16u, 8u, 2u, 0.125f, 1u };\n'
            '    assert(Skl2TrainLaunchFlashMlaFwd(&br, &q, &fm) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchFlashMlaBwd(&br, &q, &fm) == SPARK_STATUS_OK);\n'
            '    Skl2GdnKdaBwdArgs gd = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 0xA000u, 4u, 32u, 64u };\n'
            '    assert(Skl2TrainLaunchGdnKdaBwd(&br, &q, &gd) == SPARK_STATUS_OK);\n'
            '    Skl2Mxfp8TransposeQuantArgs tq = { 0x1000u, 0x2000u, 0x3000u, 64u, 96u, 11u, 22u };\n'
            '    assert(Skl2TrainLaunchMxfp8TransposeQuant(&br, &q, &tq) == SPARK_STATUS_OK);\n'
            '    Skl2GroupedMmaDesc gm = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 8u, 64u, 128u, 64u, 2u };\n'
            '    assert(Skl2TrainLaunchGroupedMoeBwdDx(&br, &q, &gm) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchGroupedMoeBwdDw(&br, &q, &gm) == SPARK_STATUS_OK);\n'
            '    SparkDeviceAddress peers[2] = { 0x1000u, 0x2000u };\n'
            '    assert(Skl2TrainLaunchDeterministicAllreduceF32(&br, &q, peers, 2u, 0x3000u, 512u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchDeterministicReduceScatterF32(&br, &q, peers, 2u, 1u, 0x3000u, 256u) == SPARK_STATUS_OK);\n'
            '    Skl2EmbedKtokEngramArgs ek = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 16u, 512u, 255u, 4095u, 0.5f, 0.25f };\n'
            '    assert(Skl2TrainLaunchEmbedKtokEngramFwd(&br, &q, &ek) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchEmbedKtokEngramBwd(&br, &q, &ek) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchGradNormSqF32(&br, &q, 0x1000u, 0x2000u, 2048u) == SPARK_STATUS_OK);\n'
            '    Skl2AdamwBf16ShadowArgs abf = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 2048u, 1e-4f, 0.9f, 0.95f, 1.1f, 1.05f, 1e-8f, 0.01f, 1.0f };\n'
            '    assert(Skl2TrainLaunchAdamwBf16Shadow(&br, &q, &abf) == SPARK_STATUS_OK);\n'
            '    Skl2GqaSpectreeArgs gs = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u, 0x7000u, 0x8000u, 0x9000u, 0xA000u, 0xB000u, 2u, 16u, 24u, 8u, 2u, 2u, 8u, 1u, 0.125f };\n'
            '    assert(Skl2TrainLaunchGqaSpectreeFwd(&br, &q, &gs) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchGqaSpectreeBwdDq(&br, &q, &gs) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchGqaSpectreeBwdDkv(&br, &q, &gs) == SPARK_STATUS_OK);\n'
            '    Skl2GqaSpectreeArgs gs_bad = gs; gs_bad.tree_mask = 0u;\n'
            '    assert(Skl2TrainLaunchGqaSpectreeFwd(&br, &q, &gs_bad) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    assert(Skl2TrainLaunchBf16PackPad64(&br, &q, 0x1000u, 0x2000u, 32u, 96u, 64u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchF32TransPad64Bf16(&br, &q, 0x1000u, 0x2000u, 96u, 32u, 64u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchBf16TransPad64(&br, &q, 0x1000u, 0x2000u, 96u, 32u, 64u) == SPARK_STATUS_OK);\n'
            '    Skl2QmmaBf16GemmArgs qm = { 0x1000u, 0x2000u, 0x3000u, 64u, 64u, 128u, 1.0f, 0.0f };\n'
            '    assert(Skl2TrainLaunchQmmaNtBf16F32(&br, &q, &qm) == SPARK_STATUS_OK);\n'
            '    Skl2QmmaBf16GemmArgs qm_bad = qm; qm_bad.k_pad64 = 96u;\n'
            '    assert(Skl2TrainLaunchQmmaNtBf16F32(&br, &q, &qm_bad) == SPARK_STATUS_INVALID_ARGUMENT);\n'
            '    Skl2GraftGemmArgs gf = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 32u, 64u, 128u, 5u, 0u, 8.0f, 1.0f, 0.0f };\n'
            '    assert(Skl2TrainLaunchGraftGemmFp8NtFwd(&br, &q, &gf) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchGraftGemmInt4NtFwd(&br, &q, &gf) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchArPackF32ToBf16Sys(&br, &q, 0x1000u, 0x2000u, 1000u, 1024u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchArAccumBf16Sys(&br, &q, 0x1000u, 0x2000u, 128u) == SPARK_STATUS_OK);\n'
            '    assert(Skl2TrainLaunchArUnpackBf16SysToF32(&br, &q, 0x1000u, 0x2000u, 1000u, 0.25f) == SPARK_STATUS_OK);\n'
            '    Skl2TrainBridgeClose(&br);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([
            host_c_cc(), "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT / 'include'}", f"-I{SKL2_DIR / 'train'}",
            str(harness_c), str(SKL2_DIR / "train" / "spark_megatron_skl2_bridge.c"),
            "-o", str(harness_bin),
        ], cwd=str(ROOT), check=True)
        out_tr = subprocess.run([str(harness_bin)], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip().splitlines()
        assert len(out_tr) == 32, out_tr
        seen_tr = set()
        for line in out_tr:
            kn, bx, gx, gy, gz, cbytes = line.split()
            seen_tr.add(kn)
            assert int(bx) == k_threads[kn], (kn, bx, k_threads[kn])
            assert int(cbytes) == k_pbytes[kn], f"{kn}: bridge constant_bytes={cbytes} != skl2c param_bytes={k_pbytes[kn]}"
            assert int(gx) > 0 and int(gy) > 0 and int(gz) > 0, line
            if kn == "mxfp8_transpose_quant_k128":
                assert (int(gx), int(gy)) == (3, 2), f"transpose grid must map cols->x (3), rows->y (2): {line}"
        assert len(seen_tr) == 32, seen_tr


def test_wave21_bar_pdef_pred_fwd_and_gqa_occ_regressions():
    from cmetric_lib import parse_manifest
    from pathlib import Path

    # 1. opt_dedup_phys pure-ALU CSE across barrier() + dominator tree + predicated @P read-only copy forwarding,
    #    plus opt_ldc64_step predicated partial-overwrite safety on a 64-bit register pair.
    w21_src = """
kernel[32, 32] k_w21_bar_cse_and_pred_fwd(global u32* out, u64 ptr, u32 k, u32 lim) {
    shared u32 sm[32];
    reg u32 ln = lane_id();
    reg u32 addr = (ln << 4) + 128;
    reg u32 cst = 0x12345;
    sts32(sm, ln, addr ^ cst);
    barrier();
    reg u32 addr2 = (ln << 4) + 128;
    reg u32 acc = lds32(sm, (ln + 1) & 31) + addr2;
    if (ln < lim) {
        reg u32 addr3 = (ln << 4) + 128;
        acc = acc + addr3 + cst + k;
    }
    reg u64 p = ptr;
    if ((ln & 1) != 0) {
        p[0] = p[0] + 16;
    }
    reg u32 lo = ldg32_persist(p);
    stg32(ptr_add(out, ln, 4), acc + lo);
}
"""
    secs_w21, _ = compile_src(w21_src)
    ins_w21 = dict(secs_w21)[".text.k_w21_bar_cse_and_pred_fwd"]
    # `(ln << 4) + 128` must be computed once (SHF/IMAD + IADD3 +128) and reused across barrier() and into `if (ln < lim)`.
    iadd_128 = [
        idx for idx, (lo, _) in enumerate(ins_w21)
        if (lo & 0xFFF) == 0x810 and ((lo >> 32) & 0xFFFFFFFF) == 128
    ]
    assert len(iadd_128) == 1, f"expected pure (ln<<4)+128 CSE across barrier() and dominator branch, got {len(iadd_128)} IADD3 +128 ops"

    g_w21 = bytearray(512)
    struct.pack_into("<I", g_w21, 256, 1000)
    struct.pack_into("<I", g_w21, 272, 2000)
    cb_w21 = bytearray(0x400)
    struct.pack_into("<QQII", cb_w21, 0x380, 64, 256, 77, 16)
    # Single-lane sim_sm121_lane uses lane-local SMEM unless pre-seeded; verify predicated 64-bit partial write + branch CSE on self-read kernel too.
    w21_lane_src = """
kernel[32, 32] k_w21_pred_ldc64_safe(global u32* out, u64 ptr, u32 k, u32 lim) {
    reg u32 ln = lane_id();
    reg u32 addr = (ln << 4) + 128;
    reg u32 cst = 0x12345;
    reg u32 acc = addr ^ cst;
    if (ln < lim) {
        acc = acc + ((ln << 4) + 128) + cst + k;
    }
    reg u64 p = ptr;
    if ((ln & 1) != 0) {
        p[0] = p[0] + 16;
    }
    stg32(ptr_add(out, ln, 4), acc + ldg32_persist(p));
}
"""
    ins_lane = dict(compile_src(w21_lane_src)[0])[".text.k_w21_pred_ldc64_safe"]
    for ln in (0, 1, 15, 16, 17, 31):
        sim_sm121_lane(ins_lane, ln, cb_w21, g_w21)
        got = struct.unpack_from("<I", g_w21, 64 + ln * 4)[0]
        addr = (ln << 4) + 128
        exp = addr ^ 0x12345
        if ln < 16:
            exp = (exp + addr + 0x12345 + 77) & 0xFFFFFFFF
        exp = (exp + (2000 if (ln & 1) else 1000)) & 0xFFFFFFFF
        assert got == exp, (ln, got, exp)

    # 2. Verify SM121 occupancy register caps on sh_gqa_shard_tiled_{192_128,512_512}_d (<=168 regs -> 12 warps)
    #    and std_gemm_grp_fp8_32x128 (<=128 regs -> 16 warps).
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for rel, checks in (
            ("skl2/kernels/attention.skl2", {"sh_gqa_shard_tiled_192_128_d": 168, "sh_gqa_shard_tiled_512_512_d": 168}),
            ("skl2/kernels/mma_gemm.skl2", {"std_gemm_grp_fp8_32x128": 128}),
        ):
            cub = td_p / "out.cubin"
            man = td_p / "out.manifest"
            res = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(cub), "--manifest", str(man)])
            assert res.returncode == 0, res.stderr
            kmap = parse_manifest(man.read_text(encoding="utf-8"))
            for kn, cap in checks.items():
                assert kmap[kn]["registers"] <= cap, f"{kn} registers={kmap[kn]['registers']} exceeds cap {cap}"


def test_wave22_post_phys_load_height_and_16warp_fp8_occ_regressions():
    from cmetric_lib import parse_manifest
    from pathlib import Path

    # 1. Post-regalloc list_schedule_block gives non-store variable-latency loads whose consumer is in a successor block
    #    base critical-path height vh (32 for LDG, 18 for LDS/LDSM) so address ALU + LDG hoist ahead of independent ALU chains.
    w22_src = """
kernel[32, 32] k_w22_cross_blk_load_sched(global u32* src, global u32* dst, u32 a, u32 b, u32 lim) {
    reg u32 ln = lane_id();
    reg u32 x = (ln ^ a) + b;
    x = (x * 5 + 3) ^ (x << 2);
    x = (x * 7 + 11) ^ (x >> 1);
    x = (x * 9 + 13) ^ a;
    reg u32 pf = ldg32_persist(ptr_add(src, ln * 3 + 1, 4));
    if (ln < lim) {
        x = x + pf;
    }
    stg32(ptr_add(dst, ln, 4), x);
}
"""
    ins_w22 = dict(compile_src(w22_src)[0])[".text.k_w22_cross_blk_load_sched"]
    ldg_pos = next(idx for idx, (lo, _) in enumerate(ins_w22) if (lo & 0xFFF) == 0x981)
    bssy_or_bra = next(idx for idx, (lo, _) in enumerate(ins_w22) if (lo & 0xFFF) in (0x945, 0x947, 0x547))
    assert bssy_or_bra - ldg_pos >= 4, f"expected cross-block LDG + addr ALU to hoist ahead of independent ALU chain: ldg={ldg_pos}, br={bssy_or_bra}"

    g_w22 = bytearray(512)
    for i in range(96):
        struct.pack_into("<I", g_w22, 128 + i * 4, 1000 + i * 17)
    cb_w22 = bytearray(0x400)
    struct.pack_into("<QQIII", cb_w22, 0x380, 128, 0, 0x5A, 7, 16)
    for ln in (0, 5, 15, 16, 31):
        sim_sm121_lane(ins_w22, ln, cb_w22, g_w22)
        got = struct.unpack_from("<I", g_w22, ln * 4)[0]
        x = ((ln ^ 0x5A) + 7) & 0xFFFFFFFF
        x = (((x * 5 + 3) & 0xFFFFFFFF) ^ ((x << 2) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = (((x * 7 + 11) & 0xFFFFFFFF) ^ (x >> 1)) & 0xFFFFFFFF
        x = (((x * 9 + 13) & 0xFFFFFFFF) ^ 0x5A) & 0xFFFFFFFF
        if ln < 16:
            x = (x + 1000 + (ln * 3 + 1) * 17) & 0xFFFFFFFF
        assert got == x, (ln, got, x)

    # 2. Verify all 9 Wave 22 FP8 GEMM & MoE m64/m96 kernels compile at <=128 regs (16 active warps on SM121).
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for rel, kns in (
            ("skl2/kernels/mma_gemm.skl2", ("std_gemm_mma_fp8_128", "std_gemm_grp_fp8_64x128")),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    "g5n_moe_mma_w1_act_fp8_m64",
                    "glm52_moe_mma_w1_act_fp8_m64",
                    "ling_moe_mma_w1w3_fp8_m32",
                    "ling_moe_mma_w1w3_fp8_m64",
                    "hy4_moe_mma_w1w3_fp8_m64",
                    "hy4_moe_mma_w2_fp8_m64",
                    "hy4_moe_mma_w2_fp8_m96",
                ),
            ),
        ):
            cub = td_p / "out.cubin"
            man = td_p / "out.manifest"
            res = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(cub), "--manifest", str(man)])
            assert res.returncode == 0, res.stderr
            kmap = parse_manifest(man.read_text(encoding="utf-8"))
            for kn in kns:
                assert kmap[kn]["registers"] <= 128, f"{kn} registers={kmap[kn]['registers']} exceeds 128-reg 16-warp cap"


def test_wave23_ureg_loops_and_licm():
    try:
        from cmetric_lib import parse_cubin_text_sections, parse_manifest
    except ImportError:
        from tests.cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    @export
    kernel[32, 32] w23_ureg_loop_sim(global u32* out, u32 n, u32 scale) {
        reg u32 lane = lane_id();
        reg u32 acc = 0;
        for (ureg u32 i = 0; i < n; i += 1) {
            ureg u32 term = i * scale + 3;
            acc = acc + term + (lane * scale);
        }
        stg32(ptr_add(out, lane, 4), acc);
    }
    '''
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        sk = p / "w23.skl2"
        cb = p / "w23.cubin"
        mf = p / "w23.manifest"
        sk.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb), "--manifest", str(mf)])
        assert res.returncode == 0, res.stderr
        insns = parse_cubin_text_sections(cb.read_bytes())["w23_ureg_loop_sim"]
        has_uisetp = any((lo & 0xFFFF) in (0x728C, 0x788C) for lo, _ in insns)
        has_bra_u = any((lo & 0xFFFF) == 0x7547 and ((lo >> 32) & 1) == 1 and (((lo >> 24) & 7) != 7) and ((hi >> 23) & 0x1F) == 0x17 for lo, hi in insns)
        assert has_uisetp and has_bra_u, "expected hardware UISETP + uniform-predicated BRA.U (0x7547)"
        cbank = bytearray(0x400)
        out_addr = 0x100
        struct.pack_into("<QII", cbank, 0x380, out_addr, 5, 7)
        gmem = bytearray(0x400)
        for lane in (0, 3, 31):
            sim_sm121_lane(insns, lane, bytes(cbank), gmem)
            got = struct.unpack_from("<I", gmem, out_addr + 4 * lane)[0]
            exp = sum((i * 7 + 3) + lane * 7 for i in range(5))
            assert got == exp, f"lane {lane}: got {got}, expected {exp}"
        r2ur_src = '''
        @export
        kernel[32, 32] w23_r2ur_sb(global u32* inp, global u32* out) {
            reg u32 v = shfl_idx(ldg32_stream(inp), 0);
            ureg u64 dst = ptr_add(out, v, 4);
            stg32(dst, v + 1);
        }
        '''
        sk.write_text(r2ur_src, encoding="utf-8")
        res_r2u = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb)])
        assert res_r2u.returncode == 0, res_r2u.stderr
        r2u_insns = parse_cubin_text_sections(cb.read_bytes())["w23_r2ur_sb"]
        r2u_his = [hi for lo, hi in r2u_insns if (lo & 0xFFF) == 0x2CA]
        assert r2u_his and all((hi & 0x00FF0000) == 0x000E0000 and ((hi >> 46) & 7) == 7 for hi in r2u_his), "R2UR must encode SM121a 0x000E0000 fixed-latency without wr scoreboard"
        for rel, caps in (
            (
                "skl2/kernels/attention.skl2",
                {
                    "sh_attn_latent_prefill_q16_dense": 80,
                    "sh_attn_latent_prefill_q16_sparse": 80,
                    "sh_gqa_shard_tiled_256_256_d": 128,
                    "sh_gqa_shard_tiled_256_256_p": 128,
                },
            ),
            (
                "skl2/kernels/recurrent.skl2",
                {
                    "sh_delta_rule_chunk_16": 80,
                    "sh_delta_rule_chunk_32": 128,
                    "sh_delta_rule_chunk_64": 128,
                    "sh_delta_rule_chunk_128": 128,
                },
            ),
        ):
            c_out = p / "occ.cubin"
            m_out = p / "occ.manifest"
            r_occ = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_occ.returncode == 0, r_occ.stderr
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn, lim in caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"


def test_wave24_lop3_reuse_dom1024_preheader_movu_and_stages2_depbar():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    kernel[32, 32] w24_lop3_iadd3_reuse_and_prehdr(global u32* out, u32 n, u32 a, u32 b, u32 c, u32 d) {
        reg u32 ln = lane_id();
        reg u32 acc = 0;
        for (reg u32 i = 0; i < n; i += 1) {
            reg u32 x = ln + i;
            reg u32 l0 = (a & b) | x;
            reg u32 l1 = (x ^ c) & 0x7FFFu;
            reg u32 s0 = c - x + d;
            reg u32 s1 = d - a + x;
            acc = acc + (l0 ^ l1) + (s0 ^ s1);
        }
        for (reg u32 j = 0; j < n; j += 1) {
            acc = acc + ((j + a) ^ (b + c + d));
        }
        stg32(ptr_add(out, ln, 4), acc);
    }
    '''
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        sk, cb, mf = p / "w24.skl2", p / "w24.cubin", p / "w24.manifest"
        sk.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb), "--manifest", str(mf)])
        assert res.returncode == 0, res.stderr
        insns = dict(parse_cubin_text_sections(cb.read_bytes()))["w24_lop3_iadd3_reuse_and_prehdr"]
        reuse_cnt = sum(bin((hi >> 58) & 0xF).count("1") for _, hi in insns)
        assert reuse_cnt >= 2, f"expected >=2 .reuse bits on LOP3/signed-IADD3 loop, got {reuse_cnt}"
        cbank = bytearray(0x400)
        out_addr = 0x100
        n_v, a_v, b_v, c_v, d_v = 4, 0x13579BDF, 0x2468ACE0, 0x10203040, 0x05060708
        struct.pack_into("<QIIIII", cbank, 0x380, out_addr, n_v, a_v, b_v, c_v, d_v)
        gmem = bytearray(0x400)
        for lane in (0, 7, 31):
            sim_sm121_lane(insns, lane, bytes(cbank), gmem)
            got = struct.unpack_from("<I", gmem, out_addr + 4 * lane)[0]
            acc = 0
            for i in range(n_v):
                x = (lane + i) & 0xFFFFFFFF
                l0 = ((a_v & b_v) | x) & 0xFFFFFFFF
                l1 = (x ^ c_v) & 0x7FFF
                s0 = (c_v - x + d_v) & 0xFFFFFFFF
                s1 = (d_v - a_v + x) & 0xFFFFFFFF
                acc = (acc + (l0 ^ l1) + (s0 ^ s1)) & 0xFFFFFFFF
            for j in range(n_v):
                acc = (acc + (((j + a_v) & 0xFFFFFFFF) ^ ((b_v + c_v + d_v) & 0xFFFFFFFF))) & 0xFFFFFFFF
            assert got == acc, f"lane {lane}: got {hex(got)}, expected {hex(acc)}"

        for rel, req_depbar1, reg_caps in (
            (
                "skl2/kernels/mma_gemm.skl2",
                ("std_gemm_mma_bf16_128", "std_gemm_mma_fp8_128", "std_gemm_mma_mxfp8_128", "glm52_kv_b_value_mma_gate_128"),
                {"std_gemm_mma_fp8_128": 128, "std_gemm_mma_mxfp8_128": 128},
            ),
            (
                "skl2/kernels/indexer.skl2",
                ("index_q_mma_skip_32x64", "hy4_index_q_mma_skip_bf16_256", "hy4_index_q_mma_skip_fp8_256"),
                {},
            ),
            (
                "skl2/kernels/attention.skl2",
                ("k3_expanded_gather_prefill_256",),
                {"sh_gqa_shard_tiled_256_256_p": 128},
            ),
        ):
            c_out, m_out = p / "dep.cubin", p / "dep.manifest"
            r_dep = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_dep.returncode == 0, r_dep.stderr
            secs = dict(parse_cubin_text_sections(c_out.read_bytes()))
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn in req_depbar1:
                dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                assert dnz >= 1, f"expected async depbar_le(>=1) in {kn}, got dnz={dnz}"
            for kn, lim in reg_caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"


def test_wave25_load_unalias_dom_movu_nvfp4_moe_and_skinny_occ():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    kernel[32, 64] w25_load_unalias_and_dom_movu(global u32* a, global u32* b, global u32* out, u32 bias, u32 scale) {
        reg u32 ln = lane_id();
        ureg u32 ub = bias + 3u;
        ureg u32 us = scale ^ 5u;
        reg u32 v0 = ldg32_stream(ptr_add(a, ln, 4));
        reg u32 acc = v0;
        reg u32 v1 = ldg32_stream(ptr_add(a, ln + 32u, 4));
        acc = acc + v1;
        reg u32x4 q0 = ldg128_stream(ptr_add(b, ln, 16));
        acc = acc + q0[0] + q0[1] + q0[2] + q0[3];
        reg u32x4 q1 = ldg128_stream(ptr_add(b, ln + 32u, 16));
        acc = acc + q1[0] + q1[3];
        if (ln < 16u) {
            acc = acc + ldg32_stream(ptr_add(a, ln, 4)) + (ln * ub) + ((ln + 1u) * ub) + (ln * us);
        } else {
            acc = acc + ((ln + 7u) * ub) + ((ln + 9u) * us);
        }
        acc = acc + ((ln + 3u) * ub) + ((ln + 5u) * us);
        stg32(ptr_add(out, ln, 4), acc);
    }
    '''
    secs, _ = compile_src(src)
    insns = secs[0][1]
    ldg_dsts = {((lo >> 16) & 0xFF) for lo, _ in insns if (lo & 0xFFF) == 0x981}
    ldg_wrs = {((hi >> 46) & 7) for lo, hi in insns if (lo & 0xFFF) == 0x981 and ((hi >> 46) & 7) < 6}
    assert len(ldg_dsts) >= 3 and len(ldg_wrs) >= 2, f"expected opt_unalias_loads >=3 dsts / >=2 scoreboards, got dsts={ldg_dsts}, wrs={ldg_wrs}"
    mov_u_urs = [((lo >> 32) & 0xFF) for lo, _ in insns if (lo & 0xFFF) == 0xC02]
    assert len(mov_u_urs) == len(set(mov_u_urs)), f"expected pre-BSSY dom/intra MOV_U dedup, got {mov_u_urs}"

    gmem = bytearray(0x1000)
    cbank = bytearray(0x400)
    a_off, b_off, out_off = 0x100, 0x300, 0xE00
    bias_v, scale_v = 19, 42
    struct.pack_into("<QQQII", cbank, 0x380, a_off, b_off, out_off, bias_v, scale_v)
    for i in range(64):
        struct.pack_into("<I", gmem, a_off + i * 4, 1000 + i * 7)
        for k in range(4):
            struct.pack_into("<I", gmem, b_off + i * 16 + k * 4, 10 + i * 4 + k)
    ub_v = (bias_v + 3) & 0xFFFFFFFF
    us_v = (scale_v ^ 5) & 0xFFFFFFFF
    for lane in (0, 7, 16, 31):
        sim_sm121_lane(insns, lane, bytes(cbank), gmem)
        got = struct.unpack_from("<I", gmem, out_off + lane * 4)[0]
        v0 = 1000 + lane * 7
        v1 = 1000 + (lane + 32) * 7
        q0 = [10 + lane * 4 + k for k in range(4)]
        q1 = [10 + (lane + 32) * 4 + k for k in range(4)]
        exp = (v0 + v1 + sum(q0) + q1[0] + q1[3]) & 0xFFFFFFFF
        if lane < 16:
            exp = (exp + v0 + lane * ub_v + (lane + 1) * ub_v + lane * us_v) & 0xFFFFFFFF
        else:
            exp = (exp + (lane + 7) * ub_v + (lane + 9) * us_v) & 0xFFFFFFFF
        exp = (exp + (lane + 3) * ub_v + (lane + 5) * us_v) & 0xFFFFFFFF
        assert got == exp, f"lane {lane}: got {hex(got)}, expected {hex(exp)}"

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, req_depbar1, reg_caps in (
            ("skl2/kernels/inkling2.skl2", ("ink2_moe_mxfp8_mma_w1w3_m32", "ink2_moe_nvfp4_mma_w1w3_m64"), {}),
            ("skl2/kernels/raon1.skl2", ("raon1_moe_mxfp8_mma_w1w3_m32", "raon1_moe_mxfp8_mma_w2_m64"), {}),
            ("skl2/kernels/moe_mma.skl2", ("g5n_shared_down_finalize_add_mma_m32", "g5n_shared_down_finalize_add_mma_m64"), {}),
            ("skl2/kernels/linear.skl2", (), {"std_linear_skinny_dense_mxfp4_r16": 80, "std_linear_skinny_dense_bf16_r8": 64}),
        ):
            c_out, m_out = p / "w25.cubin", p / "w25.manifest"
            r_out = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_out.returncode == 0, r_out.stderr
            secs_k = dict(parse_cubin_text_sections(c_out.read_bytes()))
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn in req_depbar1:
                dnz = sum(1 for lo, _ in secs_k[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                assert dnz >= 1, f"expected async depbar_le(>=1) in {kn}, got dnz={dnz}"
            for kn, lim in reg_caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"


def test_wave26_wide_movr_fwd_intraloop_movu_and_async_depbar():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    kernel[32, 32] w26_wide_movr_and_intraloop_movu(global u32* out, global u32* data, u32 n, u32 ub, u32 us) {
        reg u32 ln = lane_id();
        reg u32x4 q0 = ldg128_persist(ptr_add(data, ln << 2, 4));
        reg u32x4 cp = pack_u32x4(q0[0], q0[1], q0[2], q0[3]);
        stg128(ptr_add(out, (ln + 32u) << 2, 4), cp);
        q0 = ldg128_persist(ptr_add(data, (ln + 32u) << 2, 4));
        reg u32 acc = q0[0] + q0[3];
        for (ureg u32 i = 0u; i < n; i += 1u) {
            ureg u32 ui = ((i + 1u) * ub) ^ us;
            reg u32 br = 0u;
            if (ln < 16u) {
                br = ldg32_stream(ptr_add(data, ln + i, 4)) + (ln ^ ui) + (ln * ui);
            } else {
                br = ((ln + 7u) ^ ui) + ((ln + 3u) * ui);
            }
            acc = acc + br + (ui ^ (ln + 5u));
        }
        stg32(ptr_add(out, ln, 4), acc);
    }
    '''
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        sk, cb, mf = p / "w26.skl2", p / "w26.cubin", p / "w26.manifest"
        sk.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb), "--manifest", str(mf)])
        assert res.returncode == 0, res.stderr
        insns = dict(parse_cubin_text_sections(cb.read_bytes()))["w26_wide_movr_and_intraloop_movu"]
        mov_r_cnt = sum(1 for lo, _ in insns if (lo & 0xFFF) == 0x202)
        assert mov_r_cnt == 0, f"expected 4-wide MOV_R quad forwarded away (0 MOV_R), got {mov_r_cnt}"
        mov_u_urs = [((lo >> 24) & 0xFF) for lo, _ in insns if (lo & 0xFFF) == 0x802 and ((lo >> 24) & 0xFF) < 63]
        dup_urs = [u for u in set(mov_u_urs) if mov_u_urs.count(u) > 1]
        assert not dup_urs, f"expected intra-loop dominator MOV_U hoisting to eliminate duplicate UR reads, got {mov_u_urs}"

        cbank = bytearray(0x400)
        out_addr, data_addr = 0x100, 0x600
        n_v, ub_v, us_v = 3, 19, 0x5A3C
        struct.pack_into("<QQIII", cbank, 0x380, out_addr, data_addr, n_v, ub_v, us_v)
        gmem_init = bytearray(0x1000)
        for idx in range(256):
            struct.pack_into("<I", gmem_init, data_addr + 4 * idx, 100 + idx)
        for lane in (0, 15, 16, 31):
            gmem = bytearray(gmem_init)
            sim_sm121_lane(insns, lane, bytes(cbank), gmem)
            got_q = struct.unpack_from("<IIII", gmem, out_addr + 16 * (lane + 32))
            exp_q = tuple(100 + 4 * lane + k for k in range(4))
            assert got_q == exp_q, f"lane {lane} quad: got {got_q}, expected {exp_q}"
            got = struct.unpack_from("<I", gmem, out_addr + 4 * lane)[0]
            q1 = [100 + 4 * (lane + 32) + k for k in range(4)]
            exp = (q1[0] + q1[3]) & 0xFFFFFFFF
            for i in range(n_v):
                ui = (((i + 1) * ub_v) & 0xFFFFFFFF) ^ us_v
                if lane < 16:
                    br = ((100 + lane + i) + (lane ^ ui) + ((lane * ui) & 0xFFFFFFFF)) & 0xFFFFFFFF
                else:
                    br = (((lane + 7) ^ ui) + (((lane + 3) * ui) & 0xFFFFFFFF)) & 0xFFFFFFFF
                exp = (exp + br + (ui ^ (lane + 5))) & 0xFFFFFFFF
            assert got == exp, f"lane {lane}: got {hex(got)}, expected {hex(exp)}"

        for rel, req_depbar1, reg_caps in (
            ("skl2/kernels/mxfp_gemm.skl2", (), {"d41_mx_gemm_batch16_n8": 80, "d41_mx_gemm_batch16_n16": 80}),
            (
                "skl2/kernels/mma_gemm.skl2",
                ("g5n_kda_up_decay_beta_mma_256",),
                {
                    "std_gemm_mma_mxfp4_128": 128,
                    "std_gemm_mma_nvfp4_128": 128,
                },
            ),
            ("skl2/kernels/moe_mma.skl2", (), {"std_cell_mma_128": 128}),
        ):
            c_out, m_out = p / "w26k.cubin", p / "w26k.manifest"
            r_out = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_out.returncode == 0, r_out.stderr
            secs_k = dict(parse_cubin_text_sections(c_out.read_bytes()))
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn in req_depbar1:
                dnz = sum(1 for lo, _ in secs_k[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                assert dnz >= 1, f"expected async depbar_le(>=1) in {kn}, got dnz={dnz}"
            for kn, lim in reg_caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"
            if "std_cell_mma_128" in secs_k:
                assert kmap["std_cell_mma_128"]["smem"] == 16384
                bar_cnt = sum(1 for lo, _ in secs_k["std_cell_mma_128"] if (lo & 0xFFFF) == 0x7B1D)
                assert bar_cnt in (2, 3), f"expected 2..3 BAR.SYNC (1 inner K-loop + optional peeled drain + 1 persistent row loop) in std_cell_mma_128, got {bar_cnt}"


def test_wave27_mwar_read_fwd_tri16_shfl_and_24_32warp_latent_partial():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    kernel[32, 48] w27_hmma_mwar_read_fwd(global u32* out, global u32* src) {
        reg u32 ln = lane_id();
        reg u32x4 a = ldg128_persist(ptr_add(src, ln << 2, 4));
        reg u32x2 b = ldg64_persist(ptr_add(src, (ln + 32u) << 1, 4));
        reg f32x4 acc = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f);
        acc = hmma16816_bf16(a, b, acc);
        reg u32x4 cp = pack_u32x4(a[0], a[1], a[2], a[3]);
        stg128(ptr_add(out, (ln + 32u) << 2, 4), cp);
        a = ldg128_persist(ptr_add(src, (ln + 64u) << 2, 4));
        stg32(ptr_add(out, ln, 4), f32_as_u32(acc[0]) ^ a[0]);
    }
    kernel[32, 32] w27_ur64_mate_sim(global u32* out, global u32* base, u32 n, u32 stride) {
        reg u32 ln = lane_id();
        ureg u64 p = ptr_add(base, stride, 4);
        reg u32 acc = ln + 7u;
        for (ureg u32 i = 0u; i < n; i += 1u) {
            reg u32 v0 = ldg32_stream(ptr_add(base, ln + i, 4));
            acc = ((acc ^ v0) + (ln * 3u)) ^ (i + 11u);
            acc = (acc + (v0 >> 1)) ^ ((acc << 3) + 5u);
            acc = (acc ^ (v0 * 7u)) + (ln ^ 0x5Au);
        }
        reg u32 tail = ldg32_persist(ptr_add(p, ln, 4));
        stg32(ptr_add(out, ln, 4), acc + tail);
    }
    '''
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        sk, cb, mf = p / "w27.skl2", p / "w27.cubin", p / "w27.manifest"
        sk.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb), "--manifest", str(mf)])
        assert res.returncode == 0, res.stderr
        secs = dict(parse_cubin_text_sections(cb.read_bytes()))
        ins_hmma = secs["w27_hmma_mwar_read_fwd"]
        mov_r_cnt = sum(1 for lo, _ in ins_hmma if (lo & 0xFFF) == 0x202)
        assert mov_r_cnt == 0, f"expected post-HMMA 4-wide MOV_R forwarded across read-only mwar (0 MOV_R), got {mov_r_cnt}"

        ins_sim = secs["w27_ur64_mate_sim"]
        cbank = bytearray(0x400)
        out_addr, base_addr = 0x100, 0x500
        n_v, stride_v = 4, 48
        struct.pack_into("<QQII", cbank, 0x380, out_addr, base_addr, n_v, stride_v)
        gmem_init = bytearray(0x1000)
        for idx in range(128):
            struct.pack_into("<I", gmem_init, base_addr + 4 * idx, (idx * 131 + 29) & 0xFFFFFFFF)
        for lane in (0, 15, 16, 31):
            gmem = bytearray(gmem_init)
            sim_sm121_lane(ins_sim, lane, bytes(cbank), gmem)
            got = struct.unpack_from("<I", gmem, out_addr + 4 * lane)[0]
            acc = (lane + 7) & 0xFFFFFFFF
            for i in range(n_v):
                v0 = ((lane + i) * 131 + 29) & 0xFFFFFFFF
                acc = (((acc ^ v0) + ((lane * 3) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ (i + 11)
                acc = ((acc + (v0 >> 1)) & 0xFFFFFFFF) ^ ((((acc << 3) & 0xFFFFFFFF) + 5) & 0xFFFFFFFF)
                acc = ((acc ^ ((v0 * 7) & 0xFFFFFFFF)) + (lane ^ 0x5A)) & 0xFFFFFFFF
            tail = ((stride_v + lane) * 131 + 29) & 0xFFFFFFFF
            exp = (acc + tail) & 0xFFFFFFFF
            assert got == exp, f"lane {lane}: got {hex(got)}, expected {hex(exp)}"

        for rel, reg_caps, smem_eq in (
            (
                "skl2/kernels/recurrent.skl2",
                {
                    "sh_delta_rule_chunk_16": 80,
                    "sh_delta_rule_chunk_32": 80,
                },
                {},
            ),
            (
                "skl2/kernels/attention.skl2",
                {
                    "sh_attn_latent_partial_512_64_h1": 64,
                    "sh_attn_latent_partial_512_0_h1": 64,
                    "sh_attn_latent_partial_512_64_h2": 80,
                    "sh_attn_latent_partial_512_0_h2": 80,
                },
                {
                    "sh_attn_latent_partial_512_64_h1": 8304,
                    "sh_attn_latent_partial_512_0_h1": 8304,
                    "sh_attn_latent_partial_512_64_h2": 16592,
                    "sh_attn_latent_partial_512_0_h2": 16592,
                },
            ),
        ):
            c_out, m_out = p / "w27k.cubin", p / "w27k.manifest"
            r_out = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_out.returncode == 0, r_out.stderr
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn, lim in reg_caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"
            for kn, exp_sm in smem_eq.items():
                assert kmap[kn]["smem"] == exp_sm, f"{kn} smem={kmap[kn]['smem']} != {exp_sm}"


def test_wave28_lop3i_imad1_reuse_16warp_moe_w2_m64_and_async_depbar():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest
    src = '''
    kernel[32, 32] w28_lop3i_imad1_reuse_sim(global u32* out, global u32* src, u32 k) {
        reg u32 ln = lane_id();
        reg u32 a = ldg32_persist(ptr_add(src, ln, 4));
        reg u32 b = ldg32_persist(ptr_add(src, ln + 32u, 4));
        reg u32 c = (b ^ 0x5A5A5A5Au) + k;
        reg u32 d = (a & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
        reg u32 e = (k * 1u) + b;
        stg32(ptr_add(out, ln, 4), (c ^ d) + e);
    }
    '''
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        sk, cb, mf = p / "w28.skl2", p / "w28.cubin", p / "w28.manifest"
        sk.write_text(src, encoding="utf-8")
        res = run_skl2c(["--arch", "sm121", str(sk), "-o", str(cb), "--manifest", str(mf)])
        assert res.returncode == 0, res.stderr
        secs = dict(parse_cubin_text_sections(cb.read_bytes()))
        ins_sim = secs["w28_lop3i_imad1_reuse_sim"]
        lop3i_reuse = [hi for lo, hi in ins_sim if (lo & 0xFFFF) == 0x7812 and (((hi >> 58) & 1) or ((hi >> 60) & 1))]
        assert len(lop3i_reuse) >= 1, "expected LOP3_I non-RZ 3-input op to commute and set .reuse"

        cbank = bytearray(0x400)
        out_addr, src_addr, k_val = 0x100, 0x400, 0x13572468
        struct.pack_into("<QQI", cbank, 0x380, out_addr, src_addr, k_val)
        gmem_init = bytearray(0x1000)
        for idx in range(64):
            struct.pack_into("<I", gmem_init, src_addr + 4 * idx, (idx * 0x10203041 + 0x77) & 0xFFFFFFFF)
        for lane in (0, 7, 16, 31):
            gmem = bytearray(gmem_init)
            sim_sm121_lane(ins_sim, lane, bytes(cbank), gmem)
            got = struct.unpack_from("<I", gmem, out_addr + 4 * lane)[0]
            a_v = (lane * 0x10203041 + 0x77) & 0xFFFFFFFF
            b_v = ((lane + 32) * 0x10203041 + 0x77) & 0xFFFFFFFF
            c_v = ((b_v ^ 0x5A5A5A5A) + k_val) & 0xFFFFFFFF
            d_v = (a_v & 0x0F0F0F0F) | (b_v & 0xF0F0F0F0)
            e_v = (k_val + b_v) & 0xFFFFFFFF
            exp = ((c_v ^ d_v) + e_v) & 0xFFFFFFFF
            assert got == exp, f"lane {lane}: got {hex(got)}, expected {hex(exp)}"

        for rel, req_depbar1, reg_caps in (
            (
                "skl2/kernels/moe_mma.skl2",
                (),
                {
                    "g5n_moe_mma_w2_k128_fp8_m64": 80,
                    "g5n_moe_mma_w2_k128_bf16_m64": 80,
                    "glm52_moe_mma_w2_k128_fp8_m64": 80,
                    "glm52_moe_mma_w2_k128_bf16_m64": 80,
                    "glm52_moe_mma_w2_k128_nvfp4_m64": 128,
                },
            ),
            ("skl2/kernels/recurrent.skl2", ("g5n_kda_wy_state_256",), {}),
            (
                "skl2/kernels/attention.skl2",
                (),
                {
                    "sh_gqa_shard_tiled_256_256_p": 128,
                    "sh_gqa_shard_tiled_256_256_d": 128,
                },
            ),
        ):
            c_out, m_out = p / "w28k.cubin", p / "w28k.manifest"
            r_out = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(c_out), "--manifest", str(m_out)])
            assert r_out.returncode == 0, r_out.stderr
            secs_k = dict(parse_cubin_text_sections(c_out.read_bytes()))
            kmap = parse_manifest(m_out.read_text(encoding="utf-8"))
            for kn in req_depbar1:
                dnz = sum(1 for lo, _ in secs_k[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                assert dnz >= 1, f"expected async depbar_le(>=1) in {kn}, got dnz={dnz}"
            for kn, lim in reg_caps.items():
                assert kmap[kn]["registers"] <= lim, f"{kn} registers={kmap[kn]['registers']} > {lim}"


def test_wave29_m_neg1_mode0_dedup_16warp_gqa_latent_prefill_and_2d_fp8_gemm():
    from pathlib import Path
    from cmetric_lib import parse_manifest, parse_cubin_text_sections
    # 1. Verify opt_dedup_phys runs even at opt_mode == 0 (when tight strict_reg_budget selects m <= 0),
    #    eliminating redundant physical MOV_R / duplicate MOV_I ops while staying within the 128-reg budget.
    tight_src = """
@pdl
kernel[256, 128] tight_budget_128(global f32* out, global u32* inp, u32 n) {
    acqbulk();
    reg f32x4 acc[22];
    unroll (i = 0..22) { acc[i] = pack_f32x4(0.0f, 0.0f, 0.0f, 0.0f); }
    for (ureg u32 t = 0; t < n; t += 1) {
        reg u32 v = ldg32_persist(ptr_add(inp, t * 256 + tid_x(), 4));
        reg f32 fv = exp2_ftz(u32_as_f32(v));
        unroll (i = 0..22) {
            acc[i][0] = fma(fv, 1.0f + 0.01f * i, acc[i][0]);
            acc[i][1] = fma(fv, 1.02f + 0.01f * i, acc[i][1]);
            acc[i][2] = fma(fv, 1.04f + 0.01f * i, acc[i][2]);
            acc[i][3] = fma(fv, 1.06f + 0.01f * i, acc[i][3]);
        }
    }
    reg f32 s = 0.0f;
    unroll (i = 0..22) { s = s + acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3]; }
    stg32(ptr_add(out, tid_x(), 4), f32_as_u32(s));
    preexit();
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        st_f, ct_f, mt_f = p / "tight.skl2", p / "tight.cubin", p / "tight.manifest"
        st_f.write_text(tight_src, encoding="utf-8")
        rt = run_skl2c(["--arch", "sm121", str(st_f), "-o", str(ct_f), "--manifest", str(mt_f)])
        assert rt.returncode == 0, rt.stderr
        secs = parse_cubin_text_sections(ct_f.read_bytes())
        kmap_t = parse_manifest(mt_f.read_text(encoding="utf-8"))
        assert kmap_t["tight_budget_128"]["registers"] <= 128, kmap_t["tight_budget_128"]
        for lo, _ in secs["tight_budget_128"]:
            if (lo & 0xFFF) == 0x202:
                rd = (lo >> 16) & 0xFF
                rs = (lo >> 32) & 0xFF
                assert rd != rs, f"unexpected self-move R{rd} <- R{rs}"

        ca, ma = p / "attn.cubin", p / "attn.manifest"
        ra = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/attention.skl2"), "-o", str(ca), "--manifest", str(ma)])
        assert ra.returncode == 0, ra.stderr
        ka = parse_manifest(ma.read_text(encoding="utf-8"))
        for kn in (
            "sh_attn_latent_prefill_512_64",
            "sh_attn_latent_prefill_512_0",
            "sh_gqa_shard_tiled_128_128_p",
            "sh_gqa_shard_tiled_192_128_p",
            "sh_gqa_shard_tiled_256_256_d",
            "sh_gqa_shard_tiled_256_256_p",
            "sh_gqa_shard_tiled_512_512_d",
            "sh_gqa_shard_tiled_512_512_p",
        ):
            assert ka[kn]["registers"] <= 128, f"{kn} regs={ka[kn]['registers']} > 128"
        assert ka["sh_attn_latent_prefill_512_64"]["smem"] == 16
        assert ka["sh_attn_latent_prefill_512_0"]["smem"] == 16
        for kn, dyn_b in (
            ("sh_gqa_shard_tiled_128_128_p", 33280),
            ("sh_gqa_shard_tiled_192_128_p", 41472),
            ("sh_gqa_shard_tiled_512_512_p", 45056),
        ):
            assert ka[kn]["smem"] == 4160, f"{kn} static smem={ka[kn]['smem']}"
            assert 2 * (ka[kn]["smem"] + dyn_b) <= 101376, f"2 CTAs of {kn} exceed 101,376 B GB10 SMEM"

        cg, mg = p / "gemm.cubin", p / "gemm.manifest"
        rg = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/mma_gemm.skl2"), "-o", str(cg), "--manifest", str(mg)])
        assert rg.returncode == 0, rg.stderr
        kg = parse_manifest(mg.read_text(encoding="utf-8"))
        sg = parse_cubin_text_sections(cg.read_bytes())
        for kn in ("std_gemm_grp_fp8_128x128", "hy4_multi_linear_fp8_128x128"):
            assert kg[kn]["registers"] <= 240, f"{kn} regs={kg[kn]['registers']} > 240"
            assert len(sg[kn]) < 2400, f"{kn} insns={len(sg[kn])} >= 2400"


def test_wave30_movu_pair_cse_divmod_p2_16warp_gqa_d_and_20warp_cell_mma():
    from pathlib import Path
    from cmetric_lib import parse_manifest, parse_cubin_text_sections

    src30 = """
import "stdlib/math.skl2";

@pdl
kernel[32, 64] divmod_p2_and_pair_cse(global u32* a, global u32* b, global u32* out, u32 v) {
    acqbulk();
    reg u32 q = 0;
    reg u32 r = 0;
    u32_divmod(v, 32, q, r);
    reg u32 x0 = ldg32_persist(ptr_add(a, q, 4));
    reg u32 x1 = ldg32_persist(ptr_add(b, r, 4));
    reg u32 y0 = ldg32_persist(ptr_add(a, q + 1, 4));
    reg u32 y1 = ldg32_persist(ptr_add(b, r + 1, 4));
    stg32(ptr_add(out, tid_x(), 4), x0 + x1 + y0 + y1);
    preexit();
}

@pdl
kernel[32, 64] divmod_rt_ref(global u32* a, global u32* b, global u32* out, u32 v, u32 d) {
    acqbulk();
    reg u32 q = 0;
    reg u32 r = 0;
    u32_divmod(v, d, q, r);
    reg u32 x0 = ldg32_persist(ptr_add(a, q, 4));
    reg u32 x1 = ldg32_persist(ptr_add(b, r, 4));
    reg u32 y0 = ldg32_persist(ptr_add(a, q + 1, 4));
    reg u32 y1 = ldg32_persist(ptr_add(b, r + 1, 4));
    stg32(ptr_add(out, tid_x(), 4), x0 + x1 + y0 + y1);
    preexit();
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        sf, cf, mf = p / "w30.skl2", p / "w30.cubin", p / "w30.manifest"
        sf.write_text(src30, encoding="utf-8")
        r30 = run_skl2c(["--arch", "sm121", str(sf), "-o", str(cf), "--manifest", str(mf)])
        assert r30.returncode == 0, r30.stderr
        all_s30 = parse_cubin_text_sections(cf.read_bytes())
        assert len(all_s30["divmod_p2_and_pair_cse"]) + 15 < len(all_s30["divmod_rt_ref"]), (
            len(all_s30["divmod_p2_and_pair_cse"]),
            len(all_s30["divmod_rt_ref"]),
        )

        ca, ma = p / "attn30.cubin", p / "attn30.manifest"
        ra = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/attention.skl2"), "-o", str(ca), "--manifest", str(ma)])
        assert ra.returncode == 0, ra.stderr
        ka = parse_manifest(ma.read_text(encoding="utf-8"))
        sa = parse_cubin_text_sections(ca.read_bytes())
        for kn in ("sh_gqa_shard_tiled_128_128_d", "sh_gqa_shard_tiled_192_128_d", "sh_gqa_shard_tiled_256_256_p"):
            assert ka[kn]["registers"] <= 128, f"{kn} regs={ka[kn]['registers']} > 128"
        assert ka["sh_gqa_shard_tiled_256_256_p"]["smem"] == 4160
        assert 2 * (ka["sh_gqa_shard_tiled_256_256_p"]["smem"] + 37376) <= 101376
        assert len(sa["d41_attend_qt2_freq_256"]) < 4150, len(sa["d41_attend_qt2_freq_256"])

        cm_f, mm_f = p / "moe30.cubin", p / "moe30.manifest"
        rm = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/moe_mma.skl2"), "-o", str(cm_f), "--manifest", str(mm_f)])
        assert rm.returncode == 0, rm.stderr
        km = parse_manifest(mm_f.read_text(encoding="utf-8"))
        assert km["std_cell_mma_128"]["registers"] <= 96, km["std_cell_mma_128"]

        cr_f, mr_f = p / "rec30.cubin", p / "rec30.manifest"
        rr = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/recurrent.skl2"), "-o", str(cr_f), "--manifest", str(mr_f)])
        assert rr.returncode == 0, rr.stderr
        kr = parse_manifest(mr_f.read_text(encoding="utf-8"))
        assert kr["qwen_gdn_scalar_chunk_128_128_16_pdl"]["registers"] <= 96, kr["qwen_gdn_scalar_chunk_128_128_16_pdl"]


def test_wave31_pred_store_load_decl_dom_movr_and_24warp_head_cert():
    from pathlib import Path
    from cmetric_lib import parse_manifest, parse_cubin_text_sections

    src31 = """
@pdl
kernel[128, 64] pred_store_load_no_bssy(global u32* src, global u32* dst, u32 rows, u32 cols) {
    shared u32 sm[512];
    acqbulk();
    reg u32 tid = tid_x();
    reg u32 lane = lane_id();
    for (ureg u32 k = 0; k < cols; k += 32) {
        reg u32x4 r0 = pack_u32x4(0, 0, 0, 0);
        reg u32x4 r1 = pack_u32x4(0, 0, 0, 0);
        if (tid < rows) {
            reg u64 ap = ptr_add(src, tid * cols + k, 4);
            r0 = ldg128_persist(ap);
            r1 = ldg128_persist(ptr_add(ap, 4, 4));
        }
        if (tid < 64) {
            reg u32 sm_off = smem_base(sm) + (tid << 4);
            reg u32 ok = (tid < rows) ? 1 : 0;
            ldgsts128_z(sm_off, (ok != 0) ? ptr_add(src, tid * 4, 4) : src, ok);
        }
        ldgdepbar();
        depbar_le(0);
        barrier();
        reg u32 sv = lds32(sm, (tid & 63) * 4);
        if (lane < 8 && tid < rows) {
            reg u64 dp = ptr_add(dst, tid * cols + k, 4);
            unroll (j = 0..4) {
                stg32(ptr_add(dp, j, 4), r0[j] + r1[j] + sv + j);
            }
        }
        barrier();
    }
    preexit();
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        sf, cf, mf = p / "w31.skl2", p / "w31.cubin", p / "w31.manifest"
        sf.write_text(src31, encoding="utf-8")
        r31 = run_skl2c(["--arch", "sm121", str(sf), "-o", str(cf), "--manifest", str(mf)])
        assert r31.returncode == 0, r31.stderr
        ins31 = parse_cubin_text_sections(cf.read_bytes())["pred_store_load_no_bssy"]
        assert not any((lo & 0xFFFF) == 0x7945 for lo, _ in ins31), "expected 0 BSSY in predicated load/store/ldgsts loop"

        ch, mh = p / "head31.cubin", p / "head31.manifest"
        rh = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/head.skl2"), "-o", str(ch), "--manifest", str(mh)])
        assert rh.returncode == 0, rh.stderr
        kh = parse_manifest(mh.read_text(encoding="utf-8"))
        assert kh["head_certified_fp8_score_mma_16x64"]["registers"] <= 72, kh["head_certified_fp8_score_mma_16x64"]
        assert kh["head_certified_fp8_score_mma_32x64"]["registers"] <= 64, kh["head_certified_fp8_score_mma_32x64"]
        assert kh["head_certified_fp8_score_mma_64x64"]["registers"] <= 128, kh["head_certified_fp8_score_mma_64x64"]


def test_wave32_uni_planner_wuni_mask_ifconv_and_12_16_24warp_occ():
    from pathlib import Path
    from cmetric_lib import parse_manifest, parse_cubin_text_sections, sm121_active_warps
    src32 = """
@pdl
kernel[128, 64] wuni_mask_and_vec_pred_ldg(global u32* out, global u32* inp, u32 n) {
    acqbulk();
    reg u32 wid = warp_id();
    reg u32 lane = lane_id();
    reg u32 act_m = (wid & 1) | ((lane & 1) << 1) | ((lane & 2) << 1);
    unroll (sc_ = 0..1) {
        reg f32x4 scratch[13];
        unroll (i = 0..13) { scratch[i] = pack_f32x4(1.0f * i, 2.0f, 3.0f, 4.0f); }
        stg32(ptr_add(out, tid_x(), 4), f32_as_u32(scratch[0][0] + scratch[12][3]));
    }
    if ((act_m & 2) != 0) { act_m = act_m & 5; }
    reg u32x4 qv = pack_u32x4(0, 0, 0, 0);
    for (ureg u32 t = 0; t < n; t += 1) {
        if ((act_m & 2) != 0) {
            qv[0] = ldg32_persist(ptr_add(inp, t * 128 + tid_x(), 4));
            qv[2] = ldg32_persist(ptr_add(inp, t * 128 + tid_x(), 4));
        }
        if ((act_m & 1) != 0) {
            qv[1] = qv[0] + 3;
            qv[3] = qv[2] ^ 7;
        }
    }
    stg32(ptr_add(out, tid_x(), 4), qv[0] + qv[1] + qv[2] + qv[3]);
    preexit();
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        sf, cf, mf = p / "w32.skl2", p / "w32.cubin", p / "w32.manifest"
        sf.write_text(src32, encoding="utf-8")
        r32 = run_skl2c(["--arch", "sm121", str(sf), "-o", str(cf), "--manifest", str(mf)])
        assert r32.returncode == 0, r32.stderr
        ins32 = parse_cubin_text_sections(cf.read_bytes())["wuni_mask_and_vec_pred_ldg"]
        assert not any((lo & 0xFFFF) == 0x7945 for lo, _ in ins32), "expected 0 BSSY with bitwise wuni_mask + vector @P0 LDG + live-reg if-convert"

        for rel, checks in (
            (
                "skl2/kernels/attention.skl2",
                (
                    ("d41_attend_split_decode_m0_128", 255, 33792, 12, True),
                    ("d41_attend_split_decode_m1_128", 255, 33792, 12, True),
                ),
            ),
            (
                "skl2/kernels/mma_gemm.skl2",
                (("std_gemm_mma_mxfp4_128", 128, 25600, 16, True),),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("g5n_moe_mma_w2_k128_fp8_m64", 80, 102400, 24, False),
                    ("glm52_moe_mma_w2_k128_bf16_m64", 80, 102400, 24, False),
                    ("ling_moe_mma_w2_k80_m32", 48, 102400, 32, True),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("sh_delta_rule_chunk_64", 128, 102400, 16, False),
                    ("sh_delta_rule_chunk_128", 128, 102400, 16, False),
                ),
            ),
        ):
            co, mo = p / "k32.cubin", p / "k32.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, req_db1 in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                if req_db1:
                    dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                    assert dnz >= 1, f"{kn}: expected depbar_le(>=1), got {dnz}"


def test_wave33_uni_per_ur_smem_cliffs_and_4stage_mxfp_b16():
    from cmetric_lib import parse_manifest, parse_cubin_text_sections, sm121_active_warps
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/head.skl2",
                (
                    ("sample_rows_pdl_256", 44, 33792, 40, False),
                    ("head_logits_rows_pdl_bf16", 72, 33792, 24, False),
                    ("head_candidate_256_1024_pdl_bf16", 72, 33792, 24, False),
                    ("draft_q38_greedy_table_256", 64, 33792, 24, False),
                    ("draft_q38_refined_256", 64, 25344, 32, False),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("draft_split_gqa128_ring_256", 96, 33792, 24, True),
                    ("draft_split_gqa128_paged_256", 96, 33792, 24, True),
                    ("draft_split_gqa128_g53f_256", 96, 33792, 24, True),
                    ("sh_gqa_shard_tiled_128_128_p", 128, 33792, 16, True),
                    ("sh_gqa_shard_tiled_192_128_p", 128, 33792, 16, True),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("idx_shard_topk_256", 56, 16896, 32, False),
                    ("idx_select_merge_256", 64, 16896, 32, False),
                ),
            ),
            (
                "skl2/kernels/linear.skl2",
                (
                    ("glm52_kv_b_key_rope_chain_r2", 64, 1024, 16, False),
                    ("glm52_kv_b_value_chain_r2", 64, 2560, 24, False),
                    ("glm52_kv_b_value_chain_r4", 64, 4608, 32, False),
                    ("g4_exact_gate_out_r4", 72, 10240, 28, False),
                    ("hy4_shared_gate_up_silu_fp8_64", 80, 1024, 24, False),
                    ("hy4_shared_gate_up_silu_mxfp8_64", 80, 1024, 24, False),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("moe_nvfp4_skinny_w2_single_l8", 80, 1024, 24, False),
                    ("moe_nvfp4_skinny_w2_single_l16", 80, 1024, 24, False),
                    ("moe_nvfp4_skinny_w2_single_l32", 80, 1024, 24, False),
                ),
            ),
            (
                "skl2/kernels/mxfp_gemm.skl2",
                (
                    ("d41_mx_gemm_batch16_n8", 80, 16896, 16, True),
                    ("d41_mx_gemm_batch16_n16", 80, 16896, 16, True),
                ),
            ),
        ):
            co, mo = p / "k33.cubin", p / "k33.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, req_db1 in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                if req_db1:
                    dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                    assert dnz >= 1, f"{kn}: expected depbar_le(>=1), got {dnz}"


def test_wave34_recurrent_hi_reg_xor_idx_skinny_32w_and_moe_w2_depbar():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("qwen_gdn_exact_edge_pre_128_128_pdl", 80, 15632, 24, False),
                    ("qwen_gdn_exact_edge_post_128_128_pdl", 80, 15632, 24, False),
                    ("sh_delta_rule_column_128", 80, 16016, 24, False),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("d41_index_score_direct_256", 64, 24576, 32, False),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_certified_fp8_score_mma_16x64", 72, 14336, 28, True),
                    ("head_certified_fp8_score_mma_32x64", 64, 18432, 32, True),
                    ("head_certified_fp8_score_mma_64x64", 80, 26624, 24, True),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("d41_window_fold_whole_256", 40, 13960, 48, False),
                    ("d41_window_fold_whole_tiled4_256", 40, 15904, 48, False),
                    ("d41_window_fold_spread_256", 40, 14608, 48, False),
                ),
            ),
            (
                "skl2/kernels/linear.skl2",
                (
                    ("std_linear_skinny_cell_256", 64, 4096, 32, False),
                    ("std_linear_skinny_dense_fp8_r16", 64, 0, 32, False),
                    ("std_linear_skinny_dense_mxfp8_r16", 64, 0, 32, False),
                    ("std_linear_skinny_dense_mxfp4_r16", 64, 0, 32, False),
                    ("std_linear_skinny_grouped_fp8", 64, 0, 32, False),
                    ("std_linear_skinny_grouped_mxfp8", 64, 0, 32, False),
                    ("std_linear_skinny_grouped_mxfp4", 64, 0, 32, False),
                    ("std_linear_skinny_grouped_nvfp4", 64, 0, 32, False),
                    ("std_linear_skinny_multi_fp8_r4", 64, 0, 32, False),
                    ("std_linear_skinny_multi_fp8_r8", 64, 0, 32, False),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("moe_nvfp4_skinny_w1w3_single_l8", 64, 0, 32, False),
                    ("moe_nvfp4_skinny_w1w3_single_l16", 64, 0, 32, False),
                    ("moe_nvfp4_skinny_w1w3_single_l32", 64, 0, 32, False),
                    ("g5n_moe_mma_w2_k128_bf16_m16", 64, 0, 32, True),
                    ("g5n_moe_mma_w2_k128_bf16_m32", 64, 0, 32, True),
                    ("g5n_moe_mma_w2_k128_bf16_m64", 80, 0, 24, True),
                    ("g5n_moe_mma_w2_k128_bf16_m128", 128, 0, 16, True),
                    ("glm52_moe_mma_w2_k128_bf16_m16", 64, 0, 32, True),
                    ("glm52_moe_mma_w2_k128_bf16_m32", 64, 0, 32, True),
                    ("glm52_moe_mma_w2_k128_bf16_m64", 80, 0, 24, True),
                    ("glm52_moe_mma_w2_k128_nvfp4_m16", 80, 0, 24, True),
                    ("glm52_moe_mma_w2_k128_nvfp4_m32", 128, 0, 16, True),
                    ("glm52_moe_mma_w2_k128_nvfp4_m64", 128, 0, 16, True),
                ),
            ),
        ):
            co, mo = p / "k34.cubin", p / "k34.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, req_db1 in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                if req_db1:
                    dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                    assert dnz >= 1, f"{kn}: expected depbar_le(>=1), got {dnz}"


def test_wave35_48warp_topk_32warp_k3_cell_depbar1_and_peeled_kloops():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/route_quant.skl2",
                (
                    ("d41_topk_exact_fast_256", 40, 16528, 48, False, 9999),
                    ("d41_topk_exact_chunk_reg_256", 40, 16528, 48, False, 9999),
                    ("d41_topk_exact_gather_reg_256", 40, 16528, 48, False, 9999),
                    ("idx_select_local_256", 40, 16544, 48, False, 9999),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("k3_cell_mma_w1_situ_c1", 64, 8256, 32, True, 9999),
                    ("std_cell_mma_128", 96, 16384, 20, False, 9999),
                    ("g5n_moe_mma_w2_k128_fp8_m16", 48, 0, 40, True, 9999),
                    ("g5n_moe_mma_w2_k128_fp8_m64", 80, 0, 24, True, 9999),
                ),
            ),
            (
                "skl2/kernels/mxfp_gemm.skl2",
                (
                    ("d41_cell_mx_w13_c2s2", 128, 34304, 16, True, 9999),
                    ("d41_cell_mx_w2recv_c2s2", 128, 34304, 16, True, 9999),
                    ("d41_mx_gemm_batch16_n8", 64, 12672, 32, True, 9999),
                ),
            ),
            (
                "skl2/kernels/mma_gemm.skl2",
                (
                    ("std_gemm_grp_fp8_128x128", 240, 0, 8, True, 2400),
                    ("std_gemm_mma_fp8_128", 128, 24576, 16, True, 9999),
                    ("glm52_kv_b_value_mma_gate_128", 128, 32768, 12, True, 9999),
                    ("std_gemm_mxfp8_128x128", 192, 0, 8, True, 9999),
                    ("std_gemm_nvfp4_128x128", 224, 0, 8, True, 9999),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("d41_attend_qt2_freq_256", 255, 0, 8, True, 4150),
                    ("sh_gqa_shard_tiled_128_128_d", 128, 4160, 16, True, 9999),
                    ("sh_attn_latent_prefill_q16_dense", 80, 18704, 24, True, 9999),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_certified_fp8_score_mma_16x64", 72, 14336, 28, True, 1450),
                    ("head_certified_fp8_score_mma_32x64", 64, 18432, 32, True, 1450),
                    ("head_certified_fp8_score_mma_64x64", 80, 26624, 24, True, 2350),
                ),
            ),
        ):
            co, mo = p / "k35.cubin", p / "k35.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, req_db1, max_insns in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) < max_insns, f"{kn}: insns={len(secs[kn])} >= {max_insns}"
                if req_db1:
                    dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                    assert dnz >= 1, f"{kn}: expected depbar_le(>=1), got {dnz}"


def test_wave36_16_48warp_occ_peeled_mxfp_conv_and_head_ldsm_pipeline():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/mxfp_gemm.skl2",
                (
                    ("d41_mx_gemm_small_32x64_bf16", 112, 25344, 16, True, 0, 9999),
                    ("d41_mx_gemm_small_32x64_f32", 112, 25344, 16, True, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/mma_gemm.skl2",
                (
                    ("qwen_hc_up_mix_mma_32", 128, 24576, 16, True, 8, 9999),
                    ("k3_kda_proj_mma_32x64", 128, 24576, 16, True, 8, 9999),
                    ("std_gemm_grp_fp8_128x128", 240, 0, 8, True, 16, 2400),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("g4_moe_exact_w1_w3_r4", 64, 0, 32, False, 0, 9999),
                    ("mimo_mxfp4_experts_m1_w13_256", 64, 0, 32, True, 0, 9999),
                    ("mimo_mxfp4_experts_m1_w2_256", 64, 0, 32, True, 0, 9999),
                    ("std_cell_mma_128", 96, 16384, 20, False, 8, 1360),
                ),
            ),
            (
                "skl2/kernels/norm_rope.skl2",
                (
                    ("k3_partial_add_attnres_slice_256", 40, 14592, 48, False, 0, 9999),
                    ("k3_partial_add_attnres_norm_256", 40, 14592, 48, False, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/hyperconn.skl2",
                (
                    ("d41_hc_mix_norm_staged_r8_256", 80, 10276, 24, False, 0, 9999),
                    ("d41_hc_mix_norm_ksplit_r8_256", 80, 10276, 24, False, 0, 9999),
                    ("d41_hc_mix_norm_staged_r4_256", 64, 10276, 32, False, 0, 9999),
                    ("g5n_hc_multi_dot24_plain", 48, 33184, 24, False, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/linear.skl2",
                (
                    ("d41_cell_fp4_gemv_c8_m1", 80, 28160, 24, True, 0, 9999),
                    ("d41_cell_fp4_gemv_c4_m1", 80, 15104, 24, True, 0, 9999),
                    ("std_linear_skinny_dense_nvfp4_r16", 64, 0, 32, False, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_certified_rescore_f32_bf16", 40, 64, 48, False, 0, 9999),
                    ("head_certified_fp8_quantize_256", 40, 0, 48, False, 0, 9999),
                    ("head_certified_fp8_score_mma_16x64", 72, 14336, 28, True, 8, 1450),
                    ("head_softmax_pdl_f32", 40, 32, 48, False, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("causal_conv_tiled_4_swish_bf16_pdl", 40, 8576, 48, False, 0, 9999),
                    ("gdn_conv_split_tiled_4_128_pdl", 40, 8576, 48, False, 0, 9999),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("d41_attend_qt2_freq_256", 255, 0, 8, True, 16, 4150),
                ),
            ),
        ):
            co, mo = p / "k36.cubin", p / "k36.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, req_db1, min_ldsm, max_insns in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) < max_insns, f"{kn}: insns={len(secs[kn])} >= {max_insns}"
                if req_db1:
                    dnz = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x791A and ((lo >> 38) & 0x3F) > 0)
                    assert dnz >= 1, f"{kn}: expected depbar_le(>=1), got {dnz}"
                if min_ldsm > 0:
                    ldsm = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x783B)
                    assert ldsm >= min_ldsm, f"{kn}: expected ldsm >= {min_ldsm}, got {ldsm}"


def test_wave37_vec128_linear_head_nemotron_32warp_route_and_ldsm_bf16_mma():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/linear.skl2",
                (("d41_bf16_linear_256", 40, 0, 48, 0),),
            ),
            (
                "skl2/kernels/moe_route.skl2",
                (
                    ("ling_group_route_small_256", 64, 4364, 32, 0),
                    ("ling_group_topk_256", 64, 0, 32, 0),
                    ("hy4_sigmoid_route_small_256", 48, 384, 40, 0),
                ),
            ),
            (
                "skl2/kernels/mma_gemm.skl2",
                (
                    ("mma_bf16_gemm_bf16", 40, 4096, 48, 6),
                    ("mma_bf16_gemm_f32", 40, 4096, 48, 6),
                    ("g4_dense_mma_64x16", 96, 20480, 16, 16),
                    ("g4_dense_mma_64x32", 128, 24576, 16, 24),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("g5n_pool_score_mma_256", 40, 0, 48, 0),
                    ("index_local_topk_pack_256", 40, 9280, 48, 0),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_certified_hidden_norm_256", 24, 0, 48, 0),
                    ("head_certified_hidden_norm_batched_256", 24, 0, 48, 0),
                    ("draft_markov_row_256", 40, 2048, 48, 0),
                    ("draft_g53f_logits_summary_256", 40, 160, 48, 0),
                    ("draft_q38_greedy_table_256", 64, 33792, 24, 0),
                    ("draft_q38_refined_256", 64, 22560, 32, 0),
                    ("sample_rows_pdl_256", 40, 16736, 48, 0),
                ),
            ),
            (
                "skl2/kernels/nemotron_h.skl2",
                (
                    ("nem_relu2_256", 24, 0, 48, 0),
                    ("nem_add_bf16_256", 24, 0, 48, 0),
                    ("nem_mamba_state_copy_256", 28, 0, 48, 0),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("sh_gqa_shard_tiled_128_128_p", 128, 4160, 16, 32),
                    ("sh_gqa_shard_tiled_192_128_p", 128, 4160, 16, 32),
                    ("sh_gqa_shard_tiled_256_256_p", 128, 4160, 16, 32),
                    ("sh_gqa_shard_tiled_512_512_p", 128, 4160, 16, 32),
                ),
            ),
        ):
            co, mo = p / "k37.cubin", p / "k37.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, min_ldsm in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                if min_ldsm > 0:
                    ldsm = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x783B)
                    assert ldsm >= min_ldsm, f"{kn}: expected ldsm >= {min_ldsm}, got {ldsm}"


def test_wave38_12_16_32_48warp_occ_ink2_fa_mxfp_dense_hy4_m96_and_lds128_head():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/inkling2.skl2",
                (
                    ("ink2_fa_prefill_tc", 168, 32768, 12),
                    ("ink2_kv1_fa_prefill_tc", 168, 32768, 12),
                ),
            ),
            (
                "skl2/kernels/mxfp_gemm.skl2",
                (
                    ("d41_mx_gemm_dense_128x128", 128, 0, 16),
                    ("d41_mx_gemm_dense_16x32", 40, 0, 48),
                    ("d41_cell_mx_exp_c4", 128, 0, 16),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("hy4_moe_mma_w1w3_mxfp8_m96", 128, 0, 16),
                    ("hy4_moe_mma_w2_mxfp8_m32", 80, 0, 24),
                    ("k3_cell_mma_w2_slice_c2", 72, 9984, 28),
                    ("k3_cell_mma_w2_slice_c1", 56, 8256, 36),
                    ("k3_cell_mma_w1_situ_c2", 72, 9984, 28),
                    ("moe_nvfp4_skinny_w2_single_l16", 64, 0, 32),
                ),
            ),
            (
                "skl2/kernels/linear.skl2",
                (
                    ("ling_staged_gate_out_fp8_l16_r4", 64, 8704, 32),
                    ("ling_staged_gate_out_fp8_l32_r4", 64, 8704, 32),
                    ("g4_exact_gate_out_r8", 80, 16640, 24),
                    ("skinny_bf16_dense_l32_r1_n1_pdl", 40, 64, 48),
                ),
            ),
            (
                "skl2/kernels/collective.skl2",
                (("mesh_fast_2d_reduce_publish", 64, 208, 32),),
            ),
            (
                "skl2/kernels/hyperconn.skl2",
                (("hc_inject_norm_256_w8192", 40, 8224, 48),),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_logits_rows_pdl_bf16", 64, 33792, 24),
                    ("head_candidate_256_1024_pdl_bf16", 72, 33792, 24),
                ),
            ),
            (
                "skl2/kernels/route_quant.skl2",
                (("d41_topk_exact_gather_reg_256", 40, 16528, 48),),
            ),
        ):
            co, mo = p / "k38.cubin", p / "k38.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) > 0


def test_wave39_28warp_delta_decode1_16warp_k3_expanded_24warp_gdn16_and_ldsm_mimo():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("delta_rule_decode1_256_128_128_4_pdl", 96, 1552, 24, 0, 20),
                    ("qwen_gdn_scalar_chunk_128_128_16_pdl", 80, 0, 24, 0, 220),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (("k3_expanded_gather_prefill_256", 128, 0, 16, 20, 80),),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("mimo_mxfp4_experts_m1_w13_256", 64, 0, 32, 8, 40),
                    ("mimo_mxfp4_experts_m4_w13_256", 128, 0, 16, 16, 60),
                    ("mimo_mxfp4_experts_m4_w2_256", 128, 0, 16, 16, 60),
                    ("ergo_mxfp4_experts_m4_up_relu2_256", 128, 0, 16, 16, 60),
                    ("g5n_moe_mma_w2_k128_bf16_m32", 64, 0, 32, 8, 95),
                    ("glm52_moe_mma_w2_k128_bf16_m32", 64, 0, 32, 8, 95),
                    ("g5n_moe_mma_w2_k128_bf16_m64", 80, 0, 24, 16, 145),
                    ("g5n_moe_mma_w2_k128_bf16_m128", 128, 0, 16, 32, 115),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (("draft_markov_pick_1024", 48, 17036, 32, 0, 30),),
            ),
        ):
            co, mo = p / "k39.cubin", p / "k39.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, min_ldsm, max_mov in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                ldsm = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x783B)
                mov_r = sum(1 for lo, _ in secs[kn] if (lo & 0xFFFF) == 0x7202)
                assert ldsm >= min_ldsm, f"{kn}: expected ldsm >= {min_ldsm}, got {ldsm}"
                assert mov_r <= max_mov, f"{kn}: expected mov_r <= {max_mov}, got {mov_r}"


def test_wave40_24warp_nvfp4_skinny_w1w3_unified_idx_topk_vec128_latent_partial_and_conv():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("moe_nvfp4_skinny_w1w3_batched_l8", 80, 0, 24, 7000),
                    ("moe_nvfp4_skinny_w1w3_batched_l16", 80, 0, 24, 7000),
                    ("moe_nvfp4_skinny_w1w3_batched_l32", 80, 0, 24, 7000),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("idx_shard_topk_256", 40, 16560, 48, 620),
                    ("idx_select_merge_256", 40, 16560, 48, 680),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("sh_attn_latent_partial_512_64_h1", 64, 8304, 32, 1600),
                    ("sh_attn_latent_partial_512_0_h1", 64, 8304, 32, 1600),
                    ("sh_attn_latent_partial_512_64_h2", 80, 16592, 24, 2000),
                    ("sh_attn_latent_partial_512_0_h2", 80, 16592, 24, 1960),
                    ("sh_gqa_shard_tiled_512_512_p", 128, 33792, 16, 3720),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("causal_conv_serial_256_4_swish_bf16_pdl", 48, 0, 48, 420),
                    ("causal_conv_tiled_4_swish_bf16_pdl", 48, 8576, 48, 540),
                    ("sh_causal_conv_tiled_4_d3_swish_bf16", 48, 9344, 48, 640),
                ),
            ),
        ):
            co, mo = p / "k40.cubin", p / "k40.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, max_ins in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) <= max_ins, f"{kn}: insns={len(secs[kn])} > {max_ins}"


def test_wave41_16warp_mxfp_mla_32_40warp_idx_and_branchless_mimo_route():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/moe_route.skl2",
                (
                    ("mimo_sigmoid_topk_local_e384_256", 40, 0, 48, 860),
                    ("mimo_sigmoid_route_small_e384_256", 40, 512, 48, 1060),
                    ("mimo_sigmoid_topk_local_e256_256", 40, 0, 48, 620),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("glm52_index_score_skip_h32_r1", 48, 8192, 40, 700),
                    ("glm52_index_score_skip_h64_r1", 64, 16384, 32, 790),
                ),
            ),
            (
                "skl2/kernels/mma_gemm.skl2",
                (
                    ("std_gemm_mxfp8_128x128", 128, 0, 16, 3050),
                    ("std_gemm_mxfp4_128x128", 128, 0, 16, 3700),
                    ("std_gemm_multi_mxfp8_128x128", 128, 0, 16, 3520),
                    ("hy4_multi_linear_mxfp8_128x128", 128, 0, 16, 3520),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_certified_fp8_score_mma_64x64", 80, 32768, 24, 2200),
                    ("head_certified_fp8_score_mma_32x64", 64, 18432, 32, 1280),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("k3_mla_gather_prefill_sparse_256", 128, 0, 16, 1820),
                    ("hy4_gather_prefill_dense_256", 128, 0, 16, 2550),
                    ("hy4_gather_prefill_sparse_256", 128, 0, 16, 2600),
                    ("motif_mla_local_prefill_256", 128, 0, 16, 1160),
                ),
            ),
        ):
            co, mo = p / "k41.cubin", p / "k41.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, max_ins in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) <= max_ins, f"{kn}: insns={len(secs[kn])} > {max_ins}"


def test_wave42_16_24_32warp_prefill_delta_index_hc_moe_and_conv():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/mma_gemm.skl2",
                (
                    ("qwen_hc_up_mix_mma_128", 128, 49152, 16, 1750),
                ),
            ),
            (
                "skl2/kernels/moe_mma.skl2",
                (
                    ("glm52_moe_mma_w1_act_nvfp4_m64", 128, 50000, 16, 1950),
                    ("moe_nvfp4_skinny_w1w3_batched_l8", 64, 0, 32, 6600),
                    ("moe_nvfp4_skinny_w1w3_batched_l16", 64, 0, 32, 6600),
                    ("moe_nvfp4_skinny_w1w3_batched_l32", 64, 0, 32, 6700),
                ),
            ),
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("glm52_index_q_exact_skip_fp8_128", 80, 256, 24, 3850),
                    ("hy4_index_q_exact_skip_mxfp8_128", 80, 256, 24, 3850),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("sh_delta_rule_chunk_64", 80, 102400, 24, 3500),
                    ("sh_delta_rule_chunk_128", 80, 102400, 24, 3500),
                    ("sh_causal_conv_serial_4_d3_swish_bf16", 56, 0, 48, 760),
                    ("sh_causal_conv_serial_4_swish_f32", 48, 0, 48, 380),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("qwen_local_prefill_attn_gen_256", 160, 0, 12, 5150),
                    ("g4_local_prefill_attn_128_q4", 160, 0, 12, 3850),
                    ("g4_local_prefill_attn_128_q4_c", 160, 0, 12, 2000),
                    ("g4_local_prefill_attn_256_q1", 128, 0, 16, 4050),
                    ("g4_local_prefill_attn_256_q2", 128, 0, 16, 3950),
                    ("g4_local_prefill_attn_256_q4", 128, 0, 16, 3850),
                    ("g4_local_prefill_attn_256_q1_c", 128, 0, 16, 2150),
                    ("g4_local_prefill_attn_256_q2_c", 128, 0, 16, 2050),
                    ("g4_local_prefill_attn_256_q4_c", 128, 0, 16, 1950),
                    ("g4_local_prefill_attn_512_q1", 128, 0, 16, 4200),
                    ("g4_local_prefill_attn_512_q2", 128, 0, 16, 4050),
                    ("g4_local_prefill_attn_512_q1_c", 128, 0, 16, 2300),
                    ("g4_local_prefill_attn_512_q2_c", 128, 0, 16, 2180),
                ),
            ),
        ):
            co, mo = p / "k42.cubin", p / "k42.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, max_ins in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) <= max_ins, f"{kn}: insns={len(secs[kn])} > {max_ins}"


def test_wave43_idx_unroll_16w_mxfp_small_32w_skinny_multi_delta_and_attn():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/indexer.skl2",
                (
                    ("idx_score_bf16_packed_f32_w16", 48, 0, 40, 640),
                    ("idx_score_bf16_packed_r16_w16", 48, 0, 40, 650),
                    ("idx_score_fp8_256", 48, 0, 40, 1100),
                    ("idx_score_bf16_paged_f32_w16", 64, 0, 32, 880),
                ),
            ),
            (
                "skl2/kernels/mxfp_gemm.skl2",
                (
                    ("d41_mx_gemm_small_16x32_bf16", 80, 12672, 16, 730),
                    ("d41_mx_gemm_small_16x32_f32", 80, 12672, 16, 720),
                ),
            ),
            (
                "skl2/kernels/linear.skl2",
                (
                    ("std_linear_skinny_multi_fp8_r16", 64, 8192, 32, 3560),
                ),
            ),
            (
                "skl2/kernels/head.skl2",
                (
                    ("head_candidate_256_1024_pdl_bf16", 72, 33344, 24, 840),
                    ("head_logits_rows_pdl_bf16", 64, 33792, 24, 500),
                ),
            ),
            (
                "skl2/kernels/norm_rope.skl2",
                (
                    ("fused_residual_rmsnorm_bf16x8", 40, 32, 48, 305),
                    ("g5n_kda_norm_gate_prefill_256", 40, 0, 48, 240),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("sh_delta_rule_column_128", 80, 16016, 24, 945),
                    ("sh_delta_rule_chunk_16", 80, 102400, 24, 2765),
                    ("sh_delta_rule_chunk_32", 80, 102400, 24, 2760),
                    ("sh_delta_rule_chunk_64", 80, 102400, 24, 3350),
                    ("sh_delta_rule_chunk_128", 80, 102400, 24, 3360),
                ),
            ),
            (
                "skl2/kernels/attention.skl2",
                (
                    ("sh_attn_prefill_sparse_union_256", 40, 16520, 48, 410),
                    ("sh_attn_latent_partial_512_64_h1", 64, 8304, 32, 1530),
                    ("sh_attn_latent_partial_512_0_h1", 64, 8304, 32, 1510),
                    ("sh_gqa_shard_tiled_128_128_p", 128, 4160, 16, 4310),
                    ("sh_gqa_shard_tiled_192_128_p", 128, 4160, 16, 4475),
                    ("sh_gqa_shard_tiled_128_128_d", 128, 4160, 16, 3220),
                    ("sh_gqa_shard_tiled_192_128_d", 128, 6208, 16, 3335),
                ),
            ),
        ):
            co, mo = p / "k43.cubin", p / "k43.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, max_ins in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) <= max_ins, f"{kn}: insns={len(secs[kn])} > {max_ins}"


def test_wave44_qstream_24_16warp_mla_d41_48warp_conv_and_24warp_gdn32():
    from cmetric_lib import parse_cubin_text_sections, parse_manifest, sm121_active_warps

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        for rel, checks in (
            (
                "skl2/kernels/attention.skl2",
                (
                    ("d41_attend_tree_qt1_256", 80, 0, 24, 1980),
                    ("d41_attend_qt1_table_256", 80, 0, 24, 2530),
                    ("d41_attend_qt1_freq_256", 80, 0, 24, 2570),
                    ("d41_attend_qt2_table_256", 128, 0, 16, 4030),
                    ("d41_attend_qt2_freq_256", 128, 0, 16, 4000),
                    ("hy4_gather_prefill_dense_256", 80, 0, 24, 2440),
                    ("hy4_gather_prefill_sparse_256", 80, 0, 24, 2465),
                    ("g5n_mla_gather_prefill_dense_256", 128, 0, 16, 2030),
                    ("g5n_mla_gather_prefill_sparse_256", 128, 0, 16, 2085),
                    ("k3_mla_gather_prefill_sparse_256", 80, 0, 24, 1820),
                    ("motif_mla_local_prefill_256", 80, 0, 24, 1105),
                    ("draft_k31_ctx_attn_256", 128, 0, 16, 1520),
                ),
            ),
            (
                "skl2/kernels/recurrent.skl2",
                (
                    ("causal_conv_tiled_4_swish_bf16_pdl", 40, 8576, 48, 520),
                    ("sh_causal_conv_tiled_4_swish_f32", 40, 8576, 48, 675),
                    ("sh_causal_conv_tiled_4_d3_swish_bf16", 40, 9344, 48, 600),
                    ("gdn_conv_split_tiled_4_128_pdl", 40, 8576, 48, 975),
                    ("ling_kda_conv_split_tiled_256", 40, 8576, 48, 775),
                    ("qwen_gdn_conv_prefill_2d_4_128_pdl", 40, 8576, 48, 315),
                    ("qwen_gdn_scalar_chunk_128_128_32_pdl", 80, 0, 24, 3730),
                    ("qwen_gdn_scalar_chunk_128_128_64_pdl", 96, 0, 16, 4340),
                    ("qwen_gdn_scalar_chunk_128_128_128_pdl", 112, 0, 16, 4345),
                ),
            ),
        ):
            co, mo = p / "k44.cubin", p / "k44.manifest"
            rk = run_skl2c(["--arch", "sm121", str(ROOT / rel), "-o", str(co), "--manifest", str(mo)])
            assert rk.returncode == 0, rk.stderr
            secs = dict(parse_cubin_text_sections(co.read_bytes()))
            km = parse_manifest(mo.read_text(encoding="utf-8"))
            for kn, max_r, max_sm, min_w, max_ins in checks:
                m = km[kn]
                _, aw = sm121_active_warps(m["threads"], m["registers"], m["smem"])
                assert m["registers"] <= max_r, f"{kn}: regs={m['registers']} > {max_r}"
                assert m["smem"] <= max_sm, f"{kn}: smem={m['smem']} > {max_sm}"
                assert aw >= min_w, f"{kn}: active_warps={aw} < {min_w}"
                assert len(secs[kn]) <= max_ins, f"{kn}: insns={len(secs[kn])} > {max_ins}"


def test_ur_overflow_conditional_s2r_ldc_gumbel_and_stage_regressions():
    from cmetric_lib import parse_cubin_text_sections

    p32 = ", ".join(f"u32 q{i}" for i in range(60))
    u32_xor = " ^ ".join(f"q{i}" for i in range(60))
    src = f"""
kernel[256, 80] k_ur_overflow_s2r_ldc({p32}, global u32* out, u32 p_tail) {{
    ureg u32 wid = warp_id();
    reg u32 lane = lane_id();
    reg u32 s = 0;
    for (reg u32 it = 0; it < 2; it += 1) {{
        s = s ^ ({u32_xor});
    }}
    if ((wid | lane) == 0) {{
        reg u32 v = ctaid_y() + p_tail + s;
        for (reg u32 k = 0; k < 4; k += 1) {{
            stg32(ptr_add(out, k, 4), v + k);
        }}
    }}
    barrier();
    stg32(ptr_add(out, tid_x() + 4, 4), ctaid_y() + p_tail);
}}
"""
    secs, _ = compile_src(src)
    ins = dict(secs)[".text.k_ur_overflow_s2r_ldc"]
    bssy_idx = [idx for idx, (lo, _) in enumerate(ins) if (lo & 0xFFFF) == 0x7945]
    assert bssy_idx, "expected BSSY in k_ur_overflow_s2r_ldc"
    first_bssy = bssy_idx[0]
    s2r_cy = [idx for idx, (lo, hi) in enumerate(ins) if (lo & 0xFFFF) == 0x7919 and ((hi >> 8) & 0xFF) == 0x26]
    assert s2r_cy and s2r_cy[0] < first_bssy, f"SR_CTAID.Y S2R must precede first BSSY ({first_bssy}), got {s2r_cy}"
    ldc_tail = [idx for idx, (lo, _) in enumerate(ins) if (lo & 0xFFFF) == 0x7B82 and ((lo >> 38) & 0xFFFC) == 0x478]
    assert ldc_tail and ldc_tail[0] < first_bssy, f"UR-overflow p_tail LDC must precede first BSSY ({first_bssy}), got {ldc_tail}"

    with tempfile.TemporaryDirectory(prefix="skl2-ur-s2r-") as td:
        p = pathlib.Path(td)
        co = p / "attn.cubin"
        rk = run_skl2c(["--arch", "sm121", str(ROOT / "skl2/kernels/attention.skl2"), "-o", str(co)])
        assert rk.returncode == 0, rk.stderr
        d41_ins = dict(parse_cubin_text_sections(co.read_bytes()))["d41_attend_qt2_table_256"]
        d41_bssy = next(idx for idx, (lo, _) in enumerate(d41_ins) if (lo & 0xFFFF) == 0x7945)
        d41_cy = [idx for idx, (lo, hi) in enumerate(d41_ins) if (lo & 0xFFFF) == 0x7919 and ((hi >> 8) & 0xFF) == 0x26]
        assert d41_cy and d41_cy[0] < d41_bssy, f"d41_attend_qt2_table_256 SR_CTAID.Y S2R must precede BSSY ({d41_bssy}), got {d41_cy}"

        m64 = 0xFFFFFFFFFFFFFFFF

        def sm64(v):
            z = (v + 0x9E3779B97F4A7C15) & m64
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
            return (z ^ (z >> 31)) & m64

        def inv_sm64(h):
            z = (h ^ (h >> 31) ^ (h >> 62)) & m64
            z = (z * pow(0x94D049BB133111EB, -1, 1 << 64)) & m64
            z = (z ^ (z >> 27) ^ (z >> 54)) & m64
            z = (z * pow(0xBF58476D1CE4E5B9, -1, 1 << 64)) & m64
            z = (z ^ (z >> 30) ^ (z >> 60)) & m64
            return (z - 0x9E3779B97F4A7C15) & m64

        witness_seed = inv_sm64(0xFFFFFFFF00000000) ^ sm64(1)
        probe_c = p / "gumbel_probe.c"
        probe_bin = p / "gumbel_probe"
        probe_c.write_text(
            "#include <assert.h>\n"
            "#include <math.h>\n"
            "#include <stdint.h>\n"
            '#include "inference/kernels/kernel_math.h"\n'
            "int main(void) {\n"
            "    assert(SPARK_MATH_GUMBEL_UNIFORM_BITS == 23u);\n"
            "    const uint32_t max_i = (UINT32_C(1) << SPARK_MATH_GUMBEL_UNIFORM_BITS) - 1u;\n"
            "    const float max_u = ((float)max_i + 0.5f) / (float)(1u << SPARK_MATH_GUMBEL_UNIFORM_BITS);\n"
            "    assert(max_u < 1.0f);\n"
            f"    const float wg = SparkMathGumbelNoise(UINT64_C(0x{witness_seed:016x}), 0u, 1u);\n"
            "    assert(isfinite(wg) && wg > 16.0f && wg < 20.0f);\n"
            "    for (uint32_t t = 0u; t < 4096u; ++t) {\n"
            "        const float g = SparkMathGumbelNoise(UINT64_C(0xDEADBEEFCAFEBABE), 17u, t);\n"
            "        assert(isfinite(g));\n"
            "    }\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ROOT}", str(probe_c), "-lm", "-o", str(probe_bin)],
            cwd=str(ROOT),
            check=True,
        )
        subprocess.run([str(probe_bin)], cwd=str(ROOT), check=True)


def main():
    test_ur_overflow_conditional_s2r_ldc_gumbel_and_stage_regressions()
    test_wave44_qstream_24_16warp_mla_d41_48warp_conv_and_24warp_gdn32()
    test_wave43_idx_unroll_16w_mxfp_small_32w_skinny_multi_delta_and_attn()
    test_wave42_16_24_32warp_prefill_delta_index_hc_moe_and_conv()
    test_wave41_16warp_mxfp_mla_32_40warp_idx_and_branchless_mimo_route()
    test_wave40_24warp_nvfp4_skinny_w1w3_unified_idx_topk_vec128_latent_partial_and_conv()
    test_wave39_28warp_delta_decode1_16warp_k3_expanded_24warp_gdn16_and_ldsm_mimo()
    test_wave38_12_16_32_48warp_occ_ink2_fa_mxfp_dense_hy4_m96_and_lds128_head()
    test_wave37_vec128_linear_head_nemotron_32warp_route_and_ldsm_bf16_mma()
    test_wave36_16_48warp_occ_peeled_mxfp_conv_and_head_ldsm_pipeline()
    test_wave35_48warp_topk_32warp_k3_cell_depbar1_and_peeled_kloops()
    test_wave34_recurrent_hi_reg_xor_idx_skinny_32w_and_moe_w2_depbar()
    test_wave33_uni_per_ur_smem_cliffs_and_4stage_mxfp_b16()
    test_wave32_uni_planner_wuni_mask_ifconv_and_12_16_24warp_occ()
    test_wave31_pred_store_load_decl_dom_movr_and_24warp_head_cert()
    test_wave30_movu_pair_cse_divmod_p2_16warp_gqa_d_and_20warp_cell_mma()
    test_wave29_m_neg1_mode0_dedup_16warp_gqa_latent_prefill_and_2d_fp8_gemm()
    test_wave28_lop3i_imad1_reuse_16warp_moe_w2_m64_and_async_depbar()
    test_wave27_mwar_read_fwd_tri16_shfl_and_24_32warp_latent_partial()
    test_wave26_wide_movr_fwd_intraloop_movu_and_async_depbar()
    test_wave25_load_unalias_dom_movu_nvfp4_moe_and_skinny_occ()
    test_wave24_lop3_reuse_dom1024_preheader_movu_and_stages2_depbar()
    test_wave23_ureg_loops_and_licm()
    test_wave22_post_phys_load_height_and_16warp_fp8_occ_regressions()
    test_wave21_bar_pdef_pred_fwd_and_gqa_occ_regressions()
    test_wave20_reuse_stall_delta_and_16_train_bridge_regressions()
    test_wave19_udp16_pred_sched_and_2656_2665_2679_regressions()
    test_wave18_self_mov_dom_pdef_and_epilogue_regressions()
    test_wave17_skl2c13_train_and_2771_regressions()
    test_wave16_2766_2768_and_cmetric_regressions()
    test_fmnmx_pipe_stall_and_fadd_abs_commute_regressions()
    test_wave15_2756_2757_2758_2761_2763_regressions()
    test_wave14_2753_2654_2657_and_codegen_regressions()
    test_wave13_2749_2661_2678_and_slack_hoist_regressions()
    test_dedup_phys_bwd_pdef_and_trans_alias_regressions()
    test_wave12_mov_u_hoist_tp_gather_stage_and_cache_regressions()
    test_wave11_cmetric_udp_and_2736_regressions()
    test_wave10_sass_peepholes_hy4_ernie55_and_2505_regressions()
    test_wave9_sass_speed_ernie55_serving_and_stage_regressions()
    test_wave8_sass_dedup_prmt_shf_and_issue_regressions()
    test_wave7_sass_fsetp_dom_lanes_weightd_and_pack_regressions = test_wave7_sass_fsetp_dom_lanes_weightd_and_pack_window_regressions
    test_wave7_sass_fsetp_dom_lanes_weightd_and_pack_regressions()
    test_wave6_sass_cse_nvrm_prefill_and_pack_regressions()
    test_wave5_wide_sass_and_issue_regressions()
    test_wave4_sass_peepholes_and_issue_regressions()
    test_wave3_cta_ret_div_policy_tags_and_mcp_regressions()
    test_wave2_nan_cvt_u64_strides_and_alignment_regressions()
    test_wave1_compiler_hardening_and_reconv_regressions()
    test_cycle15_bssy_cfg_web_coalesce_and_issue_regressions()
    test_cycle14_smem_war_ldc_narrow_and_issue_regressions()
    test_fadd_and_hadd2_reuse_slots_legal()
    test_anti_slop_hard_errors()
    test_skl2c_1_1_hardening()
    test_skl2c_1_2_audit_hardening()
    test_audit_f1_skl2_hardening()
    test_audit_c_compiler_fixes()
    test_codegen_perf_optimizations()
    test_issues_2528_to_2538_regressions()
    test_issues_2506_2507_2508()
    test_cycle3_compiler_optimizations()
    test_cycle4_fixes_and_optimizations()
    test_cycle5_fixes_and_optimizations()
    test_cycle6_predicate_cse_and_reg_compaction()
    test_cycle7_jump_threading_dominator_cse_and_fneg()
    test_cycle8_u64_mul_funnel_shf_kz_and_reuse()
    test_cycle9_dynamic_ldc_dom_cse_rd_bar_and_regressions()
    test_cycle10_smem_wide_sel_reuse_and_regressions()
    test_cycle11_peepholes_kz_ernie55_and_packer_regressions()
    test_cycle12_u64_branch_bf16_idemp_isetp_and_pack_regressions()
    test_cycle13_lop3_be_nested_if_cse_and_issue_regressions()
    test_assignment_widths_unset_registers_and_constant_rules()
    test_accuracy_invariants()
    test_wide_operands_are_aligned()
    test_loop_condition_short_circuit()
    test_allreduce_stdlib_update_propagates_to_unpinned_and_preserves_pinned()
    test_macro_param_shadows_template_field()
    test_stdlib_policy_versioning_and_lockfile()
    test_differential_models_and_dedup()
    test_full_cubin_emission_and_cli()
    test_pdl_preexit_and_mio_war_invariants()
    test_repo_wide_dry_policy_and_model_cubin()
    print("PASS skl2c anti-slop gates, hill-climbed stdlib policy/versioning/lockfile, live C99 policy gen, repo-wide DRY ratchet, model-driven cubin emission, .skl2bin bundles, and 1281 sm_121a/sm_120a kernels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
