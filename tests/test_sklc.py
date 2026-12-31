#!/usr/bin/env python3
import hashlib
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKL2C = ROOT / "build" / "skl2c"
SKL2_DIR = ROOT / "skl2" / "kernels"
SUITES = [
    SKL2_DIR / "linear.skl2",
    SKL2_DIR / "recurrent.skl2",
    SKL2_DIR / "route_quant.skl2",
    SKL2_DIR / "norm_rope.skl2",
    SKL2_DIR / "head.skl2",
    SKL2_DIR / "stage_mem.skl2",
    SKL2_DIR / "attention.skl2",
]
EXPECTED_KERNELS = [
    "skinny_nvfp4_b1",
    "skinny_mxfp4_b1",
    "skinny_bf16_b1",
    "skinny_bf16_dense_l32_r1_n1_pdl",
    "skinny_bf16_multi_l32_r1_n1_pdl",
    "skinny_bf16_split_r1_pdl",
    "delta_rule_decode1_256_128_128_4_pdl",
    "gdn_conv_split_tiled_4_128_pdl",
    "causal_conv_serial_256_4_swish_bf16_pdl",
    "causal_conv_tiled_4_swish_bf16_pdl",
    "mx_quantize_e4m3_ue8m0",
    "rmsnorm_bf16_vec16",
    "fused_residual_rmsnorm_bf16x8",
    "swiglu_packed_bf16x8",
    "swiglu_pdl_exact_bf16x8",
    "rmsnorm_pdl_exact_5120_bf16x8",
    "fused_residual_rmsnorm_pdl_exact_5120_bf16x8",
    "head_rmsnorm_silu_gate_pdl_exact_128_bf16",
    "head_rmsnorm_sigmoid_gate_pdl_exact_128_bf16",
    "fused_residual_rmsnorm_f32_generic_pdl_exact_bf16x8",
    "fused_residual_rmsnorm_f32_round_pdl_bf16x8",
    "fused_residual_rmsnorm_bf16_pdl_bf16x8",
    "fused_residual_rmsnorm_bf16_round_pdl_bf16x8",
    "bf16_rmsnorm_pdl_bf16x8",
    "centered_rmsnorm_pdl_bf16x8",
    "lm_silu_mul_pdl_bf16x8",
    "head_rmsnorm_f32_pdl_bf16",
    "head_rmsnorm_bf16_pdl_bf16",
    "head_rmsnorm_silu_gate_generic_pdl",
    "head_rmsnorm_sigmoid_gate_generic_pdl",
    "head_rmsnorm_sigmoid_gate_once_generic_pdl",
    "lm_gather_rows_pdl_bf16x8",
    "lm_scatter_rows_pdl_bf16x8",
    "lm_slice_columns_pdl_bf16x8",
    "lm_concat_rows_pdl_bf16x8",
    "lm_rank_major_rows_pdl_bf16x8",
    "lm_scale_elements_bf16_pdl",
    "lm_scale_elements_f32_pdl",
    "lm_output_gate_pdl_exact_bf16x8",
    "lm_sigmoid_rows_pdl_bf16x8",
    "lm_add_rows_pdl_bf16x8",
    "lm_copy_rows_pdl_bf16x8",
    "lm_add_rows_strided_pdl_bf16x8",
    "lm_copy_rows_strided_pdl_bf16x8",
    "lm_widen_bf16_to_f32_pdl",
    "attn_tp1_merge_sigmoid_gate_pdl_exact_bf16",
    "add_elements_pdl_exact_bf16x8",
    "gqa_split_reduce_sigmoid_gate_pdl_exact_bf16",
    "head_certified_reduce_f32",
    "head_certified_rescore_f32_bf16",
    "head_certified_fp8_score_1024",
    "head_candidate_256_1024_pdl_bf16",
    "head_commit_argmax_pdl_f32",
    "head_softmax_pdl_f32",
    "stage_embedding_lookup_pdl_bf16x8",
    "stage_embedding_alias_pdl_bf16x8",
    "stage_embedding_whole_pdl_bf16x8",
    "stage_store_outputs_u32_f32",
    "stage_chain_advance_u32",
    "stage_last_rows_gather_pdl_bf16x8",
    "stage_last_rows_scatter_pdl_u32_f32",
    "stage_rows_gather_pdl_bf16x8",
    "stage_head_rank_token_pdl_u32",
    "stage_maxloc_pack_pdl_f32_u32",
    "stage_maxloc_unpack_pdl_u64",
    "stage_combine_pair_bf16",
    "stage_combine_u64_max",
    "stage_tap_copy_bf16",
    "stage_row_lanes_u32",
    "stage_row_dot_pdl_bf16x8",
    "latent_attn_decode_512_64",
    "router_softmax_256",
    "router_softmax_bf16_256",
    "tp_f32_to_bf16_vec16",
    "tp_bf16_to_f32_vec16",
    "device_program_copy_vec256",
    "device_program_copy_exact",
    "device_program_fill_exact",
]


def ensure_skl2c():
    if not SKL2C.exists():
        subprocess.run(["make", "-s", "build/skl2c"], cwd=ROOT, check=True)
    return str(SKL2C)


def parse_elf_sections(blob):
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", blob, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off = shdrs[e_shstrndx][4]
    by_name = {blob[str_off + sh[0]:blob.index(b"\x00", str_off + sh[0])].decode(): sh for sh in shdrs}
    return by_name


def kernel_insns(blob, kname):
    by_name = parse_elf_sections(blob)
    sh = by_name[f".text.{kname}"]
    off, sz = sh[4], sh[5]
    return [struct.unpack_from("<QQ", blob, off + i) for i in range(0, sz, 16)]


def compile_src(src, arch="sm121"):
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "t.skl2"
        cubin = pathlib.Path(tmp) / "t.cubin"
        manifest = pathlib.Path(tmp) / "t.manifest"
        p.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [ensure_skl2c(), "--arch", arch, str(p), "-o", str(cubin), "--manifest", str(manifest)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            return res, None, None
        return res, cubin.read_bytes(), manifest.read_text(encoding="utf-8")


def verify_arch(arch, expected_sm):
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / f"hot6_{arch}.cubin"
        manifest_path = pathlib.Path(tmp) / f"hot6_{arch}.manifest"
        cmd = [
            ensure_skl2c(),
            "--arch", arch,
            *[str(s) for s in SUITES],
            "-o", str(cubin_path),
            "--manifest", str(manifest_path),
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"skl2c failed for {arch}: {res.stderr}"
        blob = cubin_path.read_bytes()
        assert blob[:4] == b"\x7fELF", f"bad ELF magic for {arch}"
        e_machine = struct.unpack_from("<H", blob, 18)[0]
        assert e_machine == 190, f"expected EM_CUDA=190, got {e_machine}"
        e_flags = struct.unpack_from("<I", blob, 48)[0]
        assert ((e_flags >> 8) & 0xFF) == expected_sm, f"expected sm {expected_sm}, got {(e_flags >> 8) & 0xFF}"
        mtxt = manifest_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(blob).hexdigest()
        assert f"cubin {digest} {len(blob)}" in mtxt, f"manifest digest/size mismatch for {arch}"
        for kname in EXPECTED_KERNELS:
            assert f"kernel {kname} " in mtxt, f"missing kernel {kname} in {arch} manifest"
        if arch == "sm121":
            for tool, args in (("cuobjdump", ["--dump-sass", str(cubin_path)]), ("nvdisasm", [str(cubin_path)])):
                exe = shutil.which(tool)
                if exe is None:
                    continue
                dis = subprocess.run([exe, *args], capture_output=True, text=True, check=False)
                assert dis.returncode == 0, f"{tool} failed on {arch} cubin: {dis.stderr}"
                for line in dis.stdout.splitlines():
                    upper = line.upper()
                    assert not any(tok in upper for tok in ("UNKNOWN", "ILLEGAL", "INVALID", "???")), (
                        f"{tool} found invalid sm_121 opcode: {line}"
                    )


def verify_long_name_manifest():
    long_name = "k_" + ("a" * 80)
    src = f"kernel[256, 32] {long_name}(global u32* dst, global u32* src, u32 n) {{ reg u32 i = ctaid_x() * 256 + tid_x(); if (i >= n) {{ return; }} reg u32 v = ldg32_stream(ptr_add(src, i, 4)); stg32(ptr_add(dst, i, 4), v); }}\n"
    expected_short = f"{long_name[:51]}_{hashlib.sha256(long_name.encode('utf-8')).hexdigest()[:12]}"
    res, _, mtxt = compile_src(src)
    assert res.returncode == 0, f"skl2c failed for long kernel name: {res.stderr}"
    assert f"kernel {long_name} short {expected_short} " in mtxt, f"expected NVRM hashed short name {expected_short} in manifest:\n{mtxt}"

    mangled = "_Z26SampleLongTemplateKernelOpILj24ELj256ELj14336EEvPKfPKtPKjS5_S5_Ptj"
    expected_mangled = f"SampleLongTemplateKernelOp_{hashlib.sha256(mangled.encode('utf-8')).hexdigest()[:12]}"
    src2 = f"kernel[256, 32] {mangled}(global u32* dst, global u32* src, u32 n) {{ reg u32 i = ctaid_x() * 256 + tid_x(); if (i >= n) {{ return; }} reg u32 v = ldg32_stream(ptr_add(src, i, 4)); stg32(ptr_add(dst, i, 4), v); }}\n"
    res2, _, mtxt2 = compile_src(src2)
    assert res2.returncode == 0, f"skl2c failed for mangled long kernel name: {res2.stderr}"
    assert f"kernel {mangled} short {expected_mangled} " in mtxt2, f"expected NVRM demangled short name {expected_mangled} in manifest:\n{mtxt2}"


def verify_codegen_invariants():
    assert not list((ROOT / "inference" / "kernels" / "skl").glob("*.skl")), "legacy .skl v1 files must be retired"
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / "inv.cubin"
        manifest_path = pathlib.Path(tmp) / "inv.manifest"
        res = subprocess.run(
            [ensure_skl2c(), "--arch", "sm121", *[str(s) for s in SUITES], "-o", str(cubin_path), "--manifest", str(manifest_path), "--stats"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"skl2c failed: {res.stderr}"
        blob = cubin_path.read_bytes()
        mtxt = manifest_path.read_text(encoding="utf-8")
        by_name = parse_elf_sections(blob)

        stats_bar = {}
        stats_reg = {}
        for line in res.stdout.splitlines():
            m = re.match(r"^\s+(\S+):\s+insns=\d+\s+regs=(\d+)\s+block=\d+\s+smem=\d+\s+barriers=(\d+)", line)
            if m:
                stats_reg[m.group(1)] = int(m.group(2))
                stats_bar[m.group(1)] = int(m.group(3))

        assert len(stats_reg) >= len(EXPECTED_KERNELS)
        for line in mtxt.splitlines():
            if line.startswith("kernel "):
                assert "spill_stores 0 spill_loads 0" in line, f"unexpected spill in manifest line: {line}"

        assert stats_reg["latent_attn_decode_512_64"] <= 80, stats_reg["latent_attn_decode_512_64"]
        assert stats_reg["head_certified_fp8_score_1024"] <= 64, stats_reg["head_certified_fp8_score_1024"]
        assert stats_reg["skinny_bf16_dense_l32_r1_n1_pdl"] <= 88, stats_reg["skinny_bf16_dense_l32_r1_n1_pdl"]
        assert stats_reg["skinny_bf16_multi_l32_r1_n1_pdl"] <= 56, stats_reg["skinny_bf16_multi_l32_r1_n1_pdl"]
        assert stats_reg["skinny_bf16_split_r1_pdl"] <= 56, stats_reg["skinny_bf16_split_r1_pdl"]

        for kname, bar_cnt in stats_bar.items():
            sh = by_name[f".text.{kname}"]
            assert (sh[7] >> 20) == 0, f"legacy bar_bits in .text sh_info for {kname}"
            insns = [struct.unpack_from("<QQ", blob, sh[4] + off) for off in range(0, sh[5], 16)]
            for idx, (lo, hi) in enumerate(insns):
                wr = (hi >> 46) & 0x7
                rd = (hi >> 49) & 0x7
                wait = (hi >> 52) & 0x3F
                if wr < 6:
                    assert (wait & (1 << wr)) == 0, f"self-wait on wr barrier {wr} in {kname} at insn {idx}"
                if rd < 6:
                    assert (wait & (1 << rd)) == 0, f"self-wait on rd barrier {rd} in {kname} at insn {idx}"
                if (lo & 0xFFFF) == 0x7B1D:
                    assert (hi & 0x10000) == 0, f"BAR.SYNC must not set DEFER_BLOCKING in {kname}"
                    assert idx + 1 < len(insns) and (insns[idx + 1][0] & 0xFFFF) == 0x7918, f"BAR.SYNC must be followed by NOP in {kname}"
            ish = by_name[f".nv.info.{kname}"]
            b, pos, attr4c = blob[ish[4]:ish[4] + ish[5]], 0, None
            while pos < len(b):
                fmt, attr, val = struct.unpack_from("<BBH", b, pos)
                pos += 4
                if fmt == 4:
                    pos += val
                if attr == 0x4C:
                    attr4c = (fmt, val)
            expected = (2, bar_cnt) if bar_cnt > 0 else None
            assert attr4c == expected, f"EIATTR_NUM_BARRIERS mismatch for {kname}: got {attr4c}, expected {expected}"


def verify_new_builtins():
    src = """kernel[256, 32] builtin_smoke(global u32* out, u32 n, u8 flag) {
    reg u32 gy = grid_y();
    reg u32 bz = ctaid_z();
    reg u32 ny = ntid_y();
    reg u32 i = ctaid_x() * ntid_x() + tid_x();
    if (i >= n) { return; }
    reg f32 f = u32_to_f32(i + gy + bz + ny);
    reg f32 u = shfl_up(f, 1);
    reg u32 lo = f32_as_u32(u);
    reg u32 hi = flag & 0xFF;
    stg64(ptr_add(out, i, 8), pack_u32x2(lo, hi));
}
"""
    res, blob, mtxt = compile_src(src)
    assert res.returncode == 0, f"builtin_smoke compile failed: {res.stderr}"
    assert "param builtin_smoke 0 ptr align 8 bytes 8 offset 0" in mtxt, mtxt
    assert "param builtin_smoke 1 u32 align 4 bytes 4 offset 8" in mtxt, mtxt
    assert "param builtin_smoke 2 u8 align 1 bytes 1 offset 12" in mtxt, mtxt
    assert struct.pack("<IHHI", 0, 2, 12, (1 << 18) | (0x1F << 12)) in blob, "expected exact 1-byte EIATTR_KPARAM_INFO size encoding"

    src2 = """kernel[256, 32] phase3_builtins_smoke(blob[216, 8] args) {
    shared f32 scratch[8];
    reg u32 tid = tid_x();
    reg u32 n = param_u32(args, 144);
    reg u64 dst = param_u64(args, 16);
    if (n == 0) { return; }
    reg f32 v = e4m3_to_f32(tid & 0xFF);
    reg f32x4 ev = cvt_e4m3x4_f32x4(tid);
    reg f32x4 sv = lds128(scratch, 0);
    dyn_sts32(tid, v + ev[0] + sv[0]);
    barrier();
    reg f32 back = dyn_lds32_f32(tid);
    if (tid == 0) {
        sts32(scratch, 0, back);
    }
    stg32_stream(ptr_add(dst, 4, 4), f32_as_u32(back));
}
"""
    res2, blob2, mtxt2 = compile_src(src2)
    assert res2.returncode == 0, f"phase3_builtins_smoke failed: {res2.stderr}"
    assert "param phase3_builtins_smoke 0 b8 align 8 bytes 216 offset 0" in mtxt2, mtxt2
    assert struct.pack("<IHHI", 0, 0, 0, (216 << 18) | (0x1F << 12)) in blob2, "expected exact 216-byte EIATTR_KPARAM_INFO blob encoding"

    src3 = """kernel[32, 32] atomg_smoke(global u32* counter, global u32* out, global u64* g64) {
    acqbulk();
    membar_gpu();
    membar_all_gpu();
    errbar();
    shared u64 sm64[4];
    reg u32 tid = tid_x();
    reg u64 t0 = globaltimer_u64();
    reg u32 mask = ballot(tid < 16);
    reg u32 bits = popc(mask) + ctz(mask) + bswap32(mask);
    reg u64 sw = bswap64(t0);
    sts64(sm64, tid & 3, sw);
    barrier();
    reg u64 back = lds64(sm64, 0);
    reg u32 spin = 0;
    while (spin < 2) {
        reg u64 v = ldg64_acq_sys(g64);
        if (v >= back) { break; }
        nanosleep(64);
        spin += 1;
    }
    if (tid == 0) {
        reg u32 prev = atomg_add_u32(counter, 1);
        reg u32 old = atomg_exch_u32(counter, 0);
        reg u64 a64 = atomg_add_u64(g64, 1);
        reg u64 m64 = atomg_max_u64(g64, a64 + 1);
        reg u64 c64 = atomg_cas_u64(g64, m64, u64_pack(bits, u64_hi(m64)));
        stg64_rel_sys(g64, c64);
        stg64_rel_gpu(g64, c64);
        stg32_rel_sys(out, prev + old + u64_lo(c64));
    }
    preexit();
}
"""
    res3, _, _ = compile_src(src3)
    assert res3.returncode == 0, f"atomg_smoke failed: {res3.stderr}"

    src4 = """@pdl
@cluster(8, 1, 1)
kernel[32, 32] cluster_smoke(global f32* out) {
    shared f32 s[16];
    acqbulk();
    reg u32 tid = tid_x();
    reg u32 rk = ctaid_x();
    if (tid < 16) { sts32(s, tid, u32_to_f32(rk)); }
    barrier();
    cluster_sync();
    reg f32 v = cluster_lds32(s, (rk + 1) & 7, tid & 15);
    cluster_sync();
    stg32(ptr_add(out, rk * 32 + tid, 4), f32_as_u32(v));
    preexit();
}
@pdl
kernel[32, 64] mx_smoke(global u32* inp, global f32* out) {
    shared u32 sm[256];
    acqbulk();
    reg u32 tid = tid_x();
    reg u32 sb = smem_base(sm);
    ldgsts32(sb + tid * 4, ptr_add(inp, tid, 4));
    ldgdepbar();
    depbar_le(0);
    barrier();
    reg u32x4 a = ldsm_x4(sb);
    reg u32x2 b = ldsm_x2(sb);
    reg u32 s8 = lds8_addr(sb + tid);
    reg u32 s32 = lds32_addr(sb + (tid << 2));
    reg u32 pm = prmt_i(s32, s8, 0x5410);
    reg f32x4 d = qmma_mxf8_e4m3(a, b, 0, s32, s32, 0, 0);
    d = qmma_mxf8_e4m3(a, b, d, s32, s32, 2, 3);
    d = qmma_mxf8_e2m1(a, b, d, s32, s32);
    d = omma_mxf4(a, b, d, s32, s32);
    if (tid == 0) { stg32(out, f32_as_u32(d[0] + u32_to_f32(pm & 1))); }
    preexit();
}
"""
    res4, blob4, mtxt4 = compile_src(src4)
    assert res4.returncode == 0, f"mxcl_smoke failed: {res4.stderr}"
    assert struct.pack("<BBH", 1, 0x3E, 0) in blob4, "expected EIATTR_EXPLICIT_CLUSTER in cluster cubin"
    assert struct.pack("<BBHIII", 4, 0x3D, 12, 8, 1, 1) in blob4, "expected EIATTR_CTA_PER_CLUSTER(8,1,1)"
    assert "bound cluster_smoke explicitcluster" in mtxt4 and "bound cluster_smoke reqnctapercluster 8 1 1" in mtxt4, mtxt4


def verify_rename_and_only():
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / "overlay.cubin"
        manifest_path = pathlib.Path(tmp) / "overlay.manifest"
        cmd = [
            ensure_skl2c(),
            "--arch", "sm121a",
            "--only", "swiglu_pdl_exact_bf16x8",
            "--only", "fused_residual_rmsnorm_pdl_exact_5120_bf16x8",
            "--only", "head_rmsnorm_silu_gate_pdl_exact_128_bf16",
            "--rename", "swiglu_pdl_exact_bf16x8=_Z17TestSiluMulKernelILj256EEvPKtPtj",
            "--rename", "fused_residual_rmsnorm_pdl_exact_5120_bf16x8=_Z17TestRmsNormKernelILj5120ELb1EEvPtPKtPKfS0_f",
            "--rename", "head_rmsnorm_silu_gate_pdl_exact_128_bf16=_Z28TestHeadRmsNormGateKernelILb0EEvPKtS1_S1_Ptjjjj",
            str(SKL2_DIR / "norm_rope.skl2"),
            "-o", str(cubin_path),
            "--manifest", str(manifest_path),
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"skl2c --only/--rename failed: {res.stderr}"
        mtxt = manifest_path.read_text(encoding="utf-8")
        kernel_lines = [line for line in mtxt.splitlines() if line.startswith("kernel ")]
        assert len(kernel_lines) == 3, f"expected exactly 3 selected kernels, got {len(kernel_lines)}:\n{mtxt}"
        for target in (
            "_Z17TestSiluMulKernelILj256EEvPKtPtj",
            "_Z17TestRmsNormKernelILj5120ELb1EEvPtPKtPKfS0_f",
            "_Z28TestHeadRmsNormGateKernelILb0EEvPKtS1_S1_Ptjjjj",
        ):
            assert f"kernel {target} " in mtxt, f"missing renamed kernel {target} in manifest:\n{mtxt}"
        assert "rmsnorm_bf16_vec16" not in mtxt, f"unselected kernel leaked into manifest:\n{mtxt}"


def verify_guarded_store_load_branches():
    src = """kernel[256, 32] guarded_load_store(global u32* src, global u32* dst, u32 n) {
    shared u32 s[1024];
    reg u32 tid = tid_x();
    if (tid < n) {
        sts128(s, tid << 2, ldg128_persist(ptr_add(src, tid, 16)));
    }
    barrier();
    if (tid == 0) {
        stg128(dst, lds128(s, 0));
    }
}
"""
    res, blob, _ = compile_src(src)
    assert res.returncode == 0, res.stderr
    insns = kernel_insns(blob, "guarded_load_store")
    bra_idx = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x947]
    ldg_idx = [i for i, (lo, _) in enumerate(insns) if (lo & 0xFFF) == 0x981]
    assert bra_idx and ldg_idx and bra_idx[0] < ldg_idx[0], f"guarded store with nested ldg must branch before LDG (bra={bra_idx}, ldg={ldg_idx})"


def verify_compiler_audit_fixes():
    def compile_one_insns(src, kname):
        res, blob, _ = compile_src(src)
        assert res.returncode == 0, f"{kname} failed: {res.stderr}"
        return kernel_insns(blob, kname)

    def stall_between(insns, i_from, i_to):
        return sum((insns[k][1] >> 41) & 0xF for k in range(i_from, i_to))

    # SP-COMP-01: Uniform-register stall tracking (UMOV->QMMA, ULEA->STS/LDS) & ALU->MMA stall
    qmma_insns = compile_one_insns("""kernel[32, 64] qmma_ur_stall(global f32* out) {
    reg u32x4 a = pack_u32x4(0x38383838, 0x38383838, 0x38383838, 0x38383838);
    reg u32x2 b = pack_u32x2(0x38383838, 0x38383838);
    reg u32 sc = 0x8281807F;
    reg f32x4 d = qmma_mxf8_e4m3(a, b, 0, sc, sc, 2, 3);
    d = qmma_mxf8_e4m3(a, b, d, sc, sc, 1, 2);
    if (tid_x() == 0) { stg32(out, f32_as_u32(d[0])); }
}
""", "qmma_ur_stall")
    umov_idxs = [i for i, (lo, _) in enumerate(qmma_insns) if (lo & 0xFFFF) == 0x7882]
    qmma_idxs = [i for i, (lo, _) in enumerate(qmma_insns) if (lo & 0xFFFF) == 0x747A]
    assert len(umov_idxs) == 2 and len(qmma_idxs) == 2
    umov_urs = [(qmma_insns[i][0] >> 16) & 0xFF for i in umov_idxs]
    assert umov_urs == [6, 9] and umov_idxs[1] < qmma_idxs[0], (umov_urs, umov_idxs, qmma_idxs)
    assert stall_between(qmma_insns, umov_idxs[0], qmma_idxs[0]) >= 9
    assert stall_between(qmma_insns, umov_idxs[1], qmma_idxs[1]) >= 9
    mov_sc = [i for i, (lo, _) in enumerate(qmma_insns) if (lo & 0xFFF) == 0x802 and ((lo >> 32) & 0xFFFFFFFF) == 0x8281807F]
    assert mov_sc and stall_between(qmma_insns, mov_sc[0], qmma_idxs[0]) >= 8

    cl_insns = compile_one_insns("""@cluster(4, 1, 1)
kernel[32, 32] cl_ur_stall(global u32* out) {
    shared u32 s[32];
    sts32(s, 0, 7);
    barrier();
    if (tid_x() == 0) { stg32(out, lds32(s, 0)); }
}
""", "cl_ur_stall")
    ulea_idxs = [i for i, (lo, _) in enumerate(cl_insns) if (lo & 0xFFFF) == 0x7291]
    sts_idxs = [i for i, (lo, _) in enumerate(cl_insns) if (lo & 0xFFF) == 0x988]
    assert ulea_idxs and sts_idxs and stall_between(cl_insns, ulea_idxs[0], sts_idxs[0]) >= 6

    # SP-COMP-02: CS2R.32 32-bit globaltimer HI/LO/HI wraparound-safe read (bit 16 = 0 so odd rd is legal on sm_121a)
    gt_insns = compile_one_insns("""kernel[32, 32] gt_check(global u64* out) {
    reg u64 t = globaltimer_u64();
    if (tid_x() == 0) { stg64(out, t); }
}
""", "gt_check")
    cs2r = [(lo, hi) for lo, hi in gt_insns if (lo & 0xFFFF) == 0x7805]
    assert len(cs2r) == 3
    assert [hi & 0xFFFFFF for _, hi in cs2r] == [0x005300, 0x005200, 0x005300]
    rd_hi, rd_lo = ((cs2r[0][0] >> 16) & 0xFF), ((cs2r[1][0] >> 16) & 0xFF)
    assert (rd_lo & 1) == 0 and rd_hi == rd_lo + 1

    # SP-COMP-03: ptr_add 64-bit constant (negative and >= 4 GiB) and runtime u64 index with stride != 1
    ptr_insns = compile_one_insns("""kernel[32, 48] ptr_add_64(u64 base, u64 idx64, u32 str32, global u64* out) {
    if (tid_x() == 0) {
        stg64(ptr_add(out, 0, 8), ptr_add(base, -2, 8));
        stg64(ptr_add(out, 1, 8), ptr_add(base, 1073741824, 8));
        stg64(ptr_add(out, 2, 8), ptr_add(base, idx64, 8));
        stg64(ptr_add(out, 3, 8), ptr_add(base, idx64, 12));
        stg64(ptr_add(out, 4, 8), ptr_add(base, idx64, str32));
    }
}
""", "ptr_add_64")
    iadd64_cnt = sum(1 for lo, _ in ptr_insns if (lo & 0xFFFF) == 0x7235)
    assert iadd64_cnt >= 5, f"expected >=5 IADD64 in 64-bit ptr_add cases, got {iadd64_cnt}"

    # SP-COMP-04: atomg_cas_u64 signed 16-bit encoding (preserves bits [63:56]) & out-of-range fallback
    cas_insns = compile_one_insns("""kernel[32, 32] cas_wide_off(global u64* p, global u64* out) {
    if (tid_x() == 0) {
        reg u64 a = atomg_cas_u64(ptr_add(p, -1, 8), 1, 2);
        reg u64 b = atomg_cas_u64(ptr_add(p, 1200000, 8), 1, 2);
        reg u64 c = atomg_cas_u64(ptr_add(p, 10001, 8), 1, 2);
        reg u64 d = atomg_cas_u64(ptr_add(p, 1000, 8), 1, 2);
        stg64(out, a + b + c + d);
    }
}
""", "cas_wide_off")
    cas_ops = [lo for lo, _ in cas_insns if (lo & 0xFFF) == 0x3A9]
    assert len(cas_ops) == 4
    assert ((cas_ops[0] >> 40) & 0xFFFFFF) == 0x00FFF8
    assert ((cas_ops[1] >> 40) & 0xFFFFFF) == 0
    assert ((cas_ops[2] >> 40) & 0xFFFFFF) == 0
    assert ((cas_ops[3] >> 40) & 0xFFFFFF) == 8000

    # SP-COMP-05: IMAD.WIDE latency (fixed_lat=8, pipe="int64")
    mw_insns = compile_one_insns("""kernel[32, 32] imad_wide_lat(u32 a, u32 b, global u32* out) {
    reg u64 p = mul_wide_u32(a, b);
    reg u32 s = u64_lo(p) + u64_hi(p);
    if (tid_x() == 0) { stg32(out, s); }
}
""", "imad_wide_lat")
    mw_idxs = [i for i, (lo, _) in enumerate(mw_insns) if (lo & 0xFFFF) in (0x7225, 0x7825)]
    iadd_idxs = [i for i, (lo, _) in enumerate(mw_insns) if (lo & 0xFFF) == 0x210]
    assert mw_idxs and iadd_idxs and stall_between(mw_insns, mw_idxs[0], iadd_idxs[0]) >= 8

    # SP-COMP-07: Value-context && / || short-circuiting when RHS has memory load
    sc_insns = compile_one_insns("""kernel[32, 32] val_short_circuit(global u32* p, u32 n, global u32* out) {
    reg u32 tid = tid_x();
    reg u32 a = (tid < n) && (ldg32_stream(ptr_add(p, tid, 4)) > 0);
    reg u32 b = (tid >= n) || (ldg32_stream(ptr_add(p, tid, 4)) == 0);
    stg32(ptr_add(out, tid, 4), a + b);
}
""", "val_short_circuit")
    bra_idxs = [i for i, (lo, _) in enumerate(sc_insns) if (lo & 0xFFF) == 0x947]
    ldg_idxs = [i for i, (lo, _) in enumerate(sc_insns) if (lo & 0xFFF) == 0x981]
    assert len(ldg_idxs) == 2 and any(b < ldg_idxs[0] for b in bra_idxs) and any(ldg_idxs[0] < b < ldg_idxs[1] for b in bra_idxs)

    # SP-COMP-08: Per-lane & CFG definite-assignment soundness
    compile_one_insns("""kernel[32, 32] uninit_ok(u32 n, global f32* out) {
    reg f32x4 v;
    v.x = 1.0f;
    reg f32 a = v.x;
    reg u32 x;
    if (tid_x() < n) { x = 1; } else { x = 2; }
    reg u32 y;
    if (tid_x() < n) { y = 3; } else { return; }
    if (tid_x() == 0) { stg32(out, f32_as_u32(a) + x + y); }
}
""", "uninit_ok")
    bad_cases = [
        ("partial_lane_read_other", """kernel[32, 32] k(global f32* out) { reg f32x4 v; v.x = 1.0f; stg32(out, f32_as_u32(v.y)); }"""),
        ("partial_lane_read_whole", """kernel[32, 32] k(global f32* out) { reg f32x4 v; v.x = 1.0f; reg f32x4 w = v; stg32(out, f32_as_u32(w.x)); }"""),
        ("if_without_else", """kernel[32, 32] k(u32 n, global u32* out) { reg u32 x; if (tid_x() < n) { x = 1; } stg32(out, x); }"""),
        ("if_one_branch_only", """kernel[32, 32] k(u32 n, global u32* out) { reg u32 x; reg u32 z = 0; if (tid_x() < n) { x = 1; } else { z = 2; } stg32(out, x + z); }"""),
        ("for_loop_zero_trip", """kernel[32, 32] k(u32 n, global u32* out) { reg u32 x; for (reg u32 i = 0; i < n; i += 1) { x = i; } stg32(out, x); }"""),
        ("while_loop_zero_trip", """kernel[32, 32] k(u32 n, global u32* out) { reg u32 x; reg u32 m = n; while (m > 0) { x = m; m -= 1; } stg32(out, x); }"""),
    ]
    for label, bad_src in bad_cases:
        res, _, _ = compile_src(bad_src)
        assert res.returncode != 0, f"SP-COMP-08 expected E_UNINIT for {label}, but succeeded"
        assert "error[E_UNINIT]:" in res.stderr, f"SP-COMP-08 {label}: expected E_UNINIT, got {res.stderr}"

    # SM121 IADD3 forbids negating both Ra (hi bit 8) and Rb (lo bit 63) simultaneously (Xid 13 Illegal Instruction Encoding)
    dneg_insns = compile_one_insns("""kernel[32, 32] iadd3_dneg(u32 a, u32 b, u32 c, global u32* out) {
    reg u32 x = (c - a) - b;
    if (tid_x() == 0) { stg32(out, x); }
}
""", "iadd3_dneg")
    for lo, hi in dneg_insns:
        if (lo & 0xFFF) == 0x210:
            assert not (((lo >> 63) & 1) and ((hi >> 8) & 1)), f"illegal IADD3 -Ra,-Rb encoding: lo={lo:#x} hi={hi:#x}"

    # SM121 LDGSTS global offset is signed 12-bit (bits 32..43); bits 44..63 are SMEM offset.
    # Offsets >= 2048 or < -2048 must NEVER fold into LDGSTS (neither in eval_addr_offset nor in wide peephole).
    ldgsts_insns = compile_one_insns("""kernel[32, 32] ldgsts_disp_bounds(global u32* p, u32 off) {
    shared u32 sm[128];
    reg u32 sb = smem_base(sm) + (tid_x() << 4);
    ldgsts128_z(sb, ptr_add(p, 1, 4096), 1);
    ldgsts128_z(sb, ptr_add(p, 1, 4112), 1);
    ldgsts128_z(sb, ptr_add(p, 1, 2032), 1);
    ldgsts128_z(sb, ptr_add(p, -1, 16), 1);
    ldgsts128_z(sb, ptr_add(p, -1, 4096), 1);
    ldgsts128_z(sb, ptr_add(p, -1, 4112), 1);
    ldgsts128_z(sb, p, 1);
    ldgdepbar();
    depbar_le(0);
}
""", "ldgsts_disp_bounds")
    ldgsts_ops = [(lo, hi) for lo, hi in ldgsts_insns if (lo & 0xFFF) == 0xFAE]
    assert len(ldgsts_ops) == 7, f"expected 7 LDGSTS ops, got {len(ldgsts_ops)}"
    for lo, _ in ldgsts_ops:
        assert ((lo >> 44) & 0xFFFFF) == 0, f"LDGSTS clobbered smem offset bits 44..63: lo={lo:#018x}"
    goffs = [(lo >> 32) & 0xFFF for lo, _ in ldgsts_ops]
    assert goffs == [0x000, 0x000, 0x7F0, 0xFF0, 0x000, 0x000, 0x000], f"unexpected LDGSTS 12-bit global offsets: {[hex(x) for x in goffs]}"
    gregs = [(lo >> 24) & 0xFF for lo, _ in ldgsts_ops]
    assert gregs[2] == gregs[3] == gregs[6], f"in-range +2032, -16, 0 should share base ptr reg: {gregs}"
    for idx in (0, 1, 4, 5):
        assert gregs[idx] != gregs[6], f"out-of-range LDGSTS[{idx}] illegally folded onto base ptr reg R{gregs[6]}: {gregs}"
    # Also verify unrolled large-stride ptr_add (prefill_copy_kv32 / g4_prefill_copy_kv pattern) never folds >= 2048.
    ldgsts_unroll_insns = compile_one_insns("""kernel[32, 48] ldgsts_unroll_4096(global u32* p, u32 idx) {
    shared u32 sm[256];
    reg u32 sb = smem_base(sm) + (tid_x() << 4);
    reg u64 fsrc = ptr_add(p, idx, 16);
    unroll (it = 0..4) { ldgsts128_z(sb + it * 1024, ptr_add(fsrc, it, 4096), 1); }
    ldgsts128_z(sb, fsrc, 1);
    ldgdepbar();
    depbar_le(0);
}
""", "ldgsts_unroll_4096")
    u_ops = [(lo, hi) for lo, hi in ldgsts_unroll_insns if (lo & 0xFFF) == 0xFAE]
    assert len(u_ops) == 5, f"expected 5 unrolled LDGSTS ops, got {len(u_ops)}"
    u_goffs = [(lo >> 32) & 0xFFF for lo, _ in u_ops]
    u_gregs = [(lo >> 24) & 0xFF for lo, _ in u_ops]
    assert u_goffs == [0, 0, 0, 0, 0], f"unexpected unrolled LDGSTS goffs: {u_goffs}"
    assert u_gregs[0] == u_gregs[4] and all(r != u_gregs[0] for r in u_gregs[1:4]), f"unrolled +4096 LDGSTS folded onto base reg R{u_gregs[0]}: {u_gregs}"

    hmul_insns = compile_one_insns("""kernel[32, 32] hmul2_e4m3_test(u32 w, u32 sc, global u32* out) {
    reg u32x2 b4 = cvt_e4m3x4_bf16x4(w);
    reg u32 b2 = cvt_e4m3x2_bf16x2(w, 0x1404);
    reg u32 p0 = hmul2_bf16(b4[0], sc);
    reg u32 p1 = hmul2_bf16(b2, 0x3F803F80);
    if (tid_x() == 0) { stg32(out, p0 ^ p1 ^ b4[1]); }
}
""", "hmul2_e4m3_test")
    hmul_i = [(lo, hi) for lo, hi in hmul_insns if (lo & 0xFFF) == 0x832]
    hmul_r = [(lo, hi) for lo, hi in hmul_insns if (lo & 0xFFF) == 0x232]
    assert len(hmul_i) == 4 and len(hmul_r) == 1, f"expected 4 HMUL2_I + 1 HMUL2_R, got {len(hmul_i)} + {len(hmul_r)}"
    assert all((hi & 0x00200000) != 0 for _, hi in hmul_i + hmul_r), "HMUL2.BF16_V2 missing BF16_V2 bit"

    u_params = ", ".join(f"u64 k{i}" for i in range(16))
    u_xors = " ^ ".join(f"u64_lo(k{i})" for i in range(16))
    compile_one_insns(f"""kernel[32, 32] ureg_ternary_rel(global u32* p, u32 x, u32 y, {u_params}) {{
    reg u32 kp = {u_xors};
    ureg u32 u = (x == 1) ? (y + 1) : ((x == 2) ? (y + 2) : ((x == 3) ? (y + 3) : ((x == 4) ? (y + 4) : ((x == 5) ? (y + 5) : (y + 6)))));
    ureg u32 n = (x == 0) ? ((y == 0) ? (x + 11) : (y + 22)) : (x + 33);
    ureg u64 q = (x < y) ? ((y < 9) ? ptr_add(p, x, 4) : ptr_add(p, y, 4)) : ptr_add(p, u, 4);
    ureg u64 f0 = ((x != 1) && (y != 1)) ? ptr_add(p, x, 8) : ptr_add(p, y, 8);
    ureg u64 f1 = ((x != 2) && (y != 2)) ? ptr_add(p, x, 12) : ptr_add(p, y, 12);
    if (tid_x() == 0) {{ stg32(q, kp ^ u ^ n ^ f0[0] ^ f1[0]); }}
}}
""", "ureg_ternary_rel")

    cc = shutil.which("clang") or shutil.which("cc") or "cc"
    with tempfile.TemporaryDirectory(prefix="sklc-audit-10-11-") as td:
        td_p = pathlib.Path(td)
        harness = td_p / "repro_skl2_10_11.c"
        bin_p = td_p / "repro_skl2_10_11"
        harness.write_text(r"""#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include "skl2/compiler_c/sklc_codegen.c"

static int g_allow_threads = 8;
static int g_spawn_calls = 0;
int __real_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
int __wrap_pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    int idx = __atomic_fetch_add(&g_spawn_calls, 1, __ATOMIC_RELAXED);
    if (idx >= g_allow_threads) return EAGAIN;
    return __real_pthread_create(t, a, fn, arg);
}

static Skl2KernelImage **run_prog(Skl2Arena *a, Skl2Err *err, const char *src, int allow, size_t *cnt) {
    g_allow_threads = allow;
    __atomic_store_n(&g_spawn_calls, 0, __ATOMIC_RELAXED);
    Skl2Unit *unit = skl2_parse_file(a, err, src, "repro.skl2");
    Skl2LoweredProg *lp = skl2_lower_unit(a, err, unit, NULL, NULL, 1);
    return sklc_compile_program(a, err, lp, 1, cnt);
}

int main(void) {
    uint64_t m = 0ull;
    op_add_ur(&m, SKL2_UREG_LIMIT);
    op_add_ur(&m, ISA_URZ);
    assert(m == 0ull);
    op_add_ur(&m, 63u);
    assert(m == (1ull << 63u));

    char src[4096];
    size_t off = 0u;
    for (int i = 0; i < 12; ++i)
        off += (size_t)snprintf(src + off, sizeof(src) - off,
            "kernel[32, 32] k%d(global u32* p, u32 x) { if (tid_x() == 0) { stg32(p, x + %d); } }\n", i, i);

    Skl2Arena a8, a0, a3, ae;
    Skl2Err err;
    memset(&err, 0, sizeof(err));
    skl2_arena_init(&a8);
    size_t n8 = 0u, n0 = 0u, n3 = 0u;
    Skl2KernelImage **im8 = run_prog(&a8, &err, src, 8, &n8);
    skl2_arena_init(&a0);
    Skl2KernelImage **im0 = run_prog(&a0, &err, src, 0, &n0);
    skl2_arena_init(&a3);
    Skl2KernelImage **im3 = run_prog(&a3, &err, src, 3, &n3);
    assert(n8 == 12u && n0 == 12u && n3 == 12u);
    for (size_t i = 0u; i < 12u; ++i) {
        assert(im0[i]->insn_count == im8[i]->insn_count && im3[i]->insn_count == im8[i]->insn_count);
        size_t nb = im8[i]->insn_count * sizeof(Skl2Insn);
        assert(memcmp(im0[i]->insns, im8[i]->insns, nb) == 0);
        assert(memcmp(im3[i]->insns, im8[i]->insns, nb) == 0);
    }
    skl2_arena_free(&a3);
    skl2_arena_free(&a0);
    skl2_arena_free(&a8);

    off += (size_t)snprintf(src + off, sizeof(src) - off,
        "kernel[32, 32] kbad(global u32* p) { no_such_intrinsic(p); }\n");
    skl2_arena_init(&ae);
    memset(&err, 0, sizeof(err));
    err.has_jmp = 1;
    int caught = 0;
    if (setjmp(err.jmp) != 0) caught = 1;
    else { size_t ne = 0u; (void)run_prog(&ae, &err, src, 2, &ne); }
    assert(caught == 1 && strcmp(err.code, "E_INTRINSIC") == 0);
    skl2_arena_free(&ae);
    return 0;
}
""")
        cmd = [
            cc, "-std=c11", "-D_GNU_SOURCE", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Winit-self",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-I" + str(ROOT), "-I" + str(ROOT / "include"), "-I" + str(ROOT / "skl2" / "compiler_c"),
            str(harness),
            str(ROOT / "skl2" / "compiler_c" / "skl2_lex.c"),
            str(ROOT / "skl2" / "compiler_c" / "skl2_parse.c"),
            str(ROOT / "skl2" / "compiler_c" / "skl2_lower.c"),
            str(ROOT / "skl2" / "compiler_c" / "sklc_isa_sm121.c"),
            str(ROOT / "skl2" / "compiler_c" / "sklc_elf.c"),
            str(ROOT / "src" / "spark_sha256.c"),
            "-Wl,--wrap=pthread_create", "-pthread", "-lm", "-o", str(bin_p),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(bin_p)], check=True)


def main():
    verify_arch("sm121", 121)
    verify_arch("sm120", 120)
    verify_long_name_manifest()
    verify_rename_and_only()
    verify_codegen_invariants()
    verify_new_builtins()
    verify_guarded_store_load_branches()
    verify_compiler_audit_fixes()
    print(f"PASS sklc compiled {len(EXPECTED_KERNELS)} kernels cleanly for sm121 and sm120")


if __name__ == "__main__":
    main()
