import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKLC = ROOT / "skl2" / "compiler" / "sklc" / "sklc.py"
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


def verify_arch(arch, expected_sm):
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / f"hot6_{arch}.cubin"
        manifest_path = pathlib.Path(tmp) / f"hot6_{arch}.manifest"
        cmd = [
            sys.executable,
            str(SKLC),
            "--arch",
            arch,
            *[str(s) for s in SUITES],
            "-o",
            str(cubin_path),
            "--manifest",
            str(manifest_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"sklc failed for {arch}: {res.stderr}"
        blob = cubin_path.read_bytes()
        assert blob[:4] == b"\x7fELF", f"bad ELF magic for {arch}"
        e_machine = struct.unpack_from("<H", blob, 18)[0]
        assert e_machine == 190, f"expected EM_CUDA=190, got {e_machine}"
        e_flags = struct.unpack_from("<I", blob, 48)[0]
        assert ((e_flags >> 8) & 0xFF) == expected_sm, f"expected sm {expected_sm}, got {(e_flags >> 8) & 0xFF}"
        mtxt = manifest_path.read_text()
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
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "long.skl"
        cubin_path = pathlib.Path(tmp) / "long.cubin"
        manifest_path = pathlib.Path(tmp) / "long.manifest"
        skl_path.write_text(src)
        cmd = [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path), "--manifest", str(manifest_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"sklc failed for long kernel name: {res.stderr}"
        mtxt = manifest_path.read_text()
        assert f"kernel {long_name} short {expected_short} " in mtxt, f"expected NVRM hashed short name {expected_short} in manifest:\n{mtxt}"
    mangled = "_Z26SampleLongTemplateKernelOpILj24ELj256ELj14336EEvPKfPKtPKjS5_S5_Ptj"
    expected_mangled = f"SampleLongTemplateKernelOp_{hashlib.sha256(mangled.encode('utf-8')).hexdigest()[:12]}"
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "mangled.skl"
        cubin_path = pathlib.Path(tmp) / "mangled.cubin"
        manifest_path = pathlib.Path(tmp) / "mangled.manifest"
        skl_path.write_text(f"kernel[256, 32] {mangled}(global u32* dst, global u32* src, u32 n) {{ reg u32 i = ctaid_x() * 256 + tid_x(); if (i >= n) {{ return; }} reg u32 v = ldg32_stream(ptr_add(src, i, 4)); stg32(ptr_add(dst, i, 4), v); }}\n")
        cmd = [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path), "--manifest", str(manifest_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"sklc failed for mangled long kernel name: {res.stderr}"
        mtxt = manifest_path.read_text()
        assert f"kernel {mangled} short {expected_mangled} " in mtxt, f"expected NVRM demangled short name {expected_mangled} in manifest:\n{mtxt}"


def verify_codegen_invariants():
    sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "sklc"))
    sys.path.append(str(ROOT / "skl2" / "compiler" / "skl2c"))
    import isa_sm121 as isa
    from codegen import compile_program
    from skl2_frontend import load_unit
    from skl2_lower import lower_unit

    try:
        isa.encode_ldc(2, isa.C0_PARAM_BASE, width=128)
        raise AssertionError("encode_ldc must reject width=128 (LDC.INVALID6 on sm_121a)")
    except KeyError:
        pass

    assert not list((ROOT / "inference" / "kernels" / "skl").glob("*.skl")), "legacy .skl v1 files must be retired"
    unit = load_unit([str(s) for s in SUITES], search_roots=[str(ROOT / "skl2")])
    kernels = compile_program(lower_unit(unit), strict_reg_budget=True)
    for k in kernels:
        assert k.stack_bytes == 0, f"unexpected stack usage in {k.name}: {k.stack_bytes}"
        if k.name == "latent_attn_decode_512_64":
            assert k.registers <= 80, f"expected <=80 regs for {k.name}, got {k.registers}"
        if k.name == "head_certified_fp8_score_1024":
            assert k.registers <= 64, f"expected <=64 regs for 1024-thread {k.name}, got {k.registers}"
        if k.name == "skinny_bf16_dense_l32_r1_n1_pdl":
            assert k.registers <= 88, f"expected <=88 regs for 8-way {k.name}, got {k.registers}"
        if k.name in ("skinny_bf16_multi_l32_r1_n1_pdl", "skinny_bf16_split_r1_pdl"):
            assert k.registers <= 56, f"expected <=56 regs for 4-way {k.name}, got {k.registers}"
        for idx, (lo, hi) in enumerate(k.insns):
            wr = (hi >> 46) & 0x7
            rd = (hi >> 49) & 0x7
            wait = (hi >> 52) & 0x3F
            if wr < 6:
                assert (wait & (1 << wr)) == 0, f"self-wait on wr barrier {wr} in {k.name} at insn {idx}"
            if rd < 6:
                assert (wait & (1 << rd)) == 0, f"self-wait on rd barrier {rd} in {k.name} at insn {idx}"
            if (lo & 0xFFFF) == 0x7B1D:
                assert (hi & 0x10000) == 0, f"BAR.SYNC must not set DEFER_BLOCKING in {k.name}"
                assert idx + 1 < len(k.insns) and (k.insns[idx + 1][0] & 0xFFFF) == 0x7918, f"BAR.SYNC must be followed by NOP in {k.name}"
    from cubin_elf import build_cubin
    blob = build_cubin(kernels, arch="sm121")
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", blob, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off = shdrs[e_shstrndx][4]
    by_name = {blob[str_off + sh[0]:blob.index(b"\x00", str_off + sh[0])].decode(): sh for sh in shdrs}
    for k in kernels:
        assert (by_name[f".text.{k.name}"][7] >> 20) == 0, f"legacy bar_bits in .text sh_info for {k.name}"
        ish = by_name[f".nv.info.{k.name}"]
        b, pos, attr4c = blob[ish[4]:ish[4] + ish[5]], 0, None
        while pos < len(b):
            fmt, attr, val = struct.unpack_from("<BBH", b, pos); pos += 4
            if fmt == 4: pos += val
            if attr == 0x4C: attr4c = (fmt, val)
        expected = (2, k.barriers) if k.barriers > 0 else None
        assert attr4c == expected, f"EIATTR_NUM_BARRIERS mismatch for {k.name}: got {attr4c}, expected {expected}"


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
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "builtin.skl"
        cubin_path = pathlib.Path(tmp) / "builtin.cubin"
        manifest_path = pathlib.Path(tmp) / "builtin.manifest"
        skl_path.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path), "--manifest", str(manifest_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"builtin_smoke compile failed: {res.stderr}"
        mtxt = manifest_path.read_text(encoding="utf-8")
        assert "param builtin_smoke 0 ptr align 8 bytes 8 offset 0" in mtxt, mtxt
        assert "param builtin_smoke 1 u32 align 4 bytes 4 offset 8" in mtxt, mtxt
        assert "param builtin_smoke 2 u8 align 1 bytes 1 offset 12" in mtxt, mtxt
        blob = cubin_path.read_bytes()
        assert struct.pack("<IHHI", 0, 2, 12, (1 << 18) | (0x1F << 12)) in blob, "expected exact 1-byte EIATTR_KPARAM_INFO size encoding"

    src2 = """kernel[256, 32] phase3_builtins_smoke(blob[216, 8] args) {
    shared f32 scratch[8];
    reg u32 tid = tid_x();
    reg u32 n = param_u32(args, 144);
    reg u64 dst = param_u64(args, 16);
    if (tid >= n) { return; }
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
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "p3.skl"
        cubin_path = pathlib.Path(tmp) / "p3.cubin"
        manifest_path = pathlib.Path(tmp) / "p3.manifest"
        skl_path.write_text(src2, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path), "--manifest", str(manifest_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"phase3_builtins_smoke failed: {res.stderr}"
        mtxt = manifest_path.read_text(encoding="utf-8")
        assert "param phase3_builtins_smoke 0 b8 align 8 bytes 216 offset 0" in mtxt, mtxt
        blob = cubin_path.read_bytes()
        assert struct.pack("<IHHI", 0, 0, 0, (216 << 18) | (0x1F << 12)) in blob, "expected exact 216-byte EIATTR_KPARAM_INFO blob encoding"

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
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "atomg.skl"
        cubin_path = pathlib.Path(tmp) / "atomg.cubin"
        skl_path.write_text(src3, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"atomg_smoke failed: {res.stderr}"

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
    with tempfile.TemporaryDirectory() as tmp:
        skl_path = pathlib.Path(tmp) / "mxcl.skl"
        cubin_path = pathlib.Path(tmp) / "mxcl.cubin"
        manifest_path = pathlib.Path(tmp) / "mxcl.manifest"
        skl_path.write_text(src4, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(SKLC), "--arch", "sm121", str(skl_path), "-o", str(cubin_path), "--manifest", str(manifest_path)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"mxcl_smoke failed: {res.stderr}"
        blob = cubin_path.read_bytes()
        assert struct.pack("<BBH", 1, 0x3E, 0) in blob, "expected EIATTR_EXPLICIT_CLUSTER in cluster cubin"
        assert struct.pack("<BBHIII", 4, 0x3D, 12, 8, 1, 1) in blob, "expected EIATTR_CTA_PER_CLUSTER(8,1,1)"
        mtxt = manifest_path.read_text(encoding="utf-8")
        assert "bound cluster_smoke explicitcluster" in mtxt and "bound cluster_smoke reqnctapercluster 8 1 1" in mtxt, mtxt


def verify_rename_and_only():
    with tempfile.TemporaryDirectory() as tmp:
        cubin_path = pathlib.Path(tmp) / "overlay.cubin"
        manifest_path = pathlib.Path(tmp) / "overlay.manifest"
        cmd = [
            sys.executable,
            str(SKLC),
            "--arch",
            "sm121a",
            "--only",
            "swiglu_pdl_exact_bf16x8",
            "--only",
            "fused_residual_rmsnorm_pdl_exact_5120_bf16x8",
            "--only",
            "head_rmsnorm_silu_gate_pdl_exact_128_bf16",
            "--rename",
            "swiglu_pdl_exact_bf16x8=_Z17TestSiluMulKernelILj256EEvPKtPtj",
            "--rename",
            "fused_residual_rmsnorm_pdl_exact_5120_bf16x8=_Z17TestRmsNormKernelILj5120ELb1EEvPtPKtPKfS0_f",
            "--rename",
            "head_rmsnorm_silu_gate_pdl_exact_128_bf16=_Z28TestHeadRmsNormGateKernelILb0EEvPKtS1_S1_Ptjjjj",
            str(SKL2_DIR / "norm_rope.skl2"),
            "-o",
            str(cubin_path),
            "--manifest",
            str(manifest_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"sklc --only/--rename failed: {res.stderr}"
        mtxt = manifest_path.read_text()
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
    sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "sklc"))
    sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "skl2c"))
    import isa_sm121 as isa
    from codegen import compile_program
    from skl2_frontend import load_unit
    from skl2_lower import lower_unit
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
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "guarded.skl2"
        p.write_text(src, encoding="utf-8")
        k = compile_program(lower_unit(load_unit([str(p)], search_roots=[str(ROOT / "skl2")])), strict_reg_budget=True)[0]
        bra_op = isa.encode_bra(0)[0] & 0xFFF
        ldg_op = isa.encode_ldg(0, 0, 0)[0] & 0xFFF
        bra_idx = [i for i, (lo, _) in enumerate(k.insns) if (lo & 0xFFF) == bra_op]
        ldg_idx = [i for i, (lo, _) in enumerate(k.insns) if (lo & 0xFFF) == ldg_op]
        assert bra_idx and ldg_idx and bra_idx[0] < ldg_idx[0], f"guarded store with nested ldg must branch before LDG (bra={bra_idx}, ldg={ldg_idx})"


def main():
    verify_arch("sm121", 121)
    verify_arch("sm120", 120)
    verify_long_name_manifest()
    verify_rename_and_only()
    verify_codegen_invariants()
    verify_new_builtins()
    verify_guarded_store_load_branches()
    print(f"PASS sklc compiled {len(EXPECTED_KERNELS)} kernels cleanly for sm121 and sm120")


if __name__ == "__main__":
    main()
