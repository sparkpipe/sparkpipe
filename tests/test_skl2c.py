#!/usr/bin/env python3
import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKL2C = ROOT / "skl2" / "compiler" / "skl2c" / "skl2c.py"
SKL2_DIR = ROOT / "skl2"

sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "skl2c"))
sys.path.append(str(ROOT / "skl2" / "compiler" / "sklc"))

from skl2_frontend import Skl2CompileError, load_unit, parse_skl2_text
from skl2_lower import build_lockfile, compile_unit, lower_unit, resolve_models, select_primitive_variant, verify_lockfile


def expect_error(src, expected_code):
    try:
        u = parse_skl2_text(src, file="neg_test.skl2")
        compile_unit(u, arch="sm121")
    except Skl2CompileError as err:
        assert err.code == expected_code, f"expected {expected_code}, got {err.code}: {err}"
        return err
    raise AssertionError(f"expected {expected_code}, but compilation succeeded")


def test_anti_slop_hard_errors():
    dup_block = "\n".join(f"    reg u32 v{i} = tid + {i + 1};" for i in range(10))
    dup_sum = " + ".join(f"v{i}" for i in range(10))
    err_dup = expect_error(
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
    assert "neg_test.skl2:" in str(err_dup), str(err_dup)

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
    unit = load_unit([str(SKL2_DIR / "models" / "families.skl2")], search_roots=[str(SKL2_DIR)])

    s_small = select_primitive_variant(unit, "std.allreduce", "latest", {"msg_bytes": 10240, "ranks": 16, "topology": "hybrid_mode0"})
    assert s_small["version"] == "v4" and s_small["variant"] == "hybrid_epilogue_fused_1cta_128", s_small
    s_fused_64k = select_primitive_variant(unit, "std.allreduce", "latest", {"msg_bytes": 131072, "ranks": 16, "topology": "hybrid_mode0"})
    assert s_fused_64k["version"] == "v4" and s_fused_64k["variant"] == "hybrid_epilogue_fused_1cta_128", s_fused_64k
    s_v3 = select_primitive_variant(unit, "std.allreduce", "v3", {"msg_bytes": 10240, "ranks": 16, "topology": "hybrid_mode0"})
    assert s_v3["version"] == "v3" and s_v3["variant"] == "hybrid_fused_1cta_128", s_v3
    s_v2 = select_primitive_variant(unit, "std.allreduce", "v2", {"msg_bytes": 10240, "ranks": 16, "topology": "hybrid_mode0"})
    assert s_v2["version"] == "v2" and s_v2["variant"] == "hybrid_single_acquire_128", s_v2
    s_v1 = select_primitive_variant(unit, "std.allreduce", "v1", {"msg_bytes": 10240, "ranks": 16, "topology": "hybrid_mode0"})
    assert s_v1["version"] == "v1" and s_v1["variant"] == "hybrid_inline_128", s_v1
    s_2d = select_primitive_variant(unit, "std.allreduce", "latest", {"msg_bytes": 65536, "ranks": 16, "topology": "2d_4x4"})
    assert s_2d["variant"] == "two_d_4x4", s_2d
    s_ring = select_primitive_variant(unit, "std.allreduce", "latest", {"msg_bytes": 65536, "ranks": 16, "topology": "ring"})
    assert s_ring["variant"] == "hybrid_dma_ring", s_ring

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
    with tempfile.TemporaryDirectory() as tmp:
        pin_p = pathlib.Path(tmp) / "version_test.skl2"
        pin_p.write_text(pin_src, encoding="utf-8")
        u_ver = load_unit([str(pin_p)], search_roots=[str(SKL2_DIR)])
    plan_ver = resolve_models(u_ver, ["dev_hybrid", "pinned_v3_hybrid", "pinned_v2_hybrid", "pinned_hybrid"])
    assert plan_ver["models"]["dev_hybrid"]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128", plan_ver
    assert plan_ver["models"]["pinned_v3_hybrid"]["resolved_primitives"]["std.allreduce"] == "v3:hybrid_fused_1cta_128", plan_ver
    assert plan_ver["models"]["pinned_v2_hybrid"]["resolved_primitives"]["std.allreduce"] == "v2:hybrid_single_acquire_128", plan_ver
    assert plan_ver["models"]["pinned_hybrid"]["resolved_primitives"]["std.allreduce"] == "v1:hybrid_inline_128", plan_ver
    lock_dev = build_lockfile(u_ver, ["dev_hybrid"])
    lock_v3 = build_lockfile(u_ver, ["pinned_v3_hybrid"])
    lock_v2 = build_lockfile(u_ver, ["pinned_v2_hybrid"])
    lock_pin = build_lockfile(u_ver, ["pinned_hybrid"])
    assert lock_dev["models"]["dev_hybrid"]["sha256"] != lock_pin["models"]["pinned_hybrid"]["sha256"]
    assert lock_dev["models"]["dev_hybrid"]["sha256"] != lock_v2["models"]["pinned_v2_hybrid"]["sha256"]
    assert lock_dev["models"]["dev_hybrid"]["sha256"] != lock_v3["models"]["pinned_v3_hybrid"]["sha256"]
    assert lock_dev["resolved_models"]["dev_hybrid"]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128"
    assert lock_v3["resolved_models"]["pinned_v3_hybrid"]["resolved_primitives"]["std.allreduce"] == "v3:hybrid_fused_1cta_128"
    assert lock_v2["resolved_models"]["pinned_v2_hybrid"]["resolved_primitives"]["std.allreduce"] == "v2:hybrid_single_acquire_128"
    assert lock_pin["resolved_models"]["pinned_hybrid"]["resolved_primitives"]["std.allreduce"] == "v1:hybrid_inline_128"

    lock_doc = build_lockfile(unit)
    assert lock_doc["schema"] == "skl2.lock.v1"
    assert lock_doc["primitives"]["std.allreduce"]["version"] == "v4"
    assert "std.linear" in lock_doc["primitives"]
    verify_lockfile(unit, lock_doc)

    bad_lock = json.loads(json.dumps(lock_doc))
    bad_lock["primitives"]["std.allreduce"]["sha256"] = "0" * 64
    try:
        verify_lockfile(unit, bad_lock)
        raise AssertionError("expected E_LOCK_MISMATCH")
    except Skl2CompileError as err:
        assert err.code == "E_LOCK_MISMATCH", err


def test_differential_models_and_dedup():
    unit = load_unit([str(SKL2_DIR / "models" / "families.skl2")], search_roots=[str(SKL2_DIR)])
    plan = resolve_models(unit)
    expected_models = {
        "qwen38_27b", "qwen38_flash", "qwen38_max",
        "deepseek_v41_flash", "kimi_k31_pro",
        "glm53", "glm53_flash",
        "gemma4_31b", "gemma4_26b_a4b", "ling_30_flash",
        "mimo26", "motif", "hy4", "drafters",
    }
    assert set(plan["models"].keys()) == expected_models, plan["models"].keys()
    assert plan["models"]["deepseek_v41_flash"]["inheritance"] == [
        "deepseek_v41_flash@v1",
        "ReferenceMlaTransformer@v1",
        "ReferenceMoeTransformer@v1",
        "ReferenceTransformer@v1",
    ]
    assert plan["models"]["qwen38_27b"]["spec"]["hidden"] == 5120
    assert plan["models"]["qwen38_max"]["spec"]["hidden"] == 8192
    assert plan["models"]["kimi_k31_pro"]["spec"]["moe_experts"] == 896
    assert plan["models"]["glm53"]["spec"]["layers"] == 78
    assert plan["models"]["glm53_flash"]["spec"]["layers"] == 45
    assert plan["models"]["gemma4_31b"]["spec"]["vocab"] == 262144
    assert plan["models"]["gemma4_26b_a4b"]["spec"]["moe_experts"] == 128
    assert plan["models"]["ling_30_flash"]["spec"]["moe_experts"] == 512
    assert plan["models"]["mimo26"]["spec"]["moe_experts"] == 384
    assert plan["models"]["motif"]["spec"]["layers"] == 53
    assert plan["models"]["hy4"]["spec"]["moe_experts"] == 256
    assert plan["models"]["drafters"]["spec"]["layers"] == 5
    for m in expected_models:
        assert plan["models"][m]["resolved_primitives"]["std.allreduce"] == "v4:hybrid_epilogue_fused_1cta_128", (m, plan["models"][m])
    assert plan["dedup_ratio"] >= 0.65, f"expected >=65% cross-model dedup across 14 models, got {plan['dedup_ratio']}"
    assert "allreduce.hybrid_epilogue_fused_1cta_128_fused_rmsnorm" in plan["shared_kernels"]

    families_lines = len((SKL2_DIR / "models" / "families.skl2").read_text(encoding="utf-8").splitlines())
    assert families_lines <= 250, f"expected all 14 differential models in <=250 lines, got {families_lines}"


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
        images, _ = compile_unit(parse_skl2_text(src, file="wide_test.skl2"), arch="sm121")
        assert misaligned_wide_operands(images[0].insns) == [], (src, misaligned_wide_operands(images[0].insns))
        adds = [(lo >> 24) & 0xFF for lo, hi in images[0].insns if lo & 0xFFFF == 0x7235]
        wides = [hi & 0xFF for lo, hi in images[0].insns if lo & 0xFFFF in (0x7825, 0x7225)]
        assert adds or wides, src
    assert misaligned_wide_operands([(0x7235 | (4 << 16) | (87 << 24) | (84 << 32), 0)]) == [(0, "IADD64 a", 87)]
    assert misaligned_wide_operands([(0x981 | (6 << 16), 0x1D00), (0x986 | (5 << 32), 0x1B00), (0x981 | (5 << 16), 0x1900)]) == [(0, "LDG dst", 6), (1, "STG value", 5)]


def test_full_cubin_emission_and_cli():
    assert not list((ROOT / "inference" / "kernels" / "skl").glob("*.skl")), "legacy .skl v1 files must be retired"
    inputs = [
        str(SKL2_DIR / "stdlib" / "allreduce.skl2"),
        *(str(p) for p in sorted((SKL2_DIR / "kernels").glob("*.skl2"))),
    ]
    for arch, expected_sm in (("sm121", 121), ("sm120", 120)):
        with tempfile.TemporaryDirectory() as tmp:
            cubin_path = pathlib.Path(tmp) / f"skl2_{arch}.cubin"
            manifest_path = pathlib.Path(tmp) / f"skl2_{arch}.manifest"
            lock_path = pathlib.Path(tmp) / "skl2.lock"
            res = subprocess.run(
                [sys.executable, str(SKL2C), "--arch", arch, *inputs, "-o", str(cubin_path), "--manifest", str(manifest_path), "--stats"],
                capture_output=True, text=True, check=False,
            )
            assert res.returncode == 0, f"skl2c failed for {arch}: {res.stderr}"
            blob = cubin_path.read_bytes()
            assert blob[:4] == b"\x7fELF"
            sections = list(cubin_code(blob))
            misaligned = {name: found[:3] for name, code in sections if (found := misaligned_wide_operands(code))}
            assert len(sections) >= 1200 and not misaligned, f"{arch}: {len(sections)} code sections, misaligned wide operands in {misaligned}"
            assert struct.unpack_from("<H", blob, 18)[0] == 190
            assert ((struct.unpack_from("<I", blob, 48)[0] >> 8) & 0xFF) == expected_sm
            mtxt = manifest_path.read_text(encoding="utf-8")
            assert f"cubin {hashlib.sha256(blob).hexdigest()} {len(blob)}" in mtxt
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
                "k3_splitk_mma_32x32", "k3_wide_mma_32x32", "k3_kda_proj_mma_32x32",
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
            ):
                assert f"kernel {required} " in mtxt, f"missing {required} in {arch} manifest"
            assert "spill_stores 0 spill_loads 0" in mtxt
            res_lock = subprocess.run(
                [sys.executable, str(SKL2C), "lock", str(SKL2_DIR / "models" / "families.skl2"), "-o", str(lock_path)],
                capture_output=True, text=True, check=False,
            )
            assert res_lock.returncode == 0, res_lock.stderr
            res_v = subprocess.run(
                [sys.executable, str(SKL2C), "--verify-lock", str(lock_path), "--model", "all", str(SKL2_DIR / "models" / "families.skl2")],
                capture_output=True, text=True, check=False,
            )
            assert res_v.returncode == 0, res_v.stderr
            hdr_path = pathlib.Path(tmp) / f"qwen38_27b_{arch}.h"
            res_hdr = subprocess.run(
                [sys.executable, str(SKL2C), "--arch", arch, "--model", "qwen38_27b", "--emit-c-header", str(hdr_path), str(SKL2_DIR / "models" / "families.skl2"), *inputs],
                capture_output=True, text=True, check=False,
            )
            assert res_hdr.returncode == 0, f"skl2c --emit-c-header failed: {res_hdr.stderr}"
            htxt = hdr_path.read_text(encoding="utf-8")
            assert "//" not in htxt and "/*" not in htxt, "generated C99 header must be comment-free"
            for tok in (
                "#define SKL2_QWEN38_27B_HIDDEN 5120u",
                "SKL2_ORD_COUNT = 1247",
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
            if arch == "sm121":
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
                emb_res = subprocess.run(
                    [sys.executable, str(SKL2C), "--arch", "sm_121a", "--only", "qwen_bf16_dense_mma_16x64", "--prefix", "TestEmb", "--emit-embedded-h", str(emb_hdr), str(SKL2_DIR / "kernels" / "mma_gemm.skl2")],
                    capture_output=True, text=True, check=False,
                )
                assert emb_res.returncode == 0, f"--emit-embedded-h failed:\n{emb_res.stderr}"
                etxt = emb_hdr.read_text(encoding="utf-8")
                for tok in ("TESTEMB_qwen_bf16_dense_mma_16x64 = 0", "kTestEmbNames[1]", "kTestEmbCubin[", "0x7f,0x45,0x4c,0x46", "kTestEmbManifest["):
                    assert tok in etxt, f"missing {tok!r} in embedded header"
                emb_cc = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(emb_hdr)], capture_output=True, text=True, check=False)
                assert emb_cc.returncode == 0, f"embedded header failed cc:\n{emb_cc.stderr}"


def test_pdl_preexit_and_mio_war_invariants():
    unit = load_unit([str(SKL2_DIR / "kernels" / "norm_rope.skl2")], search_roots=[str(SKL2_DIR)])
    images, _ = compile_unit(unit, arch="sm121", only_set={"head_rmsnorm_silu_gate_pdl_exact_128_bf16"}, allow_unused_lib=True)
    insns = images[0].insns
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


def test_repo_wide_dry_policy_and_model_cubin():
    res_aud = subprocess.run([sys.executable, str(SKL2C), "--audit-repo", str(SKL2_DIR)], capture_output=True, text=True, check=False)
    assert res_aud.returncode == 0, res_aud.stderr
    audit = json.loads(res_aud.stdout)
    assert not audit["model_files"], f"FORBIDDEN model-prefixed .skl2 files (use parameterized stdlib instead): {audit['model_files']}"
    assert audit["total_lines"] <= 29623, f".skl2 line budget exceeded: {audit['total_lines']} > 29623"
    assert audit["dup_cross"] == 0, f"cross-file 8-stmt structural duplicates must be 0, got {audit['dup_cross']} ({audit['top_dup_pairs'][:5]})"
    assert audit["dup_total"] == 0, f"repo-wide 8-stmt structural duplicates must be 0, got {audit['dup_total']} ({audit['top_dup_pairs'][:5]})"
    with tempfile.TemporaryDirectory() as tmp:
        pol_h = pathlib.Path(tmp) / "skl2_allreduce_policy.h"
        res_p = subprocess.run([sys.executable, str(SKL2C), "--emit-policy-h", str(pol_h), str(SKL2_DIR / "stdlib" / "allreduce.skl2")], capture_output=True, text=True, check=False)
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
        res_m = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm121", "--model", "deepseek_v41_flash", "-o", str(mcubin), "--manifest", str(mman), *model_inputs], capture_output=True, text=True, check=False)
        assert res_m.returncode == 0, res_m.stderr
        mmtxt = mman.read_text(encoding="utf-8")
        for req in ("allreduce_wqe_stg128", "skinny_bf16_b1", "latent_attn_decode_512_64", "fused_residual_rmsnorm_bf16x8", "head_certified_fp8_score_1024"):
            assert f"kernel {req} " in mmtxt, f"model-driven cubin missing {req}: {mmtxt}"
        ar_hdr = pathlib.Path(tmp) / "allreduce_emb.h"
        res_ar = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.allreduce@latest", "--prefix", "AllReduceTest", "--emit-header", str(ar_hdr)], capture_output=True, text=True, check=False)
        assert res_ar.returncode == 0, res_ar.stderr
        artxt = ar_hdr.read_text(encoding="utf-8")
        for tok in ("ALLREDUCETEST_mesh_fast_publish", "ALLREDUCETEST_mesh_fast_rsag_fused", "ALLREDUCETEST_mesh_fast_2d_gather", "ALLREDUCETEST_runner_combine_tp4_tree_bf16", "ALLREDUCETEST_runner_pass_older_keys_u128", "ALLREDUCETEST_stage_chain_advance_u32", "ALLREDUCETEST_tp_mesh_wait", "ALLREDUCETEST_tp_sum_ranks_f32", "ALLREDUCETEST_tp_hw_fused_direct", "kAllReduceTestNames[77]"):
            assert tok in artxt, f"missing {tok!r} in std.allreduce@latest embedded header"
        cc_ar = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(ar_hdr)], capture_output=True, text=True, check=False)
        assert cc_ar.returncode == 0, cc_ar.stderr
        hd_hdr = pathlib.Path(tmp) / "head_emb.h"
        res_hd = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.head@latest", "--prefix", "HeadTest", "--emit-header", str(hd_hdr)], capture_output=True, text=True, check=False)
        assert res_hd.returncode == 0, res_hd.stderr
        hdtxt = hd_hdr.read_text(encoding="utf-8")
        for tok in ("HEADTEST_head_certified_fp8_score_mma_64x64", "HEADTEST_sample_rows_pdl_256", "HEADTEST_stage_softcap_pdl_f32", "HEADTEST_stage_embedding_lookup_pdl_bf16x8", "kHeadTestNames[26]"):
            assert tok in hdtxt, f"missing {tok!r} in std.head@latest embedded header"
        cc_hd = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(hd_hdr)], capture_output=True, text=True, check=False)
        assert cc_hd.returncode == 0, cc_hd.stderr
        nm_hdr = pathlib.Path(tmp) / "norm_emb.h"
        res_nm = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.norm_rope@latest", "--prefix", "NormTest", "--emit-header", str(nm_hdr)], capture_output=True, text=True, check=False)
        assert res_nm.returncode == 0, res_nm.stderr
        nmtxt = nm_hdr.read_text(encoding="utf-8")
        for tok in ("NORMTEST_lm_layer_norm_bf16_pdl", "NORMTEST_lm_situ_mul_pdl", "NORMTEST_hc_sinkhorn_row_4_32", "NORMTEST_head_logits_rows_pdl_bf16", "kNormTestNames[46]"):
            assert tok in nmtxt, f"missing {tok!r} in std.norm_rope@latest embedded header"
        cc_nm = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(nm_hdr)], capture_output=True, text=True, check=False)
        assert cc_nm.returncode == 0, cc_nm.stderr
        k3_hdr = pathlib.Path(tmp) / "k3_auto.h"
        res_k3 = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--model", "kimi_k31_pro", "--prefix", "K3Auto", "--emit-header", str(k3_hdr)], capture_output=True, text=True, check=False)
        assert res_k3.returncode == 0, res_k3.stderr
        k3_txt = k3_hdr.read_text(encoding="utf-8")
        for tok in ("K3AUTO_k3_splitk_mma_32x32", "K3AUTO_k3_attn_block_partial_192_128_256", "K3AUTO_k3_expanded_gather_prefill_256", "K3AUTO_k3_dispatch_pair_256"):
            assert tok in k3_txt, f"missing {tok!r} in kimi_k31_pro embedded header"
        mimo_hdr = pathlib.Path(tmp) / "mimo26_auto.h"
        res_mimo = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--model", "mimo26", "--prefix", "Mimo26Auto", "--emit-header", str(mimo_hdr)], capture_output=True, text=True, check=False)
        assert res_mimo.returncode == 0, res_mimo.stderr
        assert "MIMO26AUTO_mimo_mxfp4_experts_m4_w13_256" in mimo_hdr.read_text(encoding="utf-8")
        motif_hdr = pathlib.Path(tmp) / "motif_auto.h"
        res_motif = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--model", "motif", "--prefix", "MotifAuto", "--emit-header", str(motif_hdr)], capture_output=True, text=True, check=False)
        assert res_motif.returncode == 0, res_motif.stderr
        assert "MOTIFAUTO_motif_mla_local_prefill_256" in motif_hdr.read_text(encoding="utf-8")
        draft_hdr = pathlib.Path(tmp) / "drafters_auto.h"
        res_draft = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--model", "drafters", "--prefix", "DraftersAuto", "--emit-header", str(draft_hdr)], capture_output=True, text=True, check=False)
        assert res_draft.returncode == 0, res_draft.stderr
        assert "DRAFTERSAUTO_draft_ds41_expert_down_256" in draft_hdr.read_text(encoding="utf-8")
        lin_hdr = pathlib.Path(tmp) / "linear_emb.h"
        res_lin = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.linear@latest", "--prefix", "LinearTest", "--emit-header", str(lin_hdr)], capture_output=True, text=True, check=False)
        assert res_lin.returncode == 0, res_lin.stderr
        lintxt = lin_hdr.read_text(encoding="utf-8")
        for tok in ("LINEARTEST_std_linear_skinny_dense_bf16", "LINEARTEST_std_linear_skinny_split_bf16_256", "LINEARTEST_std_linear_skinny_cell_256", "LINEARTEST_std_gemm_mma_bf16_128", "LINEARTEST_std_cell_mma_128", "LINEARTEST_std_proj_head_mma_128", "LINEARTEST_std_proj_split2_256", "kLinearTestNames[29]"):
            assert tok in lintxt, f"missing {tok!r} in std.linear@latest embedded header"
        cc_lin = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(lin_hdr)], capture_output=True, text=True, check=False)
        assert cc_lin.returncode == 0, cc_lin.stderr
        rt_hdr = pathlib.Path(tmp) / "route_emb.h"
        res_rt = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.route_topk@latest", "--prefix", "RouteTest", "--emit-header", str(rt_hdr)], capture_output=True, text=True, check=False)
        assert res_rt.returncode == 0, res_rt.stderr
        rttxt = rt_hdr.read_text(encoding="utf-8")
        for tok in ("ROUTETEST_route_topk_select_256", "ROUTETEST_route_build_generic_256", "ROUTETEST_idx_select_local_256", "ROUTETEST_idx_select_merge_256", "ROUTETEST_idx_score_bf16_paged_f32_w16", "ROUTETEST_idx_score_fp8_256", "kRouteTestNames[28]"):
            assert tok in rttxt, f"missing {tok!r} in std.route_topk@latest embedded header"
        cc_rt = subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", str(rt_hdr)], capture_output=True, text=True, check=False)
        assert cc_rt.returncode == 0, cc_rt.stderr
        att_hdr = pathlib.Path(tmp) / "attn_shared_emb.h"
        res_att = subprocess.run([sys.executable, str(SKL2C), "--arch", "sm_121a", "--primitive", "std.attention@latest", "--primitive", "std.recurrent@latest", "--prefix", "AttnSharedTest", "--emit-header", str(att_hdr)], capture_output=True, text=True, check=False)
        assert res_att.returncode == 0, res_att.stderr
        att_txt = att_hdr.read_text(encoding="utf-8")
        for tok in ("ATTNSHAREDTEST_sh_kv_shard_store_256", "ATTNSHAREDTEST_sh_attn_decode_256", "ATTNSHAREDTEST_sh_gqa_shard_tiled_128_128_d", "ATTNSHAREDTEST_sh_delta_rule_column_128", "ATTNSHAREDTEST_sh_causal_conv_tiled_4_swish_f32", "kAttnSharedTestNames[44]"):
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
    unit = parse_skl2_text(src, "<shadow_test>")
    lowered = lower_unit(unit)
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
    compile_unit(parse_skl2_text(unroll_ok, file="neg_test.skl2"), arch="sm121")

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
    compile_unit(parse_skl2_text(const_tern_ok, file="neg_test.skl2"), arch="sm121")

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
    compile_unit(parse_skl2_text(good_pipe, file="neg_test.skl2"), arch="sm121")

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
    shf_imgs, _ = compile_unit(parse_skl2_text(shf_src, file="neg_test.skl2"), arch="sm121")
    shf_insns = [(lo & 0xFFFF, hi & 0x0003FF00) for lo, hi in shf_imgs[0].insns if (lo & 0xFFF) in (0x819, 0x219) and (hi & 0x00010000)]
    assert shf_insns.count((0x7819, 0x00011400)) >= 1, f"missing imm SHF.R.S32.HI: {shf_insns}"
    assert shf_insns.count((0x7219, 0x00011400)) >= 1, f"missing reg SHF.R.S32.HI: {shf_insns}"
    assert shf_insns.count((0x7819, 0x00011600)) >= 1, f"missing imm SHF.R.U32.HI: {shf_insns}"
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
    compile_unit(parse_skl2_text(macro_ok, file="neg_test.skl2"), arch="sm121")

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
    lg_imgs, _ = compile_unit(parse_skl2_text(ldgsts_src, file="neg_test.skl2"), arch="sm121")
    ldgsts_ops = [(lo, hi) for lo, hi in lg_imgs[0].insns if (lo & 0xFFFF) == 0x7FAE]
    assert len(ldgsts_ops) == 1, f"expected 1 LDGSTS.E.128 op, got {len(ldgsts_ops)}"
    assert ((ldgsts_ops[0][1] >> 23) & 0x7) == 7, f"expected PT zfill_pred=7, got {(ldgsts_ops[0][1] >> 23) & 0x7}"


def test_allreduce_stdlib_update_propagates_to_unpinned_and_preserves_pinned():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = pathlib.Path(tmp)
        skl2_copy = tmp_root / "skl2"
        shutil.copytree(SKL2_DIR, skl2_copy)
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
        copy_skl2c = skl2_copy / "compiler" / "skl2c" / "skl2c.py"
        pol_latest = tmp_root / "policy_latest.h"
        pol_unpinned = tmp_root / "policy_k31.h"
        pol_unpinned_fb = tmp_root / "policy_k31_fb.h"
        pol_pinned = tmp_root / "policy_glm53.h"
        emb_latest = tmp_root / "emb_latest.h"
        emb_unpinned_fb = tmp_root / "emb_k31_fb.h"
        emb_pinned = tmp_root / "emb_glm53.h"
        lock_out = tmp_root / "skl2.lock"
        for cmd in (
            [sys.executable, str(copy_skl2c), "--primitive", "std.allreduce", "--emit-policy-h", str(pol_latest)],
            [sys.executable, str(copy_skl2c), "--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--emit-policy-h", str(pol_unpinned)],
            [sys.executable, str(copy_skl2c), "--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_policy.h", "--emit-policy-h", str(pol_unpinned_fb)],
            [sys.executable, str(copy_skl2c), "--model", "glm53", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_policy.h", "--emit-policy-h", str(pol_pinned)],
            [sys.executable, str(copy_skl2c), "--arch", "sm_121a", "--primitive", "std.allreduce@latest", "--prefix", "ArV5", "--emit-embedded-h", str(emb_latest)],
            [sys.executable, str(copy_skl2c), "--arch", "sm_121a", "--model", "kimi_k31_pro", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_embedded.h", "--prefix", "ArK31", "--emit-embedded-h", str(emb_unpinned_fb)],
            [sys.executable, str(copy_skl2c), "--arch", "sm_121a", "--model", "glm53", "--primitive", "std.allreduce", "--fallback-include", "build/skl2_allreduce_embedded.h", "--prefix", "ArG53", "--emit-embedded-h", str(emb_pinned)],
            [sys.executable, str(copy_skl2c), "lock", str(fam_file), "-o", str(lock_out)],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"cmd failed: {cmd}\n{res.stderr}"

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

    # #2463: BSSY/BSYNC depth > 16 raises E_SYNC_DEPTH
    deep_src = ""
    for m in range(5, 0, -1):
        inner = f"m{m + 1}(p, a);" if m < 5 else "stg32(p, a); reg u32 z = a + 1; stg32(p, z);"
        deep_src += f"macro m{m}(p, a) {{ if (a > {m}0) {{ if (a > {m}1) {{ if (a > {m}2) {{ if (a > {m}3) {{ {inner} }} }} }} }} }}\n"
    deep_src += "kernel[32, 32] too_deep_bssy(global u32* out, u32 a) { m1(out, a); }\n"
    expect_error(deep_src, "E_SYNC_DEPTH")

    # #2464: early if (c) { return; } in @pdl kernel branches to EPILOGUE PREEXIT+EXIT (never bare predicated EXIT)
    pdl_early = """
    @pdl
    kernel[32, 32] pdl_early_ret(global u32* dst, u32 n) {
        acqbulk();
        reg u32 tid = tid_x();
        preexit();
        if (tid >= n) { return; }
        stg32(ptr_add(dst, tid, 4), tid);
    }
    """
    pdl_imgs, _ = compile_unit(parse_skl2_text(pdl_early, file="pdl_early.skl2"), arch="sm121")
    exits = [(i, lo) for i, (lo, _) in enumerate(pdl_imgs[0].insns) if (lo & 0xFFF) == 0x94D]
    preexits = [i for i, (lo, _) in enumerate(pdl_imgs[0].insns) if (lo & 0xFFFF) == 0x782D]
    last_stg = max(i for i, (lo, _) in enumerate(pdl_imgs[0].insns) if (lo & 0xFFF) == 0x986)
    assert len(exits) == 1 and ((exits[0][1] >> 12) & 0xF) == 7, f"expected single unconditional EXIT at epilogue: {exits}"
    assert len(preexits) == 1 and last_stg < preexits[0] < exits[0][0], f"PREEXIT must sit between last STG and EXIT: stg={last_stg} pre={preexits} exit={exits}"

    # #2465: u64 unary minus emits IADD.64 Rd, RZ, -Rb (0x7235 with ra=0xFF, neg_b=1)
    neg64_src = """
    kernel[32, 32] neg64_k(global u64* dst, u64 x) {
        reg u64 y = -x;
        stg64(dst, y);
    }
    """
    n64_imgs, _ = compile_unit(parse_skl2_text(neg64_src, file="neg64.skl2"), arch="sm121")
    iadd64_ops = [(lo, hi) for lo, hi in n64_imgs[0].insns if (lo & 0xFFFF) == 0x7235]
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
    pk_imgs, _ = compile_unit(parse_skl2_text(pack_src, file="pack.skl2"), arch="sm121")
    mov_pairs = [((lo >> 16) & 0xFF, (lo >> 32) & 0xFF) for lo, _ in pk_imgs[0].insns if (lo & 0xFFF) == 0x202]
    assert len(mov_pairs) >= 6, f"expected temp-staged MOVs for self-referential packs, got {mov_pairs}"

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
    ic_imgs, _ = compile_unit(parse_skl2_text(i32_cmp_src, file="i32cmp.skl2"), arch="sm121")
    isetps = [hi for lo, hi in ic_imgs[0].insns if (lo & 0xFFFF) in (0x780C, 0x720C)]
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
    sc_imgs, _ = compile_unit(parse_skl2_text(sc_src, file="sc.skl2"), arch="sm121")
    bras = [i for i, (lo, _) in enumerate(sc_imgs[0].insns) if (lo & 0xFFF) == 0x947]
    ldgs = [i for i, (lo, _) in enumerate(sc_imgs[0].insns) if (lo & 0xFFF) == 0x981]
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
    cf_imgs, _ = compile_unit(parse_skl2_text(cf_src, file="cf.skl2"), arch="sm121")
    stgs = [((lo >> 32) & 0xFF) for lo, _ in cf_imgs[0].insns if (lo & 0xFFF) == 0x986]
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

    # #2474: semantic errors carry file:line as Skl2CompileError (no raw Python tracebacks)
    for bad, code in (
        ("kernel[32, 32] e1(global u32* o) { stg32(o, missing_var); }", "E_UNDEF"),
        ("kernel[32, 32] e2(global u32* o) { stg32(o, bogus_fn(1)); }", "E_INTRINSIC"),
        ("kernel[32, 32] e3(global u32* o, u32 n) { n = 1; stg32(o, n); }", "E_ASSIGN_PARAM"),
        ("kernel[32, 32] e4(global u32* o, u32 n) { stg32(o, !n); }", "E_UNSUPPORTED_OP"),
        ("kernel[32, 32] e5(global u32* o, u32 n) { stg32(o, n / 3); }", "E_INT_DIV"),
        ("kernel[32, 32] e6(global u32* o) { break; stg32(o, 1); }", "E_BREAK"),
        ("macro rec(p) { rec(p); }\nkernel[32, 32] e7(global u32* o) { rec(o); }", "E_MACRO_RECURSION"),
    ):
        err = expect_error(bad, code)
        assert "neg_test.skl2:" in str(err) and err.line >= 1, str(err)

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
    u_lk = parse_skl2_text("const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\n", file="lk.skl2")
    lk = build_lockfile(u_lk)
    assert "K" in lk["consts"] and "m" in lk["macros"] and "lk" in lk["kernels"]
    verify_lockfile(u_lk, lk)
    for tampered in (
        "const K = 8;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\n",
        "const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 2); }\n",
        "const K = 7;\nmacro m(p, x) { stg32(p, x + K); }\nkernel[32, 32] lk(global u32* o) { m(o, 1); }\nkernel[32, 32] extra(global u32* o) { stg32(o, 1); }\n",
    ):
        try:
            verify_lockfile(parse_skl2_text(tampered, file="lk.skl2"), lk)
            raise AssertionError("expected E_LOCK_MISMATCH")
        except Skl2CompileError as err:
            assert err.code == "E_LOCK_MISMATCH", err

    # #2479: policy expressions reject floats, ternaries, and unknown variables
    for bad_pol in (
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when batch > 0.5 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when (batch > 4 ? 1 : 0) == 1 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
        'primitive std.demo @v1 { concept = demo; variant a { kernel = k; } policy { when bacth <= 8 => a; default => a; } }\nkernel[32, 32] k(global u32* o) { stg32(o, 1); }',
    ):
        expect_error(bad_pol, "E_POLICY_EXPR")

    # #2481: head_codec default is consistently FP8_E4M3 in resolve_models
    u_hc = parse_skl2_text("model hc_default { hidden = 4096; }\n", file="hc.skl2")
    plan_hc = resolve_models(u_hc, ["hc_default"])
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
    unit = parse_skl2_text(src, file="loop_sc.skl2")
    prog = lower_unit(unit)
    body = prog["kernels"][0]["body"]
    whiles = [st for st in body if st[0] == "while"]
    fors = [st for st in body if st[0] == "for"]
    assert len(whiles) == 1 and len(fors) == 1, (whiles, fors)
    # Neither loop header may directly evaluate the RHS load inside &&:
    assert whiles[0][1] == ("int", 1), whiles[0][1]
    assert fors[0][5] == ("int", 1), fors[0][5]
    # Both loops must guard the RHS ldg32_persist inside a nested `if (i < last)` before `if (__sc == 0) { break; }`:
    for loop_body in (whiles[0][2], fors[0][7]):
        assert loop_body[0][0] == "decl" and loop_body[0][3].startswith("__sc_"), loop_body[0]
        assert loop_body[1][0] == "if" and loop_body[1][1][0] == "bin" and loop_body[1][1][1] == "<", loop_body[1]
        assert loop_body[2][0] == "if" and loop_body[2][2][0][0] == "break", loop_body[2]
    images, cubin = compile_unit(unit, arch="sm121")
    assert len(images) == 1 and cubin[:4] == b"\x7fELF"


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
    err = expect_error(k + "(global u32* o, u32 a) {\n\n  reg u32 r[2]; r[0] = a; stg32(o, r[0] + r[1]); }", "E_UNINIT")
    assert err.line == 3 and "r[1]" in err.raw_message, err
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
        images, _ = compile_unit(parse_skl2_text(good, file="ok_test.skl2"), arch="sm121")
        assert len(images) == 1
    folded = "const C = -7 / 2;\nconst D = 7 / -2;\nconst E = 7 / 2;\nconst F = -8 / 2;\n" + k + "(global u32* o) { stg32(o, C + D + E + F); }"
    consts = lower_unit(parse_skl2_text(folded, file="fold_test.skl2"))["consts"]
    assert (consts["C"], consts["D"], consts["E"], consts["F"]) == (-3, -3, 3, -4), consts
    for bad in (
        "const Z = 4 / 0;\n" + k + "(global u32* o) { stg32(o, Z); }",
        "const B = (~0 == 0xFFFFFFFF);\n" + k + "(global u32* o) { stg32(o, B); }",
        k + "(global u32* o) { if constexpr (0xFFFFFFFF > -1) { stg32(o, 1); } }",
    ):
        expect_error(bad, "E_CONST")


def test_accuracy_invariants():
    import re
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
    for rel in ("runtime/device/cuda/device_cuda.c", "runtime/device/cuda/launch_cuda.h"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "49152u" not in src, f"{rel} must not pre-seed max_dyn to 49152u (skips CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES when static+dynamic > 48 KiB)"


def main():
    test_anti_slop_hard_errors()
    test_skl2c_1_1_hardening()
    test_skl2c_1_2_audit_hardening()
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
    print("PASS skl2c anti-slop gates, hill-climbed stdlib policy/versioning/lockfile, live C99 policy gen, repo-wide DRY ratchet, model-driven cubin emission, and 1247 sm_121a/sm_120a kernels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
