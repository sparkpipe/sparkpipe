#!/usr/bin/env python3
import ctypes
import glob
import math
import pathlib
import random
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import skl2_ast_c99


def f32_to_bf16_u16(x):
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16_u16_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def f32_to_e4m3_u8(x):
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    ax = abs(float(x))
    if ax >= 448.0:
        return sign | 0x7E
    best, best_err = 0, ax
    for code in range(1, 0x7F):
        v = e4m3_u8_to_f32(code)
        err = abs(ax - v)
        if err < best_err or (err == best_err and (code & 1) == 0):
            best_err, best = err, code
    return sign | best


def e4m3_u8_to_f32(b):
    sign = -1.0 if (b & 0x80) else 1.0
    absb = b & 0x7F
    if absb == 0x7F:
        return float("nan")
    exp = absb >> 3
    mant = absb & 7
    if exp == 0:
        return sign * (mant / 512.0)
    return sign * math.ldexp(1.0 + mant / 8.0, exp - 7)


def make_bf16_buf(vals):
    arr = (ctypes.c_uint16 * len(vals))(*[f32_to_bf16_u16(v) for v in vals])
    return arr, ctypes.addressof(arr)


def read_bf16_buf(arr):
    return [bf16_u16_to_f32(arr[i]) for i in range(len(arr))]


def make_f32_buf(vals):
    arr = (ctypes.c_float * len(vals))(*vals)
    return arr, ctypes.addressof(arr)


def make_u32_buf(vals):
    arr = (ctypes.c_uint32 * len(vals))(*vals)
    return arr, ctypes.addressof(arr)


def make_u64_buf(vals):
    arr = (ctypes.c_uint64 * len(vals))(*vals)
    return arr, ctypes.addressof(arr)


def make_u8_buf(vals):
    arr = (ctypes.c_uint8 * len(vals))(*vals)
    return arr, ctypes.addressof(arr)


def assert_close(name, got, exp, atol=2e-2, rtol=2e-2):
    assert len(got) == len(exp), f"{name}: len mismatch {len(got)} vs {len(exp)}"
    max_abs = 0.0
    worst = None
    for i, (g, e) in enumerate(zip(got, exp)):
        err = abs(g - e)
        tol = atol + rtol * abs(e)
        if err > max_abs:
            max_abs = err
        if not math.isfinite(g) or err > tol:
            worst = (i, g, e, err, tol)
            break
    if worst is not None:
        i, g, e, err, tol = worst
        raise AssertionError(f"{name}[{i}]: got={g:.6g} exp={e:.6g} err={err:.6g} tol={tol:.6g}")
    return max_abs


def test_all_shipped_kernels_emit_c99():
    total = 0
    for path in sorted(glob.glob(str(ROOT / "skl2" / "kernels" / "*.skl2"))):
        prog = skl2_ast_c99.dump_ir([path])
        for k in prog["kernels"]:
            c_src = skl2_ast_c99.KernelC99Emitter(k, prog["consts"]).emit()
            assert f"void skl2_exec_{k['name']}(" in c_src
            total += 1
    assert total >= 1200, f"expected >= 1200 shipped skl2 kernels, got {total}"
    print(f"  PASS all {total} shipped skl2 kernels lower and emit C99")


def test_mutation_detection():
    prog = skl2_ast_c99.dump_ir([str(ROOT / "skl2" / "kernels" / "norm_rope.skl2")], only_names=["bf16_rmsnorm_pdl_bf16x8"])
    k = prog["kernels"][0]

    def flip_rsqrt(node):
        if isinstance(node, list):
            return [flip_rsqrt(x) for x in node]
        if isinstance(node, tuple):
            if node[0] == "call" and node[1] == "rsqrt":
                return ("bin", "*", ("float", 2.0), ("call", "rsqrt", node[2]))
            return tuple(flip_rsqrt(x) for x in node)
        return node

    k["body"] = flip_rsqrt(k["body"])
    src = skl2_ast_c99.RUNTIME_HEADER + "\n" + skl2_ast_c99.KernelC99Emitter(k, prog["consts"]).emit() + "\n"
    import hashlib, os, subprocess, tempfile
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    td = pathlib.Path(tempfile.gettempdir()) / f"skl2_mut_{h}"
    td.mkdir(parents=True, exist_ok=True)
    cp = td / "mut.c"
    sp = td / ("mut.dylib" if sys.platform == "darwin" else "mut.so")
    cp.write_text(src)
    res = subprocess.run([os.environ.get("CC", "cc"), "-O2", "-std=c99", "-shared", "-fPIC", "-pthread", str(cp), "-o", str(sp), "-lm"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    lib = ctypes.CDLL(str(sp))
    fn = lib.skl2_exec_bf16_rmsnorm_pdl_bf16x8
    fn.argtypes = [ctypes.c_uint32] * 4 + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float]
    x_buf, x_p = make_bf16_buf([1.0 + 0.01 * i for i in range(64)])
    w_buf, w_p = make_bf16_buf([1.0] * 64)
    o_buf, o_p = make_bf16_buf([0.0] * 64)
    fn(1, 1, 1, 0, x_p, w_p, o_p, 64, 64, 1e-5)
    got = read_bf16_buf(o_buf)
    xf = read_bf16_buf(x_buf)
    inv = 1.0 / math.sqrt(sum(v * v for v in xf) / 64.0 + 1e-5)
    exp = [v * inv for v in xf]
    caught = False
    try:
        assert_close("mutated_rmsnorm", got, exp)
    except AssertionError:
        caught = True
    assert caught, "mutation detector failed to catch 2x rsqrt bug in bf16_rmsnorm_pdl_bf16x8"
    print("  PASS mutation detection caught injected bug in lowered skl2 AST")


def test_c99_shared_offsets_and_cluster_lds32():
    import os
    import subprocess
    import tempfile

    src = """@cluster(4, 1, 1)
kernel[32, 32] c99_cluster_shared_check(global u32* out_bases, global u32* out_ring) {
    shared u8 su8[3];
    shared u16 su16[2];
    shared u32x8 su32x8[1];
    shared u32 s_ring[32];
    reg u32 tid = tid_x();
    reg u32 rk = ctaid_x();
    sts32(s_ring, tid, (rk + 1) * 100 + tid);
    barrier();
    cluster_sync();
    reg u32 nb = cluster_lds32(s_ring, (rk + 1) & 3, tid);
    cluster_sync();
    stg32(ptr_add(out_ring, rk * 32 + tid, 4), nb);
    if (rk == 0 && tid == 0) {
        stg32(ptr_add(out_bases, 0, 4), smem_base(su8));
        stg32(ptr_add(out_bases, 1, 4), smem_base(su16));
        stg32(ptr_add(out_bases, 2, 4), smem_base(su32x8));
        stg32(ptr_add(out_bases, 3, 4), smem_base(s_ring));
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "c99_cl.skl2"
        cubin = pathlib.Path(tmp) / "c99_cl.cubin"
        p.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [str(skl2_ast_c99.ensure_skl2c()), "--arch", "sm_121a", str(p), "-o", str(cubin), "--stats"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "smem=1216 " in res.stdout or "smem=1216\n" in res.stdout, res.stdout
        blob = cubin.read_bytes()
        e_shoff = struct.unpack_from("<Q", blob, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
        shdrs = [struct.unpack_from("<IIQQQQIIQQ", blob, e_shoff + i * e_shentsize) for i in range(e_shnum)]
        str_off = shdrs[e_shstrndx][4]
        text_sh = [sh for sh in shdrs if blob[str_off + sh[0]:blob.index(b"\x00", str_off + sh[0])] == b".text.c99_cluster_shared_check"][0]
        insns = [struct.unpack_from("<QQ", blob, text_sh[4] + off) for off in range(0, text_sh[5], 16)]
        mov_imms = [(lo >> 32) & 0xFFFFFFFF for lo, _ in insns if (lo & 0xFFF) == 0x802]
        exp_bases = [0x400, 0x40C, 0x420, 0x440]
        for off_v in exp_bases:
            assert off_v in mov_imms, f"native skl2c cubin missing smem_base immediate {off_v:#x} in {mov_imms}"
        rel = os.path.relpath(str(p), str(ROOT))
        _, fns, _ = skl2_ast_c99.compile_and_load([(rel, ["c99_cluster_shared_check"])])
        bases_b, bases_p = make_u32_buf([0] * 4)
        ring_b, ring_p = make_u32_buf([0] * (4 * 32))
        fns["c99_cluster_shared_check"](4, 1, 1, 0, bases_p, ring_p)
        assert list(bases_b) == exp_bases, f"C99 smem_base mismatch: got {list(bases_b)} vs codegen {exp_bases}"
        exp_ring = [(((rk + 1) & 3) + 1) * 100 + t for rk in range(4) for t in range(32)]
        assert list(ring_b) == exp_ring, f"C99 cluster_lds32 mismatch: got {list(ring_b)[:8]} vs {exp_ring[:8]}"
    print("  PASS SP-COMP-06 C99 shared array offsets match codegen and multi-rank cluster_lds32 verified")


def main():
    rng = random.Random(20261129)
    specs = [
        ("skl2/kernels/norm_rope.skl2", [
            "bf16_rmsnorm_pdl_bf16x8",
            "fused_residual_rmsnorm_bf16_pdl_bf16x8",
            "k3_rms_norm_slice_256",
            "k3_attnres_score_add_256",
            "k3_attnres_mix_norm_256",
            "swiglu_pdl_exact_bf16x8",
            "lm_situ_mul_pdl",
            "sh_attn_rope_row_256",
        ]),
        ("skl2/kernels/linear.skl2", ["skinny_bf16_b1"]),
        ("skl2/kernels/mma_gemm.skl2", ["mma_bf16_gemm_bf16", "mma_bf16_gemm_f32"]),
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_small_16x32_f32"]),
        ("skl2/kernels/attention.skl2", ["latent_attn_decode_512_64", "qwen_gqa_split_reduce_gate_gen"]),
        ("skl2/kernels/recurrent.skl2", ["sh_causal_conv_serial_4_swish_f32"]),
        ("skl2/kernels/route_quant.skl2", ["router_softmax_256"]),
        ("skl2/kernels/stage_mem.skl2", [
            "stage_embedding_lookup_pdl_bf16x8",
            "stage_softcap_pdl_f32",
            "stage_combine_u64_max",
            "ling_output_gate_256",
            "k3_split_fused_proj_256",
        ]),
        ("skl2/kernels/hyperconn.skl2", ["hc_expand_streams_256", "hc_streams_mean_256"]),
        ("skl2/kernels/collective.skl2", ["runner_pass_older_keys_u128"]),
    ]

    test_all_shipped_kernels_emit_c99()
    _, fns, _ = skl2_ast_c99.compile_and_load(specs)
    checked = 0

    # 1. bf16_rmsnorm_pdl_bf16x8
    rows, dim, eps = 3, 256, 1e-5
    x_buf, x_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * dim)])
    w_buf, w_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(dim)])
    o_buf, o_p = make_bf16_buf([0.0] * (rows * dim))
    fns["bf16_rmsnorm_pdl_bf16x8"](rows, 1, 1, 0, x_p, w_p, o_p, dim, dim, eps)
    xf, wf = read_bf16_buf(x_buf), read_bf16_buf(w_buf)
    exp = []
    for r in range(rows):
        row = xf[r * dim:(r + 1) * dim]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / dim + eps)
        exp.extend(v * inv * w for v, w in zip(row, wf))
    assert_close("bf16_rmsnorm_pdl_bf16x8", read_bf16_buf(o_buf), exp)
    checked += 1

    # 2. fused_residual_rmsnorm_bf16_pdl_bf16x8
    res_buf, res_p = make_bf16_buf([rng.uniform(-1.5, 1.5) for _ in range(rows * dim)])
    ro_buf, ro_p = make_bf16_buf([0.0] * (rows * dim))
    no_buf, no_p = make_bf16_buf([0.0] * (rows * dim))
    fns["fused_residual_rmsnorm_bf16_pdl_bf16x8"](rows, 1, 1, 0, x_p, res_p, w_p, ro_p, no_p, dim, dim, eps)
    rf = read_bf16_buf(res_buf)
    exp_r, exp_n = [], []
    for r in range(rows):
        comb = [bf16_u16_to_f32(f32_to_bf16_u16(xf[r * dim + i] + rf[r * dim + i])) for i in range(dim)]
        exp_r.extend(comb)
        inv = 1.0 / math.sqrt(sum(v * v for v in comb) / dim + eps)
        exp_n.extend(v * inv * wf[i] for i, v in enumerate(comb))
    assert_close("fused_residual_rmsnorm.res", read_bf16_buf(ro_buf), exp_r, atol=1e-2, rtol=1e-2)
    assert_close("fused_residual_rmsnorm.norm", read_bf16_buf(no_buf), exp_n)
    checked += 1

    # 3. k3_rms_norm_slice_256
    col_off, sl_w = 64, 128
    so_buf, so_p = make_bf16_buf([0.0] * (rows * sl_w))
    fns["k3_rms_norm_slice_256"](rows, 1, 1, 0, x_p, w_p, so_p, dim, col_off, sl_w, eps)
    exp_s = []
    for r in range(rows):
        row = xf[r * dim:(r + 1) * dim]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / dim + eps)
        exp_s.extend(bf16_u16_to_f32(f32_to_bf16_u16(row[col_off + i] * inv)) * wf[col_off + i] for i in range(sl_w))
    assert_close("k3_rms_norm_slice_256", read_bf16_buf(so_buf), exp_s)
    checked += 1

    # 4 & 5. k3_attnres_score_add_256 + k3_attnres_mix_norm_256
    ar_rows, ar_srcs, ar_hid, ar_max = 2, 3, 256, 8
    bank_buf, bank_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range((ar_srcs - 1) * ar_rows * ar_hid)])
    part_buf, part_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(ar_rows * ar_hid)])
    add_buf, add_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(ar_rows * ar_hid)])
    sw_buf, sw_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(ar_hid)])
    nw_buf, nw_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(ar_hid)])
    sc_buf, sc_p = make_f32_buf([0.0] * (ar_rows * ar_max))
    hid_buf, hid_p = make_bf16_buf([0.0] * (ar_rows * ar_hid))
    nrm_buf, nrm_p = make_bf16_buf([0.0] * (ar_rows * ar_hid))
    part_init = read_bf16_buf(part_buf)
    add_f, bank_f, sw_f, nw_f = read_bf16_buf(add_buf), read_bf16_buf(bank_buf), read_bf16_buf(sw_buf), read_bf16_buf(nw_buf)
    fns["k3_attnres_score_add_256"](ar_rows, ar_srcs, 1, 0, bank_p, part_p, add_p, sw_p, sc_p, ar_srcs, ar_rows, ar_hid, ar_max, eps)
    fns["k3_attnres_mix_norm_256"](ar_rows, 1, 1, 0, bank_p, part_p, sc_p, 0, hid_p, 0, ar_srcs, ar_rows, ar_hid, ar_max, eps)
    fns["k3_attnres_mix_norm_256"](ar_rows, 1, 1, 0, bank_p, part_p, sc_p, nw_p, 0, nrm_p, ar_srcs, ar_rows, ar_hid, ar_max, eps)
    exp_part, exp_hid, exp_nrm = [], [], []
    for r in range(ar_rows):
        p_new = [bf16_u16_to_f32(f32_to_bf16_u16(part_init[r * ar_hid + i] + add_f[r * ar_hid + i])) for i in range(ar_hid)]
        exp_part.extend(p_new)
        cands = [bank_f[(s * ar_rows + r) * ar_hid:(s * ar_rows + r + 1) * ar_hid] for s in range(ar_srcs - 1)] + [p_new]
        scores = []
        for c in cands:
            inv = 1.0 / math.sqrt(sum(v * v for v in c) / ar_hid + eps)
            scores.append(sum(bf16_u16_to_f32(f32_to_bf16_u16(v * inv)) * w for v, w in zip(c, sw_f)))
        mx = max(scores)
        ws = [math.exp(s - mx) for s in scores]
        wt = sum(ws)
        ws = [w / wt for w in ws]
        mix = [bf16_u16_to_f32(f32_to_bf16_u16(sum(ws[s] * cands[s][i] for s in range(ar_srcs)))) for i in range(ar_hid)]
        exp_hid.extend(mix)
        inv = 1.0 / math.sqrt(sum(v * v for v in mix) / ar_hid + eps)
        exp_nrm.extend(bf16_u16_to_f32(f32_to_bf16_u16(mix[i] * inv)) * nw_f[i] for i in range(ar_hid))
    assert_close("k3_attnres_score_add_256.partial", read_bf16_buf(part_buf), exp_part)
    assert_close("k3_attnres_mix_norm_256.hidden", read_bf16_buf(hid_buf), exp_hid)
    assert_close("k3_attnres_mix_norm_256.normed", read_bf16_buf(nrm_buf), exp_nrm)
    checked += 2

    # 6. swiglu_pdl_exact_bf16x8
    s_dim = 128
    gu_buf, gu_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * 2 * s_dim)])
    sw_out, sw_op = make_bf16_buf([0.0] * (rows * s_dim))
    fns["swiglu_pdl_exact_bf16x8"](rows, 1, 1, 0, gu_p, sw_op, s_dim)
    guf = read_bf16_buf(gu_buf)
    exp_sw = []
    for r in range(rows):
        base = r * 2 * s_dim
        for i in range(s_dim):
            g, u = guf[base + i], guf[base + s_dim + i]
            exp_sw.append((g / (1.0 + math.exp(-g))) * u)
    assert_close("swiglu_pdl_exact_bf16x8", read_bf16_buf(sw_out), exp_sw)
    checked += 1

    # 7. lm_situ_mul_pdl
    beta, lbeta = 1.25, 0.5
    st_out, st_op = make_bf16_buf([0.0] * (rows * s_dim))
    fns["lm_situ_mul_pdl"](rows, 1, 1, 0, gu_p, st_op, s_dim, s_dim, beta, lbeta, 1)
    exp_st = []
    for r in range(rows):
        base = r * 2 * s_dim
        for i in range(s_dim):
            g, u = guf[base + i], guf[base + s_dim + i]
            act = (beta * math.tanh(g / beta)) / (1.0 + math.exp(-g))
            ue = lbeta * math.tanh(u / lbeta) if lbeta > 0.0 else u
            exp_st.append(act * ue)
    assert_close("lm_situ_mul_pdl", read_bf16_buf(st_out), exp_st)
    checked += 1

    # 8. ling_output_gate_256
    lo_buf, lo_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * s_dim)])
    lg_buf, lg_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * s_dim)])
    lo_init, lg_f = read_bf16_buf(lo_buf), read_bf16_buf(lg_buf)
    fns["ling_output_gate_256"](rows, 1, 1, 0, lo_p, lg_p, s_dim)
    exp_lg = [o / (1.0 + math.exp(-g)) for o, g in zip(lo_init, lg_f)]
    assert_close("ling_output_gate_256", read_bf16_buf(lo_buf), exp_lg)
    checked += 1

    # 9. sh_attn_rope_row_256 (half-split AND interleaved)
    rope_dim, rope_rows = 64, 2
    pos_buf, pos_p = make_u32_buf([5, 17])
    theta = 10000.0
    for flags, label in [(0, "half_split"), (1, "interleaved")]:
        rp_buf, rp_p = make_bf16_buf([rng.uniform(-1.5, 1.5) for _ in range(rope_rows * rope_dim)])
        rp_init = read_bf16_buf(rp_buf)
        fns["sh_attn_rope_row_256"](rope_rows, 1, 1, 0, rp_p, pos_p, rope_dim, 0, rope_dim, math.log2(theta), -2.0 / rope_dim, 0, flags)
        exp_rp = list(rp_init)
        half = rope_dim // 2
        for r, pos in enumerate([5, 17]):
            for idx in range(half):
                freq = theta ** (-2.0 * idx / rope_dim)
                ang = pos * freq
                s, c = math.sin(ang), math.cos(ang)
                lo_i = r * rope_dim + (2 * idx if flags == 1 else idx)
                hi_i = r * rope_dim + (2 * idx + 1 if flags == 1 else half + idx)
                lo, hi = rp_init[lo_i], rp_init[hi_i]
                exp_rp[lo_i] = lo * c - hi * s
                exp_rp[hi_i] = lo * s + hi * c
        assert_close(f"sh_attn_rope_row_256.{label}", read_bf16_buf(rp_buf), exp_rp)
    checked += 1

    # 10. skinny_bf16_b1
    out_dim, in_dim = 16, 512
    w_mat = [rng.uniform(-0.5, 0.5) for _ in range(out_dim * in_dim)]
    a_vec = [rng.uniform(-0.5, 0.5) for _ in range(in_dim)]
    wm_buf, wm_p = make_bf16_buf(w_mat)
    av_buf, av_p = make_bf16_buf(a_vec)
    yo_buf, yo_p = make_bf16_buf([0.0] * out_dim)
    fns["skinny_bf16_b1"]((out_dim + 7) // 8, 1, 1, 0, wm_p, av_p, yo_p, in_dim // 16, out_dim, 0)
    wmf, avf = read_bf16_buf(wm_buf), read_bf16_buf(av_buf)
    exp_gemv = [sum(wmf[r * in_dim + k] * avf[k] for k in range(in_dim)) for r in range(out_dim)]
    assert_close("skinny_bf16_b1", read_bf16_buf(yo_buf), exp_gemv)
    checked += 1

    # 11 & 12. mma_bf16_gemm_bf16 & mma_bf16_gemm_f32 (REAL Tensor Core hmma16816_bf16!)
    M, N, K = 32, 32, 32
    ma_buf, ma_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(M * K)])
    mb_buf, mb_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(N * K)])
    mc_bf16, mc_bf16_p = make_bf16_buf([0.0] * (M * N))
    mc_f32, mc_f32_p = make_f32_buf([0.0] * (M * N))
    fns["mma_bf16_gemm_bf16"](N // 32, M // 32, 1, 0, ma_p, mb_p, mc_bf16_p, M, N, K)
    fns["mma_bf16_gemm_f32"](N // 32, M // 32, 1, 0, ma_p, mb_p, mc_f32_p, M, N, K)
    maf, mbf = read_bf16_buf(ma_buf), read_bf16_buf(mb_buf)
    exp_mm = [sum(maf[m * K + k] * mbf[n * K + k] for k in range(K)) for m in range(M) for n in range(N)]
    assert_close("mma_bf16_gemm_bf16", read_bf16_buf(mc_bf16), exp_mm, atol=2e-2, rtol=2e-2)
    assert_close("mma_bf16_gemm_f32", list(mc_f32), exp_mm, atol=1e-4, rtol=1e-4)
    checked += 2

    # 13. d41_mx_gemm_small_16x32_f32 (REAL Blackwell MXFP8 qmma_mxf8_e4m3 + ldsm_x4 + XOR swizzle!)
    mx_m, mx_n, mx_k = 16, 32, 128
    mx_sc = mx_k // 32
    a_u8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(mx_m * mx_k)]
    b_u8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(mx_n * mx_k)]
    sa_u8 = [rng.choice([125, 126, 127, 128]) for _ in range(mx_m * mx_sc)]
    sb_u8 = [rng.choice([125, 126, 127, 128]) for _ in range(mx_n * mx_sc)]
    ma8_b, ma8_p = make_u8_buf(a_u8)
    mb8_b, mb8_p = make_u8_buf(b_u8)
    sa8_b, sa8_p = make_u8_buf(sa_u8)
    sb8_b, sb8_p = make_u8_buf(sb_u8)
    mxo_b, mxo_p = make_f32_buf([0.0] * (mx_m * mx_n))
    fns["d41_mx_gemm_small_16x32_f32"](1, 1, 1, 32768, ma8_p, sa8_p, mb8_p, sb8_p, mxo_p, mx_n, 0, 0, 0, 0, mx_m, mx_k, mx_n, 0, 0, 0, 0, 0)
    exp_mx = []
    for m in range(mx_m):
        for n in range(mx_n):
            tot = 0.0
            for blk in range(mx_sc):
                sa = math.ldexp(1.0, sa_u8[m * mx_sc + blk] - 127)
                sb = math.ldexp(1.0, sb_u8[n * mx_sc + blk] - 127)
                dot = sum(e4m3_u8_to_f32(a_u8[m * mx_k + blk * 32 + k]) * e4m3_u8_to_f32(b_u8[n * mx_k + blk * 32 + k]) for k in range(32))
                tot += dot * sa * sb
            exp_mx.append(tot)
    assert_close("d41_mx_gemm_small_16x32_f32", list(mxo_b), exp_mx, atol=1e-3, rtol=1e-3)
    checked += 1

    # 14. latent_attn_decode_512_64 (REAL MLA 512+64 FlashAttention decode!)
    mla_h, mla_kv, mla_sc = 1, 12, 1.0 / math.sqrt(576.0)
    qn_b, qn_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(mla_h * 512)])
    qr_b, qr_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(mla_h * 64)])
    kn_b, kn_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(mla_kv * 512)])
    kr_b, kr_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(mla_kv * 64)])
    ao_b, ao_p = make_bf16_buf([0.0] * (mla_h * 512))
    fns["latent_attn_decode_512_64"](mla_h, 1, 1, 0, qn_p, qr_p, kn_p, kr_p, ao_p, mla_h, mla_kv, mla_sc)
    qnf, qrf, knf, krf = read_bf16_buf(qn_b), read_bf16_buf(qr_b), read_bf16_buf(kn_b), read_bf16_buf(kr_b)
    logits = [(sum(qnf[i] * knf[t * 512 + i] for i in range(512)) + sum(qrf[i] * krf[t * 64 + i] for i in range(64))) * mla_sc for t in range(mla_kv)]
    mx_l = max(logits)
    ps = [math.exp(v - mx_l) for v in logits]
    sp = sum(ps)
    exp_mla = [sum(ps[t] * knf[t * 512 + d] for t in range(mla_kv)) / sp for d in range(512)]
    assert_close("latent_attn_decode_512_64", read_bf16_buf(ao_b), exp_mla)
    checked += 1

    # 15. qwen_gqa_split_reduce_gate_gen (GQA split-K reduce + sigmoid gate!)
    gqa_rows, gqa_h, gqa_lim = 1, 8, 256
    slen = ((((gqa_lim + 767) >> 8) * 21846) >> 16) << 6
    active_splits = [s for s in range(12) if s * slen < gqa_lim]
    part_f32 = [0.0] * (gqa_rows * 12 * gqa_h * 260)
    for s in active_splits:
        for h in range(gqa_h):
            base = ((0 * 12 + s) * gqa_h + h) * 260
            for d in range(256):
                part_f32[base + d] = rng.uniform(-1.0, 1.0)
            part_f32[base + 256] = rng.uniform(-2.0, 2.0)
            part_f32[base + 257] = rng.uniform(0.5, 3.0)
    pf_b, pf_p = make_f32_buf(part_f32)
    qkv_v = gqa_h * 2 * 32
    al_b, al_p = make_bf16_buf([rng.uniform(-1.5, 1.5) for _ in range(gqa_rows * qkv_v * 8)])
    sor_b, sor_p = make_u32_buf([0])
    ctx_b, ctx_p = make_u32_buf([gqa_lim])
    mo_b, mo_p = make_bf16_buf([0.0] * (gqa_rows * gqa_h * 256))
    fns["qwen_gqa_split_reduce_gate_gen"](1, gqa_rows, 1, 0, pf_p, al_p, sor_p, ctx_p, 0, mo_p, gqa_rows, gqa_h, qkv_v)
    alf = read_bf16_buf(al_b)
    exp_gqa = []
    for h in range(gqa_h):
        ms = [part_f32[(s * gqa_h + h) * 260 + 256] for s in active_splits]
        ls = [part_f32[(s * gqa_h + h) * 260 + 257] for s in active_splits]
        gm = max(ms)
        ws = [math.exp(m - gm) for m in ms]
        denom = max(sum(l * w for l, w in zip(ls, ws)), 1e-20)
        g_off = (h * 2 + 1) * 256
        for d in range(256):
            num = sum(part_f32[(s * gqa_h + h) * 260 + d] * ws[idx] for idx, s in enumerate(active_splits))
            q = bf16_u16_to_f32(f32_to_bf16_u16(num / denom))
            gv = alf[g_off + d]
            exp_gqa.append(q / (1.0 + math.exp(-gv)))
    assert_close("qwen_gqa_split_reduce_gate_gen", read_bf16_buf(mo_b), exp_gqa)
    checked += 1

    # 16. sh_causal_conv_serial_4_swish_f32
    ch, seqs, n_tok = 64, 1, 5
    win_b, win_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(4 * ch)])
    st_idx_b, st_idx_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0])
    src_b, src_p = make_u32_buf([n_tok])
    cin_b, cin_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * ch)])
    cw_b, cw_p = make_f32_buf([rng.uniform(-0.5, 0.5) for _ in range(ch * 4)])
    cout_b, cout_p = make_bf16_buf([0.0] * (n_tok * ch))
    win_init, cin_f = read_bf16_buf(win_b), read_bf16_buf(cin_b)
    fns["sh_causal_conv_serial_4_swish_f32"](seqs, 1, 1, 0, win_p, st_idx_p, srb_p, src_p, cin_p, cw_p, cout_p, ch, seqs, 1, 0, 0)
    exp_conv = [0.0] * (n_tok * ch)
    exp_win = [0.0] * (4 * ch)
    for c in range(ch):
        taps = [win_init[c * 4 + 1], win_init[c * 4 + 2], win_init[c * 4 + 3]]
        w0, w1, w2, w3 = cw_b[c * 4], cw_b[c * 4 + 1], cw_b[c * 4 + 2], cw_b[c * 4 + 3]
        for t in range(n_tok):
            cur = cin_f[t * ch + c]
            tot = taps[0] * w0 + taps[1] * w1 + taps[2] * w2 + cur * w3
            exp_conv[t * ch + c] = tot / (1.0 + math.exp(-tot))
            taps = [taps[1], taps[2], cur]
        exp_win[c * 4 + 0] = win_init[c * 4 + 3] if n_tok == 1 else (cin_f[(n_tok - 4) * ch + c] if n_tok >= 4 else win_init[c * 4 + 4 - n_tok])
        exp_win[c * 4 + 1], exp_win[c * 4 + 2], exp_win[c * 4 + 3] = taps[0], taps[1], taps[2]
    assert_close("sh_causal_conv_serial_4_swish_f32", read_bf16_buf(cout_b), exp_conv)
    assert_close("sh_causal_conv_serial_4_swish_f32.state", read_bf16_buf(win_b), exp_win, atol=0.0, rtol=0.0)
    checked += 1

    # 17. router_softmax_256
    rs_rows = 2
    rl_b, rl_p = make_f32_buf([rng.uniform(-3.0, 3.0) for _ in range(rs_rows * 256)])
    rp_b, rp_p = make_f32_buf([0.0] * (rs_rows * 256))
    fns["router_softmax_256"](rs_rows, 1, 1, 0, rl_p, rp_p, rs_rows)
    exp_rs = []
    for r in range(rs_rows):
        row = list(rl_b)[r * 256:(r + 1) * 256]
        mx = max(row)
        es = [math.exp(v - mx) for v in row]
        sm = sum(es)
        exp_rs.extend(v / sm for v in es)
    assert_close("router_softmax_256", list(rp_b), exp_rs, atol=1e-4, rtol=1e-4)
    checked += 1

    # 18. stage_embedding_lookup_pdl_bf16x8
    vocab, emb_h = 8, 128
    ew_b, ew_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(vocab * emb_h)])
    tids_b, tids_p = make_u32_buf([10, 12, 99, 17])
    eo_b, eo_p = make_bf16_buf([9.0] * (4 * emb_h))
    fns["stage_embedding_lookup_pdl_bf16x8"](1, 4, 1, 0, ew_p, tids_p, eo_p, emb_h, 10, vocab)
    ewf = read_bf16_buf(ew_b)
    exp_emb = []
    for tid in [10, 12, 99, 17]:
        if 10 <= tid < 10 + vocab:
            exp_emb.extend(ewf[(tid - 10) * emb_h:(tid - 10 + 1) * emb_h])
        else:
            exp_emb.extend([0.0] * emb_h)
    assert_close("stage_embedding_lookup_pdl_bf16x8", read_bf16_buf(eo_b), exp_emb, atol=0.0, rtol=0.0)
    checked += 1

    # 19. stage_softcap_pdl_f32
    sc_n, cap, scale = 300, 30.0, 0.5
    sv_b, sv_p = make_f32_buf([rng.uniform(-50.0, 50.0) for _ in range(sc_n)])
    sv_init = list(sv_b)
    fns["stage_softcap_pdl_f32"]((sc_n + 255) // 256, 1, 1, 0, sv_p, sc_n, cap, scale)
    exp_sc = [cap * math.tanh((v * scale) / cap) for v in sv_init]
    assert_close("stage_softcap_pdl_f32", list(sv_b), exp_sc, atol=1e-4, rtol=1e-4)
    checked += 1

    # 20. stage_combine_u64_max
    u_n = 100
    u_src = [rng.getrandbits(64) for _ in range(u_n)]
    u_dst = [rng.getrandbits(64) for _ in range(u_n)]
    us_b, us_p = make_u64_buf(u_src)
    ud_b, ud_p = make_u64_buf(u_dst)
    fns["stage_combine_u64_max"](1, 1, 1, 0, us_p, ud_p, u_n)
    exp_u64 = [max(a, b) for a, b in zip(u_src, u_dst)]
    assert list(ud_b) == exp_u64, "stage_combine_u64_max mismatch"
    checked += 1

    # 21. k3_split_fused_proj_256
    sp_rows, qk_d, v_d, hds = 2, 64, 128, 8
    fused_r = 2 * qk_d + v_d + hds
    qkvb_b, qkvb_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(sp_rows * fused_r)])
    q_b, q_p = make_bf16_buf([0.0] * (sp_rows * qk_d))
    k_b, k_p = make_bf16_buf([0.0] * (sp_rows * qk_d))
    v_b, v_p = make_bf16_buf([0.0] * (sp_rows * v_d))
    b_b, b_p = make_bf16_buf([0.0] * (sp_rows * hds))
    rq_b, rq_p = make_bf16_buf([0.0] * (sp_rows * qk_d))
    fns["k3_split_fused_proj_256"](sp_rows, 1, 1, 0, qkvb_p, q_p, k_p, v_p, b_p, rq_p, 0, 0, sp_rows, qk_d, v_d, hds, fused_r)
    qf_in = read_bf16_buf(qkvb_b)
    exp_q, exp_k, exp_v, exp_b = [], [], [], []
    for r in range(sp_rows):
        base = r * fused_r
        exp_q.extend(qf_in[base:base + qk_d])
        exp_k.extend(qf_in[base + qk_d:base + 2 * qk_d])
        exp_v.extend(qf_in[base + 2 * qk_d:base + 2 * qk_d + v_d])
        exp_b.extend(qf_in[base + 2 * qk_d + v_d:base + fused_r])
    assert_close("k3_split_fused_proj_256.q", read_bf16_buf(q_b), exp_q, atol=0.0, rtol=0.0)
    assert_close("k3_split_fused_proj_256.rq", read_bf16_buf(rq_b), exp_q, atol=0.0, rtol=0.0)
    assert_close("k3_split_fused_proj_256.k", read_bf16_buf(k_b), exp_k, atol=0.0, rtol=0.0)
    assert_close("k3_split_fused_proj_256.v", read_bf16_buf(v_b), exp_v, atol=0.0, rtol=0.0)
    assert_close("k3_split_fused_proj_256.b", read_bf16_buf(b_b), exp_b, atol=0.0, rtol=0.0)
    checked += 1

    # 22 & 23. hc_expand_streams_256 & hc_streams_mean_256
    hc_rows, hc_w, hc_s = 2, 128, 4
    hh_b, hh_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(hc_rows * hc_w)])
    hs_b, hs_p = make_bf16_buf([0.0] * (hc_rows * hc_s * hc_w))
    hm_b, hm_p = make_bf16_buf([0.0] * (hc_rows * hc_w))
    fns["hc_expand_streams_256"](1, hc_rows, 1, 0, hh_p, hs_p, hc_s, hc_w, hc_rows)
    fns["hc_streams_mean_256"](hc_rows, 1, 1, 0, hs_p, hm_p, hc_w, hc_rows)
    hhf = read_bf16_buf(hh_b)
    assert_close("hc_streams_mean_256", read_bf16_buf(hm_b), hhf, atol=1e-2, rtol=1e-2)
    checked += 2

    # 24. runner_pass_older_keys_u128 (#2508 exact O(1) reciprocal u32_divmod on non-pow2 grain + large quotient)
    for deg_k, grain_k, first_loc in ((3, 3, 4096), (4, 7, 2051), (2, 4, 512)):
        rpr_k, sb_k = 18, 16
        tot_keys = first_loc + deg_k * rpr_k + 32
        gath_vals = [(i * 17 + 5) & 0xFF for i in range(deg_k * rpr_k * sb_k)]
        gath_b, gath_p = make_u8_buf(gath_vals)
        lat_b, lat_p = make_u8_buf([0] * (tot_keys * sb_k))
        fns["runner_pass_older_keys_u128"](2, deg_k, 1, 0, deg_k, grain_k, sb_k, gath_p, first_loc, rpr_k, tot_keys, lat_p)
        exp_lat = [0] * (tot_keys * sb_k)
        for rk in range(deg_k):
            for rem in range(rpr_k):
                loc = first_loc + rem
                q, r = divmod(loc, grain_k)
                pos = (q * deg_k + rk) * grain_k + r
                if pos < tot_keys:
                    src_o = (rk * rpr_k + rem) * sb_k
                    exp_lat[pos * sb_k:(pos + 1) * sb_k] = gath_vals[src_o:src_o + sb_k]
        assert list(lat_b) == exp_lat, f"runner_pass_older_keys_u128 mismatch for deg={deg_k}, grain={grain_k}"
    checked += 1

    test_mutation_detection()
    test_c99_shared_offsets_and_cluster_lds32()
    with __import__("tempfile").TemporaryDirectory() as td:
        p = pathlib.Path(td) / "pipe_k.skl2"
        p.write_text(
            "template kernel[32, 48] pk<K>(global u32* out, global u32* src, u32 n) {\n"
            "    reg u32 acc = 0;\n"
            "    pipeline(K) for (reg u32 i = tid_x(); i < n; i += 32) {\n"
            "        reg u32 v = ldg32_stream(ptr_add(src, i, 4));\n"
            "        acc = acc + (v ^ (i * 3));\n"
            "    }\n"
            "    stg32(ptr_add(out, tid_x(), 4), acc);\n"
            "}\n"
            "instantiate pk<2> as pk2;\ninstantiate pk<3> as pk3;\ninstantiate pk<4> as pk4;\n",
            encoding="utf-8",
        )
        rel = __import__("os").path.relpath(str(p), str(ROOT))
        _, pfns, _ = skl2_ast_c99.compile_and_load([(rel, ["pk2", "pk3", "pk4"])])
        s_vals = [(i * 2654435761) & 0xFFFFFFFF for i in range(512)]
        s_b, s_p = make_u32_buf(s_vals)
        for kn in ("pk2", "pk3", "pk4"):
            for n_trip in (0, 1, 32, 33, 64, 96, 128, 352):
                o_b, o_p = make_u32_buf([0] * 32)
                pfns[kn](1, 1, 1, 0, o_p, s_p, n_trip)
                exp = [sum((s_vals[i] ^ (i * 3)) for i in range(t, n_trip, 32)) & 0xFFFFFFFF for t in range(32)]
                assert list(o_b) == exp, f"{kn} mismatch at n={n_trip}"
    checked += _test_wave5j_qmma_and_collective()
    checked += _test_wave2_nan_strides_tails_and_alignment()
    checked += _test_wave5p_kernels()
    checked += _test_wave3_moe_odd_dim_ink2_and_sync()
    checked += _test_wave4_gc4_odd_vocab()
    checked += _test_wave5_tails_and_shared_w1()
    checked += _test_wave7_long_context_u64_strides()
    checked += _test_wave8_tp_sum_ranks_and_1m_prefill_strides()
    checked += _test_wave9_sentinel_bounds_64bit_strides_ink2_and_muse()
    checked += _test_wave10_ernie55_glm52_gc4_hy4_64bit_and_sentinels()
    checked += _test_wave11_hyperconn_gt4gib_and_mma_store()
    checked += _test_wave12_2740_2742_2746_and_cmetric_kernels()
    checked += _test_wave13_2749_and_cmetric_kernels()
    checked += _test_wave14_2753_and_cmetric_kernels()
    checked += _test_wave15_2756_2757_2758_2761_2763_kernels()
    checked += _test_wave16_2766_2768_and_cmetric_kernels()
    checked += _test_hyperconn_lanes32_col_shift()
    checked += _test_wave17_2771_and_kllm01_train_kernels()
    checked += _test_wave18_moe_gemm_and_gqa_kernels()
    checked += _test_wave19_q16_prefill_and_delta_chunk_kernels()
    checked += _test_wave21_gqa_qtail_smem_and_grp_fp8_kernels()
    checked += _test_wave22_16warp_fp8_gemm_and_moe_m64_kernels()
    checked += _test_wave23_cmetric_9423_kernels()
    checked += _test_wave24_stages2_depbar1_gemm_kernels()
    checked += _test_wave25_skinny_fp4_and_g5n_shared_down_kernels()
    checked += _test_wave26_batch16_kda_up_fp4_128_grp_fp8_and_cell_mma()
    checked += _test_wave27_tri16_solve_and_latent_partial_wacc_kernels()
    checked += _test_wave28_moe_w2_async_ling_k80_wy_state_and_split_decode()
    checked += _test_wave29_16warp_gqa_prefill_latent_prefill_and_2d_fp8_gemm()
    checked += _test_wave30_gqa256_d41_rope_bf16_tail_unaligned_scales_and_cell96()
    checked += _test_wave31_fp8_mxfp8_pingpong_and_24warp_head_cert_64x64()
    checked += _test_wave32_idx_merge_topk_24warp_g5n_w2_m64_and_12warp_d41_m0()
    checked += _test_wave33_xor_head_proj_q38_draft_gqa128_and_nvfp4_w2()
    checked += _test_wave34_recurrent_snapshots_xor_idx_tile12_and_skinny_32w()
    checked += _test_wave35_48warp_topk_prmt_head_cert_srun_gqa_and_peeled_kloops()
    checked += _test_wave36_mxfp_small_head_ldsm_pipeline_attnres_and_peeled_conv()
    checked += _test_wave37_vec128_bf16_linear_32warp_ling_route_ldsm_bf16_mma_and_head_norm()
    checked += _test_wave38_16warp_mxfp_dense_cell_exp_c4_hy4_m96_and_topk_gather()
    checked += _test_wave39_delta_decode1_gdn16_mimo_ldsm_moe_bf16_ping_and_k3_expanded()
    checked += _test_wave40_nvfp4_w1w3_batched_idx_topk_conv_unroll_and_vec128_latent()
    checked += _test_wave41_16warp_mxfp_mla_32_40warp_idx_and_branchless_mimo_route()
    checked += _test_wave42_16_24_32warp_prefill_delta_index_hc_moe_and_conv()
    checked += _test_wave43_idx_unroll_skinny_r16_sparse_union_and_norm_rope()
    checked += _test_wave44_qstream_d41_mla_48warp_conv_split_and_24warp_gdn32()
    checked += _test_gumbel_23bit_and_d41_whole_block_max_pin()
    checked += _test_centralized_kllm_train_enhancements()
    print(f"PASS test_skl2_cpu_exec: executed and verified {checked} real shipped production skl2 kernels on CPU")


def _test_wave5j_qmma_and_collective():
    rng = random.Random(5059)
    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    valid_e4 = [b for b in range(256) if (b & 0x7F) != 0x7F]
    e4_lut = [e4m3_u8_to_f32(b) for b in range(256)]

    def quant_mxfp8_row(row_f32):
        out = [0.0] * len(row_f32)
        for g in range(0, len(row_f32), 32):
            grp = row_f32[g:g + 32]
            am = max(abs(v) for v in grp)
            if am <= 0.0:
                continue
            sc_f = struct.unpack("<f", struct.pack("<f", am * (1.0 / 448.0)))[0]
            eb = min(((struct.unpack("<I", struct.pack("<f", sc_f))[0] + 0x007FFFFF) >> 23) & 0xFF, 254)
            if eb == 0:
                continue
            inv = struct.unpack("<f", struct.pack("<I", (254 - eb) << 23))[0]
            sc = math.ldexp(1.0, eb - 127)
            for i in range(32):
                out[g + i] = e4_lut[f32_to_e4m3_u8(grp[i] * inv)] * sc
        return out

    def rel_l2(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / max(sum(y ** 2 for y in b), 1e-30))

    _, qfns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_fp8_128x128", "std_gemm_mma_fp8_128", "std_gemm_mxfp8_128x128", "std_gemm_mxfp4_128x128"]),
        ("skl2/kernels/moe_mma.skl2", ["k3_cell_mma_w2_slice_c1", "k3_cell_mma_w2_slice_c4"]),
        ("skl2/stdlib/allreduce.skl2", ["allreduce_combine_rmsnorm_bf16"]),
        ("skl2/kernels/collective.skl2", ["mesh_fast_stream_ar_d4_w0", "mesh_fast_wide_stream_gather", "mesh_fast_2d_reduce_publish"]),
    ])

    M, N, K = 131, 130, 128
    a_vals = [0.0] * K + [rng.gauss(0.0, 0.5) for _ in range((M - 1) * K)]
    a_b, a_p = make_bf16_buf(a_vals)
    a_f32 = read_bf16_buf(a_b)
    a_qf = []
    for m in range(M):
        a_qf.extend(quant_mxfp8_row(a_f32[m * K:(m + 1) * K]))
    gsc_b, gsc_p = make_f32_buf([1.0])

    w_fp8 = [rng.choice(valid_e4) for _ in range(N * K)]
    sc_fp8 = [rng.uniform(0.05, 0.4) for _ in range(N)]
    w_b, w_p = make_u8_buf(w_fp8)
    s_b, s_p = make_f32_buf(sc_fp8)
    ob_b, ob_p = make_bf16_buf([0.0] * (M * N))
    of_b, of_p = make_f32_buf([0.0] * (M * N))
    qfns["std_gemm_fp8_128x128"](2, 2, 1, 73728, w_p, a_p, ob_p, of_p, 0, s_p, gsc_p, 0, 1, 1, M, K, N, N, 0)
    ref_fp8 = [sum(a_f32[m * K + k] * e4_lut[w_fp8[n * K + k]] for k in range(K)) * sc_fp8[n] for m in range(M) for n in range(N)]
    assert rel_l2(list(of_b), ref_fp8) < 1e-3 and max(abs(of_b[n]) for n in range(N)) == 0.0
    ofm_b, ofm_p = make_f32_buf([0.0] * (M * N))
    qfns["std_gemm_mma_fp8_128"](3, 3, 1, 0, w_p, a_p, ob_p, ofm_p, 0, s_p, gsc_p, 0, 0, 0, (N * K) >> 4, N, 1, 1, 0, M, 0, K, N, N, 0)
    assert rel_l2(list(ofm_b), ref_fp8) < 1e-3 and max(abs(ofm_b[n]) for n in range(N)) == 0.0

    sc_mx = [rng.randint(123, 129) for _ in range(N * 4)]
    smx_b, smx_p = make_u8_buf(sc_mx)
    of2_b, of2_p = make_f32_buf([0.0] * (M * N))
    qfns["std_gemm_mxfp8_128x128"](2, 2, 1, 101376, w_p, a_p, ob_p, of2_p, 0, smx_p, gsc_p, 0, 4, 1, M, K, N, N, 0)
    ref_mx8 = [
        sum(math.ldexp(1.0, sc_mx[n * 4 + g] - 127) * sum(a_qf[m * K + g * 32 + k] * e4_lut[w_fp8[n * K + g * 32 + k]] for k in range(32)) for g in range(4))
        for m in range(M) for n in range(N)
    ]
    assert rel_l2(list(of2_b), ref_mx8) < 1e-4 and max(abs(of2_b[n]) for n in range(N)) == 0.0

    w_fp4 = [rng.randint(0, 255) for _ in range(N * (K // 2))]
    w4_b, w4_p = make_u8_buf(w_fp4)
    of4_b, of4_p = make_f32_buf([0.0] * (M * N))
    qfns["std_gemm_mxfp4_128x128"](2, 2, 1, 76800, w4_p, a_p, ob_p, of4_p, 0, smx_p, gsc_p, 0, 4, 1, M, K, N, N, 0)
    ref_mx4 = [
        sum(math.ldexp(1.0, sc_mx[n * 4 + g] - 127) * sum(a_qf[m * K + g * 32 + k] * e2m1[(w_fp4[n * (K // 2) + (g * 32 + k) // 2] >> ((k & 1) * 4)) & 0xF] for k in range(32)) for g in range(4))
        for m in range(M) for n in range(N)
    ]
    assert rel_l2(list(of4_b), ref_mx4) < 1e-4 and max(abs(of4_b[n]) for n in range(N)) == 0.0

    kr, kcells = 65, 8
    ka_b, ka_p = make_bf16_buf(a_f32[:kr * K])
    kaq_b, kaq_p = make_bf16_buf(a_qf[:kr * K])
    kw = bytearray(4 * kcells * 272)
    for kt in range(4):
        for c in range(kcells):
            b0 = (kt * kcells + c) * 272
            for i in range(256):
                kw[b0 + i] = rng.randint(0, 255)
            for i in range(16):
                kw[b0 + 256 + i] = rng.randint(124, 128)
    kw_b, kw_p = make_u8_buf(list(kw))
    gro_b, gro_p = make_u32_buf([0, kr])
    ae_b, ae_p = make_u32_buf([1, 0])
    oc1_b, oc1_p = make_bf16_buf([0.0] * (kr * kcells * 16))
    oc4_b, oc4_p = make_bf16_buf([0.0] * (kr * kcells * 16))
    qfns["k3_cell_mma_w2_slice_c1"](1, 1, 1, 0, kw_p, kaq_p, oc1_p, gro_p, ae_p, len(kw), 4, kcells, 0, kcells, K)
    qfns["k3_cell_mma_w2_slice_c4"](1, 1, 1, 0, kw_p, ka_p, oc4_p, gro_p, ae_p, len(kw), 4, kcells, 0, kcells, K)
    assert rel_l2(read_bf16_buf(oc4_b), read_bf16_buf(oc1_b)) < 1e-4

    ar_d = 4096 * 2
    r0_b, r0_p = make_bf16_buf([rng.gauss(0.0, 0.5) for _ in range(ar_d)])
    r1_b, r1_p = make_bf16_buf([rng.gauss(0.0, 0.5) for _ in range(ar_d)])
    wt_b, wt_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(ar_d)])
    ao_b, ao_p = make_bf16_buf([0.0] * ar_d)
    r0f, r1f, wtf = read_bf16_buf(r0_b), read_bf16_buf(r1_b), read_bf16_buf(wt_b)
    qfns["allreduce_combine_rmsnorm_bf16"](1, 1, 1, 0, r0_p, r1_p, wt_p, ao_p, 1, ar_d // 16, 1e-5, 1.0 / ar_d)
    comb = [bf16_u16_to_f32(f32_to_bf16_u16(a + b)) for a, b in zip(r0f, r1f)]
    inv = 1.0 / math.sqrt(sum((a + b) ** 2 for a, b in zip(r0f, r1f)) / ar_d + 1e-5)
    assert_close("allreduce_combine_rmsnorm_bf16", read_bf16_buf(ao_b), [c * inv * w for c, w in zip(comb, wtf)], atol=2e-2, rtol=2e-2)

    deg, spr, sb, nel = 4, 2, 4096, 512
    band = (ctypes.c_uint8 * (deg * spr * sb))()
    ctrl = (ctypes.c_uint64 * 64)()
    ctrl[3] = 1
    ctrl[6] = 1
    gate = (ctypes.c_uint64 * 32)()
    entry = (ctypes.c_uint64 * 16)()
    mbox = (ctypes.c_uint64 * 32)()
    pvs = [[f32_to_bf16_u16(rng.gauss(0.0, 0.4)) for _ in range(nel)] for _ in range(deg)]
    for p in range(deg):
        off = (p * spr) * sb
        for i in range(nel):
            struct.pack_into("<H", band, off + i * 2, pvs[p][i])
        struct.pack_into("<Q", band, off + sb - 8, 1)
    loc_b = (ctypes.c_uint16 * nel)(*pvs[2])
    out_b = (ctypes.c_uint16 * nel)()
    qfns["mesh_fast_stream_ar_d4_w0"](
        1, 1, 1, 0, ctypes.addressof(band), sb, spr, ctypes.addressof(entry), ctypes.addressof(gate),
        ctypes.addressof(ctrl), 2, deg, 10**6, 0, 0, ctypes.addressof(loc_b), ctypes.addressof(out_b), 0,
        ctypes.addressof(mbox), nel // 8, 1, nel * 2, 0, 0, 0, 0, 0, 0,
    )
    exp_ar = [sum(bf16_u16_to_f32(pvs[p][i]) for p in range(deg)) for i in range(nel)]
    assert_close("mesh_fast_stream_ar_d4_w0", read_bf16_buf(out_b), exp_ar, atol=2e-2, rtol=2e-2)

    loc1_b = (ctypes.c_uint16 * nel)(*pvs[1])
    gout_b = (ctypes.c_uint16 * (deg * nel))()
    ctypes.memset(ctypes.addressof(mbox), 0, ctypes.sizeof(mbox))
    ctrl[18] = 0
    qfns["mesh_fast_wide_stream_gather"](
        1, deg, 1, 0, ctypes.addressof(band), sb, spr, ctypes.addressof(gate), ctypes.addressof(ctrl),
        1, deg, 10**6, 0, 0, ctypes.addressof(loc1_b), ctypes.addressof(gout_b),
        ctypes.addressof(mbox), 0, deg * nel, nel, 1, 0, 1,
    )
    assert list(gout_b) == [v for row in pvs for v in row]
    print("  PASS wave5j QMMA (FP8/MXFP8/MXFP4/K3-c4) + collective prefetch/pipelining CPU-exec")
    return 7


def _test_wave2_nan_strides_tails_and_alignment():
    _, w2fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_fp8_128x128", "std_gemm_mma_fp8_128", "std_gemm_b32_bf16_128"]),
        ("skl2/kernels/collective.skl2", ["mesh_mxfp8_stage_b16_s2", "mesh_mxfp8_reduce_out_b16_s2"]),
        ("skl2/stdlib/allreduce.skl2", ["allreduce_wqe_stg128"]),
        ("skl2/kernels/head.skl2", ["head_certified_rescore_f32_bf16"]),
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_small_16x32_f32", "d41_mx_gemm_small_16x32_bf16"]),
    ])

    M, N, K = 4, 4, 64
    a_b, a_p = make_bf16_buf([1.0] * (M * K))
    w_nan = [0] * (N * K)
    w_nan[0] = 0x7F
    w_nan[K] = 0xFF
    w_nan[2 * K] = 0x38
    w_b, w_p = make_u8_buf(w_nan)
    sc_b, sc_p = make_f32_buf([1.0] * N)
    gsc_b, gsc_p = make_f32_buf([1.0])
    ob_b, ob_p = make_bf16_buf([0.0] * (M * N))
    of1_b, of1_p = make_f32_buf([0.0] * (M * N))
    w2fns["std_gemm_fp8_128x128"](1, 1, 1, 73728, w_p, a_p, ob_p, of1_p, 0, sc_p, gsc_p, 0, 1, 1, M, K, N, N, 0)
    assert math.isnan(of1_b[0]) and math.isnan(of1_b[1]) and abs(of1_b[2] - 1.0) < 1e-5 and of1_b[3] == 0.0

    of_stride = 5
    of2_raw = (ctypes.c_float * (M * of_stride + 2))(*([-777.0] * (M * of_stride + 2)))
    of2_misaligned_p = ctypes.addressof(of2_raw) + 4
    gro_b, gro_p = make_u32_buf([1, 3])
    w2fns["std_gemm_mma_fp8_128"](1, 1, 1, 0, w_p, a_p, ob_p, of2_misaligned_p, 0, sc_p, gsc_p, gro_p, 0, 0, (N * K) >> 4, N, 1, 1, 0, M, 0, K, N, of_stride, 1)
    assert of2_raw[1] == -777.0 and of2_raw[1 + of_stride] == -777.0 and of2_raw[1 + 3 * of_stride + 1] == -777.0
    for r in (1, 2):
        base = 1 + r * of_stride + 1
        assert math.isnan(of2_raw[base + 0]) and math.isnan(of2_raw[base + 1]) and abs(of2_raw[base + 2] - 1.0) < 1e-5 and of2_raw[base + 3] == 0.0

    of3_b, of3_p = make_f32_buf([-555.0] * (M * N))
    w2fns["std_gemm_fp8_128x128"](1, 1, 1, 73728, w_p, a_p, ob_p, of3_p, 0, sc_p, gsc_p, gro_p, 1, 1, M, K, N, N, 0)
    assert of3_b[0] == -555.0 and of3_b[3 * N] == -555.0 and math.isnan(of3_b[1 * N]) and abs(of3_b[2 * N + 2] - 1.0) < 1e-5

    wb16_b, wb16_p = make_bf16_buf([0.5] * (N * K))
    ob32_b, ob32_p = make_bf16_buf([-11.0] * (M * N))
    w2fns["std_gemm_b32_bf16_128"](1, 1, 1, 0, wb16_p, a_p, ob32_p, 0, 0, 0, 0, gro_p, 0, 1, M, K, N, N, 0)
    ob32_f = read_bf16_buf(ob32_b)
    assert ob32_f[0] == -11.0 and ob32_f[3 * N] == -11.0 and all(abs(ob32_f[r * N + c] - 32.0) < 1e-3 for r in (1, 2) for c in range(N))

    sl = 48
    slot_b = 512
    band = (ctypes.c_uint8 * (2 * slot_b))()
    entry = (ctypes.c_uint64 * 16)()
    ctrl = (ctypes.c_uint64 * 64)()
    staging = (ctypes.c_uint8 * 512)()
    loc_b, loc_p = make_bf16_buf([16.0] * sl)
    w2fns["mesh_mxfp8_stage_b16_s2"](1, 1, 1, 0, ctypes.addressof(band), slot_b, 1, ctypes.addressof(entry), ctypes.addressof(ctrl), ctypes.addressof(staging), 256, loc_p, 0, sl, sl, sl, sl, 64, 0, 2, 0)
    s_scales = [struct.unpack_from("<H", band, sl + i * 2)[0] for i in range(3)]
    assert s_scales[0] != 0 and s_scales[0] == s_scales[1] == s_scales[2], f"odd-octet scale tail dropped: {[hex(x) for x in s_scales]}"
    ctypes.memmove(ctypes.addressof(band) + slot_b, ctypes.addressof(band), slot_b)
    comb_out, comb_p = make_bf16_buf([0.0] * sl)
    ctrl[3] = 1
    w2fns["mesh_mxfp8_reduce_out_b16_s2"](1, 1, 1, 0, ctypes.addressof(band), slot_b, 1, ctypes.addressof(ctrl), 2, comb_p, sl, 0, sl, 0, 0, 0)
    assert_close("mesh_mxfp8_reduce_out_b16_s2_odd_oct", read_bf16_buf(comb_out), [32.0] * sl, atol=0.5, rtol=2e-2)

    wqe_words4 = 512
    src_wqe = [(i * 17 + 3) & 0xFFFFFFFF for i in range(wqe_words4 * 4)]
    wqe_src_b, wqe_src_p = make_u32_buf(src_wqe)
    wqe_dst_b, wqe_dst_p = make_u32_buf([0] * (wqe_words4 * 4))
    db_b, db_p = make_u32_buf([0])
    w2fns["allreduce_wqe_stg128"](2, 1, 1, 0, wqe_dst_p, db_p, wqe_src_p, wqe_words4, 0xCAFEBABE)
    assert list(wqe_dst_b) == src_wqe and db_b[0] == 0xCAFEBABE

    hd = 65
    h_vals = [0.0] * 64 + [100.0]
    w_vals = [0.0] * 64 + [1.5] + [0.0] * 64 + [3.0]
    hb_raw = (ctypes.c_uint16 * (hd + 2))(*([0] + [f32_to_bf16_u16(v) for v in h_vals] + [0]))
    wb_raw = (ctypes.c_uint16 * (2 * hd + 2))(*([0] + [f32_to_bf16_u16(v) for v in w_vals] + [0]))
    cids_b, cids_p = make_u32_buf([0, 1])
    ccnt_b, ccnt_p = make_u32_buf([2])
    ps_b, ps_p = make_f32_buf([0.0])
    pc_b, pc_p = make_u32_buf([99])
    w2fns["head_certified_rescore_f32_bf16"](1, 1, 1, hd * 4, ctypes.addressof(hb_raw) + 2, ctypes.addressof(wb_raw) + 2, cids_p, ccnt_p, ps_p, pc_p, hd)
    assert abs(ps_b[0] - 300.0) < 1e-3 and pc_b[0] == 1, f"odd/unaligned rescore failed: score={ps_b[0]} cand={pc_b[0]}"

    sm_m, sm_n, sm_k = 2, 3, 128
    mx_a, mx_ap = make_u8_buf([0x38] * (sm_m * sm_k))
    mx_as, mx_asp = make_u8_buf([127] * (sm_m * (sm_k // 32)))
    mx_w, mx_wp = make_u8_buf([0x38] * (sm_n * sm_k))
    mx_ws, mx_wsp = make_u8_buf([127] * (sm_n * (sm_k // 32)))
    mx_of, mx_ofp = make_f32_buf([-999.0] * 8)
    w2fns["d41_mx_gemm_small_16x32_f32"](1, 1, 1, 0, mx_ap, mx_asp, mx_wp, mx_wsp, mx_ofp, sm_n, 0, 0, 0, 0, sm_m, sm_k, sm_n, 0, 0, 0, 0, 0)
    assert list(mx_of[:6]) == [128.0] * 6 and list(mx_of[6:]) == [-999.0, -999.0], f"odd-out_dim f32 OOB/clobber: {list(mx_of)}"
    mx_ob, mx_obp = make_bf16_buf([-999.0] * 8)
    w2fns["d41_mx_gemm_small_16x32_bf16"](1, 1, 1, 0, mx_ap, mx_asp, mx_wp, mx_wsp, mx_obp, sm_n, 0, 0, 0, 0, sm_m, sm_k, sm_n, 0, 0, 0, 0, 0)
    mx_obf = read_bf16_buf(mx_ob)
    assert mx_obf[:6] == [128.0] * 6 and mx_obf[6:] == [-1000.0, -1000.0], f"odd-out_dim bf16 OOB/clobber: {mx_obf}"

    with __import__("tempfile").TemporaryDirectory() as td:
        kp = pathlib.Path(td) / "wave2_unit.skl2"
        kp.write_text(
            'import "stdlib/math.skl2";\n'
            "kernel[32, 32] k_sort_and_ptr(global u32* keys, global f32* vals, u32 n, u64 base_addr, u32 idx, u64 big_stride, global u64* out_addr) {\n"
            "    reg u32 t = tid_x();\n"
            "    if (t < n) { reg u32 k = 0; route_f32_sort_key(u32_as_f32(ldg32_persist(ptr_add(vals, t, 4))), k); stg32(ptr_add(keys, t, 4), k); }\n"
            "    if (t == 0) { stg64(out_addr, ptr_add(base_addr, idx, big_stride)); }\n"
            "}\n",
            encoding="utf-8",
        )
        rel = __import__("os").path.relpath(str(kp), str(ROOT))
        _, ufns, _ = skl2_ast_c99.compile_and_load([(rel, ["k_sort_and_ptr"])])
        sv = [float("inf"), 3.4e38, 0.0, -3.4e38, float("-inf"), float("nan")]
        sv_b, sv_p = make_f32_buf(sv)
        sk_b, sk_p = make_u32_buf([0] * len(sv))
        oa_b = (ctypes.c_uint64 * 1)(0)
        ufns["k_sort_and_ptr"](1, 1, 1, 0, sk_p, sv_p, len(sv), 0x2000000000, 3, 0x100000008, ctypes.addressof(oa_b))
        ks = list(sk_b)
        assert ks[0] == 0xFF800000 and ks[0] > ks[1] > ks[2] > ks[3] > ks[4] > ks[5] == 0, f"bad sort keys: {[hex(x) for x in ks]}"
        assert oa_b[0] == 0x2000000000 + 3 * 0x100000008, f"u64 stride truncated in ptr_add: {oa_b[0]:#x}"

    print("  PASS wave2 FP8->BF16 NaN, group_row_offset, odd-octet/odd-hidden/odd-N tails, WQE barrier, +Inf sort key & u64 strides")
    return 10


def _test_wave5p_kernels():
    rng = random.Random(5071)
    _, fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/linear.skl2", ["glm52_kv_b_value_b1_gate_32", "glm52_kv_b_value_chain_r4"]),
        ("skl2/kernels/moe_mma.skl2", ["glm52_moe_b1_w1_act_bf16", "glm52_moe_exact_w1_act_bf16", "glm52_moe_b1_w2_finalize_bf16", "glm52_moe_small_w2_finalize_bf16", "g5n_moe_b1_w2_finalize_fp8"]),
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_cell_mx_w13_c1s3", "d41_cell_mx_w13_c2s2", "d41_cell_mx_w2act_c1s3"]),
    ])

    H, D_IN, D_OUT = 2, 128, 32
    lat_b, lat_p = make_bf16_buf([rng.gauss(0.0, 0.3) for _ in range(4 * H * D_IN)])
    kv_b, kv_p = make_bf16_buf([rng.gauss(0.0, 0.2) for _ in range(H * D_OUT * D_IN)])
    q_b, q_p = make_bf16_buf([0.0] * (4 * H * D_OUT))
    ob1_b, ob1_p = make_bf16_buf([0.0] * (H * D_OUT))
    ob4_b, ob4_p = make_bf16_buf([0.0] * (4 * H * D_OUT))
    fns["glm52_kv_b_value_b1_gate_32"](D_OUT // 16, H, 1, 0, lat_p, kv_p, q_p, ob1_p, D_IN, D_OUT, D_OUT, 0, 0)
    fns["glm52_kv_b_value_chain_r4"](D_OUT // 16, H, 1, 0, lat_p, kv_p, q_p, ob4_p, H, 4, D_IN, D_OUT, D_OUT, 0, 0)
    assert list(ob1_b) == list(ob4_b[:H * D_OUT]), "glm52_kv_b_value B1 vs R4 bit-invariance mismatch"
    lat_f, kv_f = read_bf16_buf(lat_b), read_bf16_buf(kv_b)
    ref_v = [sum(lat_f[h * D_IN + k] * kv_f[(h * D_OUT + o) * D_IN + k] for k in range(D_IN)) for h in range(H) for o in range(D_OUT)]
    assert_close("glm52_kv_b_value_b1_gate_32(has_gate=0)", read_bf16_buf(ob1_b), ref_v, atol=2e-2, rtol=2e-2)

    HID, INTER, EXPS = 512, 128, 12
    act_b, act_p = make_bf16_buf([rng.gauss(0.0, 0.25) for _ in range(4 * HID)])
    ew1_b, ew1_p = make_bf16_buf([rng.gauss(0.0, 0.15) for _ in range(EXPS * 2 * INTER * HID)])
    sw1_b, sw1_p = make_bf16_buf([rng.gauss(0.0, 0.15) for _ in range(2 * INTER * HID)])
    rex_vals = [0, 2, 3, 5, 7, 8, 9, 11]
    rex_b, rex_p = make_u32_buf(rex_vals)
    i1_b, i1_p = make_bf16_buf([0.0] * (8 * INTER))
    si1_b, si1_p = make_bf16_buf([0.0] * INTER)
    fns["glm52_moe_b1_w1_act_bf16"](8 * (INTER // 8) + INTER // 2, 1, 1, 0, ew1_p, 0, sw1_p, act_p, rex_p, i1_p, si1_p, INTER, HID)
    gro_vals = [0]
    rsrc_vals = []
    for e in range(EXPS):
        if e in rex_vals:
            rsrc_vals.extend([0, 1, 2, 3])
        gro_vals.append(len(rsrc_vals))
    gro_b, gro_p = make_u32_buf(gro_vals)
    rsrc_b, rsrc_p = make_u32_buf(rsrc_vals)
    i4_b, i4_p = make_bf16_buf([0.0] * (len(rsrc_vals) * INTER))
    fns["glm52_moe_exact_w1_act_bf16"](INTER // 4, EXPS, 1, 0, ew1_p, 0, act_p, gro_p, rsrc_p, i4_p, HID)
    for sl, e in enumerate(rex_vals):
        p0 = gro_vals[e]
        assert list(i1_b[sl * INTER:(sl + 1) * INTER]) == list(i4_b[p0 * INTER:(p0 + 1) * INTER]), f"moe_w1 B1 vs B4 bit-invariance mismatch at slot {sl}"

    ew2_b, ew2_p = make_bf16_buf([rng.gauss(0.0, 0.15) for _ in range(EXPS * HID * INTER)])
    sw2_b, sw2_p = make_bf16_buf([rng.gauss(0.0, 0.15) for _ in range(HID * INTER)])
    rwt_vals = [rng.uniform(0.05, 0.25) for _ in range(8)]
    rwt_b, rwt_p = make_f32_buf(rwt_vals)
    mo_b, mo_p = make_bf16_buf([0.0] * HID)
    fns["glm52_moe_b1_w2_finalize_bf16"](HID // 16, 1, 1, 0, ew2_p, 0, sw2_p, i1_p, si1_p, rex_p, rwt_p, mo_p, HID)
    i1_f, si1_f, ew2_f, sw2_f = read_bf16_buf(i1_b), read_bf16_buf(si1_b), read_bf16_buf(ew2_b), read_bf16_buf(sw2_b)
    ref_mo = []
    for o in range(HID):
        acc = 0.0
        for sl, e in enumerate(rex_vals):
            d = sum(i1_f[sl * INTER + k] * ew2_f[(e * HID + o) * INTER + k] for k in range(INTER))
            acc += bf16_u16_to_f32(f32_to_bf16_u16(d)) * rwt_vals[sl]
        sd = sum(si1_f[k] * sw2_f[o * INTER + k] for k in range(INTER))
        ref_mo.append(bf16_u16_to_f32(f32_to_bf16_u16(acc)) + bf16_u16_to_f32(f32_to_bf16_u16(sd)))
    assert_close("glm52_moe_b1_w2_finalize_bf16", read_bf16_buf(mo_b), ref_mo, atol=2e-2, rtol=2e-2)
    rpr_vals = [gro_vals[e] + r for r in range(4) for e in rex_vals]
    rex4_b, rex4_p = make_u32_buf(rex_vals * 4)
    rpr4_b, rpr4_p = make_u32_buf(rpr_vals)
    rwt4_b, rwt4_p = make_f32_buf(rwt_vals * 4)
    si4_b, si4_p = make_bf16_buf(read_bf16_buf(si1_b) * 4)
    mo4_b, mo4_p = make_bf16_buf([0.0] * (4 * HID))
    fns["glm52_moe_small_w2_finalize_bf16"](HID // 16, 4, 1, 0, ew2_p, 0, sw2_p, i4_p, si4_p, rex4_p, rpr4_p, rwt4_p, mo4_p, HID)
    assert list(mo_b) == list(mo4_b[:HID]), "glm52_moe_small_w2_finalize_bf16 row 0 vs b1 bit-invariance mismatch"

    N_OUT, K_IN, NR = 128, 256, 3
    ncells = N_OUT // 16
    ktiles = K_IN // 32
    wc_bytes = bytearray(2 * ktiles * ncells * 272)
    for g in range(2):
        for kt in range(ktiles):
            for c in range(ncells):
                b0 = ((g * ktiles + kt) * ncells + c) * 272
                for i in range(256):
                    wc_bytes[b0 + i] = rng.randint(0, 255)
                for i in range(16):
                    wc_bytes[b0 + 256 + i] = rng.randint(124, 128)
    wc_b, wc_p = make_u8_buf(list(wc_bytes[:ktiles * ncells * 272]))
    wb_b, wb_p = make_u8_buf(list(wc_bytes[ktiles * ncells * 272:]))
    valid_e4 = [b for b in range(256) if (b & 0x7F) != 0x7F]
    ac_b, ac_p = make_u8_buf([rng.choice(valid_e4) for _ in range(NR * K_IN)])
    as_b, as_p = make_u8_buf([rng.randint(124, 128) for _ in range(NR * ktiles)])
    gro2_b, gro2_p = make_u32_buf([0, 2, NR])
    rst2_b, rst2_p = make_u32_buf([0, 2, 1])
    ae2_b, ae2_p = make_u32_buf([2, 0, 1])
    o_c1_b, o_c1_p = make_bf16_buf([0.0] * (NR * N_OUT))
    o_c2_b, o_c2_p = make_bf16_buf([0.0] * (NR * N_OUT))
    fns["d41_cell_mx_w13_c1s3"](2 * (N_OUT // 64), 1, 1, 0, wc_p, ac_p, as_p, 0, o_c1_p, gro2_p, rst2_p, ae2_p, NR, 0, wb_p, 1, 2, 128, K_IN, N_OUT)
    fns["d41_cell_mx_w13_c2s2"](2 * (N_OUT // 128), 1, 1, 0, wc_p, ac_p, as_p, 0, o_c2_p, gro2_p, rst2_p, ae2_p, NR, 0, wb_p, 1, 2, 128, K_IN, N_OUT)
    assert list(o_c1_b) == list(o_c2_b), "d41_cell_mx_w13_c1s3 (N=64) vs c2s2 (N=128) mismatch!"
    ow2_b, ow2_p = make_bf16_buf([0.0] * (NR * N_OUT))
    fns["d41_cell_mx_w2act_c1s3"](2 * (N_OUT // 64), 1, 1, 0, wc_p, ac_p, as_p, 0, ow2_p, gro2_p, 0, ae2_p, NR, 0, wb_p, 1, 2, 128, K_IN, N_OUT)
    o_id_b, o_id_p = make_bf16_buf([0.0] * (NR * N_OUT))
    rst_id_b, rst_id_p = make_u32_buf([0, 1, 2])
    fns["d41_cell_mx_w13_c2s2"](2 * (N_OUT // 128), 1, 1, 0, wc_p, ac_p, as_p, 0, o_id_p, gro2_p, rst_id_p, ae2_p, NR, 0, wb_p, 1, 2, 128, K_IN, N_OUT)
    assert list(ow2_b) == list(o_id_b), "d41_cell_mx_w2act_c1s3 (N=64) vs reference mismatch!"
    print("  PASS wave5p GLM5.3/5.3-Flash (kvb, w1 ldg256, w2 prefetch) + DSV4.1 (N=64 cell_mx) CPU-exec")
    return 7


def _test_wave3_moe_odd_dim_ink2_and_sync():
    _, w3fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_fp8_128"]),
        ("skl2/kernels/inkling2.skl2", ["ink2_moe_mxfp8_mma_w2_m16", "ink2_attn_res_f32", "ink2_kv1_gqa_rel_sink", "ink2_kv1_fa_prefill_tc"]),
        ("skl2/kernels/minimax_m3.skl2", ["mm3_moe_nvfp4_mma_w2_m16"]),
        ("skl2/kernels/moe_mma.skl2", ["g4_moe_mma_w2_16x64"]),
        ("skl2/kernels/raon1.skl2", ["raon1_moe_mxfp8_mma_w2_m16", "raon1_ple_combine_256"]),
        ("skl2/kernels/attention.skl2", ["qwen_gqa_direct_decode_gate_gen_512"]),
    ])

    a1_b, a1_p = make_bf16_buf([1.0] * 64)
    w1_b, w1_p = make_u8_buf([0x38] * (3 * 64))
    s1_b, s1_p = make_f32_buf([1.0] * 3)
    gs_b, gs_p = make_f32_buf([1.0])
    of_b, of_p = make_f32_buf([0.0] * 3)
    ac_b, ac_p = make_bf16_buf([10.0, 10.0, 10.0])
    w3fns["std_gemm_mma_fp8_128"](1, 1, 1, 0, w1_p, a1_p, 0, of_p, ac_p, s1_p, gs_p, 0, 0, 0, (3 * 64) >> 4, 3, 1, 1, 0, 1, 0, 64, 3, 3, 0)
    assert list(of_b) == [64.0, 64.0, 64.0] and read_bf16_buf(ac_b) == [74.0, 74.0, 74.0]

    m_odd, n_odd, k_odd = 2, 3, 128
    act_b, act_p = make_bf16_buf([1.0] * (m_odd * k_odd))
    gro_b, gro_p = make_u32_buf([0, m_odd])
    rsrc_b, rsrc_p = make_u32_buf([0, 1])
    w_mx8, w_mx8_p = make_u8_buf([0x38] * (n_odd * k_odd))
    s_mx8, s_mx8_p = make_u8_buf([127] * (n_odd * (k_odd // 32)))
    out_ink, out_ink_p = make_bf16_buf([-1000.0] * 8)
    w3fns["ink2_moe_mxfp8_mma_w2_m16"](1, 1, 1, 0, w_mx8_p, s_mx8_p, w_mx8_p, s_mx8_p, act_p, out_ink_p, gro_p, rsrc_p, 1, k_odd, n_odd, 4.0, 25.0)
    assert read_bf16_buf(out_ink) == [128.0] * 6 + [-1000.0, -1000.0]

    out_r1, out_r1_p = make_bf16_buf([-1000.0] * 8)
    w3fns["raon1_moe_mxfp8_mma_w2_m16"](1, 1, 1, 0, w_mx8_p, s_mx8_p, w_mx8_p, s_mx8_p, act_p, out_r1_p, gro_p, rsrc_p, 1, k_odd, n_odd, 1.0, 1.0)
    assert read_bf16_buf(out_r1) == [128.0] * 6 + [-1000.0, -1000.0]

    w_nv4, w_nv4_p = make_u8_buf([0x22] * (n_odd * (k_odd // 2)))
    s_nv4 = [0, 0, 0x80, 0x3F] + [0x38] * (n_odd * (k_odd // 16))
    s_nv4_b, s_nv4_p = make_u8_buf(s_nv4)
    out_mm3, out_mm3_p = make_bf16_buf([-1000.0] * 8)
    w3fns["mm3_moe_nvfp4_mma_w2_m16"](1, 1, 1, 0, w_nv4_p, s_nv4_p, w_nv4_p, s_nv4_p, act_p, out_mm3_p, gro_p, rsrc_p, 1, k_odd, n_odd, 1.0, 10.0)
    assert read_bf16_buf(out_mm3) == [128.0] * 6 + [-1000.0, -1000.0]

    k_g4 = 64
    act_g4, act_g4_p = make_bf16_buf([1.0] * (m_odd * k_g4))
    w_g4, w_g4_p = make_bf16_buf([1.0] * (n_odd * k_g4))
    pfx_b, pfx_p = make_u32_buf([0, 1])
    out_g4, out_g4_p = make_bf16_buf([-1000.0] * 8)
    w3fns["g4_moe_mma_w2_16x64"](1, 1, 1, 3 * (16 + 64) * 128, w_g4_p, act_g4_p, gro_p, pfx_p, out_g4_p, 1, k_g4, n_odd, 0)
    assert read_bf16_buf(out_g4) == [64.0] * 6 + [-1000.0, -1000.0]

    nb, nq, h_ink = 20, 5, 64
    bs_b, bs_p = make_f32_buf([1.0] * (nb * h_ink))
    pt_b, pt_p = make_f32_buf([1.0] * h_ink)
    qr_b, qr_p = make_f32_buf([0.25] * (nq * h_ink))
    os_b, os_p = make_f32_buf([0.0] * (nq * h_ink))
    w3fns["ink2_attn_res_f32"](1, 1, 1, 0, bs_p, pt_p, qr_p, os_p, 1, 1, h_ink, nb, nq, 1e-6, 1.0 / math.sqrt(h_ink))
    assert max(abs(v - 1.0) for v in os_b) < 1e-3, f"ink2_attn_res_f32 overflow/non-convex: {list(os_b[:8])}"

    kv_slots = 4
    kv_buf = (ctypes.c_uint16 * (kv_slots * 256))(*([f32_to_bf16_u16(((s + 1) * 0.25) if (i % 7 == 0) else 0.1) for s in range(kv_slots) for i in range(256)]))
    ptbl_b, ptbl_p = make_u32_buf([0])
    kv_view = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", kv_view, 0, ctypes.addressof(kv_buf), ptbl_p, 1, 1, 1, 64, kv_slots * 512, 0, 0)
    q_ink, q_ink_p = make_bf16_buf([0.5] * (3 * 128))
    rel_ink, rel_ink_p = make_bf16_buf([0.5] * (3 * 16))
    rproj_ink, rproj_ink_p = make_f32_buf([float(d + 1) * 0.05 for d in range(16 * 16)])
    sk_ink, sk_ink_p = make_bf16_buf([-2.0] * 3)
    gt_ink, gt_ink_p = make_bf16_buf([0.5] * (3 * 128))
    seq_b, seq_p = make_u32_buf([0])
    clen_b, clen_p = make_u32_buf([kv_slots])
    rpos_ff, rpos_ff_p = make_u32_buf([0xFFFFFFFF])
    rpos_ex, rpos_ex_p = make_u32_buf([kv_slots - 1])
    o_ff, o_ff_p = make_bf16_buf([0.0] * (3 * 128))
    o_ex, o_ex_p = make_bf16_buf([0.0] * (3 * 128))
    w3fns["ink2_kv1_gqa_rel_sink"](1, 1, 1, 0, ctypes.byref(kv_view), q_ink_p, rel_ink_p, rproj_ink_p, sk_ink_p, gt_ink_p, seq_p, clen_p, rpos_ff_p, o_ff_p, 1, 0, 16, 0.125)
    w3fns["ink2_kv1_gqa_rel_sink"](1, 1, 1, 0, ctypes.byref(kv_view), q_ink_p, rel_ink_p, rproj_ink_p, sk_ink_p, gt_ink_p, seq_p, clen_p, rpos_ex_p, o_ex_p, 1, 0, 16, 0.125)
    assert list(o_ff) == list(o_ex) and any(v != 0 for v in o_ff)

    ofa_ff, ofa_ff_p = make_bf16_buf([0.0] * (3 * 128))
    ofa_ex, ofa_ex_p = make_bf16_buf([0.0] * (3 * 128))
    w3fns["ink2_kv1_fa_prefill_tc"](3, 1, 1, 0, ctypes.byref(kv_view), q_ink_p, rel_ink_p, rproj_ink_p, sk_ink_p, gt_ink_p, seq_p, clen_p, rpos_ff_p, ofa_ff_p, 1, 0, 16, 0.125)
    w3fns["ink2_kv1_fa_prefill_tc"](3, 1, 1, 0, ctypes.byref(kv_view), q_ink_p, rel_ink_p, rproj_ink_p, sk_ink_p, gt_ink_p, seq_p, clen_p, rpos_ex_p, ofa_ex_p, 1, 0, 16, 0.125)
    assert list(ofa_ff) == list(ofa_ex) and any(v != 0 for v in ofa_ff)

    ple_d = 64
    pr_b, pr_p = make_bf16_buf([2.0] * ple_d)
    tb_b, tb_p = make_bf16_buf([1.0] * ple_d)
    nw_b, nw_p = make_bf16_buf([1.0] * ple_d)
    po_b, po_p = make_bf16_buf([-99.0] * (ple_d + 8))
    w3fns["raon1_ple_combine_256"](1, 1, 1, 0, pr_p, tb_p, nw_p, po_p, 1, 1, ple_d, 1e-6, 1.0)
    po_f = read_bf16_buf(po_b)
    assert all(abs(v - 2.0 * 0.70710678) < 2e-2 for v in po_f[:ple_d]) and po_f[ple_d:] == [-99.0] * 8

    q_sl = 8
    q_kv_buf = (ctypes.c_uint16 * (q_sl * 512))(*([f32_to_bf16_u16(1.0 if s >= 6 else 0.0) for s in range(q_sl) for _ in range(512)]))
    q_kv_view = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", q_kv_view, 0, ctypes.addressof(q_kv_buf), ptbl_p, 1, 1, 1, 64, q_sl * 1024, 0, 0)
    qq_b, qq_p = make_bf16_buf([0.5] * (6 * 256))
    qa_b, qa_p = make_bf16_buf([0.0] * (12 * 256))
    qcl_b, qcl_p = make_u32_buf([q_sl])
    qmo_b, qmo_p = make_bf16_buf([-5.0] * (6 * 256))
    w3fns["qwen_gqa_direct_decode_gate_gen_512"](1, 1, 1, 0, ctypes.byref(q_kv_view), qq_p, qa_p, seq_p, qcl_p, 0, 0.125, qmo_p, 1, 6, 1, 384)
    qmo_f = read_bf16_buf(qmo_b)
    assert max(abs(v) for v in qmo_f) > 0.1, f"qwen_gqa_direct_decode_gate_gen_512 dropped staged KV slots 6..7: {qmo_f[:8]}"

    print("  PASS wave3 MoE odd-dim pair guards, accum_bf16+out_f32, Inkling2 SMEM/row_pos, and CTA-uniform barrier fixes")
    return 9


def _test_wave4_gc4_odd_vocab():
    _, w4fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/gigachat4.skl2", ["gc4_mtp_softcap_top2_256"]),
    ])
    for vocab, vals, exp_tok, exp_sc in (
        (1, [-3.5], [0, 0], [-3.5, float("-inf")]),
        (3, [1.0, 2.5, 6.0], [2, 1], [6.0, 2.5]),
        (515, [0.25] * 513 + [3.0, 7.5], [514, 513], [7.5, 3.0]),
        (515, [0.25] * 512 + [9.0, 1.0, 4.5], [512, 514], [9.0, 4.5]),
    ):
        lb, lp = make_bf16_buf(vals)
        tb, tp = make_u32_buf([999, 999])
        sb, sp = make_f32_buf([0.0, 0.0])
        w4fns["gc4_mtp_softcap_top2_256"](1, 1, 1, 0, lp, tp, sp, vocab, 0.0)
        assert list(tb) == exp_tok, f"vocab={vocab}: got {list(tb)}, expected {exp_tok}"
        assert sb[0] == exp_sc[0] and (math.isinf(exp_sc[1]) and sb[1] < 0 or sb[1] == exp_sc[1]), f"vocab={vocab}: scores {list(sb)}"
    lb, lp = make_bf16_buf([1.0, 2.0, 10.0])
    tb, tp = make_u32_buf([0, 0])
    sb, sp = make_f32_buf([0.0, 0.0])
    w4fns["gc4_mtp_softcap_top2_256"](1, 1, 1, 0, lp, tp, sp, 3, 5.0)
    assert list(tb) == [2, 1] and abs(sb[0] - 5.0 * math.tanh(2.0)) < 1e-3 and abs(sb[1] - 5.0 * math.tanh(0.4)) < 1e-3
    print("  PASS wave4 gc4_mtp_softcap_top2_256 odd-vocab tail & softcap CPU-exec")
    return 1


def _test_wave5_tails_and_shared_w1():
    _, w5fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/muse_spark.skl2", ["draft_ms_softcap_bf16_256", "draft_ms_softcap_f32_256"]),
        ("skl2/kernels/ergo.skl2", ["ergo_bf16_to_f32", "ergo_relu2_bf16"]),
        ("skl2/kernels/minimax_m3.skl2", ["mm3_swigluoai_bf16", "mm3_add_bf16"]),
        ("skl2/kernels/moe_mma.skl2", ["glm52_shared_w1_act_tile_bf16_r4"]),
        ("skl2/kernels/norm_rope.skl2", ["fused_residual_rmsnorm_f32_round_pdl_bf16x8"]),
    ])

    raw7 = [-60.0, -3.0, 0.0, 4.5, 12.0, 45.0, 700.0, -999.0]
    cap = 30.0
    bf_b, bf_p = make_bf16_buf(raw7)
    bf_in = read_bf16_buf(bf_b)
    w5fns["draft_ms_softcap_bf16_256"](1, 1, 1, 0, bf_p, 7, 1.0 / cap, cap)
    bf_got = read_bf16_buf(bf_b)
    bf_exp = [cap * math.tanh(v / cap) for v in bf_in[:7]] + [bf_in[7]]
    assert_close("draft_ms_softcap_bf16_256_tail7", bf_got, bf_exp, atol=0.25, rtol=2e-2)

    f_b, f_p = make_f32_buf(raw7)
    w5fns["draft_ms_softcap_f32_256"](1, 1, 1, 0, f_p, 7, 1.0 / cap, cap)
    f_exp = [cap * math.tanh(v / cap) for v in raw7[:7]] + [-999.0]
    assert_close("draft_ms_softcap_f32_256_tail7", list(f_b), f_exp, atol=1e-4, rtol=1e-4)

    eb_b, eb_p = make_bf16_buf([1.5, -2.25, 0.5, 3.0, -4.0, 6.0, 7.5, 99.0])
    eb_in = read_bf16_buf(eb_b)
    ef_b, ef_p = make_f32_buf([-777.0] * 8)
    w5fns["ergo_bf16_to_f32"](1, 1, 1, 0, eb_p, ef_p, 7)
    assert_close("ergo_bf16_to_f32_tail7", list(ef_b), eb_in[:7] + [-777.0], atol=1e-6, rtol=1e-6)

    r2_vals = [-2.0, 1.5, -0.5, 2.0, 0.0, 3.0, -1.0, 2.5, -3.0, 4.0, 0.5, -0.25, 3.5, -88.0]
    r2_b, r2_p = make_bf16_buf(r2_vals)
    r2_in = read_bf16_buf(r2_b)
    r2_o, r2_op = make_bf16_buf([-555.0] * 14)
    r2_sent = read_bf16_buf(r2_o)[13]
    w5fns["ergo_relu2_bf16"](1, 1, 1, 0, r2_p, r2_op, 13)
    r2_exp = [max(v, 0.0) ** 2 for v in r2_in[:13]] + [r2_sent]
    assert_close("ergo_relu2_bf16_tail13", read_bf16_buf(r2_o), r2_exp, atol=0.15, rtol=2e-2)

    g7_b, g7_p = make_bf16_buf([-2.0, -0.5, 0.0, 0.75, 1.5, 3.0, 8.0, 42.0])
    u7_b, u7_p = make_bf16_buf([0.5, 1.0, -1.0, 2.0, -0.5, 1.5, 2.0, 42.0])
    g7_f, u7_f = read_bf16_buf(g7_b), read_bf16_buf(u7_b)
    so7_b, so7_p = make_bf16_buf([-333.0] * 8)
    so7_sent = read_bf16_buf(so7_b)[7]
    w5fns["mm3_swigluoai_bf16"](1, 1, 1, 0, g7_p, u7_p, so7_p, 7, 1.702, 7.0)
    sw_exp = []
    for gv, uv in zip(g7_f[:7], u7_f[:7]):
        gc = min(gv, 7.0)
        uc = min(max(uv, -7.0), 7.0)
        sw_exp.append((gc / (1.0 + math.exp(-1.702 * gc))) * (uc + 1.0))
    sw_exp.append(so7_sent)
    assert_close("mm3_swigluoai_bf16_tail7", read_bf16_buf(so7_b), sw_exp, atol=0.1, rtol=2e-2)

    ad7_b, ad7_p = make_bf16_buf(g7_f[:7] + [-111.0])
    ad7_sent = read_bf16_buf(ad7_b)[7]
    w5fns["mm3_add_bf16"](1, 1, 1, 0, ad7_p, u7_p, 7)
    assert_close("mm3_add_bf16_tail7", read_bf16_buf(ad7_b), [a + b for a, b in zip(g7_f[:7], u7_f[:7])] + [ad7_sent], atol=0.1, rtol=2e-2)

    for hid in (64, 192):
        inter = 128
        rows = 2
        w1_vals = [0.25 if r < inter else 0.5 for r in range(2 * inter) for _ in range(hid)]
        act_vals = [1.0] * (rows * hid)
        w1_b, w1_p = make_bf16_buf(w1_vals)
        ac_b, ac_p = make_bf16_buf(act_vals)
        out_b, out_p = make_bf16_buf([0.0] * (rows * inter))
        w5fns["glm52_shared_w1_act_tile_bf16_r4"](inter // 2, 1, 1, 0, w1_p, ac_p, out_p, rows, hid)
        su = 0.25 * hid
        sg = 0.5 * hid
        ev = (sg / (1.0 + math.exp(-sg))) * su
        assert_close(f"glm52_shared_w1_act_tile_bf16_r4_h{hid}", read_bf16_buf(out_b), [ev] * (rows * inter), atol=1.0, rtol=2e-2)

    nd = 32
    raw_w = (ctypes.c_ubyte * (nd * 4 + 64))()
    base_a = ctypes.addressof(raw_w)
    mis16_a = ((base_a + 31) & ~31) + 16
    assert (mis16_a & 15) == 0 and (mis16_a & 31) == 16
    for i in range(nd):
        struct.pack_into("<f", raw_w, (mis16_a - base_a) + i * 4, 2.0)
    rin_b, rin_p = make_bf16_buf([1.0] * nd)
    rout_b, rout_p = make_bf16_buf([0.0] * nd)
    w5fns["fused_residual_rmsnorm_f32_round_pdl_bf16x8"](1, 1, 1, 0, rin_p, 0, mis16_a, 0, rout_p, nd, nd, 1e-6)
    assert_close("rmsnorm_f32_16b_misaligned32_weight", read_bf16_buf(rout_b), [2.0] * nd, atol=2e-2, rtol=2e-2)
    print("  PASS wave5 1D remainder tails, shared_w1 (hidden & 127) tail, and 16B-vs-32B f32 weight guard CPU-exec")
    return 8


def _test_wave7_long_context_u64_strides():
    import mmap
    _, w7fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/stage_mem.skl2", ["hy4_flash_engram_unpack_256"]),
        ("skl2/kernels/step5.skl2", ["step5_indexer_topk_regions"]),
    ])
    stride_bf16 = (1 << 32) + 8
    span_bytes = (stride_bf16 + 16) * 2
    mm = mmap.mmap(-1, span_bytes)
    try:
        base_p = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        r0 = [f32_to_bf16_u16(1.5 + i) for i in range(4)]
        r1 = [f32_to_bf16_u16(10.5 + i) for i in range(4)]
        mm[0:8] = struct.pack("<4H", *r0)
        mm[16:24] = struct.pack("<4H", *([f32_to_bf16_u16(-99.0)] * 4))
        off1 = stride_bf16 * 2
        mm[off1:off1 + 8] = struct.pack("<4H", *r1)
        out_b = (ctypes.c_uint16 * 8)()
        w7fns["hy4_flash_engram_unpack_256"](1, 2, 1, 0, base_p, ctypes.addressof(out_b), 1, 2, 4, stride_bf16)
        assert list(out_b) == r0 + r1, f"hy4_flash_engram_unpack_256 >4GiB u64 stride mismatch: {list(out_b)} vs {r0 + r1}"
    finally:
        mm.close()

    sc_vals = [0.1 * i for i in range(16)] + [5.0, 9.0, 2.0, 7.0] + [-1.0] * 12
    sc_b = (ctypes.c_float * len(sc_vals))(*sc_vals)
    rpos_b, rpos_p = make_u32_buf([20 * 8])
    oreg_b, oreg_p = make_u32_buf([999] * 8)
    ocnt_b, ocnt_p = make_u32_buf([0])
    w7fns["step5_indexer_topk_regions"](1, 1, 1, 0, ctypes.addressof(sc_b), rpos_p, oreg_p, ocnt_p, 1, 1, len(sc_vals), 3)
    assert ocnt_b[0] == 4 and set(list(oreg_b)[:3]) == {17, 19, 16} and oreg_b[3] == 20
    print("  PASS wave7 >4GiB u64 rank_stride_bf16 (hy4_flash_engram_unpack_256) + step5_indexer_topk_regions CPU-exec")
    return 2


def _test_wave8_tp_sum_ranks_and_1m_prefill_strides():
    import mmap
    _, w8fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/collective.skl2", ["tp_sum_ranks_f32", "runner_combine_tp4_tree_bf16", "runner_gather_stripes_bf16"]),
        ("skl2/kernels/mma_gemm.skl2", ["ling_gqa_local_prefill_merge_gate_128"]),
        ("skl2/kernels/moe_route.skl2", ["d41_slice_gather_256"]),
    ])
    for elem_cnt in (1, 3):
        s0 = [1.25 + i for i in range(elem_cnt)] + [500.0]
        s1 = [2.5 + 0.5 * i for i in range(elem_cnt)] + [600.0]
        b0, p0 = make_bf16_buf(s0)
        b1, p1 = make_bf16_buf(s1)
        f0, f1 = read_bf16_buf(b0), read_bf16_buf(b1)
        db = (ctypes.c_uint16 * (elem_cnt + 2))(*([0xDEAD] * (elem_cnt + 2)))
        srcs = (ctypes.c_uint64 * 16)(p0, p1, *([0] * 14))
        w8fns["tp_sum_ranks_f32"](1, 1, 1, 0, ctypes.addressof(db), ctypes.addressof(srcs), 2, elem_cnt)
        assert db[elem_cnt] == 0xDEAD and db[elem_cnt + 1] == 0xDEAD, f"odd tail OOB clobber for {elem_cnt}: {list(db)}"
        exp = [f32_to_bf16_u16(f0[i] + f1[i]) for i in range(elem_cnt)]
        assert list(db)[:elem_cnt] == exp, (elem_cnt, list(db)[:elem_cnt], exp)

    raw = (ctypes.c_ubyte * 64)()
    base = (ctypes.addressof(raw) + 7) & ~3
    p_s0 = base + 2
    p_s1 = base + 18
    p_dst = base + 34
    assert (p_s0 & 3) == 2 and (p_s1 & 3) == 2 and (p_dst & 3) == 2
    u_v0 = [1.0, -0.5, 2.25, 3.0, 0.75]
    u_v1 = [0.5, 1.5, -0.25, 1.0, 1.25]
    for i in range(5):
        struct.pack_into("<H", raw, (p_s0 - ctypes.addressof(raw)) + i * 2, f32_to_bf16_u16(u_v0[i]))
        struct.pack_into("<H", raw, (p_s1 - ctypes.addressof(raw)) + i * 2, f32_to_bf16_u16(u_v1[i]))
    struct.pack_into("<H", raw, (p_dst - ctypes.addressof(raw)) + 5 * 2, 0xBEEF)
    srcs_u = (ctypes.c_uint64 * 16)(p_s0, p_s1, *([0] * 14))
    w8fns["tp_sum_ranks_f32"](1, 1, 1, 0, p_dst, ctypes.addressof(srcs_u), 2, 5)
    got_u = [struct.unpack_from("<H", raw, (p_dst - ctypes.addressof(raw)) + i * 2)[0] for i in range(6)]
    assert got_u[5] == 0xBEEF and got_u[:5] == [f32_to_bf16_u16(u_v0[i] + u_v1[i]) for i in range(5)]

    n_tree = 300
    r_bufs = [make_bf16_buf([0.25 * (rk + 1) + (i % 7) * 0.125 for i in range(n_tree)]) for rk in range(4)]
    dt_b, dt_p = make_bf16_buf([0.0] * n_tree)
    w8fns["runner_combine_tp4_tree_bf16"](1, 1, 1, 0, r_bufs[0][1], r_bufs[1][1], r_bufs[2][1], r_bufs[3][1], dt_p, n_tree)
    r_f = [read_bf16_buf(b) for b, _ in r_bufs]
    exp_tree = [(r_f[0][i] + r_f[1][i]) + (r_f[2][i] + r_f[3][i]) for i in range(n_tree)]
    assert_close("runner_combine_tp4_tree_bf16_stride", read_bf16_buf(dt_b), exp_tree, atol=2e-2, rtol=2e-2)

    dg_b, dg_p = make_bf16_buf([0.0] * (2 * n_tree))
    g_srcs = (ctypes.c_uint64 * 16)(r_bufs[0][1], r_bufs[1][1], *([0] * 14))
    w8fns["runner_gather_stripes_bf16"](1, 2, 1, 0, ctypes.addressof(g_srcs), dg_p, 2, n_tree)
    assert list(dg_b) == list(r_bufs[0][0]) + list(r_bufs[1][0])

    rows_l, rh_l = 8192, 1024
    cstr_f32 = rows_l * rh_l * 130
    mm_l = mmap.mmap(-1, (cstr_f32 + 256) * 4)
    try:
        lp = ctypes.addressof(ctypes.c_char.from_buffer(mm_l))
        mm_l[0:8] = struct.pack("<2f", 1.0, 2.0)
        for d in range(128):
            struct.pack_into("<f", mm_l, (2 + d) * 4, 4.0)
        off_c1 = cstr_f32 * 4
        assert off_c1 > (1 << 32)
        mm_l[off_c1:off_c1 + 8] = struct.pack("<2f", 1.0, 2.0)
        for d in range(128):
            struct.pack_into("<f", mm_l, off_c1 + (2 + d) * 4, 8.0)
        pos_b, pos_p = make_u32_buf([600])
        gate_b, gate_p = make_bf16_buf([0.0] * 128)
        mout_b, mout_p = make_bf16_buf([0.0] * 128)
        w8fns["ling_gqa_local_prefill_merge_gate_128"](1, 1, 1, 0, lp, pos_p, gate_p, rows_l, rh_l, 2, 1.0, mout_p)
        assert_close("ling_gqa_merge_gate_gt4gib", read_bf16_buf(mout_b), [1.5] * 128, atol=2e-2, rtol=2e-2)
    finally:
        mm_l.close()

    a0_s, a1_s, a2_s = 134217729, 16, 2
    off_rk1 = a0_s * a1_s * 2
    assert off_rk1 > (1 << 32)
    mm_s = mmap.mmap(-1, off_rk1 + 128)
    try:
        sp = ctypes.addressof(ctypes.c_char.from_buffer(mm_s))
        rk0_u = [f32_to_bf16_u16(1.0 + i * 0.25) for i in range(a1_s)]
        rk1_u = [f32_to_bf16_u16(10.0 + i * 0.25) for i in range(a1_s)]
        mm_s[0:a1_s * 2] = struct.pack(f"<{a1_s}H", *rk0_u)
        mm_s[off_rk1:off_rk1 + a1_s * 2] = struct.pack(f"<{a1_s}H", *rk1_u)
        sout_b = (ctypes.c_uint16 * (a1_s * a2_s))()
        w8fns["d41_slice_gather_256"](1, 1, 1, 0, sp, ctypes.addressof(sout_b), a0_s, a1_s, a2_s)
        assert list(sout_b) == rk0_u + rk1_u
    finally:
        mm_s.close()
    print("  PASS wave8 tp_sum_ranks_f32 odd/2B-aligned + >4GiB 1M-prefill strides CPU-exec")
    return 5


def _test_wave9_sentinel_bounds_64bit_strides_ink2_and_muse():
    import mmap
    _, w9fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/stage_mem.skl2", ["k3_fill_dense_selected_256", "g5n_pool_permute_256", "glm52_index_pack_direct_256"]),
        ("skl2/kernels/attention.skl2", ["gqa_split_reduce_sigmoid_gate_pdl_exact_bf16"]),
        ("skl2/kernels/indexer.skl2", ["index_local_topk_pack_256", "idx_shard_pack_256"]),
        ("skl2/kernels/inkling2.skl2", ["ink2_kv1_gqa_rel_sink_prefill"]),
        ("skl2/kernels/muse_spark.skl2", ["ms_post_ffn_gather_res_next_norm_256", "draft_ms_embed_to_f32_256"]),
    ])

    seq_b, seq_p = make_u32_buf([0, 0xFFFFFFFF])
    ctx_b, ctx_p = make_u32_buf([3])
    pos_b, pos_p = make_u32_buf([2, 0xFFFFFFFF])
    sel_b, sel_p = make_u32_buf([777] * 8)
    w9fns["k3_fill_dense_selected_256"](2, 1, 1, 0, seq_p, ctx_p, pos_p, sel_p, 4)
    assert list(sel_b) == [0, 1, 2, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]

    part_b, part_p = make_f32_buf([0.0] * (2 * 12 * 24 * 260))
    aloc_b, aloc_p = make_bf16_buf([0.0] * (2 * 1792 * 8))
    mout_b, mout_p = make_bf16_buf([-9.0] * (2 * 24 * 256))
    mout_sent = read_bf16_buf(mout_b)[24 * 256]
    w9fns["gqa_split_reduce_sigmoid_gate_pdl_exact_bf16"](3, 2, 1, 0, part_p, aloc_p, seq_p, ctx_p, 0, mout_p, 2)
    assert read_bf16_buf(mout_b)[24 * 256] == mout_sent

    emb_in, emb_in_p = make_bf16_buf([1.5, -2.0, 0.25, 3.5, -4.5, 6.0, 7.25, 88.0])
    emb_in_f = read_bf16_buf(emb_in)
    emb_out, emb_out_p = make_f32_buf([-111.0] * 8)
    w9fns["draft_ms_embed_to_f32_256"](1, 1, 1, 0, emb_in_p, emb_out_p, 7)
    assert_close("draft_ms_embed_to_f32_256_tail7", list(emb_out), emb_in_f[:7] + [-111.0], atol=1e-6, rtol=1e-6)

    lstr = (1 << 29) + 4
    off_p = 2 * lstr * 4
    assert off_p > (1 << 32)
    mm_p = mmap.mmap(-1, off_p + 256)
    try:
        pp = ctypes.addressof(ctypes.c_char.from_buffer(mm_p))
        mm_p[16:32] = struct.pack("<4I", 9, 9, 9, 9)
        mm_p[off_p:off_p + 16] = struct.pack("<4I", 101, 202, 303, 404)
        pseq_b, pseq_p = make_u32_buf([0, 0, 0, 0xFFFFFFFF])
        pctx_b, pctx_p = make_u32_buf([64])
        pdst_b, pdst_p = make_u32_buf([999] * 16)
        w9fns["g5n_pool_permute_256"](4, 1, 1, 0, pp, pdst_p, 4, lstr, 0, 1, pseq_p, pctx_p, 0, 8, 1, 0)
        assert list(pdst_b)[8:12] == [101, 202, 303, 404]
        assert list(pdst_b)[12:16] == [999, 999, 999, 999]
    finally:
        mm_p.close()

    psrc_tail_b, psrc_tail_p = make_u32_buf([0x3F800000, 0x40000000, 0x40400000, 0x40800000])
    pseq_tail_b, pseq_tail_p = make_u32_buf([0])
    pctx_tail_b, pctx_tail_p = make_u32_buf([14])
    pdst_tail_b, pdst_tail_p = make_u32_buf([0x4479C000] * 8)
    w9fns["g5n_pool_permute_256"](1, 1, 1, 0, psrc_tail_p, pdst_tail_p, 8, 4, 0, 1, pseq_tail_p, pctx_tail_p, 0, 8, 1, 0)
    assert list(pdst_tail_b)[:4] == [0x3F800000, 0x40000000, 0x40400000, 0xFF800000]

    sstr = (1 << 31) + 4
    off_sc = 2 * sstr * 4
    assert (2 * sstr) > (1 << 32)
    mm_sc = mmap.mmap(-1, off_sc + 64)
    try:
        scp = ctypes.addressof(ctypes.c_char.from_buffer(mm_sc))
        mm_sc[32:40] = struct.pack("<2f", -5.0, -5.0)
        mm_sc[off_sc:off_sc + 8] = struct.pack("<2f", 2.5, float("-inf"))
        lsel_b, lsel_p = make_u32_buf([0, 1, 0, 1, 0, 1])
        cand2_b = (ctypes.c_uint32 * 12)()
        w9fns["idx_shard_pack_256"](3, 1, 1, 0, scp, lsel_p, ctypes.addressof(cand2_b), sstr, 2, 2, 1, 1)
        s_u0, p_u0, s_u1, p_u1 = list(cand2_b)[8:12]
        assert abs(struct.unpack("<f", struct.pack("<I", s_u0))[0] - 2.5) < 1e-6 and p_u0 == 1 and p_u1 == 0xFFFFFFFF
    finally:
        mm_sc.close()

    dsc_b, dsc_p = make_f32_buf([float("-inf"), 3.25, 1.5, float("-inf")])
    dcd_b = (ctypes.c_uint32 * 8)()
    w9fns["glm52_index_pack_direct_256"](1, 2, 1, 0, 2, 1, 1, dsc_p, 2, 2, ctypes.addressof(dcd_b))
    assert list(dcd_b)[1] == 0xFFFFFFFF and list(dcd_b)[3] == 3 and list(dcd_b)[5] == 1 and list(dcd_b)[7] == 0xFFFFFFFF

    tap_str = (1 << 30) + 16
    off_tap = 2 * tap_str * 2
    assert off_tap > (1 << 32)
    mm_tap = mmap.mmap(-1, off_tap + 256)
    try:
        tapp = ctypes.addressof(ctypes.c_char.from_buffer(mm_tap))
        g_b, g_p = make_bf16_buf([1.0] * (3 * 16))
        nw_b, nw_p = make_f32_buf([0.0] * 16)
        rab_b, rab_p = make_f32_buf([1.0] * 16 + [1.0] * 16)
        sf_b, sf_p = make_f32_buf([2.0] * (3 * 16))
        nxw_b, nxw_p = make_f32_buf([1.0] * 16)
        out_ms, out_ms_p = make_bf16_buf([0.0] * (3 * 16))
        w9fns["ms_post_ffn_gather_res_next_norm_256"](3, 1, 1, 0, g_p, nw_p, rab_p, sf_p, nxw_p, out_ms_p, tapp, 3, 1, 16, 1e-6, 1e-6, 0.0, tap_str)
        tap_u16 = struct.unpack_from("<4H", mm_tap, off_tap)
        tap_f = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in tap_u16]
        assert all(abs(v - 3.0) < 0.05 for v in tap_f), f"ms tap >4GiB got {tap_f}"
    finally:
        mm_tap.close()

    ikv_buf = (ctypes.c_uint16 * 512)(*([f32_to_bf16_u16(1.0)] * 512))
    iptbl_b, iptbl_p = make_u32_buf([0, 0xFFFFFFFF])
    ikv_view = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIIII", ikv_view, 0, ctypes.addressof(ikv_buf), iptbl_p, 2, 1, 1, 1, 1024, 0, 1, 0)
    struct.pack_into("<III", ikv_view, 40, 1, 0, 1)
    iq_b, iq_p = make_bf16_buf([0.5] * (2 * 3 * 128))
    ir_b, ir_p = make_bf16_buf([0.0] * (2 * 3 * 16))
    irp_b, irp_p = make_f32_buf([0.0] * (3 * 16 * 32))
    isk_b, isk_p = make_bf16_buf([0.0] * (2 * 3))
    igt_b, igt_p = make_bf16_buf([2.0] * (2 * 3 * 128))
    isq_b, isq_p = make_u32_buf([0, 0xFFFFFFFF])
    icl_b, icl_p = make_u32_buf([2])
    ipos_b, ipos_p = make_u32_buf([1, 0xFFFFFFFF])
    iout_b, iout_p = make_bf16_buf([0.0] * (2 * 3 * 128))
    w9fns["ink2_kv1_gqa_rel_sink_prefill"](1, 1, 1, 0, ctypes.byref(ikv_view), iq_p, ir_p, irp_p, isk_p, igt_p, isq_p, icl_p, ipos_p, iout_p, 2, 0, 16, 0.0883883476)
    iout_f = read_bf16_buf(iout_b)
    assert all(math.isfinite(v) for v in iout_f) and max(abs(v) for v in iout_f[:128]) > 0.1
    print("  PASS wave9 sentinel 0xFFFFFFFF guards, >4GiB 64-bit strides, Inkling2 KV tile zeroing, and MuseSpark tail/tap CPU-exec")
    return 8


def _test_wave10_ernie55_glm52_gc4_hy4_64bit_and_sentinels():
    import mmap
    _, w10fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/ernie55.skl2", ["e55_vha_v_post_256", "e55_hca_woa_gate_256", "e55_hca_q_kv_rope_256", "e55_sub_clamp_u32_256"]),
        ("skl2/kernels/norm_rope.skl2", ["glm52_projection_norm_256", "hy4_flash_extract_rope_32"]),
        ("skl2/kernels/gigachat4.skl2", ["gc4_prefill_extract_rope_32"]),
    ])

    sc_in, sc_in_p = make_u32_buf([10, 600, 0xFFFFFFFF])
    sc_out, sc_out_p = make_u32_buf([777, 777, 777])
    w10fns["e55_sub_clamp_u32_256"](1, 1, 1, 0, sc_in_p, sc_out_p, 3, 512)
    assert list(sc_out) == [0, 88, 0xFFFFFFFF], f"e55_sub_clamp_u32_256 corrupted sentinel: {list(sc_out)}"

    o_b, o_p = make_bf16_buf([1.0] * (2 * 8))
    vl_b, vl_p = make_bf16_buf([0.5, 0.0])
    zf_b, zf_p = make_f32_buf([2.0] * 8 + [0.0] * 8 + [4.0] * 8 + [0.0] * 8)
    gt_b, gt_p = make_bf16_buf([0.0] * (2 * 8))
    if_b, if_p = make_f32_buf([0.5, 0.25])
    w10fns["e55_vha_v_post_256"](1, 2, 1, 0, o_p, vl_p, zf_p, gt_p, if_p, 0, 2, 1, 8, 2, 4, 1, 1)
    assert_close("e55_vha_null_positions", read_bf16_buf(o_b), [2.0] * 8 + [3.0] * 8, atol=2e-2, rtol=2e-2)

    o2_b, o2_p = make_bf16_buf([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0] * 2)
    vp_b, vp_p = make_u32_buf([2, 0xFFFFFFFF])
    w10fns["e55_vha_v_post_256"](1, 2, 1, 0, o2_p, vl_p, zf_p, gt_p, if_p, vp_p, 2, 1, 8, 2, 4, 1, 1)
    o2_f = read_bf16_buf(o2_b)
    assert abs(o2_f[4] - (2.0 * math.cos(-1.0) - 1.0 * math.sin(-1.0))) < 0.05 and abs(o2_f[5] - (1.0 * math.cos(-1.0) + 2.0 * math.sin(-1.0))) < 0.05
    assert_close("e55_vha_sentinel_row1", o2_f[8:], [3.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0], atol=2e-2, rtol=2e-2)

    eq_b, eq_p = make_bf16_buf([1.0, 0.0] * 8)
    ek_b, ek_p = make_bf16_buf([1.0, 0.0] * 8)
    w10fns["e55_hca_q_kv_rope_256"](2, 1, 1, 0, eq_p, ek_p, if_p, vp_p, 2, 1, 8, 4)
    eq_f = read_bf16_buf(eq_b)
    assert abs(eq_f[4] - math.cos(1.0)) < 0.03 and eq_f[12] == 1.0 and eq_f[13] == 0.0

    gq_b, gq_p = make_bf16_buf(([1.0, 0.0] * 32) * 2)
    go_b, go_p = make_bf16_buf([-9.0] * (2 * 64))
    gif_b, gif_p = make_f32_buf([0.25] * 32)
    w10fns["gc4_prefill_extract_rope_32"](2, 1, 1, 0, gq_p, go_p, vp_p, gif_p, 2, 1, 64, 0, 64, 0)
    go_f = read_bf16_buf(go_b)
    assert abs(go_f[0] - math.cos(0.5)) < 0.03 and go_f[64] == 1.0 and go_f[65] == 0.0

    hq_b, hq_p = make_bf16_buf(([1.0, 0.0] * 32) * 2)
    ho_b, ho_p = make_bf16_buf([-9.0] * (2 * 64))
    w10fns["hy4_flash_extract_rope_32"](2, 1, 1, 0, hq_p, ho_p, vp_p, 2, 1, 64, 0, 64, 0, math.log2(10000.0))
    ho_f = read_bf16_buf(ho_b)
    assert abs(ho_f[0] - math.cos(2.0)) < 0.03 and ho_f[64] == 1.0 and ho_f[65] == 0.0

    mflags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)
    olora = 1 << 28
    off_r0 = 16 * olora * 2
    off_r1 = 17 * olora * 2
    assert (16 * olora) == (1 << 32)
    mm_w = mmap.mmap(-1, off_r1 + 256, flags=mflags)
    try:
        wp = ctypes.addressof(ctypes.c_char.from_buffer(mm_w))
        mm_w[0:8] = struct.pack("<4H", *[f32_to_bf16_u16(99.0)] * 4)
        mm_w[off_r0:off_r0 + 8] = struct.pack("<4H", *[f32_to_bf16_u16(1.5)] * 4)
        mm_w[off_r1:off_r1 + 8] = struct.pack("<4H", *[f32_to_bf16_u16(2.5)] * 4)
        wg_b, wg_p = make_bf16_buf([0.0] * 4)
        wo_b, wo_p = make_bf16_buf([0.0] * 4)
        w10fns["e55_hca_woa_gate_256"](1, 1, 1, 0, wp, wg_p, wo_p, 1, 16, 4, olora)
        assert_close("e55_hca_woa_gate_gt4gib_preshift", read_bf16_buf(wo_b), [2.0] * 4, atol=3e-2, rtol=3e-2)
    finally:
        mm_w.close()

    gwidth = 1 << 28
    off_rk8 = (8 * 2) * gwidth * 2
    assert (8 * 2 * gwidth) == (1 << 32)
    mm_g = mmap.mmap(-1, (16 * 2) * gwidth * 2 + 256, flags=mflags)
    try:
        gp = ctypes.addressof(ctypes.c_char.from_buffer(mm_g))
        mm_g[0:16] = struct.pack("<8H", *[f32_to_bf16_u16(50.0)] * 8)
        for rk in range(1, 16):
            off_rk = (rk * 2) * gwidth * 2
            val = 4.0 if rk == 8 else 1.0
            mm_g[off_rk:off_rk + 16] = struct.pack("<8H", *[f32_to_bf16_u16(val)] * 8)
        gn_b, gn_p = make_bf16_buf([1.0] * 128)
        gp_b, gp_p = make_u32_buf([0, 0])
        go2_b, go2_p = make_bf16_buf([0.0] * (2 * 128))
        gs_b, gs_p = make_bf16_buf([0.0] * (2 * 128))
        dummy_sh = (ctypes.c_ubyte * 56)()
        w10fns["glm52_projection_norm_256"](2, 1, 1, 0, gp, gn_p, gn_p, gp_p, go2_p, gs_p, 2, 16, gwidth, 128, 128, 128, 128, 1.0, 1e-6, 0, 0, ctypes.byref(dummy_sh), gp_p, gp_p, 0, 64, 0)
        go2_f = read_bf16_buf(go2_b)
        assert go2_f[64] < 0.5 and abs(go2_f[64] / go2_f[8] - 4.0) < 0.15, f"glm52_projection_norm_256 wrapped rk=8: rk8={go2_f[64]}, rk1={go2_f[8]}"
    finally:
        mm_g.close()

    print("  PASS wave10 ERNIE 5.5 VHA null/sentinel, >4GiB pre-shift rank offsets, and GC4/HY4 RoPE CPU-exec")
    return 7


def _test_wave11_hyperconn_gt4gib_and_mma_store():
    import mmap
    _, w11fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/hyperconn.skl2", ["d41_hc_post_fused_m2_256", "hc_inject_norm_256_w2048"]),
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_mxfp8_128", "std_gemm_mma_bf16_128"]),
        ("skl2/kernels/recurrent.skl2", ["sh_delta_rule_chunk_16", "sh_delta_rule_column_128"]),
    ])

    mflags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)
    rows_big, width_d41, degree = 210000, 5120, 2
    off_src1 = rows_big * width_d41 * 4
    off_wrap = off_src1 & 0xFFFFFFFF
    assert off_src1 > (1 << 32) and off_wrap == 5832704
    mm_gath = mmap.mmap(-1, off_src1 + 32768, flags=mflags)
    try:
        g_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_gath))
        mm_gath[0:width_d41 * 4] = struct.pack(f"<{width_d41}f", *([1.5] * width_d41))
        mm_gath[off_wrap:off_wrap + width_d41 * 4] = struct.pack(f"<{width_d41}f", *([-999.0] * width_d41))
        mm_gath[off_src1:off_src1 + width_d41 * 4] = struct.pack(f"<{width_d41}f", *([2.5] * width_d41))
        post_b, post_p = make_f32_buf([1.0, 1.0, 1.0, 1.0])
        comb_b, comb_p = make_f32_buf([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        str_b, str_p = make_bf16_buf([0.5] * (4 * width_d41))
        w11fns["d41_hc_post_fused_m2_256"](3, 1, 1, 0, g_p, post_p, comb_p, str_p, rows_big, width_d41, degree, 0)
        assert_close("d41_hc_post_fused_m2_gt4gib", read_bf16_buf(str_b), [4.5] * (4 * width_d41), atol=2e-2, rtol=2e-2)
    finally:
        mm_gath.close()

    groups_big, w_inj = 1 << 20, 2048
    off_r1 = groups_big * w_inj * 2
    assert off_r1 == (1 << 32)
    mm_res = mmap.mmap(-1, off_r1 + 8192, flags=mflags)
    mm_out = mmap.mmap(-1, off_r1 + 8192, flags=mflags)
    mm_inj = mmap.mmap(-1, groups_big * 4 + 4096, flags=mflags)
    try:
        res_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_res))
        out_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_out))
        inj_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_inj))
        mm_res[0:w_inj * 2] = struct.pack(f"<{w_inj}H", *([f32_to_bf16_u16(1.0)] * w_inj))
        mm_res[off_r1:off_r1 + w_inj * 2] = struct.pack(f"<{w_inj}H", *([f32_to_bf16_u16(1.0)] * w_inj))
        mm_inj[0:4] = struct.pack("<f", 0.0)
        mm_inj[groups_big * 4:groups_big * 4 + 4] = struct.pack("<f", 1.5)
        part_b, part_p = make_bf16_buf([0.0] * w_inj + [2.0] * w_inj)
        nw_b, nw_p = make_f32_buf([3.0] * w_inj)
        w11fns["hc_inject_norm_256_w2048"](1, 2, 1, 0, res_p, part_p, inj_p, nw_p, out_p, groups_big, w_inj, 1e-6)
        r0_res = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<8H", mm_res, 0)]
        r1_res = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<8H", mm_res, off_r1)]
        r0_out = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<8H", mm_out, 0)]
        r1_out = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<8H", mm_out, off_r1)]
        assert_close("hc_inject_norm_r0_unclobbered", r0_res, [1.0] * 8, atol=2e-2, rtol=2e-2)
        assert_close("hc_inject_norm_r1_injected_gt4gib", r1_res, [4.0] * 8, atol=2e-2, rtol=2e-2)
        assert_close("hc_inject_norm_r0_out", r0_out, [3.0] * 8, atol=3e-2, rtol=3e-2)
        assert_close("hc_inject_norm_r1_out_gt4gib", r1_out, [3.0] * 8, atol=3e-2, rtol=3e-2)
    finally:
        mm_res.close()
        mm_out.close()
        mm_inj.close()

    for n_out in (64, 5):
        m_rows, k_dim = 2, 128
        a_b, a_p = make_bf16_buf([1.0] * (m_rows * k_dim))
        w_mx, w_mx_p = make_u8_buf([0x38] * (n_out * k_dim))
        s_mx, s_mx_p = make_u8_buf([127] * (n_out * (k_dim // 32)))
        ob_b, ob_p = make_bf16_buf([-777.0] * (m_rows * n_out + 4))
        of_b, of_p = make_f32_buf([-777.0] * (m_rows * n_out + 4))
        w11fns["std_gemm_mma_mxfp8_128"](1, 1, 1, 0, w_mx_p, a_p, 0, of_p, 0, s_mx_p, 0, 0, 0, 0, (n_out * k_dim) >> 4, n_out * (k_dim // 32), k_dim // 32, 32, 0, m_rows, 0, k_dim, n_out, n_out, 0)
        w11fns["std_gemm_mma_mxfp8_128"](1, 1, 1, 0, w_mx_p, a_p, ob_p, 0, 0, s_mx_p, 0, 0, 0, 0, (n_out * k_dim) >> 4, n_out * (k_dim // 32), k_dim // 32, 32, 0, m_rows, 0, k_dim, n_out, n_out, 0)
        assert list(of_b[:m_rows * n_out]) == [128.0] * (m_rows * n_out) and list(of_b[m_rows * n_out:]) == [-777.0] * 4
        assert read_bf16_buf(ob_b)[:m_rows * n_out] == [128.0] * (m_rows * n_out) and read_bf16_buf(ob_b)[m_rows * n_out:] == read_bf16_buf(make_bf16_buf([-777.0] * 4)[0])

        wb_b, wb_p = make_bf16_buf([0.5] * (n_out * k_dim))
        obb_b, obb_p = make_bf16_buf([-555.0] * (m_rows * n_out + 4))
        w11fns["std_gemm_mma_bf16_128"](1, 1, 1, 0, wb_p, a_p, obb_p, 0, 0, 0, 0, 0, 0, 0, (n_out * k_dim) >> 3, 0, 0, 0, 0, m_rows, 0, k_dim, n_out, n_out, 0)
        assert read_bf16_buf(obb_b)[:m_rows * n_out] == [64.0] * (m_rows * n_out)

    sp_b, sp_p = make_f32_buf([0.05] * (128 * 128))
    sp_ref_b, sp_ref_p = make_f32_buf([0.05] * (128 * 128))
    si_b, si_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0])
    src_b, src_p = make_u32_buf([4])
    qv_b, qv_p = make_bf16_buf([0.25] * (4 * 128))
    kv_b, kv_p = make_bf16_buf([0.25] * (4 * 128))
    vv_b, vv_p = make_bf16_buf([0.5] * (4 * 128))
    fg_b, fg_p = make_f32_buf([0.9] * (4 * 128))
    wg_b, wg_p = make_f32_buf([0.2] * 4)
    dc_out, dc_out_p = make_bf16_buf([0.0] * (4 * 128))
    dc_ref, dc_ref_p = make_bf16_buf([0.0] * (4 * 128))
    w11fns["sh_delta_rule_chunk_16"](1, 1, 8, 65536, sp_p, 65536, si_p, srb_p, src_p, qv_p, kv_p, vv_p, fg_p, wg_p, dc_out_p, 1, 1, 1, 1, 0)
    w11fns["sh_delta_rule_column_128"](1, 1, 4, 0, sp_ref_p, 65536, si_p, srb_p, src_p, qv_p, kv_p, vv_p, fg_p, wg_p, dc_ref_p, 1, 1, 1, 1, 0, 0, 0, 0)
    assert_close("sh_delta_rule_chunk_16_vs_column_128", read_bf16_buf(dc_out), read_bf16_buf(dc_ref), atol=2e-2, rtol=2e-2)
    assert_close("sh_delta_rule_chunk_16_state_vs_column_128", list(sp_b), list(sp_ref_b), atol=2e-3, rtol=2e-2)

    print("  PASS wave11 hyperconn >4GiB 64-bit strides (#2736), std_mma_store_mn fast/slow paths, and sh_delta_rule_chunk_16 dual-HMMA CPU-exec")
    return 5


def _test_wave12_2740_2742_2746_and_cmetric_kernels():
    import mmap
    _, w12fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/recurrent.skl2", [
            "ling_kda_window_commit_256",
            "sh_delta_rule_chunk_128",
            "sh_delta_rule_column_128",
            "qwen_gdn_scalar_chunk_128_128_64_pdl",
            "qwen_gdn_scalar_chunk_128_128_128_pdl",
        ]),
        ("skl2/kernels/linear.skl2", ["d41_cell_fp4_gemv_c4_m1"]),
        ("skl2/kernels/stage_mem.skl2", ["stage_chain_advance_u32"]),
        ("skl2/kernels/attention.skl2", [
            "qwen_gqa_direct_decode_gate_gen_128",
            "sh_gqa_shard_tiled_256_256_d",
            "sh_gqa_shard_tiled_128_128_d",
        ]),
        ("skl2/kernels/mma_gemm.skl2", ["k3_shared_w1_situ_prefill_mma_64x128"]),
        ("skl2/kernels/moe_mma.skl2", ["ling_moe_exact_w2_bf16_l32_c2"]),
    ])

    mflags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)

    # 1a. #2740: ling_kda_window_commit_256 >4GiB 64-bit qkv stride.
    rows_kda, ch_kda = 174764, 24576
    assert (rows_kda - 4) * ch_kda * 2 > (1 << 32)
    mm_qkv = mmap.mmap(-1, rows_kda * ch_kda * 2 + 4096, flags=mflags)
    try:
        qkv_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_qkv))
        for tap, val in enumerate([10.0, 20.0, 30.0, 40.0]):
            off = (rows_kda - 4 + tap) * ch_kda * 2
            off_wrap = off & 0xFFFFFFFF
            mm_qkv[off_wrap:off_wrap + 2] = struct.pack("<H", f32_to_bf16_u16(-777.0))
            mm_qkv[off:off + 2] = struct.pack("<H", f32_to_bf16_u16(val))
        win_b, win_p = make_bf16_buf([0.0] * (ch_kda * 4))
        si_b, si_p = make_u32_buf([0])
        w12fns["ling_kda_window_commit_256"](1, 1, 1, 0, win_p, si_p, qkv_p, ch_kda, rows_kda)
        assert read_bf16_buf(win_b)[:4] == [10.0, 20.0, 30.0, 40.0]
    finally:
        mm_qkv.close()

    # 1b. #2740: ling_kda_window_commit_256 short chunk (rows = 2 < 4) & rows = 0 guard.
    win_s, win_sp = make_bf16_buf([1.0, 2.0, 3.0, 4.0] + [0.0] * 12)
    qkv_s, qkv_sp = make_bf16_buf([5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0])
    si_s, si_sp = make_u32_buf([0])
    w12fns["ling_kda_window_commit_256"](1, 1, 1, 0, win_sp, si_sp, qkv_sp, 4, 2)
    assert read_bf16_buf(win_s)[:4] == [3.0, 4.0, 5.0, 6.0]
    w12fns["ling_kda_window_commit_256"](1, 1, 1, 0, win_sp, si_sp, qkv_sp, 4, 0)
    assert read_bf16_buf(win_s)[:4] == [3.0, 4.0, 5.0, 6.0]

    # 2. #2740: d41_cell_fp4_gemv_c4_m1 >4GiB routes * slice_w scale offset.
    routes_big, slice_w = 2097156, 2048
    sc_off = routes_big * slice_w
    assert sc_off == (1 << 32) + 8192
    mm_recv = mmap.mmap(-1, sc_off + 16384, flags=mflags)
    try:
        recv_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_recv))
        mm_recv[0:128] = bytes([0x38] * 128)
        mm_recv[8192:8196] = bytes([135] * 4)
        mm_recv[sc_off:sc_off + 4] = bytes([127] * 4)
        cell_bytes = (bytes([0x22] * 256) + bytes([127] * 16)) * 16
        cb_b, cb_p = make_u8_buf(list(cell_bytes))
        gro_b, gro_p = make_u32_buf([0, 1])
        ae_b, ae_p = make_u32_buf([0, 1])
        out_d41, out_d41_p = make_bf16_buf([0.0] * 64)
        w12fns["d41_cell_fp4_gemv_c4_m1"](1, 1, 1, 0, cb_p, 0, recv_p, out_d41_p, gro_p, 0, ae_p, routes_big, 0, 1, 128, 64, slice_w)
        assert_close("d41_cell_fp4_gemv_c4_m1_gt4gib", read_bf16_buf(out_d41), [128.0] * 64, atol=1e-2, rtol=1e-2)
    finally:
        mm_recv.close()

    # 3. #2740: stage_chain_advance_u32 STG_NO_ROW (0xFFFFFFFF) sentinel guard.
    tids_b, tids_p = make_u32_buf([0, 0])
    toks_b, toks_p = make_u32_buf([42, 99])
    pos_b, pos_p = make_u32_buf([7, 15])
    ctx_b, ctx_p = make_u32_buf([7, 777])
    sor_b, sor_p = make_u32_buf([0, 0xFFFFFFFF])
    cs_b, cs_p = make_u32_buf([3])
    dp_b, dp_p = make_u32_buf([11])
    w12fns["stage_chain_advance_u32"](1, 1, 1, 0, tids_p, toks_p, pos_p, ctx_p, sor_p, 2, cs_p, dp_p, 1)
    assert list(tids_b) == [42, 99] and list(pos_b) == [8, 16] and list(ctx_b) == [9, 777] and list(cs_b) == [4]

    # 4. #2742: qwen_gqa_direct_decode_gate_gen_128 unmapped page (ok == 0) zero-fill & s_ok skip.
    kv_pool_b, kv_pool_p = make_bf16_buf(([0.0] * 256 + [60.0] * 256) * 64)
    pt_b, pt_p = make_u32_buf([0, 0xFFFFFFFF])
    err_b, err_p = make_u32_buf([0] * 16)
    kv_blob56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", kv_blob56, 0, kv_pool_p, pt_p, 2, 1, 1, 0, err_p, 1, 0, 1)
    q_dec_b, q_dec_p = make_bf16_buf([1.0] * 256)
    aloc_b, aloc_p = make_bf16_buf([0.0] * 512)
    seq_dec_b, seq_dec_p = make_u32_buf([0])
    ctx_dec_b, ctx_dec_p = make_u32_buf([65])
    out_dec_b, out_dec_p = make_bf16_buf([-1.0] * 256)
    w12fns["qwen_gqa_direct_decode_gate_gen_128"](1, 1, 1, 0, ctypes.byref(kv_blob56), q_dec_p, aloc_p, seq_dec_p, ctx_dec_p, 0, 0.0625, out_dec_p, 1, 1, 1, 64)
    assert_close("qwen_gqa_direct_decode_unmapped_page", read_bf16_buf(out_dec_b), [30.0] * 256, atol=0.25, rtol=1e-2)

    # 5. sh_delta_rule_chunk_128 (<=128 regs, 49728B SMEM reuse) vs sh_delta_rule_column_128 across 20 rows.
    rng = random.Random(2742)
    n_dr = 20
    st0 = [rng.uniform(-0.08, 0.08) for _ in range(128 * 128)]
    sp128_b, sp128_p = make_f32_buf(st0)
    spref_b, spref_p = make_f32_buf(st0)
    si0_b, si0_p = make_u32_buf([0])
    srb0_b, srb0_p = make_u32_buf([0])
    src0_b, src0_p = make_u32_buf([n_dr])
    q_dr, q_dr_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(n_dr * 128)])
    k_dr, k_dr_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(n_dr * 128)])
    v_dr, v_dr_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(n_dr * 128)])
    fg_dr, fg_dr_p = make_f32_buf([rng.uniform(0.82, 0.98) for _ in range(n_dr * 128)])
    wg_dr, wg_dr_p = make_f32_buf([rng.uniform(0.05, 0.35) for _ in range(n_dr)])
    o128_b, o128_p = make_bf16_buf([0.0] * (n_dr * 128))
    oref_b, oref_p = make_bf16_buf([0.0] * (n_dr * 128))
    w12fns["sh_delta_rule_chunk_128"](1, 1, 1, 49728, sp128_p, 65536, si0_p, srb0_p, src0_p, q_dr_p, k_dr_p, v_dr_p, fg_dr_p, wg_dr_p, o128_p, 1, 1, 1, 1, 0)
    w12fns["sh_delta_rule_column_128"](1, 1, 4, 0, spref_p, 65536, si0_p, srb0_p, src0_p, q_dr_p, k_dr_p, v_dr_p, fg_dr_p, wg_dr_p, oref_p, 1, 1, 1, 1, 0, 0, 0, 0)
    assert_close("sh_delta_rule_chunk_128_out", read_bf16_buf(o128_b), read_bf16_buf(oref_b), atol=3e-2, rtol=3e-2)
    assert_close("sh_delta_rule_chunk_128_state", list(sp128_b), list(spref_b), atol=4e-3, rtol=3e-2)

    # 6. qwen_gdn_scalar_chunk_128_128_128_pdl (62464B SMEM, in-place tri MMA) vs 64_pdl (gz=2, 70656B).
    g_rows = 32
    gst0 = [rng.uniform(-0.06, 0.06) for _ in range(128 * 128)]
    gsp128_b, gsp128_p = make_f32_buf(gst0)
    gsp64_b, gsp64_p = make_f32_buf(gst0)
    gsrb_b, gsrb_p = make_u32_buf([0, g_rows])
    gsrc_b, gsrc_p = make_u32_buf([g_rows])
    gq_b, gq_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gk_b, gk_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gv_b, gv_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gba_b, gba_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(g_rows * 2)])
    gal_b, gal_p = make_f32_buf([-1.2])
    gdt_b, gdt_p = make_f32_buf([0.1])
    go128_b, go128_p = make_bf16_buf([0.0] * (g_rows * 128))
    go64_b, go64_p = make_bf16_buf([0.0] * (g_rows * 128))
    w12fns["qwen_gdn_scalar_chunk_128_128_128_pdl"](1, 1, 1, 62464, gsp128_p, 65536, si0_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go128_p, 1, 1, 1, 1, 0)
    w12fns["qwen_gdn_scalar_chunk_128_128_64_pdl"](1, 1, 2, 70656, gsp64_p, 65536, si0_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go64_p, 1, 1, 1, 1, 0)
    assert_close("qwen_gdn_scalar_chunk_128_vs_64_out", read_bf16_buf(go128_b), read_bf16_buf(go64_b), atol=1e-2, rtol=1e-2)
    assert_close("qwen_gdn_scalar_chunk_128_vs_64_state", list(gsp128_b), list(gsp64_b), atol=1e-4, rtol=1e-4)

    # 7. sh_gqa_shard_tiled_256_256_d (async K/V depbar_le(1), 162 regs) & sh_gqa_shard_tiled_128_128_d (multi-rank straddle store).
    sh_pool256, sh_pool256_p = make_bf16_buf(([0.0] * 256 + [4.0] * 256) * 32)
    pt1_b, pt1_p = make_u32_buf([0])
    kv_blob112 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_blob112, 0, sh_pool256_p, pt1_p, 1, 1, 1, 0, err_p, 1, 0, 1)
    q256_b, q256_p = make_bf16_buf([0.25] * (2 * 256))
    ctx20_b, ctx20_p = make_u32_buf([20])
    send256_b, send256_p = make_f32_buf([0.0] * 1024)
    w12fns["sh_gqa_shard_tiled_256_256_d"](1, 1, 1, 49408, ctypes.byref(kv_blob112), q256_p, 2, 1, seq_dec_p, ctx20_p, 0, 0.125, send256_p, 520, 1, 0, 0, 0, 0, 0, 0, 32, 32 * 1024, 1024)
    s256 = list(send256_b)
    assert_close("sh_gqa_256_256_d_rsum", [s256[513], s256[515]], [20.0, 20.0], atol=1e-3, rtol=1e-3)
    assert_close("sh_gqa_256_256_d_vals", [x / 20.0 for x in s256[:512]], [4.0] * 512, atol=2e-2, rtol=2e-2)

    sh_pool128, sh_pool128_p = make_bf16_buf(([0.0] * 128 + [6.0] * 128) * 64)
    kv_blob112_r3 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_blob112_r3, 0, sh_pool128_p, pt1_p, 1, 1, 1, 0, err_p, 3, 0, 1)
    q128_b, q128_p = make_bf16_buf([0.25] * (4 * 128))
    ctx12_b, ctx12_p = make_u32_buf([12])
    send128_b, send128_p = make_f32_buf([-9.0] * (3 * 256))
    w12fns["sh_gqa_shard_tiled_128_128_d"](1, 1, 1, 49152, ctypes.byref(kv_blob112_r3), q128_p, 4, 1, seq_dec_p, ctx12_p, 0, 0.125, send128_p, 256, 1, 0, 0, 0, 0, 0, 0, 64, 64 * 512, 512)
    s128 = list(send128_b)
    # deg=3, heads*VD=512 -> width=170; head 1 [128..255] straddles rank 0 [128..169] and rank 1 [0..85]!
    assert_close("sh_gqa_128_128_d_rank0_straddle", [x / 4.0 for x in s128[0:170]], [6.0] * 170, atol=2e-2, rtol=2e-2)
    assert_close("sh_gqa_128_128_d_rank1_straddle", [x / 4.0 for x in s128[256:256 + 170]], [6.0] * 170, atol=2e-2, rtol=2e-2)

    # 8. #2746 item 3: qmma_init_ptrs & reduce_store_bf16_rows >4GiB 64-bit offsets.
    ch_huge = 1 << 26
    off_up = ch_huge * 64 * 2
    assert off_up == (1 << 33)
    mm_qw = mmap.mmap(-1, off_up + 32768, flags=mflags)
    try:
        qw_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_qw))
        mm_qw[0:64 * 128] = struct.pack(f"<{64 * 64}H", *([f32_to_bf16_u16(1.0 / 64.0)] * (64 * 64)))
        mm_qw[off_up:off_up + 64 * 128] = struct.pack(f"<{64 * 64}H", *([f32_to_bf16_u16(3.0 / 64.0)] * (64 * 64)))
        qa_b, qa_p = make_bf16_buf([1.0] * 64)
        qo_b, qo_p = make_bf16_buf([0.0] * 64)
        w12fns["k3_shared_w1_situ_prefill_mma_64x128"](1, 1, 1, 73728, qw_p, qa_p, qo_p, 1, 64, ch_huge, 1.0, 0.0)
        exp_situ = math.tanh(1.0) * (1.0 / (1.0 + math.exp(-1.0))) * 3.0
        assert_close("qmma_init_ptrs_gt4gib_wrow", read_bf16_buf(qo_b)[:8], [exp_situ] * 8, atol=3e-2, rtol=3e-2)
    finally:
        mm_qw.close()

    r0_huge, nd_moe = 524288, 8192
    off_out_moe = r0_huge * nd_moe * 2
    assert off_out_moe == (1 << 33)
    mm_mo = mmap.mmap(-1, off_out_moe + 32768, flags=mflags)
    mm_ma = mmap.mmap(-1, (r0_huge + 2) * 64 * 2, flags=mflags)
    try:
        mo_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_mo))
        ma_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_ma))
        mm_mo[0:32] = struct.pack("<16H", *([f32_to_bf16_u16(7.0)] * 16))
        mm_ma[r0_huge * 128:(r0_huge + 1) * 128] = struct.pack("<64H", *([f32_to_bf16_u16(0.5)] * 64))
        mw2_b, mw2_p = make_bf16_buf([1.0] * (16 * 64))
        mae_b, mae_p = make_u32_buf([1, 0])
        mgro_b, mgro_p = make_u32_buf([r0_huge, r0_huge + 1])
        w12fns["ling_moe_exact_w2_bf16_l32_c2"](1, 1, 1, 0, mw2_p, 0, ma_p, mae_p, mgro_p, mo_p, 64, nd_moe)
        r0_keep = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<16H", mm_mo, 0)]
        rh_out = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack_from("<16H", mm_mo, off_out_moe)]
        assert r0_keep == [7.0] * 16 and rh_out == [32.0] * 16
    finally:
        mm_mo.close()
        mm_ma.close()

    print("  PASS wave12 #2740/#2742/#2746 >4GiB offsets, sentinels, unmapped-page GQA decode, async-depbar GQA tiled, and recurrent chunk CPU-exec")
    return 10


def _test_wave13_2749_and_cmetric_kernels():
    import mmap
    _, w13fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", [
            "hy4_multi_linear_fp8_16x64",
            "std_gemm_grp_fp8_32x128",
            "std_gemm_mma_bf16_128",
        ]),
        ("skl2/kernels/moe_mma.skl2", ["hy4_moe_mma_w1w3_fp8_m16"]),
        ("skl2/kernels/attention.skl2", [
            "sh_attn_latent_prefill_q16_dense",
            "sh_attn_latent_prefill_q16_sparse",
            "sh_gqa_shard_tiled_128_128_d",
        ]),
    ])

    # 1. #2749 Item 3: OCP FP8 E4M3 0x7F (+NaN) & 0xFF (-NaN) propagation in moe_fp8_decode_pair_gen.
    k_fp8, n_fp8 = 128, 8
    w_bytes = [0x38] * (n_fp8 * k_fp8)
    w_bytes[0 * k_fp8 + 0] = 0x7F
    w_bytes[1 * k_fp8 + 3] = 0xFF
    wb_fp8, wp_fp8 = make_u8_buf(w_bytes)
    sb_fp8, sp_fp8 = make_f32_buf([1.0] * n_fp8)
    ab_fp8, ap_fp8 = make_bf16_buf([1.0] * (2 * k_fp8))
    ob_mlin, op_mlin = make_bf16_buf([-33.0] * (2 * n_fp8))
    args_mlin = (ctypes.c_ubyte * 136)()
    struct.pack_into("<QQQQ", args_mlin, 0, wp_fp8, 0, 0, 0)
    struct.pack_into("<QQQQ", args_mlin, 32, sp_fp8, 0, 0, 0)
    struct.pack_into("<QQQQ", args_mlin, 64, op_mlin, 0, 0, 0)
    struct.pack_into("<IIII", args_mlin, 96, n_fp8, 0, 0, 0)
    struct.pack_into("<IIIIII", args_mlin, 112, 0, 1, 1, 1, 1, 1)
    w13fns["hy4_multi_linear_fp8_16x64"](1, 1, 1, 36864, ctypes.byref(args_mlin), ap_fp8, 2, k_fp8)
    mlin_out = read_bf16_buf(ob_mlin)
    assert math.isnan(mlin_out[0]) and math.isnan(mlin_out[1]), f"FP8 E4M3 NaN failed to propagate in hy4_multi_linear_fp8_16x64: {mlin_out[:4]}"
    assert mlin_out[2:n_fp8] == [128.0] * (n_fp8 - 2) and mlin_out[n_fp8 + 2:2 * n_fp8] == [128.0] * (n_fp8 - 2)

    gro01_b, gro01_p = make_u32_buf([0, 2])
    ob_grp, op_grp = make_bf16_buf([-44.0] * (2 * n_fp8))
    w13fns["std_gemm_grp_fp8_32x128"](1, 1, 1, 73728, wp_fp8, ap_fp8, op_grp, sp_fp8, gro01_p, 0, (n_fp8 * k_fp8) >> 4, n_fp8, 1, 1, k_fp8, n_fp8)
    grp_out = read_bf16_buf(ob_grp)
    assert math.isnan(grp_out[0]) and math.isnan(grp_out[1]) and grp_out[2:n_fp8] == [128.0] * (n_fp8 - 2)

    # 2. #2749 Item 4: >8 GiB (>2^32 elements) 64-bit row*dim activation offset in std_gemm_grp_fp8_32x128 & hy4_moe_mma_w1w3_fp8_m16.
    mflags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)
    r_huge = (1 << 25) + 3
    assert ((r_huge * k_fp8) & 0xFFFFFFFF) == 3 * k_fp8
    off_wrap_b = 3 * k_fp8 * 2
    off_huge_b = r_huge * k_fp8 * 2
    assert off_huge_b > (1 << 33)
    mm_act = mmap.mmap(-1, off_huge_b + 32768, flags=mflags)
    try:
        act_huge_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_act))
        mm_act[off_wrap_b:off_wrap_b + k_fp8 * 2] = struct.pack(f"<{k_fp8}H", *([f32_to_bf16_u16(-777.0)] * k_fp8))
        mm_act[off_huge_b:off_huge_b + k_fp8 * 2] = struct.pack(f"<{k_fp8}H", *([f32_to_bf16_u16(0.5)] * k_fp8))
        w_clean_b, w_clean_p = make_u8_buf([0x38] * (64 * k_fp8))
        s_clean_b, s_clean_p = make_f32_buf([1.0] * 64)
        smap_b, smap_p = make_u32_buf([r_huge])
        gro1_b, gro1_p = make_u32_buf([0, 1])
        og_huge_b, og_huge_p = make_bf16_buf([0.0] * 8)
        w13fns["std_gemm_grp_fp8_32x128"](1, 1, 1, 73728, w_clean_p, act_huge_p, og_huge_p, s_clean_p, gro1_p, smap_p, (8 * k_fp8) >> 4, 8, 1, 1, k_fp8, 8)
        assert read_bf16_buf(og_huge_b) == [64.0] * 8, f"std_gemm_grp_fp8_32x128 wrapped 32-bit sr*in_dim: {read_bf16_buf(og_huge_b)}"

        pwt_b, pwt_p = make_f32_buf([1.0])
        omoe_b, omoe_p = make_bf16_buf([0.0] * 64)
        w13fns["hy4_moe_mma_w1w3_fp8_m16"](1, 1, 1, 41216, w_clean_p, s_clean_p, w_clean_p, s_clean_p, act_huge_p, pwt_p, smap_p, gro1_p, omoe_p, 1, k_fp8, 64, 1000.0)
        exp_moe = (64.0 / (1.0 + math.exp(-64.0))) * 64.0
        assert_close("hy4_moe_mma_w1w3_fp8_m16_gt8gib_act", read_bf16_buf(omoe_b)[:8], [exp_moe] * 8, atol=16.0, rtol=1e-2)
    finally:
        mm_act.close()

    # 3. sh_attn_latent_prefill_q16_dense & sh_attn_latent_prefill_q16_sparse across ntiles=3 (68 keys, depbar_le(1) KV ping-pong).
    n_keys = 68
    kv_vals = []
    for pos in range(n_keys):
        v = 1.0 if pos < 32 else (3.0 if pos < 64 else 7.0)
        kv_vals.extend([v] * 512 + [0.0] * 64)
    kv_q16_b, kv_q16_p = make_bf16_buf(kv_vals)
    pt0_b, pt0_p = make_u32_buf([0])
    err_b, err_p = make_u32_buf([0] * 16)
    kv_blob56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", kv_blob56, 0, kv_q16_p, pt0_p, 1, 1, 1, 0, err_p, 1, 0, 1)
    qlat_b, qlat_p = make_bf16_buf([0.125] * (4 * 4 * 512))
    qrop_b, qrop_p = make_bf16_buf([0.0] * (4 * 4 * 64))
    seq4_b, seq4_p = make_u32_buf([0, 0, 0, 0])
    rpos4_b, rpos4_p = make_u32_buf([64, 65, 66, 67])
    odense_b, odense_p = make_bf16_buf([0.0] * (4 * 4 * 512))
    w13fns["sh_attn_latent_prefill_q16_dense"](1, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(kv_blob56), seq4_p, rpos4_p, 0.0, odense_p, 4, 0, 0, 0, 0, 0, 128, 128 * 1152, 1152)
    odense_f = read_bf16_buf(odense_b)
    for r in range(4):
        exp_r = (32.0 * 1.0 + 32.0 * 3.0 + (1 + r) * 7.0) / (65 + r)
        assert_close(f"sh_attn_latent_prefill_q16_dense_r{r}", odense_f[r * 2048:(r + 1) * 2048:64], [exp_r] * 32, atol=2e-2, rtol=2e-2)

    upos_b, upos_p = make_u32_buf(list(range(66)))
    umsk_b, umsk_p = make_u8_buf([0x0F] * 32 + [0x05] * 32 + [0x0F] * 2)
    ucnt_b, ucnt_p = make_u32_buf([66])
    osparse_b, osparse_p = make_bf16_buf([0.0] * (4 * 4 * 512))
    w13fns["sh_attn_latent_prefill_q16_sparse"](1, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(kv_blob56), seq4_p, rpos4_p, 0.0, osparse_p, 4, 0, upos_p, umsk_p, ucnt_p, 66, 128, 128 * 1152, 1152)
    osparse_f = read_bf16_buf(osparse_b)
    exp_sp = [135.0 / 65.0, 46.0 / 34.0, 142.0 / 66.0, 46.0 / 34.0]
    for r in range(4):
        assert_close(f"sh_attn_latent_prefill_q16_sparse_r{r}", osparse_f[r * 2048:(r + 1) * 2048:64], [exp_sp[r]] * 32, atol=2e-2, rtol=2e-2)

    # 4. sh_gqa_shard_tiled_128_128_d (168 regs, s_cfg[7] + act_m staging) with fork_positions + slot_offsets branch span.
    sh_pool_fk, sh_pool_fk_p = make_bf16_buf(([0.0] * 128 + [2.0] * 128) * 16 + ([0.0] * 128 + [10.0] * 128) * 16)
    kv_blob112_fk = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_blob112_fk, 0, sh_pool_fk_p, pt0_p, 1, 1, 1, 0, err_p, 1, 0, 1)
    q128_b, q128_p = make_bf16_buf([0.25] * (2 * 128))
    seq1_b, seq1_p = make_u32_buf([0])
    ctx8_b, ctx8_p = make_u32_buf([8])
    fk4_b, fk4_p = make_u32_buf([4])
    so12_b, so12_p = make_u32_buf([12])
    send_fk_b, send_fk_p = make_f32_buf([0.0] * 264)
    w13fns["sh_gqa_shard_tiled_128_128_d"](1, 1, 1, 49152, ctypes.byref(kv_blob112_fk), q128_p, 2, 1, seq1_p, ctx8_p, 0, 0.125, send_fk_p, 264, 1, 0, 0, 0, 0, fk4_p, so12_p, 32, 32 * 512, 512)
    sfk = list(send_fk_b)
    assert_close("sh_gqa_128_128_d_s_cfg_fork_rsum", [sfk[257], sfk[259]], [8.0, 8.0], atol=1e-3, rtol=1e-3)
    assert_close("sh_gqa_128_128_d_s_cfg_fork_vals", [x / 8.0 for x in sfk[:256]], [6.0] * 256, atol=2e-2, rtol=2e-2)

    # 5. u32_divmod straight-line SEL ternary edge cases & std_gemm_mma_bf16_128 unaligned <8 tail + fast/slow store.
    for m_t, n_t, k_t in ((3, 5, 67), (3, 8, 67)):
        a_tail, a_tail_p = make_bf16_buf([0.5] * (m_t * k_t))
        w_tail, w_tail_p = make_bf16_buf([2.0] * (n_t * k_t))
        o_tail, o_tail_p = make_bf16_buf([-99.0] * (m_t * n_t + 3))
        w13fns["std_gemm_mma_bf16_128"](1, 1, 1, 0, w_tail_p, a_tail_p, o_tail_p, 0, 0, 0, 0, 0, 0, 0, (n_t * k_t + 7) >> 3, 0, 0, 0, 0, m_t, 0, k_t, n_t, n_t, 0)
        ot_f = read_bf16_buf(o_tail)
        assert ot_f[:m_t * n_t] == [float(k_t)] * (m_t * n_t) and ot_f[m_t * n_t:] == read_bf16_buf(make_bf16_buf([-99.0] * 3)[0])

    with __import__("tempfile").TemporaryDirectory() as td:
        kp = pathlib.Path(td) / "wave13_divmod.skl2"
        kp.write_text(
            'import "stdlib/math.skl2";\n'
            "kernel[32, 32] k_divmod_edges(global u32* nums, global u32* dens, global u32* qs, global u32* rs, u32 cnt) {\n"
            "    reg u32 t = tid_x();\n"
            "    if (t < cnt) {\n"
            "        reg u32 q = 0; reg u32 r = 0;\n"
            "        u32_divmod(ldg32_persist(ptr_add(nums, t, 4)), ldg32_persist(ptr_add(dens, t, 4)), q, r);\n"
            "        stg32(ptr_add(qs, t, 4), q); stg32(ptr_add(rs, t, 4), r);\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        rel = __import__("os").path.relpath(str(kp), str(ROOT))
        _, dfns, _ = skl2_ast_c99.compile_and_load([(rel, ["k_divmod_edges"])])
        pairs = [
            (0, 1), (0, 24), (23, 24), (24, 24), (25, 24), (1535, 24),
            (0x80000000, 3), (0xFFFFFFFF, 3), (0xFFFFFFFF, 1),
            (0xFFFFFFFF, 0x80000000), (0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFE, 0x7FFFFFFF),
        ]
        nb, np_ = make_u32_buf([p[0] for p in pairs])
        db, dp_ = make_u32_buf([p[1] for p in pairs])
        qb, qp_ = make_u32_buf([0] * len(pairs))
        rb, rp_ = make_u32_buf([0] * len(pairs))
        dfns["k_divmod_edges"](1, 1, 1, 0, np_, dp_, qp_, rp_, len(pairs))
        assert list(qb) == [a // b for a, b in pairs] and list(rb) == [a % b for a, b in pairs]

    print("  PASS wave13 #2749 FP8 NaN & >8GiB 64-bit offsets, sh_attn_latent_prefill_q16 depbar_le(1) ping-pong, sh_gqa s_cfg, and u32_divmod/mma tails CPU-exec")
    return 8


def _test_wave14_2753_and_cmetric_kernels():
    import mmap
    _, w14fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["hy4_multi_linear_fp8_16x64"]),
        ("skl2/kernels/moe_mma.skl2", [
            "hy4_moe_mma_w1w3_fp8_m16",
            "ling_moe_mma_w1w3_bf16_m16",
            "ling_moe_small_w2_fin_bf16_l8",
        ]),
        ("skl2/kernels/stage_mem.skl2", ["draft_embed_bf16_256"]),
        ("skl2/kernels/norm_rope.skl2", ["draft_q38_bridge_codes_256"]),
        ("skl2/kernels/attention.skl2", ["sh_gqa_shard_tiled_128_128_p"]),
    ])

    # 1. #2753 Item 2: odd n_dim / < TILE_N tail stores + scale/weight bounds with trailing canary bytes.
    k_odd, n_odd, rows_odd = 128, 5, 2
    wb_odd, wp_odd = make_u8_buf([0x38] * (n_odd * k_odd))
    sb_odd, sp_odd = make_f32_buf([1.0] * n_odd)
    ab_odd, ap_odd = make_bf16_buf([1.0] * (rows_odd * k_odd))
    canary_f = read_bf16_buf(make_bf16_buf([-99.0] * 4)[0])

    ob_ml, op_ml = make_bf16_buf([-99.0] * (rows_odd * n_odd + 4))
    args_ml = (ctypes.c_ubyte * 136)()
    struct.pack_into("<QQQQ", args_ml, 0, wp_odd, 0, 0, 0)
    struct.pack_into("<QQQQ", args_ml, 32, sp_odd, 0, 0, 0)
    struct.pack_into("<QQQQ", args_ml, 64, op_ml, 0, 0, 0)
    struct.pack_into("<IIII", args_ml, 96, n_odd, 0, 0, 0)
    struct.pack_into("<IIIIII", args_ml, 112, 0, 1, 1, 1, 1, 1)
    w14fns["hy4_multi_linear_fp8_16x64"](1, 1, 1, 36864, ctypes.byref(args_ml), ap_odd, rows_odd, k_odd)
    ml_f = read_bf16_buf(ob_ml)
    assert ml_f[:rows_odd * n_odd] == [128.0] * (rows_odd * n_odd) and ml_f[rows_odd * n_odd:] == canary_f

    smap2_b, smap2_p = make_u32_buf([0, 1])
    gro2_b, gro2_p = make_u32_buf([0, rows_odd])
    pwt2_b, pwt2_p = make_f32_buf([1.0, 1.0])
    ab_half, ap_half = make_bf16_buf([0.5] * (rows_odd * k_odd))
    ob_hy4, op_hy4 = make_bf16_buf([-99.0] * (rows_odd * n_odd + 4))
    w14fns["hy4_moe_mma_w1w3_fp8_m16"](1, 1, 1, 41216, wp_odd, sp_odd, wp_odd, sp_odd, ap_half, pwt2_p, smap2_p, gro2_p, op_hy4, 1, k_odd, n_odd, 1000.0)
    hy4_f = read_bf16_buf(ob_hy4)
    exp_sw = (64.0 / (1.0 + math.exp(-64.0))) * 64.0
    assert_close("hy4_moe_mma_w1w3_fp8_m16_odd_n5", hy4_f[:rows_odd * n_odd], [exp_sw] * (rows_odd * n_odd), atol=16.0, rtol=1e-2)
    assert hy4_f[rows_odd * n_odd:] == canary_f

    k_bf, tpref_b = 64, [0, 1]
    tp_b, tp_p = make_u32_buf(tpref_b)
    w1_bf_b, w1_bf_p = make_bf16_buf([1.0] * (n_odd * k_bf))
    w3_bf_b, w3_bf_p = make_bf16_buf([1.0] * (n_odd * k_bf))
    act_bf_b, act_bf_p = make_bf16_buf([1.0] * (rows_odd * k_bf))
    ob_ling, op_ling = make_bf16_buf([-99.0] * (rows_odd * n_odd + 4))
    w14fns["ling_moe_mma_w1w3_bf16_m16"](1, 1, 1, 65536, w1_bf_p, w3_bf_p, act_bf_p, pwt2_p, gro2_p, tp_p, smap2_p, op_ling, 1, k_bf, n_odd, 0, 1000.0)
    ling_f = read_bf16_buf(ob_ling)
    assert_close("ling_moe_mma_w1w3_bf16_m16_odd_n5", ling_f[:rows_odd * n_odd], [exp_sw] * (rows_odd * n_odd), atol=16.0, rtol=1e-2)
    assert ling_f[rows_odd * n_odd:] == canary_f

    # 2. #2753 Items 3 & 4: >4 GiB 64-bit offsets in draft_embed_bf16_256, draft_q38_bridge_codes_256, and ling_moe_small_w2_fin_bf16_l8.
    mflags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)
    hid_emb = 2048
    tok_huge = (1 << 20) + 3
    assert ((tok_huge * (hid_emb * 2)) & 0xFFFFFFFF) == 3 * hid_emb * 2
    off_w_emb = 3 * hid_emb * 2
    off_h_emb = tok_huge * hid_emb * 2
    mm_emb = mmap.mmap(-1, off_h_emb + 32768, flags=mflags)
    try:
        emb_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_emb))
        mm_emb[off_w_emb:off_w_emb + hid_emb * 2] = struct.pack(f"<{hid_emb}H", *([f32_to_bf16_u16(-777.0)] * hid_emb))
        mm_emb[off_h_emb:off_h_emb + hid_emb * 2] = struct.pack(f"<{hid_emb}H", *([f32_to_bf16_u16(4.25)] * hid_emb))
        anc_b, anc_p = make_u32_buf([tok_huge])
        msk_b, msk_p = make_u32_buf([3])
        oemb_b, oemb_p = make_bf16_buf([0.0] * (2 * hid_emb))
        w14fns["draft_embed_bf16_256"](2, 1, 1, 0, emb_p, anc_p, msk_p, oemb_p, hid_emb)
        oemb_f = read_bf16_buf(oemb_b)
        assert oemb_f[:hid_emb] == [4.25] * hid_emb and oemb_f[hid_emb:] == [bf16_u16_to_f32(f32_to_bf16_u16(-777.0))] * hid_emb

        oq38_b, oq38_p = make_bf16_buf([0.0] * hid_emb)
        w14fns["draft_q38_bridge_codes_256"](1, 1, 1, 0, 0, emb_p, 0, anc_p, oq38_p, 0, hid_emb, 0, 1.0, 1e-6)
        assert_close("draft_q38_bridge_codes_256_gt4gib", read_bf16_buf(oq38_b), [4.25 * math.sqrt(float(hid_emb))] * hid_emb, atol=2.0, rtol=1e-2)
    finally:
        mm_emb.close()

    k_w2, sh_k_w2 = 128, 8
    pr_huge = (1 << 24) + 3
    assert ((pr_huge * (k_w2 * 2)) & 0xFFFFFFFF) == 3 * k_w2 * 2
    off_w_w2 = 3 * k_w2 * 2
    off_h_w2 = pr_huge * k_w2 * 2
    mm_w2 = mmap.mmap(-1, off_h_w2 + 32768, flags=mflags)
    try:
        ea_p = ctypes.addressof(ctypes.c_char.from_buffer(mm_w2))
        mm_w2[off_w_w2:off_w_w2 + k_w2 * 2] = struct.pack(f"<{k_w2}H", *([f32_to_bf16_u16(-777.0)] * k_w2))
        mm_w2[off_h_w2:off_h_w2 + k_w2 * 2] = struct.pack(f"<{k_w2}H", *([f32_to_bf16_u16(0.5)] * k_w2))
        w2_b, w2_p = make_bf16_buf([1.0] * (n_odd * k_w2))
        rpr_b, rpr_p = make_u32_buf([pr_huge] + [0] * 7)
        rexp_b, rexp_p = make_u32_buf([0] + [0xFFFFFFFF] * 7)
        rwt_b, rwt_p = make_f32_buf([1.0] * 8)
        sh_gu_b, sh_gu_p = make_bf16_buf([0.0] * (2 * sh_k_w2))
        sh_dn_b, sh_dn_p = make_bf16_buf([0.0] * (n_odd * sh_k_w2))
        ow2_b, ow2_p = make_bf16_buf([-99.0] * (n_odd + 4))
        w14fns["ling_moe_small_w2_fin_bf16_l8"](1, 1, 1, 0, w2_p, 0, ea_p, rpr_p, rexp_p, rwt_p, sh_gu_p, sh_dn_p, ow2_p, k_w2, n_odd, sh_k_w2, 1, 0, 1000.0)
        ow2_f = read_bf16_buf(ow2_b)
        assert ow2_f[:n_odd] == [64.0] * n_odd and ow2_f[n_odd:] == canary_f
    finally:
        mm_w2.close()

    # 3. sh_gqa_shard_tiled_128_128_p (hoisted u32_rcp + zero-copy lo_u32x2/hi_u32x2) + u32_rcp / u32_divmod_rcp edge divisors.
    sh_pool_p, sh_pool_ptr = make_bf16_buf(([0.0] * 128 + [2.0] * 128) * 16 + ([0.0] * 128 + [10.0] * 128) * 16)
    pt01_b, pt01_p = make_u32_buf([0, 1])
    err16_b, err16_p = make_u32_buf([0] * 16)
    kv_blob112_p = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_blob112_p, 0, sh_pool_ptr, pt01_p, 2, 1, 2, 0, err16_p, 1, 0, 1)
    qp_b, qp_p = make_bf16_buf([0.25] * (2 * 2 * 128))
    seq2_b, seq2_p = make_u32_buf([0, 0])
    ctx2_b, ctx2_p = make_u32_buf([8, 8])
    rpos2_b, rpos2_p = make_u32_buf([7, 7])
    fk2_b, fk2_p = make_u32_buf([4, 4])
    so2_b, so2_p = make_u32_buf([12, 12])
    send_p_b, send_p_p = make_f32_buf([0.0] * (2 * 262))
    w14fns["sh_gqa_shard_tiled_128_128_p"](1, 1, 1, 49152, ctypes.byref(kv_blob112_p), qp_p, 2, 1, seq2_p, ctx2_p, rpos2_p, 0.125, send_p_p, 2 * 262, 2, 0, 0, 16, 0, fk2_p, so2_p, 16, 16 * 512, 512)
    sp_vals = list(send_p_b)
    for r in range(2):
        base = r * 262
        assert_close(f"sh_gqa_128_128_p_r{r}_rsum", [sp_vals[base + 257], sp_vals[base + 259]], [8.0, 8.0], atol=1e-3, rtol=1e-3)
        assert_close(f"sh_gqa_128_128_p_r{r}_vals", [x / 8.0 for x in sp_vals[base:base + 256]], [6.0] * 256, atol=2e-2, rtol=2e-2)

    with __import__("tempfile").TemporaryDirectory() as td:
        kp = pathlib.Path(td) / "wave14_divmod_rcp.skl2"
        kp.write_text(
            'import "stdlib/math.skl2";\n'
            "kernel[32, 32] k_divmod_rcp(global u32* nums, global u32* dens, global u32* qs, global u32* rs, u32 cnt) {\n"
            "    reg u32 t = tid_x();\n"
            "    if (t < cnt) {\n"
            "        reg u32 d = ldg32_persist(ptr_add(dens, t, 4)); reg u32 inv = 0; u32_rcp(d, inv);\n"
            "        reg u32 q = 0; reg u32 r = 0; u32_divmod_rcp(ldg32_persist(ptr_add(nums, t, 4)), d, inv, q, r);\n"
            "        stg32(ptr_add(qs, t, 4), q); stg32(ptr_add(rs, t, 4), r);\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        rel = __import__("os").path.relpath(str(kp), str(ROOT))
        _, rfns, _ = skl2_ast_c99.compile_and_load([(rel, ["k_divmod_rcp"])])
        rpairs = [
            (0, 1), (1, 1), (0xFFFFFFFF, 1), (7, 2), (0xFFFFFFFF, 2), (0x80000000, 3), (0xFFFFFFFF, 3),
            (63, 64), (64, 64), (65, 64), (79, 80), (80, 80), (81, 80), (0xFFFFFFFF, 80),
            (0x7FFFFFFF, 0x7FFFFFFF), (0x80000000, 0x7FFFFFFF), (0xFFFFFFFF, 0x80000000), (0xFFFFFFFF, 0xFFFFFFFF),
        ]
        nb, np_ = make_u32_buf([p[0] for p in rpairs])
        db, dp_ = make_u32_buf([p[1] for p in rpairs])
        qb, qp_ = make_u32_buf([0] * len(rpairs))
        rb, rp_ = make_u32_buf([0] * len(rpairs))
        rfns["k_divmod_rcp"](1, 1, 1, 0, np_, dp_, qp_, rp_, len(rpairs))
        assert list(qb) == [a // b for a, b in rpairs] and list(rb) == [a % b for a, b in rpairs]

    print("  PASS wave14 #2753 odd-N/tail canary guards, >4GiB 64-bit offsets, sh_gqa_shard_tiled_128_128_p, and u32_rcp/u32_divmod_rcp CPU-exec")
    return 7


def _test_wave15_2756_2757_2758_2761_2763_kernels():
    _, w15fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/indexer.skl2", [
            "index_qk_exact_skip_128", "g5n_index_q_exact_skip_128",
            "hy4_index_q_mma_skip_bf16_256", "g5n_pool_key_build_128", "hy4_flash_group_bounds_256",
        ]),
        ("skl2/kernels/mma_gemm.skl2", [
            "glm52_kv_b_value_mma_gate_128", "g5n_kda_up_decay_beta_mma_256",
            "glm52_prefill_qkv_idx_bf16_m16", "std_proj_head_mma_128",
        ]),
        ("skl2/kernels/route_quant.skl2", [
            "d41_shard_block_max_256", "d41_topk_exact_fast_256",
            "d41_shard_block_mask_256", "d41_pack_index_keys_mxfp4_256",
        ]),
        ("skl2/kernels/stage_mem.skl2", [
            "d41_gather_plan_32", "glm52_wave_context_32", "k3_topk_route_build_row1_256",
        ]),
        ("skl2/kernels/head.skl2", ["draft_q38_chain_32"]),
        ("skl2/kernels/collective.skl2", ["tp_piece_stream_gather"]),
        ("skl2/kernels/moe_route.skl2", ["ling_group_topk_256"]),
        ("skl2/kernels/step5.skl2", ["step5_indexer_topk_regions", "step5_indexer_score_regions"]),
        ("skl2/kernels/ernie55.skl2", ["e55_hca_attend_shard_256"]),
        ("skl2/kernels/attention.skl2", ["d41_window_fold_256", "sh_gqa_shard_tiled_128_128_p"]),
    ])

    canary_bf = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. #2756 Item 2: index_qk_exact_skip_128 Q + K dispatch for even (4, 8) and odd straddling (3, 5) + Q-skip K-compute + g5n_index_q_exact_skip_128 odd n_dim=3.
    z1_b, z1_p = make_u32_buf([0])
    c8_b, c8_p = make_u32_buf([8])
    p7_b, p7_p = make_u32_buf([7])
    for n_d, k_d in ((4, 8), (3, 5)):
        hid = 8
        gx = (n_d + k_d + 7) // 8
        wq_vals = [float(r + 1) for r in range(n_d) for _ in range(hid)]
        wk_vals = [float((r + 1) * 0.5) for r in range(k_d) for _ in range(hid)]
        w_b, w_p = make_bf16_buf(wq_vals + wk_vals)
        act_b, act_p = make_bf16_buf([1.0] * hid)
        oa_b, oa_p = make_bf16_buf([-777.0] * (n_d + 4))
        ob_b, ob_p = make_bf16_buf([-777.0] * (k_d + 4))
        w15fns["index_qk_exact_skip_128"](gx, 1, 1, 0, w_p, act_p, oa_p, ob_p, z1_p, c8_p, p7_p, 1, hid, n_d, k_d, 1, 2)
        oa_f, ob_f = read_bf16_buf(oa_b), read_bf16_buf(ob_b)
        assert oa_f[:n_d] == [float((r + 1) * hid) for r in range(n_d)] and oa_f[n_d:] == [canary_bf] * 4, (n_d, oa_f)
        assert ob_f[:k_d] == [float((r + 1) * 0.5 * hid) for r in range(k_d)] and ob_f[k_d:] == [canary_bf] * 4, (k_d, ob_f)
        oa2_b, oa2_p = make_bf16_buf([-777.0] * (n_d + 4))
        ob2_b, ob2_p = make_bf16_buf([-777.0] * (k_d + 4))
        w15fns["index_qk_exact_skip_128"](gx, 1, 1, 0, w_p, act_p, oa2_p, ob2_p, z1_p, z1_p, z1_p, 1, hid, n_d, k_d, 1, 2)
        oa2_f, ob2_f = read_bf16_buf(oa2_b), read_bf16_buf(ob2_b)
        assert oa2_f == [canary_bf] * (n_d + 4) and ob2_f[:k_d] == [float((r + 1) * 0.5 * hid) for r in range(k_d)] and ob2_f[k_d:] == [canary_bf] * 4, (n_d, oa2_f, ob2_f)

    wg5_b, wg5_p = make_bf16_buf([2.0] * (3 * 8))
    ag5_b, ag5_p = make_bf16_buf([0.5] * 8)
    og5_b, og5_p = make_bf16_buf([-777.0] * 7)
    w15fns["g5n_index_q_exact_skip_128"](1, 1, 1, 0, wg5_p, ag5_p, og5_p, z1_p, c8_p, p7_p, 1, 8, 3, 2)
    og5_f = read_bf16_buf(og5_b)
    assert og5_f[:3] == [8.0] * 3 and og5_f[3:] == [canary_bf] * 4, og5_f

    # 2. #2756 Item 3: odd column/tail MMA bounds guards without clobbering trailing canaries.
    n_odd, k64 = 33, 64
    w33_b, w33_p = make_bf16_buf([0.5] * (n_odd * k64))
    a64_b, a64_p = make_bf16_buf([1.0] * k64)
    ohy_b, ohy_p = make_bf16_buf([-777.0] * (n_odd + 4))
    w15fns["hy4_index_q_mma_skip_bf16_256"](1, 1, 1, 0, w33_p, a64_p, ohy_p, z1_p, c8_p, p7_p, 1, k64, n_odd, 2)
    ohy_f = read_bf16_buf(ohy_b)
    assert ohy_f[:n_odd] == [32.0] * n_odd and ohy_f[n_odd:] == [canary_bf] * 4, ohy_f

    okv_b, okv_p = make_bf16_buf([-777.0] * (n_odd + 4))
    w15fns["glm52_kv_b_value_mma_gate_128"](1, 1, 1, 0, a64_p, w33_p, 0, okv_p, 1, 1, k64, n_odd, 0, 0, 0)
    okv_f = read_bf16_buf(okv_b)
    assert okv_f[:n_odd] == [32.0] * n_odd and okv_f[n_odd:] == [canary_bf] * 4, okv_f

    oph_b, oph_p = make_bf16_buf([-777.0] * (n_odd + 4))
    w15fns["std_proj_head_mma_128"](1, 1, 1, 0, a64_p, w33_p, oph_p, 1, 1, k64, n_odd, k64, 0, n_odd)
    oph_f = read_bf16_buf(oph_b)
    assert oph_f[:n_odd] == [32.0] * n_odd and oph_f[n_odd:] == [canary_bf] * 4, oph_f

    fdg_b, fdg_p = make_bf16_buf([1.0] * 256)
    dup_b, dup_p = make_bf16_buf([0.0] * (n_odd * 128))
    gup_b, gup_p = make_bf16_buf([0.5] * (n_odd * 128))
    db_b, db_p = make_f32_buf([0.0] * n_odd)
    hls_b, hls_p = make_f32_buf([0.0])
    bsrc_b, bsrc_p = make_bf16_buf([0.0])
    ret_b, ret_p = make_f32_buf([-777.0] * (n_odd + 4))
    gout_b, gout_p = make_bf16_buf([-777.0] * (n_odd + 4))
    wg_b, wg_p = make_f32_buf([-777.0] * 2)
    w15fns["g5n_kda_up_decay_beta_mma_256"](1, 1, 1, 0, fdg_p, dup_p, gup_p, db_p, hls_p, bsrc_p, 1, 0, ret_p, gout_p, wg_p, n_odd, 1, 1, -100.0)
    assert list(ret_b[n_odd:]) == [-777.0] * 4 and read_bf16_buf(gout_b)[n_odd:] == [canary_bf] * 4
    assert all(x > 0.0 for x in list(ret_b[:n_odd]))

    oidx_b, oidx_p = make_bf16_buf([-777.0] * (n_odd + 4))
    ploc_b, ploc_p = make_bf16_buf([0.0] * 16)
    w15fns["glm52_prefill_qkv_idx_bf16_m16"](1, 1, 1, 30720, a64_p, w33_p, 0, 0, w33_p, 0, 0, w33_p, 0, 1, n_odd, ploc_p, 0, 0, oidx_p, 1, k64)
    oidx_f = read_bf16_buf(oidx_b)
    assert oidx_f[:n_odd] == [32.0] * n_odd and oidx_f[n_odd:] == [canary_bf] * 4, oidx_f

    # 3. #2757 Items 2 & 3: ceiling block retention (act=19, grain=8 -> block 2 kept) + 0xFFFFFFFF padded-row safety.
    sh_blob = (ctypes.c_ubyte * 12)()
    struct.pack_into("<III", sh_blob, 0, 1, 0, 8)
    sc19_b, sc19_p = make_f32_buf([float(i) for i in range(24)] + [0.0] * 24)
    seq_pad_b, seq_pad_p = make_u32_buf([0, 0xFFFFFFFF])
    ctx19_b, ctx19_p = make_u32_buf([19])
    pos19_b, pos19_p = make_u32_buf([18, 0xFFFFFFFF])
    bsc_b, bsc_p = make_f32_buf([-999.0] * 8)
    w15fns["d41_shard_block_max_256"](2, 1, 1, 0, sc19_p, 24, ctypes.byref(sh_blob), seq_pad_p, ctx19_p, pos19_p, bsc_p, 4)
    assert math.isinf(bsc_b[2]) and bsc_b[2] > 0 and all(x < -1e30 for x in list(bsc_b[4:8])), list(bsc_b)
    sel_b, sel_p = make_u32_buf([99] * 4)
    w15fns["d41_topk_exact_fast_256"](2, 1, 1, 0, bsc_p, 0, 0, 4, 2, 8, 0, sel_p, seq_pad_p, ctx19_p, pos19_p, 0, 8)
    assert 2 in list(sel_b[:2]) and list(sel_b[2:4]) == [0xFFFFFFFF, 0xFFFFFFFF], list(sel_b)
    msk_b, msk_p = make_u8_buf([0] * 8)
    w15fns["d41_shard_block_mask_256"](2, 1, 1, 0, 4, sel_p, 2, ctypes.byref(sh_blob), msk_p, 4)
    assert msk_b[2] == 1 and list(msk_b[4:8]) == [0, 0, 0, 0], list(msk_b)

    kv56 = (ctypes.c_ubyte * 56)()
    pk_pool_b, pk_pool_p = make_bf16_buf([1.0] * 1024)
    pt1_b, pt1_p = make_u32_buf([0, 0])
    struct.pack_into("<QQIIIIIII", kv56, 0, pk_pool_p, pt1_p, 1, 1, 2, 16, 256, 0, 0)
    pk_c_b, pk_c_p = make_u8_buf([0] * 256)
    pk_s_b, pk_s_p = make_u8_buf([0] * 64)
    w15fns["d41_pack_index_keys_mxfp4_256"](1, 1, 1, 0, ctypes.byref(kv56), seq_pad_p, ctx19_p, 4, pk_c_p, pk_s_p, 16, 256)
    seq_no_b, seq_no_p = make_u32_buf([0xFFFFFFFF])
    w15fns["d41_pack_index_keys_mxfp4_256"](1, 1, 1, 0, ctypes.byref(kv56), seq_no_p, ctx19_p, 4, pk_c_p, pk_s_p, 16, 256)

    gplan_b, gplan_p = make_u32_buf([1] * 64)
    seq32_b, seq32_p = make_u32_buf([0xFFFFFFFF] * 4)
    w15fns["d41_gather_plan_32"](1, 1, 1, 0, gplan_p, 4, seq32_p, ctx19_p)
    wctx_b, wctx_p = make_u32_buf([99, 99, 99])
    wpos_b, wpos_p = make_u32_buf([4, 0xFFFFFFFF, 0xFFFFFFFF])
    wsl_b, wsl_p = make_u32_buf([0, 0xFFFFFFFF, 1])
    w15fns["glm52_wave_context_32"](1, 1, 1, 0, wsl_p, wpos_p, wctx_p, 3)
    assert list(wctx_b) == [5, 0, 99], list(wctx_b)

    # 4. #2758 Items 2.2 & 4: draft_q38_chain_32 (greedy=0 writes sampled probability), g5n_pool_key_build_128 (u32x2 ptr_add + 0xFFFFFFFF), hy4_flash_group_bounds_256.
    seed_b = (ctypes.c_uint64 * 1)(1234567)
    pos0_b, pos0_p = make_u32_buf([0])
    grd_b, grd_p = make_u32_buf([0])
    tk_b, tk_p = make_u32_buf([4])
    invt_b, invt_p = make_f32_buf([1.0])
    nuc_b, nuc_p = make_f32_buf([1.0])
    tr_b, tr_p = make_u32_buf([0])
    cand_b, cand_p = make_u32_buf([100 + i for i in range(15 * 16)])
    tbl_b, tbl_p = make_u32_buf([0] * (15 * 16))
    atbl_b, atbl_p = make_u32_buf([1] * (15 * 16))
    conf_b, conf_p = make_f32_buf([-999.0] * (15 * 16))
    aconf_b, aconf_p = make_f32_buf([-999.0] * (15 * 16))
    ref_b, ref_p = make_f32_buf([3.0 if (i & 15) == 2 else 0.0 for i in range(15 * 256)])
    ptok_b, ptok_p = make_u32_buf([0] * 15)
    psc_b, psc_p = make_f32_buf([-1.0] * 15)
    pbt_b, pbt_p = make_u32_buf([0] * 60)
    pbs_b, pbs_p = make_f32_buf([0.0] * 60)
    w15fns["draft_q38_chain_32"](1, 1, 1, 0, ctypes.addressof(seed_b), pos0_p, grd_p, tk_p, invt_p, nuc_p, tr_p, cand_p, tbl_p, atbl_p, conf_p, aconf_p, ref_p, ptok_p, psc_p, pbt_p, pbs_p)
    assert all(0.0 < x <= 1.0 for x in list(psc_b)), list(psc_b)

    ape_b, ape_p = make_f32_buf([0.0] * (64 * 128))
    ko_b, ko_p = make_bf16_buf([0.0] * (4 * 128))
    rdy_b, rdy_p = make_u8_buf([9, 9])
    ctx_g5_b, ctx_g5_p = make_u32_buf([64])
    pool_g5_b, pool_g5_p = make_bf16_buf([1.0] * (64 * 128))
    kv_g5 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", kv_g5, 0, pool_g5_p, pt1_p, 1, 1, 1, 64, 64 * 256, 0, 0)
    w15fns["g5n_pool_key_build_128"](1, 2, 1, 0, ctypes.byref(kv_g5), seq_pad_p, ctx_g5_p, ape_p, 1, 0, 1, 2, ko_p, rdy_p)
    assert list(rdy_b) == [1, 0], list(rdy_b)

    hy_pos_b, hy_pos_p = make_u32_buf([0xFFFFFFFF, 0, 3, 4])
    hy_ctx_b, hy_ctx_p = make_u32_buf([0, 1, 4, 9])
    gp_b, gp_p = make_u32_buf([77] * 4)
    gc_b, gc_p = make_u32_buf([77] * 4)
    w15fns["hy4_flash_group_bounds_256"](1, 1, 1, 0, hy_pos_p, hy_ctx_p, gp_p, gc_p, 4, 4)
    assert list(gp_b) == [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0] and list(gc_b) == [0, 0, 1, 2], (list(gp_b), list(gc_b))

    # 5. #2761 Items 1, 2, 3: sh_gqa_shard_tiled_128_128_p invalid-seq in multi-row batch, tp_piece_stream_gather ctrl+136 reset, NULL fault topk.
    sh_pool_b, sh_pool_p = make_bf16_buf(([0.0] * 128 + [4.0] * 128) * 16)
    err_gqa_b, err_gqa_p = make_u32_buf([0] * 16)
    kv112 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv112, 0, sh_pool_p, pt1_p, 1, 1, 1, 0, err_gqa_p, 1, 0, 1)
    qg_b, qg_p = make_bf16_buf([0.25] * (2 * 2 * 128))
    ctx_g_b, ctx_g_p = make_u32_buf([4])
    rpos_g_b, rpos_g_p = make_u32_buf([3, 0xFFFFFFFF])
    send_g_b, send_g_p = make_f32_buf([-5.0] * (2 * 262))
    w15fns["sh_gqa_shard_tiled_128_128_p"](1, 1, 1, 49152, ctypes.byref(kv112), qg_p, 2, 1, seq_pad_p, ctx_g_p, rpos_g_p, 0.125, send_g_p, 2 * 262, 2, 0, 0, 16, 0, 0, 0, 16, 16 * 512, 512)
    assert err_gqa_b[0] != 0 and abs(send_g_b[257] - 4.0) < 1e-3 and abs(send_g_b[0] / 4.0 - 4.0) < 3e-2, (err_gqa_b[0], send_g_b[0], send_g_b[257])

    ctrl_sg = (ctypes.c_ubyte * 512)()
    struct.pack_into("<Q", ctrl_sg, 64, 0xDEAD)
    struct.pack_into("<Q", ctrl_sg, 136, 0)
    band_sg, band_sg_p = make_u8_buf([0] * 1024)
    out_sg, out_sg_p = make_bf16_buf([0.0] * 64)
    w15fns["tp_piece_stream_gather"](2, 2, 1, 0, band_sg_p, 256, 2, ctypes.addressof(ctrl_sg), out_sg_p, 16, 0, 8, 1000, 0, 2, 0, 1)
    assert struct.unpack_from("<Q", ctrl_sg, 136)[0] == 0

    nan_f = float("nan")
    lg_nan_b, lg_nan_p = make_f32_buf([nan_f] * 16)
    bias_z_b, bias_z_p = make_f32_buf([0.0] * 16)
    re_b, re_p = make_u32_buf([99] * 8)
    rw_b, rw_p = make_f32_buf([-1.0] * 8)
    w15fns["ling_group_topk_256"](1, 1, 1, 0, lg_nan_p, bias_z_p, 1, 16, 2, 1, 0, 16, 1.0, 0, re_p, rw_p)
    assert all(x < 16 for x in list(re_b)), list(re_b)

    lg_f32_nan_b, lg_f32_nan_p = make_f32_buf([nan_f] * 32)
    bias_bf_b, bias_bf_p = make_f32_buf([0.0] * 32)
    re16_b, re16_p = make_u32_buf([99] * 16)
    rw16_b, rw16_p = make_f32_buf([-1.0] * 16)
    gro_k3_b, gro_k3_p = make_u32_buf([0] * 400)
    rpr_k3_b, rpr_k3_p = make_u32_buf([0] * 16)
    rst_k3_b, rst_k3_p = make_u32_buf([0] * 16)
    ae_k3_b, ae_k3_p = make_u32_buf([0] * 400)
    w15fns["k3_topk_route_build_row1_256"](1, 1, 1, 0, lg_f32_nan_p, bias_bf_p, re16_p, rw16_p, 0, gro_k3_p, rpr_k3_p, rst_k3_p, ae_k3_p, 32, 1.0)

    # 6. #2763 Item 3: 0xFFFFFFFF row_pos / positions sentinels in step5_indexer_*, e55_hca_attend_shard_256, and d41_window_fold_256.
    s5_pos_b, s5_pos_p = make_u32_buf([0xFFFFFFFF])
    s5_cnt_b, s5_cnt_p = make_u32_buf([77])
    s5_reg_b, s5_reg_p = make_u32_buf([77] * 8)
    s5_sc_b, s5_sc_p = make_f32_buf([-777.0] * 8)
    w15fns["step5_indexer_topk_regions"](1, 1, 1, 0, s5_sc_p, s5_pos_p, s5_reg_p, s5_cnt_p, 1, 1, 8, 4)
    assert s5_cnt_b[0] == 0
    iq_b, iq_p = make_bf16_buf([1.0] * 128)
    iw_b, iw_p = make_f32_buf([1.0] * 4)
    sum_b, sum_p = make_u8_buf([0] * 512)
    w15fns["step5_indexer_score_regions"](1, 1, 1, 0, iq_p, iw_p, sum_p, z1_p, s5_pos_p, s5_sc_p, 1, 1, 1, 4, 8, 1.0)
    assert list(s5_sc_b) == [-777.0] * 8

    e55_rec_b, e55_rec_p = make_f32_buf([-777.0] * 600)
    e55_q_b, e55_q_p = make_bf16_buf([1.0] * 576)
    e55_wkv_b, e55_wkv_p = make_bf16_buf([1.0] * 576)
    e55_rb_b, e55_rb_p = make_u8_buf([0] * 1024)
    e55_snk_b, e55_snk_p = make_f32_buf([0.0] * 4)
    e55_srb_b, e55_srb_p = make_u32_buf([0, 0])
    w15fns["e55_hca_attend_shard_256"](1, 1, 1, 0, e55_q_p, e55_wkv_p, e55_rb_p, e55_snk_p, ctypes.byref(kv56), s5_pos_p, z1_p, e55_srb_p, z1_p, z1_p, e55_rec_p, 600, 1024, 0, 1, 1, 1, 1, 0, 16, 1152, 0.125)
    assert e55_rec_b[513] == 0.0

    d41_rec_b, d41_rec_p = make_f32_buf([-1.0e30, 3.5] + [1.25] * 512 + [-777.0] * 686)
    d41_q_b, d41_q_p = make_bf16_buf([1.0] * 576)
    d41_srb_b, d41_srb_p = make_u32_buf([0, 1])
    w15fns["d41_window_fold_256"](1, 1, 1, 0, d41_rec_p, 600, 1, d41_q_p, 576, e55_wkv_p, e55_wkv_p, s5_pos_p, z1_p, z1_p, d41_srb_p, z1_p, z1_p, 1152, 4, 4, 1, 0, 0.125, 1, 2, 0)
    assert d41_rec_b[1] == 3.5 and d41_rec_b[601] == 3.5 and d41_rec_b[514] == -777.0

    print("  PASS wave15 #2756/#2757/#2758/#2761/#2763 Q+K/odd-N bounds, ceiling block topk, draft_q38 sample prob, NULL fault, and 0xFFFFFFFF sentinel CPU-exec")
    return 22


def _test_wave16_2766_2768_and_cmetric_kernels():
    _, w16fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_proj_head_mma_128", "std_gemm_mma_bf16_128"]),
        ("skl2/kernels/linear.skl2", [
            "glm52_kv_b_key_rope_b1_32", "glm52_kv_b_value_b1_gate_32",
            "glm52_kv_b_key_rope_chain_r2", "g4_exact_split_dense_r8_b4",
        ]),
        ("skl2/kernels/recurrent.skl2", [
            "causal_conv_tiled_4_swish_bf16_pdl", "causal_conv_serial_256_4_swish_bf16_pdl",
            "qwen_gdn_conv_split_serial_4_128_pdl", "g5n_kda_wy_state_256",
            "ling_kda_prep_serial_256", "sh_delta_rule_column_128", "sh_delta_rule_chunk_16",
        ]),
        ("skl2/kernels/nemotron_h.skl2", ["nem_moe_sigmoid_group_topk_256"]),
        ("skl2/kernels/raon1.skl2", ["raon1_ple_combine_256", "raon1_ple_gelu_mul_256"]),
        ("skl2/kernels/nemotron_sigma.skl2", ["nsig_cond_input_256", "nsig_diffusion_prior_256"]),
        ("skl2/kernels/mistral4.skl2", ["draft_m4_pick_256", "m4_q_ssmax_scale_256"]),
    ])
    canary_bf = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. Branchless store_bf16_pair_tail & std_proj_head_mma_128 / std_gemm_mma_bf16_128 on aligned + 2B-unaligned + odd-N multi-row outputs.
    n_odd, k64, heads, rows = 33, 64, 2, 2
    inp_vals = [1.0 if r == 0 else 0.5 for r in range(rows) for _ in range(heads * k64)]
    w_vals = [0.25 if h == 0 else 0.5 for h in range(heads) for _ in range(n_odd * k64)]
    inp_b, inp_p = make_bf16_buf(inp_vals)
    w_b, w_p = make_bf16_buf(w_vals)
    total_out = rows * heads * n_odd
    for lead in (0, 1):
        out_b, out_p = make_bf16_buf([-777.0] * (lead + total_out + 5))
        w16fns["std_proj_head_mma_128"](1, heads, 1, 0, inp_p, w_p, out_p + lead * 2, heads, rows, k64, n_odd, k64, 0, n_odd)
        out_f = read_bf16_buf(out_b)
        assert out_f[:lead] == [canary_bf] * lead and out_f[lead + total_out:] == [canary_bf] * 5, (lead, out_f)
        for r in range(rows):
            for h in range(heads):
                base = lead + (r * heads + h) * n_odd
                exp_v = (1.0 if r == 0 else 0.5) * (0.25 if h == 0 else 0.5) * k64
                assert out_f[base:base + n_odd] == [exp_v] * n_odd, (lead, r, h, out_f[base:base + n_odd])

        gm_a_b, gm_a_p = make_bf16_buf([1.0] * k64 + [2.0] * k64)
        gm_w_b, gm_w_p = make_bf16_buf([0.5] * (n_odd * k64))
        gm_o_b, gm_o_p = make_bf16_buf([-777.0] * (lead + 2 * n_odd + 5))
        w16fns["std_gemm_mma_bf16_128"](1, 1, 1, 0, gm_w_p, gm_a_p, gm_o_p + lead * 2, 0, 0, 0, 0, 0, 0, 0, (n_odd * k64 + 7) >> 3, 0, 0, 0, 0, 2, 0, k64, n_odd, n_odd, 0)
        gm_f = read_bf16_buf(gm_o_b)
        assert gm_f[:lead] == [canary_bf] * lead and gm_f[lead:lead + n_odd] == [32.0] * n_odd
        assert gm_f[lead + n_odd:lead + 2 * n_odd] == [64.0] * n_odd and gm_f[lead + 2 * n_odd:] == [canary_bf] * 5

    # 2. #2768 Defect 3: GLM52 kv_b SMEM guards & g4_exact_split_dense_r8_b4 oversized grid_y guard.
    z_in_b, z_in_p = make_bf16_buf([1.0] * 1024)
    z_w_b, z_w_p = make_bf16_buf([1.0] * (16 * 640))
    pos0_b, pos0_p = make_u32_buf([0, 0])
    rt_b, rt_p = make_f32_buf([0.0] * 64)
    ko_b, ko_p = make_bf16_buf([-777.0] * 256)
    w16fns["glm52_kv_b_key_rope_b1_32"](1, 1, 1, 0, z_in_p, z_w_p, pos0_p, rt_p, ko_p, 320, 16, 384, 0, 0, 10.0)
    assert read_bf16_buf(ko_b) == [canary_bf] * 256
    w16fns["glm52_kv_b_value_b1_gate_32"](1, 1, 1, 0, z_in_p, z_w_p, z_in_p, ko_p, 576, 16, 576, 0, 0)
    assert read_bf16_buf(ko_b) == [canary_bf] * 256
    w16fns["glm52_kv_b_key_rope_chain_r2"](1, 1, 1, 0, z_in_p, z_w_p, pos0_p, rt_p, ko_p, 1, 2, 256, 16, 320, 0, 0, 10.0)
    assert read_bf16_buf(ko_b) == [canary_bf] * 256

    g4_w_b, g4_w_p = make_bf16_buf([0.5] * (4 * 64))
    g4_a_b, g4_a_p = make_bf16_buf([1.0] * 64)
    g4_o_b, g4_o_p = make_bf16_buf([-777.0] * 12)
    w16fns["g4_exact_split_dense_r8_b4"](1, 2, 1, 0, g4_w_p, 0, g4_a_p, g4_o_p, 0, 0, 0, 1, 64, 4, 0)
    g4_f = read_bf16_buf(g4_o_b)
    assert g4_f[:4] == [32.0] * 4 and g4_f[4:] == [canary_bf] * 8, g4_f

    # 3. #2768 Defect 4: Empty-sequence (begin == end, state_index=[0xFFFFFFFF], commit=1) guards across recurrent kernels.
    bad_si_b, bad_si_p = make_u32_buf([0xFFFFFFFF])
    empty_srb_b, empty_srb_p = make_u32_buf([3, 3])
    win_b, win_p = make_bf16_buf([-777.0] * 512)
    out_r_b, out_r_p = make_bf16_buf([-777.0] * 512)
    cw_b, cw_p = make_bf16_buf([1.0] * 1024)
    f1_b, f1_p = make_f32_buf([0.0] * 512)
    ws_b, ws_p = make_f32_buf([0.0] * 32768)

    w16fns["causal_conv_tiled_4_swish_bf16_pdl"](1, 1, 1, 0, win_p, bad_si_p, empty_srb_p, 0, z_in_p, cw_p, out_r_p, 32, 1, 1, 0)
    w16fns["causal_conv_serial_256_4_swish_bf16_pdl"](1, 1, 1, 0, win_p, bad_si_p, empty_srb_p, 0, z_in_p, cw_p, out_r_p, 32, 1, 1, 0, 0)
    w16fns["qwen_gdn_conv_split_serial_4_128_pdl"](1, 1, 1, 0, win_p, bad_si_p, empty_srb_p, 0, z_in_p, cw_p, z_in_p, f1_p, f1_p, out_r_p, out_r_p, out_r_p, f1_p, f1_p, 0, 128, 128, 1, 384, 2, 1, 1, 0)
    w16fns["g5n_kda_wy_state_256"](1, 1, 1, 0, win_p, 65536, bad_si_p, empty_srb_p, 0, ws_p, out_r_p, 1, 1, 0, 1)
    w16fns["ling_kda_prep_serial_256"](1, 1, 1, 0, win_p, bad_si_p, empty_srb_p, 0, z_in_p, cw_p, z_in_p, f1_p, f1_p, z_in_p, z_in_p, z_in_p, out_r_p, out_r_p, out_r_p, f1_p, f1_p, 0, 0, 0, 384, 128, 1, 128, 1, 0, 1, 0, -10.0)
    w16fns["sh_delta_rule_column_128"](1, 1, 1, 0, win_p, 65536, bad_si_p, empty_srb_p, 0, z_in_p, z_in_p, z_in_p, f1_p, f1_p, out_r_p, 1, 1, 1, 1, 0, 0, 0, 0)
    w16fns["sh_delta_rule_chunk_16"](1, 1, 1, 49152, win_p, 65536, bad_si_p, empty_srb_p, 0, z_in_p, z_in_p, z_in_p, f1_p, f1_p, out_r_p, 1, 1, 1, 1, 0)
    assert read_bf16_buf(win_b) == [canary_bf] * 512 and read_bf16_buf(out_r_b) == [canary_bf] * 512

    # 4. #2770 Defect 3: Nemotron group mask -inf, Raon1 PLE >256 stride loops, Nemotron-Sigma embed_dim=64 SMEM, and Mistral4 pick n_cands=1 / ssmax 0xFFFFFFFF.
    nem_lg_b, nem_lg_p = make_f32_buf([0.0, 0.0, 0.0, 0.0])
    nem_bi_b, nem_bi_p = make_f32_buf([-0.70, -0.80, -1.10, -1.20])
    nem_oi_b, nem_oi_p = make_u32_buf([99])
    nem_ow_b, nem_ow_p = make_f32_buf([-1.0])
    w16fns["nem_moe_sigmoid_group_topk_256"](1, 1, 1, 0, nem_lg_p, nem_bi_p, nem_oi_p, nem_ow_p, 1, 4, 1, 2, 1, 0, 1.0, 0, 4)
    assert nem_oi_b[0] == 0 and abs(nem_ow_b[0] - 0.5) < 1e-4, (nem_oi_b[0], nem_ow_b[0])

    ple_d = 512
    r1_pr_b, r1_pr_p = make_bf16_buf([2.0] * ple_d)
    r1_tb_b, r1_tb_p = make_bf16_buf([1.0] * ple_d)
    r1_nw_b, r1_nw_p = make_bf16_buf([1.0] * ple_d)
    r1_co_b, r1_co_p = make_bf16_buf([-777.0] * (ple_d + 4))
    w16fns["raon1_ple_combine_256"](1, 1, 1, 0, r1_pr_p, r1_tb_p, r1_nw_p, r1_co_p, 1, 1, ple_d, 1e-6, 2.0)
    r1_co_f = read_bf16_buf(r1_co_b)
    assert all(abs(x - 3.0 * (2.0 ** -0.5)) < 0.03 for x in r1_co_f[:ple_d]) and r1_co_f[ple_d:] == [canary_bf] * 4

    r1_gt_b, r1_gt_p = make_bf16_buf([1.0] * ple_d)
    r1_pa_b, r1_pa_p = make_bf16_buf([2.0] * ple_d)
    r1_go_b, r1_go_p = make_bf16_buf([-777.0] * (ple_d + 4))
    w16fns["raon1_ple_gelu_mul_256"](1, 1, 1, 0, r1_gt_p, r1_pa_p, r1_go_p, 1, 1, 0, ple_d)
    r1_go_f = read_bf16_buf(r1_go_b)
    assert all(abs(x - 1.68) < 0.05 for x in r1_go_f[:ple_d]) and r1_go_f[ple_d:] == [canary_bf] * 4

    ns_z_b, ns_z_p = make_f32_buf([1.0] * 64)
    ns_sc_b, ns_sc_p = make_f32_buf([0.5] * 64)
    ns_w_b, ns_w_p = make_bf16_buf([1.0] * (16 * 64))
    ns_oh_b, ns_oh_p = make_bf16_buf([-777.0] * 20)
    w16fns["nsig_cond_input_256"](1, 1, 1, 0, ns_z_p, ns_sc_p, ns_w_p, ns_w_p, ns_w_p, ns_oh_p, 1, 16, 64, 1, 0, 0.0)
    ns_oh_f = read_bf16_buf(ns_oh_b)
    assert all(x > 250.0 for x in ns_oh_f[:16]) and ns_oh_f[16:] == [canary_bf] * 4
    ns_lg_b, ns_lg_p = make_f32_buf([1.0] * 8 + [-777.0] * 4)
    ns_em_b, ns_em_p = make_f32_buf([0.25] * (8 * 64))
    w16fns["nsig_diffusion_prior_256"](1, 1, 1, 0, ns_lg_p, ns_z_p, ns_em_p, 1, 8, 64, 0.0)
    assert all(abs(x - (1.0 + 64 * 0.25 * (2.0 ** 0.5))) < 0.05 for x in list(ns_lg_b[:8])) and list(ns_lg_b[8:]) == [-777.0] * 4

    m4_r_b, m4_r_p = make_f32_buf([2.5])
    m4_c_b, m4_c_p = make_u32_buf([42])
    m4_it_b, m4_it_p = make_f32_buf([1.0])
    m4_ot_b, m4_ot_p = make_u32_buf([0])
    m4_os_b, m4_os_p = make_f32_buf([-1.0])
    m4_at_b, m4_at_p = make_u32_buf([0])
    m4_as_b, m4_as_p = make_f32_buf([-1.0])
    w16fns["draft_m4_pick_256"](1, 1, 1, 0, m4_r_p, m4_c_p, m4_it_p, m4_ot_p, m4_os_p, m4_at_p, m4_as_p, 0, 1)
    assert m4_ot_b[0] == 42 and abs(m4_os_b[0] - 1.0) < 1e-4 and m4_at_b[0] == 42 and m4_as_b[0] == 0.0

    m4_q_b, m4_q_p = make_bf16_buf([3.0] * 8)
    m4_s_b, m4_s_p = make_f32_buf([0.5])
    m4_b_b, m4_b_p = make_f32_buf([1.0])
    m4_p_b, m4_p_p = make_u32_buf([0xFFFFFFFF])
    w16fns["m4_q_ssmax_scale_256"](1, 1, 1, 0, m4_q_p, m4_s_p, m4_b_p, m4_p_p, 1, 1, 8)
    assert read_bf16_buf(m4_q_b) == [3.0] * 8

    print("  PASS wave16 #2766/#2768/#2770 branchless store_bf16_pair_tail, GLM52/G4/NSIG/M4 bounds, Raon1 PLE >256, Nemotron group -inf, and empty-seq CPU-exec")
    return 20


def _test_hyperconn_lanes32_col_shift():
    _, hcfns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/hyperconn.skl2", ["hc_up_mix_skinny_r1_l32", "hc_up_mix_skinny_r4_l32"]),
    ])
    streams, width, low_rank = 2, 8, 256
    up_b, up_p = make_bf16_buf([0.0] * (streams * width * low_rank))
    for kname, rows in (("hc_up_mix_skinny_r1_l32", 1), ("hc_up_mix_skinny_r4_l32", 3)):
        low_b, low_p = make_bf16_buf([0.0] * (rows * low_rank))
        norm_vals = [float(2 * (c + 1) + r * 4) for r in range(rows) for _ in range(streams) for c in range(width)]
        norm_b, norm_p = make_bf16_buf(norm_vals)
        out_b, out_p = make_bf16_buf([-777.0] * (rows * width))
        hcfns[kname](1, 1, 1, 0, up_p, low_p, norm_p, out_p, rows, streams, width, low_rank)
        got = read_bf16_buf(out_b)
        exp = [float((c + 1) + r * 2) for r in range(rows) for c in range(width)]
        assert_close(kname, got, exp, atol=5e-2, rtol=2e-2)
    print("  PASS hyperconn LANES=32 column shift (hc_up_mix_skinny_r1_l32 / r4_l32) CPU-exec")
    return 2


def _test_wave17_2771_and_kllm01_train_kernels():
    _, w17fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/minimax_m3.skl2", ["mm3_draft_logits_summary_256"]),
        ("skl2/kernels/ernie55.skl2", ["e55_flashindexer_select_128", "e55_moe_split_route_256"]),
        ("skl2/kernels/gigachat4.skl2", ["gc4_mtp_softcap_top2_256"]),
        ("skl2/train/train_elem_bwd.skl2", ["swiglu_bwd_bf16", "rope_bwd_exact", "fused_residual_rmsnorm_bwd_f32"]),
        ("skl2/train/train_loss.skl2", ["fused_chunked_vocab_ce_kl_bwd"]),
        ("skl2/train/train_optim.skl2", ["adamw_master_f32_repack_mxfp"]),
        ("skl2/train/train_moe_bwd.skl2", ["moe_combine_unpermute_bwd", "moe_expert_count_hist_256", "moe_router_bias_update_auxfree"]),
        ("skl2/train/train_attn_bwd.skl2", ["flash_mla_fwd_train", "flash_mla_bwd_dkv_dq", "recurrent_gdn_kda_bwd"]),
        ("skl2/train/train_gemm_bwd.skl2", ["mxfp8_transpose_quant_k128", "grouped_moe_bwd_dx_mxfp8", "grouped_moe_bwd_dw_splitk"]),
        ("skl2/train/train_collective.skl2", ["mesh_allreduce_sum_f32", "mesh_reduce_scatter_sum_f32"]),
    ])
    ninf = float("-inf")

    # 1. #2771 Defect 3: mm3 odd-vocab misaligned step + tail, e55 -inf masking sentinel, gc4 -inf distinct top-2.
    mm_lg_b, mm_lg_p = make_bf16_buf([0.0, 0.0, 0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0, 8.0])
    mm_cd_b, mm_cd_p = make_u32_buf([0, 1, 2, 3])
    mm_un_b, mm_un_p = make_f32_buf([0.0] * 4)
    mm_tl_b, mm_tl_p = make_f32_buf([-1.0, -1.0])
    w17fns["mm3_draft_logits_summary_256"](2, 1, 1, 0, mm_lg_p, mm_cd_p, mm_un_p, mm_tl_p, 5, 2)
    exp_t0 = math.log(math.exp(0.0) + math.exp(0.0) + math.exp(10.0))
    exp_t1 = math.log(math.exp(0.0) + math.exp(0.0) + math.exp(8.0))
    assert abs(mm_tl_b[0] - exp_t0) < 2e-3 and abs(mm_tl_b[1] - exp_t1) < 2e-3, list(mm_tl_b)

    e55_gt_b, e55_gt_p = make_f32_buf([3.0, 4.0, 2.0, 5.0])
    e55_bi_b, e55_bi_p = make_f32_buf([ninf, ninf, 0.0, ninf])
    e55_iw_b, e55_iw_p = make_f32_buf([2.5, 2.5, 2.5, 2.5])
    w17fns["e55_flashindexer_select_128"](1, 1, 1, 0, e55_gt_p, e55_bi_p, e55_iw_p, 1, 4, 2)
    assert_close("e55_flashindexer_masked", list(e55_iw_b), [0.0, 0.0, 5.0, 0.0], atol=1e-5, rtol=1e-5)

    e55_rl_b, e55_rl_p = make_f32_buf([0.0] * 8)
    e55_sc_b, e55_sc_p = make_f32_buf([1.5, 1.5, 1.5, 1.5])
    e55_re_b, e55_re_p = make_u32_buf([99, 99])
    e55_rw_b, e55_rw_p = make_f32_buf([-1.0, -1.0])
    e55_rg_b, e55_rg_p = make_u32_buf([99, 99])
    w17fns["e55_moe_split_route_256"](1, 1, 1, 0, e55_rl_p, e55_bi_p, e55_sc_p, e55_re_p, e55_rw_p, e55_rg_p, 1, 4, 2, 0, 4)
    assert list(e55_rg_b) == [2, 0xFFFFFFFF] and list(e55_re_b) == [2, 4], (list(e55_rg_b), list(e55_re_b))
    assert abs(e55_rw_b[0] - 1.5) < 1e-4 and e55_rw_b[1] == 0.0, list(e55_rw_b)

    gc_lg_b, gc_lg_p = make_bf16_buf([20.0, ninf, ninf, ninf])
    gc_ot_b, gc_ot_p = make_u32_buf([99, 99])
    gc_os_b, gc_os_p = make_f32_buf([0.0, 0.0])
    w17fns["gc4_mtp_softcap_top2_256"](1, 1, 1, 0, gc_lg_p, gc_ot_p, gc_os_p, 4, 0.0)
    assert list(gc_ot_b) == [0, 1], list(gc_ot_b)

    # 2. kLLM 0.1 Finite-Difference Verification — swiglu_bwd_bf16, rope_bwd_exact, fused_residual_rmsnorm_bwd_f32.
    gu_vals = [0.6, -1.1, 1.4, -0.3, 0.8, 1.2, -0.5, 0.9]
    dy_sw = [0.7, -0.4, 1.1, -0.8]
    gu_b, gu_p = make_bf16_buf(gu_vals)
    dysw_b, dysw_p = make_bf16_buf(dy_sw)
    dgu_b, dgu_p = make_bf16_buf([0.0] * 8)
    w17fns["swiglu_bwd_bf16"](1, 1, 1, 0, gu_p, dysw_p, dgu_p, 1, 4)
    got_dgu = read_bf16_buf(dgu_b)
    gu_bf = read_bf16_buf(gu_b)
    dysw_bf = read_bf16_buf(dysw_b)
    def _sw_loss(vec):
        s = 0.0
        for c in range(4):
            g, u = vec[c], vec[4 + c]
            sig = 1.0 / (1.0 + math.exp(-g))
            s += (g * sig * u) * dysw_bf[c]
        return s
    eps_fd = 1e-5
    exp_dgu = [(_sw_loss(gu_bf[:k] + [gu_bf[k] + eps_fd] + gu_bf[k + 1:]) - _sw_loss(gu_bf[:k] + [gu_bf[k] - eps_fd] + gu_bf[k + 1:])) / (2 * eps_fd) for k in range(8)]
    assert_close("swiglu_bwd_bf16", got_dgu, exp_dgu, atol=2.5e-2, rtol=2.5e-2)

    rp_dy = [1.25, -0.75, 0.5, 1.5]
    rp_dy_b, rp_dy_p = make_bf16_buf(rp_dy)
    rp_pos_b, rp_pos_p = make_u32_buf([7])
    rp_fr_b, rp_fr_p = make_f32_buf([0.1, 0.03])
    rp_dx_b, rp_dx_p = make_bf16_buf([0.0] * 4)
    w17fns["rope_bwd_exact"](1, 1, 1, 0, rp_dy_p, rp_pos_p, rp_fr_p, rp_dx_p, 1, 1, 4)
    got_rpdx = read_bf16_buf(rp_dx_b)
    exp_rpdx = []
    for pr in range(2):
        ang = 7.0 * [0.1, 0.03][pr]
        sn, cs = math.sin(ang), math.cos(ang)
        y0, y1 = read_bf16_buf(rp_dy_b)[2 * pr], read_bf16_buf(rp_dy_b)[2 * pr + 1]
        exp_rpdx.extend([y0 * cs + y1 * sn, -y0 * sn + y1 * cs])
    assert_close("rope_bwd_exact", got_rpdx, exp_rpdx, atol=2e-2, rtol=2e-2)

    rng = random.Random(20261208)
    rm_rows, rm_dim, rm_eps = 2, 8, 1e-5
    rm_x = [rng.uniform(-1.5, 1.5) for _ in range(rm_rows * rm_dim)]
    rm_g = [rng.uniform(0.3, 1.7) for _ in range(rm_dim)]
    rm_dy = [rng.uniform(-1.0, 1.0) for _ in range(rm_rows * rm_dim)]
    rm_dr = [rng.uniform(-0.5, 0.5) for _ in range(rm_rows * rm_dim)]
    xb, xp = make_f32_buf(rm_x); gb, gp = make_f32_buf(rm_g)
    dyb, dyp = make_f32_buf(rm_dy); drb, drp = make_f32_buf(rm_dr)
    dxb, dxp = make_f32_buf([0.0] * (rm_rows * rm_dim))
    dgb, dgp = make_f32_buf([0.0] * rm_dim)
    w17fns["fused_residual_rmsnorm_bwd_f32"](rm_rows, 1, 1, 0, xp, gp, dyp, drp, dxp, dgp, rm_rows, rm_dim, rm_eps)
    def _rms_obj(xv, gv):
        tot = 0.0
        for r in range(rm_rows):
            sl = xv[r * rm_dim:(r + 1) * rm_dim]
            rs = 1.0 / math.sqrt(sum(v * v for v in sl) / rm_dim + rm_eps)
            for c in range(rm_dim):
                tot += (sl[c] * rs * gv[c]) * rm_dy[r * rm_dim + c] + sl[c] * rm_dr[r * rm_dim + c]
        return tot
    fd_dx = [(_rms_obj(rm_x[:i] + [rm_x[i] + eps_fd] + rm_x[i + 1:], rm_g) - _rms_obj(rm_x[:i] + [rm_x[i] - eps_fd] + rm_x[i + 1:], rm_g)) / (2 * eps_fd) for i in range(len(rm_x))]
    fd_dg = [(_rms_obj(rm_x, rm_g[:i] + [rm_g[i] + eps_fd] + rm_g[i + 1:]) - _rms_obj(rm_x, rm_g[:i] + [rm_g[i] - eps_fd] + rm_g[i + 1:])) / (2 * eps_fd) for i in range(rm_dim)]
    assert_close("rmsnorm_bwd_dx", list(dxb), fd_dx, atol=2e-4, rtol=2e-4)
    assert_close("rmsnorm_bwd_dgamma", list(dgb), fd_dg, atol=2e-4, rtol=2e-4)

    # 3. fused_chunked_vocab_ce_kl_bwd against f64 central finite differences.
    ce_rows, ce_v, ce_tk = 2, 11, 3
    ce_z = [rng.uniform(-2.0, 2.0) for _ in range(ce_rows * ce_v)]
    ce_tgt = [3, 8]
    ce_ti = [1, 3, 9, 0, 5, 8]
    ce_tp = [0.2, 0.5, 0.3, 0.25, 0.25, 0.5]
    a_ce, a_kl, g_sc = 0.7, 0.3, 0.5
    zb, zp = make_f32_buf(ce_z); tb, tp = make_u32_buf(ce_tgt)
    tib, tip = make_u32_buf(ce_ti); tpb, tpp = make_f32_buf(ce_tp)
    dzb, dzp = make_f32_buf([0.0] * (ce_rows * ce_v)); lb, lp = make_f32_buf([0.0] * ce_rows)
    w17fns["fused_chunked_vocab_ce_kl_bwd"](ce_rows, 1, 1, 0, zp, tp, tip, tpp, dzp, lp, ce_rows, ce_v, ce_tk, a_ce, a_kl, g_sc)
    def _ce_kl_row(zv, r):
        mx = max(zv)
        lse = mx + math.log(sum(math.exp(x - mx) for x in zv))
        ce = a_ce * (lse - zv[ce_tgt[r]])
        kl = sum(ce_tp[r * ce_tk + m] * (math.log(ce_tp[r * ce_tk + m]) - (zv[ce_ti[r * ce_tk + m]] - lse)) for m in range(ce_tk))
        return ce + a_kl * kl
    exp_losses = [_ce_kl_row(ce_z[r * ce_v:(r + 1) * ce_v], r) for r in range(ce_rows)]
    assert_close("vocab_ce_kl_loss", list(lb), exp_losses, atol=2e-4, rtol=2e-4)
    def _ce_kl_tot(zv):
        return g_sc * sum(_ce_kl_row(zv[r * ce_v:(r + 1) * ce_v], r) for r in range(ce_rows))
    fd_dz = [(_ce_kl_tot(ce_z[:i] + [ce_z[i] + eps_fd] + ce_z[i + 1:]) - _ce_kl_tot(ce_z[:i] + [ce_z[i] - eps_fd] + ce_z[i + 1:])) / (2 * eps_fd) for i in range(len(ce_z))]
    assert_close("vocab_ce_kl_dlogits", list(dzb), fd_dz, atol=2e-4, rtol=2e-4)

    # 4. adamw_master_f32_repack_mxfp (repack_mode=1 MXFP8 & repack_mode=2 MXFP4 cvt_f32x4_e2m1x4).
    aw_n = 32
    aw_w0 = [rng.uniform(-1.8, 1.8) for _ in range(aw_n)]
    aw_g = [rng.uniform(-0.5, 0.5) for _ in range(aw_n)]
    aw_m0 = [rng.uniform(-0.1, 0.1) for _ in range(aw_n)]
    aw_v0 = [rng.uniform(0.01, 0.2) for _ in range(aw_n)]
    lr, b1, b2, bc1i, bc2i, aeps, wd, gsc = 1e-2, 0.9, 0.95, 1.0 / (1.0 - 0.9), 1.0 / (1.0 - 0.95), 1e-8, 0.1, 0.5
    exp_w = []
    for i in range(aw_n):
        gi = aw_g[i] * gsc
        mn = b1 * aw_m0[i] + (1.0 - b1) * gi
        vn = b2 * aw_v0[i] + (1.0 - b2) * gi * gi
        exp_w.append(aw_w0[i] * (1.0 - lr * wd) - lr * (mn * bc1i) / (math.sqrt(vn * bc2i) + aeps))
    e2m1_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    for rmode in (1, 2):
        wb, wp = make_f32_buf(aw_w0); grb, grp = make_f32_buf(aw_g)
        mb, mp = make_f32_buf(aw_m0); vb, vp = make_f32_buf(aw_v0)
        cb, cp = make_u8_buf([0] * 32); sb, sp = make_u8_buf([0] * 4)
        w17fns["adamw_master_f32_repack_mxfp"](1, 1, 1, 0, wp, grp, mp, vp, cp, sp, aw_n, lr, b1, b2, bc1i, bc2i, aeps, wd, gsc, rmode)
        assert_close(f"adamw_master_mode{rmode}", list(wb), exp_w, atol=1e-5, rtol=1e-5)
        sc_f = 0.0 if sb[0] == 255 else (struct.unpack("<f", struct.pack("<I", 0x00400000))[0] if sb[0] == 0 else math.ldexp(1.0, int(sb[0]) - 127))
        if rmode == 1:
            deq = [e4m3_u8_to_f32(cb[i]) * sc_f for i in range(aw_n)]
            assert_close("adamw_repack_mxfp8", deq, exp_w, atol=0.15, rtol=0.15)
        else:
            deq4 = [e2m1_lut[(cb[i >> 1] >> (4 * (i & 1))) & 0xF] * sc_f for i in range(aw_n)]
            assert_close("adamw_repack_mxfp4", deq4, exp_w, atol=0.45, rtol=0.35)

    # 5. moe_combine_unpermute_bwd (REDG.BF16x2) + moe_expert_count_hist_256 + moe_router_bias_update_auxfree.
    mc_toks, mc_tk, mc_h, mc_slots = 2, 2, 8, 3
    mc_dy_b, mc_dy_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(mc_toks * mc_h)])
    mc_xe_b, mc_xe_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(mc_slots * mc_h)])
    mc_rs = [0, 1, 1, 0xFFFFFFFF]
    mc_rw = [0.6, 0.4, 0.75, 0.0]
    rs_b, rs_p = make_u32_buf(mc_rs); rw_b, rw_p = make_f32_buf(mc_rw)
    dxe_b, dxe_p = make_bf16_buf([0.0] * (mc_slots * mc_h))
    drw_b, drw_p = make_f32_buf([-9.0] * (mc_toks * mc_tk))
    w17fns["moe_combine_unpermute_bwd"](mc_toks * mc_tk, 1, 1, 0, mc_dy_p, mc_xe_p, rs_p, rw_p, dxe_p, drw_p, mc_toks, mc_tk, mc_h, mc_slots)
    dy_f, xe_f = read_bf16_buf(mc_dy_b), read_bf16_buf(mc_xe_b)
    exp_drw = [0.0 if mc_rs[r] == 0xFFFFFFFF else sum(dy_f[(r // mc_tk) * mc_h + c] * xe_f[mc_rs[r] * mc_h + c] for c in range(mc_h)) for r in range(4)]
    exp_dxe = [0.0] * (mc_slots * mc_h)
    for r in range(4):
        if mc_rs[r] != 0xFFFFFFFF:
            for c in range(mc_h):
                exp_dxe[mc_rs[r] * mc_h + c] += mc_rw[r] * dy_f[(r // mc_tk) * mc_h + c]
    assert_close("moe_combine_droute_wt", list(drw_b), exp_drw, atol=1e-4, rtol=1e-4)
    assert_close("moe_combine_dx_exp", read_bf16_buf(dxe_b), exp_dxe, atol=2.5e-2, rtol=2.5e-2)

    rg_h_b, rg_h_p = make_u32_buf([0, 0, 0, 2, 0xFFFFFFFF, 1])
    ec_b, ec_p = make_u32_buf([0, 0, 0, 0])
    bi_b, bi_p = make_f32_buf([0.0, 0.0, 0.0, 0.01])
    w17fns["moe_expert_count_hist_256"](1, 1, 1, 0, rg_h_p, ec_p, 6, 4)
    assert list(ec_b) == [3, 1, 1, 0], list(ec_b)
    w17fns["moe_router_bias_update_auxfree"](1, 1, 1, 0, ec_p, bi_p, 4, 4, 0.05, 0.04)
    assert list(ec_b) == [0, 0, 0, 0]
    assert_close("moe_router_bias_auxfree", list(bi_b), [-0.04, 0.0, 0.0, 0.04], atol=1e-6, rtol=1e-6)

    # 6. flash_mla_fwd_train + flash_mla_bwd_dkv_dq (GQA heads=4, kv_heads=2, causal=1) against f64 central finite differences.
    sq, skv, nh, nkvh, hd = 3, 3, 4, 2, 64
    asc = 1.0 / math.sqrt(hd)
    aq = [rng.uniform(-0.6, 0.6) for _ in range(sq * nh * hd)]
    ak = [rng.uniform(-0.6, 0.6) for _ in range(skv * nkvh * hd)]
    av = [rng.uniform(-0.6, 0.6) for _ in range(skv * nkvh * hd)]
    ado = [rng.uniform(-0.5, 0.5) for _ in range(sq * nh * hd)]
    qb, qp = make_f32_buf(aq); kb, kp = make_f32_buf(ak); vbf, vp_a = make_f32_buf(av); dob, dop = make_f32_buf(ado)
    ob, op_a = make_f32_buf([0.0] * len(aq)); lseb, lsep = make_f32_buf([0.0] * (sq * nh))
    dqb, dqp = make_f32_buf([0.0] * len(aq)); dkb, dkp = make_f32_buf([0.0] * len(ak)); dvb, dvp = make_f32_buf([0.0] * len(av))
    w17fns["flash_mla_fwd_train"](sq, nh, 1, 0, qp, kp, vp_a, op_a, lsep, sq, skv, nh, nkvh, asc, 1)
    w17fns["flash_mla_bwd_dkv_dq"](sq, nh, 1, 0, qp, kp, vp_a, op_a, lsep, dop, dqp, dkp, dvp, sq, skv, nh, nkvh, asc, 1)
    def _attn_obj(qv, kv, vv):
        tot = 0.0
        for qi in range(sq):
            for h in range(nh):
                kvh = h // (nh // nkvh)
                qvec = qv[(qi * nh + h) * hd:(qi * nh + h + 1) * hd]
                scs = [sum(qvec[d] * kv[(kj * nkvh + kvh) * hd + d] for d in range(hd)) * asc for kj in range(qi + 1)]
                mx = max(scs)
                ex = [math.exp(s - mx) for s in scs]
                sm = sum(ex)
                for d in range(hd):
                    od = sum(ex[kj] * vv[(kj * nkvh + kvh) * hd + d] for kj in range(qi + 1)) / sm
                    tot += od * ado[(qi * nh + h) * hd + d]
        return tot
    for idx_chk in (0, 17, 131, len(aq) - 1):
        fd = (_attn_obj(aq[:idx_chk] + [aq[idx_chk] + eps_fd] + aq[idx_chk + 1:], ak, av) - _attn_obj(aq[:idx_chk] + [aq[idx_chk] - eps_fd] + aq[idx_chk + 1:], ak, av)) / (2 * eps_fd)
        assert abs(dqb[idx_chk] - fd) < 3e-4, (idx_chk, dqb[idx_chk], fd)
    for idx_chk in (0, 33, 95, len(ak) - 1):
        fdk = (_attn_obj(aq, ak[:idx_chk] + [ak[idx_chk] + eps_fd] + ak[idx_chk + 1:], av) - _attn_obj(aq, ak[:idx_chk] + [ak[idx_chk] - eps_fd] + ak[idx_chk + 1:], av)) / (2 * eps_fd)
        fdv = (_attn_obj(aq, ak, av[:idx_chk] + [av[idx_chk] + eps_fd] + av[idx_chk + 1:]) - _attn_obj(aq, ak, av[:idx_chk] + [av[idx_chk] - eps_fd] + av[idx_chk + 1:])) / (2 * eps_fd)
        assert abs(dkb[idx_chk] - fdk) < 3e-4 and abs(dvb[idx_chk] - fdv) < 3e-4, (idx_chk, dkb[idx_chk], fdk, dvb[idx_chk], fdv)

    # 7. recurrent_gdn_kda_bwd against f64 central finite differences across q, k, v, g.
    gbh, gseq, gdv = 2, 4, 3
    gq = [rng.uniform(-0.5, 0.5) for _ in range(gbh * gseq * 32)]
    gk = [rng.uniform(-0.5, 0.5) for _ in range(gbh * gseq * 32)]
    gv = [rng.uniform(-0.5, 0.5) for _ in range(gbh * gseq * gdv)]
    gg = [rng.uniform(0.3, 0.95) for _ in range(gbh * gseq)]
    gdo = [rng.uniform(-0.5, 0.5) for _ in range(gbh * gseq * gdv)]
    gqb, gqp = make_f32_buf(gq); gkb, gkp = make_f32_buf(gk); gvb, gvp = make_f32_buf(gv)
    ggb, ggp = make_f32_buf(gg); gdob, gdop = make_f32_buf(gdo)
    gsbb, gsbp = make_f32_buf([0.0] * (gbh * gdv * gseq * 32))
    gdqb, gdqp = make_f32_buf([0.0] * len(gq)); gdkb, gdkp = make_f32_buf([0.0] * len(gk))
    gdvb, gdvp = make_f32_buf([0.0] * len(gv)); gdgb, gdgp = make_f32_buf([0.0] * len(gg))
    w17fns["recurrent_gdn_kda_bwd"](gbh, gdv, 1, 0, gqp, gkp, gvp, ggp, gdop, gsbp, gdqp, gdkp, gdvp, gdgp, gbh, gseq, gdv)
    def _gdn_obj(qv, kv, vv, gv_g):
        tot = 0.0
        for bh in range(gbh):
            st = [[0.0] * gdv for _ in range(32)]
            for t in range(gseq):
                bt = bh * gseq + t
                gt = gv_g[bt]
                for i in range(32):
                    kt = kv[bt * 32 + i]
                    qt = qv[bt * 32 + i]
                    for j in range(gdv):
                        st[i][j] = gt * st[i][j] + kt * vv[bt * gdv + j]
                        tot += st[i][j] * qt * gdo[bt * gdv + j]
        return tot
    fd_gdg = [(_gdn_obj(gq, gk, gv, gg[:i] + [gg[i] + eps_fd] + gg[i + 1:]) - _gdn_obj(gq, gk, gv, gg[:i] + [gg[i] - eps_fd] + gg[i + 1:])) / (2 * eps_fd) for i in range(len(gg))]
    fd_gdv = [(_gdn_obj(gq, gk, gv[:i] + [gv[i] + eps_fd] + gv[i + 1:], gg) - _gdn_obj(gq, gk, gv[:i] + [gv[i] - eps_fd] + gv[i + 1:], gg)) / (2 * eps_fd) for i in range(len(gv))]
    assert_close("gdn_kda_dg", list(gdgb), fd_gdg, atol=2e-4, rtol=2e-4)
    assert_close("gdn_kda_dv", list(gdvb), fd_gdv, atol=2e-4, rtol=2e-4)
    for idx_chk in (0, 15, 77, len(gq) - 1):
        fdq = (_gdn_obj(gq[:idx_chk] + [gq[idx_chk] + eps_fd] + gq[idx_chk + 1:], gk, gv, gg) - _gdn_obj(gq[:idx_chk] + [gq[idx_chk] - eps_fd] + gq[idx_chk + 1:], gk, gv, gg)) / (2 * eps_fd)
        fdk = (_gdn_obj(gq, gk[:idx_chk] + [gk[idx_chk] + eps_fd] + gk[idx_chk + 1:], gv, gg) - _gdn_obj(gq, gk[:idx_chk] + [gk[idx_chk] - eps_fd] + gk[idx_chk + 1:], gv, gg)) / (2 * eps_fd)
        assert abs(gdqb[idx_chk] - fdq) < 2e-4 and abs(gdkb[idx_chk] - fdk) < 2e-4, (idx_chk, gdqb[idx_chk], fdq, gdkb[idx_chk], fdk)

    # 8. mxfp8_transpose_quant_k128 + grouped_moe_bwd_dx_mxfp8 + grouped_moe_bwd_dw_splitk (SM121 qmma_mxf8_e4m3 + split-K redg_add_f32).
    tm_m, tm_n = 32, 32
    tm_src = [float(((r + 1) * (c + 2)) % 11 - 5) * 0.25 for r in range(tm_m) for c in range(tm_n)]
    tsrc_b, tsrc_p = make_f32_buf(tm_src)
    tdc_b, tdc_p = make_u8_buf([0] * (tm_n * tm_m))
    tds_b, tds_p = make_u8_buf([0] * tm_n)
    w17fns["mxfp8_transpose_quant_k128"](1, 1, 1, 0, tsrc_p, tdc_p, tds_p, tm_m, tm_n, 0x12345678, 0x9ABCDEF0)
    for c in range(tm_n):
        sc_f = math.ldexp(1.0, int(tds_b[c]) - 127)
        for r in range(tm_m):
            got_v = e4m3_u8_to_f32(tdc_b[c * tm_m + r]) * sc_f
            assert abs(got_v - tm_src[r * tm_n + c]) < 0.2, (r, c, got_v, tm_src[r * tm_n + c])

    # Exact representable E4M3 values (0.5, -0.5, 1.0, 0.25) with UE8M0=127 (scale=1.0) so QMMA product is exact!
    gm_toks, gm_n, gm_k = 16, 32, 8
    dy_ex = [0.5 if ((m + n) % 3 == 0) else -0.25 for m in range(gm_toks) for n in range(gm_n)]
    wt_ex = [1.0 if ((k + n) % 2 == 0) else -0.5 for k in range(gm_k) for n in range(gm_n)]
    dyc_b, dyc_p = make_u8_buf([f32_to_e4m3_u8(v) for v in dy_ex])
    dys_b, dys_p = make_u8_buf([127] * gm_toks)
    wtc_b, wtc_p = make_u8_buf([f32_to_e4m3_u8(v) for v in wt_ex])
    wts_b, wts_p = make_u8_buf([127] * gm_k)
    goff_b, goff_p = make_u32_buf([0, gm_toks])
    dx_o_b, dx_o_p = make_f32_buf([0.0] * (gm_toks * gm_k))
    w17fns["grouped_moe_bwd_dx_mxfp8"](1, 1, 1, 0, dyc_p, dys_p, wtc_p, wts_p, goff_p, dx_o_p, 1, gm_n, gm_k, gm_toks)
    exp_dx = [sum(dy_ex[m * gm_n + n] * wt_ex[k * gm_n + n] for n in range(gm_n)) for m in range(gm_toks) for k in range(gm_k)]
    assert_close("grouped_moe_bwd_dx_mxfp8", list(dx_o_b), exp_dx, atol=1e-5, rtol=1e-5)

    dw_n, dw_k, dw_m, spk = 16, 8, 64, 2
    dyt_ex = [0.5 if ((n + m) % 3 == 0) else -0.25 for n in range(dw_n) for m in range(dw_m)]
    xt_ex = [1.0 if ((k + m) % 2 == 0) else -0.5 for k in range(dw_k) for m in range(dw_m)]
    dytc_b, dytc_p = make_u8_buf([f32_to_e4m3_u8(v) for v in dyt_ex])
    dyts_b, dyts_p = make_u8_buf([127] * (dw_n * 2))
    xtc_b, xtc_p = make_u8_buf([f32_to_e4m3_u8(v) for v in xt_ex])
    xts_b, xts_p = make_u8_buf([127] * (dw_k * 2))
    dwo_b, dwo_p = make_f32_buf([0.0] * (dw_n * dw_k))
    w17fns["grouped_moe_bwd_dw_splitk"](1, 1, spk, 0, dytc_p, dyts_p, xtc_p, xts_p, dwo_p, 1, dw_n, dw_k, dw_m, spk)
    exp_dw = [sum(dyt_ex[n * dw_m + m] * xt_ex[k * dw_m + m] for m in range(dw_m)) for n in range(dw_n) for k in range(dw_k)]
    assert_close("grouped_moe_bwd_dw_splitk", list(dwo_b), exp_dw, atol=1e-5, rtol=1e-5)

    # 9. Bit-identical deterministic IEEE-754 f32 collectives (non-associative order sensitivity test!).
    p0_b, p0_p = make_f32_buf([1.0e8, 3.0, 10.0, -5.0])
    p1_b, p1_p = make_f32_buf([-1.0e8, 4.0, 20.0, 1.0e8])
    p2_b, p2_p = make_f32_buf([1.0, 5.0, 30.0, -1.0e8])
    p3_b, p3_p = make_f32_buf([0.5, 6.0, 40.0, 0.25])
    peers_blob = (ctypes.c_uint8 * 128)()
    struct.pack_into("<4Q", peers_blob, 0, p0_p, p1_p, p2_p, p3_p)
    ar_b, ar_p = make_f32_buf([0.0] * 4)
    w17fns["mesh_allreduce_sum_f32"](1, 1, 1, 0, ctypes.byref(peers_blob), ar_p, 4, 4)
    # Note: ((1e8 + -1e8) + 1.0) + 0.5 == 1.5 in f32, whereas 1e8 + (-1e8 + (1.0 + 0.5)) == 0.0 in f32!
    assert ar_b[0] == 1.5 and ar_b[1] == 18.0 and ar_b[2] == 100.0, list(ar_b)
    rs_out_b, rs_out_p = make_f32_buf([0.0] * 2)
    w17fns["mesh_reduce_scatter_sum_f32"](1, 1, 1, 0, ctypes.byref(peers_blob), rs_out_p, 2, 4, 0)
    assert list(rs_out_b) == [1.5, 18.0], list(rs_out_b)

    print("  PASS wave17 #2771 mm3/e55/gc4 regressions + kLLM 0.1 skl2/train finite-difference & bit-deterministic collective CPU-exec")
    return 19


def _test_wave18_moe_gemm_and_gqa_kernels():
    _, w18fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/moe_mma.skl2", ["glm52_moe_mma_w2_k128_bf16_m64", "glm52_moe_mma_w2_k128_fp8_m64"]),
        ("skl2/kernels/mma_gemm.skl2", ["hy4_multi_linear_fp8_128x128"]),
    ])
    canary_v = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. glm52_moe_mma_w2_k128_{bf16,fp8}_m64 hoisted outer-i/inner-j epilogue with tail cur_rl=10 (8 < 10 < 16) + canary rows.
    hid, k128, rows_act, rows_tot = 128, 128, 10, 14
    gro_b, gro_p = make_u32_buf([0, rows_act])
    tp_b, tp_p = make_u32_buf([0, 1])

    w2_bf_b, w2_bf_p = make_bf16_buf([0.5] * (hid * k128))
    in_bf_b, in_bf_p = make_bf16_buf([1.0 if r < rows_act else 9.0 for r in range(rows_tot) for _ in range(k128)])
    out_bf_b, out_bf_p = make_bf16_buf([-777.0] * (rows_tot * hid))
    w18fns["glm52_moe_mma_w2_k128_bf16_m64"](1, 1, 1, 49152, w2_bf_p, in_bf_p, gro_p, tp_p, out_bf_p, 0, 1, 0, hid, 1)
    got_bf = read_bf16_buf(out_bf_b)
    assert got_bf[:rows_act * hid] == [64.0] * (rows_act * hid), got_bf[:16]
    assert got_bf[rows_act * hid:] == [canary_v] * ((rows_tot - rows_act) * hid), got_bf[rows_act * hid:rows_act * hid + 16]

    w2_fp8_b, w2_fp8_p = make_u8_buf([f32_to_e4m3_u8(0.5)] * (hid * k128))
    s2_fp8_b, s2_fp8_p = make_f32_buf([0.25 if (c & 1) == 0 else 0.5 for c in range(hid)])
    out_fp8_b, out_fp8_p = make_bf16_buf([-777.0] * (rows_tot * hid))
    w18fns["glm52_moe_mma_w2_k128_fp8_m64"](1, 1, 1, 65536, w2_fp8_p, s2_fp8_p, in_bf_p, gro_p, tp_p, out_fp8_p, 0, 1, 0, hid, 1)
    got_fp8 = read_bf16_buf(out_fp8_b)
    exp_row = [16.0 if (c & 1) == 0 else 32.0 for c in range(hid)]
    assert got_fp8[:rows_act * hid] == exp_row * rows_act, got_fp8[:16]
    assert got_fp8[rows_act * hid:] == [canary_v] * ((rows_tot - rows_act) * hid)

    # 2. hy4_multi_linear_fp8_128x128 (254-reg ceiling + hy4_mlin_store_bf16 hoisted row pointers) on rows=10, odd n_dim=13.
    n_ml, r_ml = 13, 10
    w_ml_b, w_ml_p = make_u8_buf([0x38] * (n_ml * k128))
    s_ml_b, s_ml_p = make_f32_buf([0.5] * n_ml)
    a_ml_b, a_ml_p = make_bf16_buf([1.0] * (r_ml * k128))
    o_ml_b, o_ml_p = make_bf16_buf([-777.0] * (r_ml * n_ml + 8))
    args_ml128 = (ctypes.c_ubyte * 136)()
    struct.pack_into("<QQQQ", args_ml128, 0, w_ml_p, 0, 0, 0)
    struct.pack_into("<QQQQ", args_ml128, 32, s_ml_p, 0, 0, 0)
    struct.pack_into("<QQQQ", args_ml128, 64, o_ml_p, 0, 0, 0)
    struct.pack_into("<IIII", args_ml128, 96, n_ml, 0, 0, 0)
    struct.pack_into("<IIIIII", args_ml128, 112, 0, 1, 1, 1, 1, 1)
    w18fns["hy4_multi_linear_fp8_128x128"](1, 1, 1, 49152, ctypes.byref(args_ml128), a_ml_p, r_ml, k128)
    got_ml = read_bf16_buf(o_ml_b)
    assert got_ml[:r_ml * n_ml] == [64.0] * (r_ml * n_ml) and got_ml[r_ml * n_ml:] == [canary_v] * 8

    print("  PASS wave18 glm52_moe_mma_w2_k128_{bf16,fp8}_m64 + hy4_multi_linear_fp8_128x128 hoisted epilogue CPU-exec")
    return 3


def _test_wave19_q16_prefill_and_delta_chunk_kernels():
    _, w19fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/attention.skl2", ["sh_attn_latent_prefill_q16_dense", "sh_attn_latent_prefill_q16_sparse"]),
        ("skl2/kernels/recurrent.skl2", ["sh_delta_rule_chunk_16", "sh_delta_rule_chunk_32", "sh_delta_rule_column_128"]),
    ])
    canary_v = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. sh_attn_latent_prefill_q16_{dense,sparse}: exercises sh_q16_load_q_side half=0 (latent) & half=1 (latent+RoPE)
    #    plus hoisted epilogue with partial rows=3 (<4) leaving row 3 untouched at canary -777.0.
    n_keys = 40
    kv_vals = []
    for pos in range(n_keys):
        if pos < 32:
            kv_vals.extend([2.0] * 512 + [0.5] * 64)
        else:
            kv_vals.extend([10.0] * 512 + [-0.5] * 64)
    kv_b, kv_p = make_bf16_buf(kv_vals)
    pt0_b, pt0_p = make_u32_buf([0])
    err_b, err_p = make_u32_buf([0] * 16)
    kv_blob56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", kv_blob56, 0, kv_p, pt0_p, 1, 1, 1, 0, err_p, 1, 0, 1)

    qlat_b, qlat_p = make_bf16_buf([0.0] * (4 * 4 * 512))
    q_rope_rows = [1.0, -1.0, 0.0, 0.0]
    qrop_b, qrop_p = make_bf16_buf([s for s in q_rope_rows for _ in range(4 * 64)])
    seq3_b, seq3_p = make_u32_buf([0, 0, 0, 0])
    rpos3_b, rpos3_p = make_u32_buf([35, 37, 39, 39])

    od_b, od_p = make_bf16_buf([-777.0] * (4 * 4 * 512))
    w19fns["sh_attn_latent_prefill_q16_dense"](1, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(kv_blob56), seq3_p, rpos3_p, 1.0 / 32.0, od_p, 3, 0, 0, 0, 0, 0, 128, 128 * 1152, 1152)
    od_f = read_bf16_buf(od_b)
    for r, (s_r, n1) in enumerate(((1.0, 4), (-1.0, 6), (0.0, 8))):
        w0, w1 = 32.0 * math.exp(s_r), float(n1) * math.exp(-s_r)
        exp_v = (w0 * 2.0 + w1 * 10.0) / (w0 + w1)
        assert_close(f"w19_q16_dense_rope_r{r}", od_f[r * 2048:(r + 1) * 2048:32], [exp_v] * 64, atol=3e-2, rtol=2e-2)
    assert od_f[3 * 2048:] == [canary_v] * 2048

    upos_b, upos_p = make_u32_buf(list(range(n_keys)))
    umsk_b, umsk_p = make_u8_buf([0x07] * 32 + [0x05] * 8)
    ucnt_b, ucnt_p = make_u32_buf([n_keys])
    os_b, os_p = make_bf16_buf([-777.0] * (4 * 4 * 512))
    w19fns["sh_attn_latent_prefill_q16_sparse"](1, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(kv_blob56), seq3_p, rpos3_p, 1.0 / 32.0, os_p, 3, 0, upos_p, umsk_p, ucnt_p, n_keys, 128, 128 * 1152, 1152)
    os_f = read_bf16_buf(os_b)
    for r, (s_r, n1) in enumerate(((1.0, 4), (-1.0, 0), (0.0, 8))):
        w0, w1 = 32.0 * math.exp(s_r), float(n1) * math.exp(-s_r)
        exp_v = (w0 * 2.0 + w1 * 10.0) / (w0 + w1)
        assert_close(f"w19_q16_sparse_rope_r{r}", os_f[r * 2048:(r + 1) * 2048:32], [exp_v] * 64, atol=3e-2, rtol=2e-2)
    assert os_f[3 * 2048:] == [canary_v] * 2048

    # 2. sh_delta_rule_chunk_16 & sh_delta_rule_chunk_32 (prefetched SMEM operands) vs sh_delta_rule_column_128 across 22 rows.
    rng = random.Random(2019)
    n_rows = 22
    st_init = [rng.uniform(-0.07, 0.07) for _ in range(128 * 128)]
    sp16_b, sp16_p = make_f32_buf(st_init)
    sp32_b, sp32_p = make_f32_buf(st_init)
    spref_b, spref_p = make_f32_buf(st_init)
    si_b, si_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0])
    src_b, src_p = make_u32_buf([n_rows])
    q_b, q_p = make_bf16_buf([rng.uniform(-0.45, 0.45) for _ in range(n_rows * 128)])
    k_b, k_p = make_bf16_buf([rng.uniform(-0.45, 0.45) for _ in range(n_rows * 128)])
    v_b, v_p = make_bf16_buf([rng.uniform(-0.45, 0.45) for _ in range(n_rows * 128)])
    fg_b, fg_p = make_f32_buf([rng.uniform(0.84, 0.98) for _ in range(n_rows * 128)])
    wg_b, wg_p = make_f32_buf([rng.uniform(0.05, 0.30) for _ in range(n_rows)])
    o16_b, o16_p = make_bf16_buf([0.0] * (n_rows * 128))
    o32_b, o32_p = make_bf16_buf([0.0] * (n_rows * 128))
    oref_b, oref_p = make_bf16_buf([0.0] * (n_rows * 128))
    w19fns["sh_delta_rule_chunk_16"](1, 1, 8, 65536, sp16_p, 65536, si_p, srb_p, src_p, q_p, k_p, v_p, fg_p, wg_p, o16_p, 1, 1, 1, 1, 0)
    w19fns["sh_delta_rule_chunk_32"](1, 1, 4, 65536, sp32_p, 65536, si_p, srb_p, src_p, q_p, k_p, v_p, fg_p, wg_p, o32_p, 1, 1, 1, 1, 0)
    w19fns["sh_delta_rule_column_128"](1, 1, 4, 0, spref_p, 65536, si_p, srb_p, src_p, q_p, k_p, v_p, fg_p, wg_p, oref_p, 1, 1, 1, 1, 0, 0, 0, 0)
    assert_close("w19_delta_chunk_16_out", read_bf16_buf(o16_b), read_bf16_buf(oref_b), atol=3e-2, rtol=3e-2)
    assert_close("w19_delta_chunk_32_out", read_bf16_buf(o32_b), read_bf16_buf(oref_b), atol=3e-2, rtol=3e-2)
    assert_close("w19_delta_chunk_16_state", list(sp16_b), list(spref_b), atol=4e-3, rtol=3e-2)
    assert_close("w19_delta_chunk_32_state", list(sp32_b), list(spref_b), atol=4e-3, rtol=3e-2)

    print("  PASS wave19 sh_attn_latent_prefill_q16_{dense,sparse} RoPE/tail + sh_delta_rule_chunk_{16,32} prefetch CPU-exec")
    return 4


def _test_wave21_gqa_qtail_smem_and_grp_fp8_kernels():
    import subprocess
    _, w21fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/attention.skl2", ["sh_gqa_shard_tiled_192_128_d", "sh_gqa_shard_tiled_512_512_d"]),
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_grp_fp8_32x128"]),
    ])

    # 0. Verify skl2_ast_c99 traps misaligned 16B SMEM sts128_addr (e.g. offset 0x34 after 13 u32s).
    bad_align_py = (
        "import ctypes, skl2_ast_c99, tempfile\n"
        "from pathlib import Path\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    p = Path(td) / 'bad.skl2'\n"
        "    p.write_text('kernel[32, 32] k_bad16(global u32* out) { shared u32 a[6]; shared u32 b[7]; shared u32 c[32]; "
        "if (tid_x() == 0) { sts32(a, 0, 1); sts32(b, 0, 2); sts128_addr(smem_base(c), pack_u32x4(1, 2, 3, 4)); stg32(out, lds32(a, 0) + lds32(b, 0) + lds32(c, 0)); } }\\n')\n"
        "    _, fns, _ = skl2_ast_c99.compile_and_load([(str(p), ['k_bad16'])])\n"
        "    buf = (ctypes.c_uint32 * 4)()\n"
        "    fns['k_bad16'](1, 1, 1, 0, ctypes.addressof(buf))\n"
    )
    r_bad = subprocess.run([sys.executable, "-c", bad_align_py], cwd=str(ROOT / "tests"), capture_output=True, text=True)
    assert r_bad.returncode != 0 and "SKL2 misaligned shared memory in sts128_addr: offset 0x34" in r_bad.stderr, (
        f"expected misaligned sts128_addr trap at 0x34, got rc={r_bad.returncode}, stderr={r_bad.stderr!r}"
    )

    # 0b. sh_gqa_shard_tiled_512_512_d (Gemma-4 HD=512, VD=512, WARP_K_STEPS=16 > 8, V_GROUPS=2) 16B s_qtail alignment & Q-tail dot.
    kv512 = ([0.0] * 96 + [0.25] * 416 + [3.0] * 512) * 2 + ([0.0] * 1024) * 30
    p512_b, p512_p = make_bf16_buf(kv512)
    pt512_b, pt512_p = make_u32_buf([0])
    err512_b, err512_p = make_u32_buf([0])
    seq512_b, seq512_p = make_u32_buf([0])
    ctx512_b, ctx512_p = make_u32_buf([2])
    blob512 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", blob512, 0, p512_p, pt512_p, 1, 1, 1, 0, err512_p, 1, 0, 1)
    q512_b, q512_p = make_bf16_buf(([0.0] * 96 + [0.125] * 416) * 2)
    send512_b, send512_p = make_f32_buf([0.0] * 2048)
    w21fns["sh_gqa_shard_tiled_512_512_d"](
        2, 1, 1, 81920, ctypes.byref(blob512), q512_p, 2, 1, seq512_p, ctx512_p, 0, 0.25,
        send512_p, 1040, 1, 0, 0, 0, 0, 0, 0, 32, 32 * 2048, 2048,
    )
    s512 = list(send512_b)
    assert abs(s512[1025] - 2.0) < 2e-2 and abs(s512[0] / s512[1025] - 3.0) < 3e-2, (s512[0], s512[1024:1028])

    # 1. sh_gqa_shard_tiled_192_128_d (WARP_K_STEPS=12 > 8, 168 regs / 12 warps):
    #    zero dims 0..95 (in-register st_=0..5) and place distinct non-zero Q/K weights
    #    solely on dims 96..191 (st_=6..11 staged via thread-private s_qtail SMEM).
    n_tok = 4
    kv_slots = []
    for t in range(64):
        if t < n_tok:
            k_vec = [0.0] * 96 + [0.25 * (t + 1)] * 96
            v_vec = [2.0 * (t + 1)] * 128
        else:
            k_vec = [0.0] * 192
            v_vec = [0.0] * 128
        kv_slots.extend(k_vec + v_vec)
    pool_b, pool_p = make_bf16_buf(kv_slots)
    pt_b, pt_p = make_u32_buf([0])
    err_b, err_p = make_u32_buf([0])
    seq_b, seq_p = make_u32_buf([0])
    ctx_b, ctx_p = make_u32_buf([n_tok])
    kv_blob = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_blob, 0, pool_p, pt_p, 1, 1, 1, 0, err_p, 1, 0, 1)
    q_vals = []
    for h in range(4):
        q_vals.extend([0.0] * 96 + [0.125 * (h + 1)] * 96)
    q_b, q_p = make_bf16_buf(q_vals)
    send_b, send_p = make_f32_buf([0.0] * 640)
    qk_scale = 0.25
    w21fns["sh_gqa_shard_tiled_192_128_d"](
        1, 1, 1, 49152, ctypes.byref(kv_blob), q_p, 4, 1, seq_p, ctx_p, 0, qk_scale,
        send_p, 528, 1, 0, 0, 0, 0, 0, 0, 64, 64 * 640, 640,
    )
    got_s = list(send_b)
    for h in range(4):
        scores = [96.0 * (0.125 * (h + 1)) * (0.25 * (t + 1)) * qk_scale for t in range(n_tok)]
        m_sc = max(scores)
        exps = [math.exp(sc - m_sc) for sc in scores]
        rsum_ref = sum(exps)
        v_ref = sum(exps[t] * (2.0 * (t + 1)) for t in range(n_tok)) / rsum_ref
        rmax_got, rsum_got = got_s[512 + 2 * h], got_s[513 + 2 * h]
        assert abs(rmax_got - m_sc) < 2e-2, (h, rmax_got, m_sc)
        assert abs(rsum_got - rsum_ref) / rsum_ref < 2e-2, (h, rsum_got, rsum_ref)
        head_out = [x / rsum_got for x in got_s[h * 128:(h + 1) * 128]]
        assert_close(f"w21_gqa_192_128_d_qtail_h{h}", head_out, [v_ref] * 128, atol=3e-2, rtol=2e-2)

    # 2. std_gemm_grp_fp8_32x128 (128 regs / 16 warps, computed a_sm0/b_sm0 q<<12 swizzle + a_foff[1]):
    #    m_rows=24 (q=0..1), n_cols=80 (q=0..1), k_dim=256 (kt=0..1) with distinct kt scales.
    m_rows, n_cols, k_dim = 24, 80, 256
    # 0x38 = 1.0 in OCP FP8 E4M3; scale kt=0 by 0.5 and kt=1 by 1.5 across 128-col K blocks.
    w_b, w_p = make_u8_buf([0x38] * (n_cols * k_dim))
    sc_vals = []
    for c in range(n_cols):
        sc_vals.extend([0.5 + 0.01 * (c & 7), 1.5 + 0.01 * (c & 7)])
    sc_b, sc_p = make_f32_buf(sc_vals)
    act_vals = []
    for r in range(m_rows):
        rv = 0.25 + 0.0625 * (r & 3)
        act_vals.extend([rv] * 128 + [2.0 * rv] * 128)
    act_b, act_p = make_bf16_buf(act_vals)
    gro_b, gro_p = make_u32_buf([0, m_rows])
    out_b, out_p = make_bf16_buf([-99.0] * (m_rows * n_cols))
    w21fns["std_gemm_grp_fp8_32x128"](
        1, 1, 1, 73728, w_p, act_p, out_p, sc_p, gro_p, 0,
        (n_cols * k_dim) >> 4, n_cols * 2, 1, 1, k_dim, n_cols,
    )
    got_grp = read_bf16_buf(out_b)
    exp_grp = []
    for r in range(m_rows):
        rv = 0.25 + 0.0625 * (r & 3)
        for c in range(n_cols):
            s0 = 0.5 + 0.01 * (c & 7)
            s1 = 1.5 + 0.01 * (c & 7)
            exp_grp.append(128.0 * rv * s0 + 128.0 * (2.0 * rv) * s1)
    assert_close("w21_std_gemm_grp_fp8_32x128_q1_swizzle", got_grp, exp_grp, atol=1.0, rtol=1.5e-2)

    print("  PASS wave21 sh_gqa_shard_tiled_192_128_d Q-tail SMEM + std_gemm_grp_fp8_32x128 q<<12 swizzle CPU-exec")
    return 2


def _test_wave22_16warp_fp8_gemm_and_moe_m64_kernels():
    _, w22fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_fp8_128", "std_gemm_grp_fp8_64x128"]),
        ("skl2/kernels/moe_mma.skl2", ["hy4_moe_mma_w1w3_fp8_m64", "hy4_moe_mma_w2_fp8_m64"]),
    ])

    # 1. std_gemm_mma_fp8_128 (128 regs / 16 warps): M=45 (spans mh_=0 rows 0..31 & mh_=1 rows 32..44),
    #    N=20, K=192 (k_tiles=3: exercises paired kb_=0 kt=0..1 s0+s1 AND odd tail kb_=1 kt=2 s0-only).
    m1, n1, k1 = 45, 20, 192
    w1_b, w1_p = make_u8_buf([0x38] * (n1 * k1))
    sc1 = []
    for c in range(n1):
        sc1.extend([0.5 + 0.02 * (c & 3), 1.25 + 0.02 * (c & 3)])
    sc1_b, sc1_p = make_f32_buf(sc1)
    gsc_b, gsc_p = make_f32_buf([1.0])
    act1 = []
    for r in range(m1):
        rv = 0.25 + 0.0625 * (r & 3)
        act1.extend([rv] * 128 + [2.0 * rv] * 64)
    act1_b, act1_p = make_bf16_buf(act1)
    ob1_b, ob1_p = make_bf16_buf([0.0] * (m1 * n1))
    of1_b, of1_p = make_f32_buf([-99.0] * (m1 * n1))
    w22fns["std_gemm_mma_fp8_128"](
        1, 1, 1, 0, w1_p, act1_p, ob1_p, of1_p, 0, sc1_p, gsc_p, 0, 0, 0,
        (n1 * k1) >> 4, n1 * 2, 2, 1, 0, m1, 0, k1, n1, n1, 0,
    )
    exp1 = []
    for r in range(m1):
        rv = 0.25 + 0.0625 * (r & 3)
        for c in range(n1):
            exp1.append(128.0 * rv * (0.5 + 0.02 * (c & 3)) + 64.0 * (2.0 * rv) * (1.25 + 0.02 * (c & 3)))
    assert_close("w22_std_gemm_mma_fp8_128_kt3_mh1", list(of1_b), exp1, atol=1e-2, rtol=1e-3)

    # 2. std_gemm_grp_fp8_64x128 (128 regs / 16 warps, MF=4 chunked part[NF]): M=52 (ch=0..3), N=80, K=256 (kt=0..1).
    m2, n2, k2 = 52, 80, 256
    w2_b, w2_p = make_u8_buf([0x38] * (n2 * k2))
    sc2 = []
    for c in range(n2):
        sc2.extend([0.5 + 0.01 * (c & 7), 1.5 + 0.01 * (c & 7)])
    sc2_b, sc2_p = make_f32_buf(sc2)
    act2 = []
    for r in range(m2):
        rv = 0.25 + 0.0625 * (r & 3)
        act2.extend([rv] * 128 + [1.5 * rv] * 128)
    act2_b, act2_p = make_bf16_buf(act2)
    gro2_b, gro2_p = make_u32_buf([0, m2])
    out2_b, out2_p = make_bf16_buf([-77.0] * (m2 * n2))
    w22fns["std_gemm_grp_fp8_64x128"](
        1, 1, 1, 98304, w2_p, act2_p, out2_p, sc2_p, gro2_p, 0,
        (n2 * k2) >> 4, n2 * 2, 1, 1, k2, n2,
    )
    exp2 = [
        128.0 * (0.25 + 0.0625 * (r & 3)) * (0.5 + 0.01 * (c & 7))
        + 128.0 * 1.5 * (0.25 + 0.0625 * (r & 3)) * (1.5 + 0.01 * (c & 7))
        for r in range(m2) for c in range(n2)
    ]
    assert_close("w22_std_gemm_grp_fp8_64x128_mf4", read_bf16_buf(out2_b), exp2, atol=1.0, rtol=1.5e-2)

    # 3. hy4_moe_mma_w1w3_fp8_m64 & hy4_moe_mma_w2_fp8_m64 (128 regs / 16 warps, sequential DUAL & scalar swizzles).
    m3, n3_w1, n3_w2, k3 = 40, 48, 80, 128
    w3_1_b, w3_1_p = make_u8_buf([0x38] * (n3_w1 * k3))
    w3_3_b, w3_3_p = make_u8_buf([0x38] * (n3_w1 * k3))
    s3_1_b, s3_1_p = make_f32_buf([0.5] * n3_w1)
    s3_3_b, s3_3_p = make_f32_buf([0.75] * n3_w1)
    act3_b, act3_p = make_bf16_buf([0.25] * (m3 * k3))
    pwt3_b, pwt3_p = make_f32_buf([1.0] * m3)
    smap3_b, smap3_p = make_u32_buf(list(range(m3)))
    gro3_b, gro3_p = make_u32_buf([0, m3])
    om3_b, om3_p = make_bf16_buf([-55.0] * (m3 * n3_w1))
    w22fns["hy4_moe_mma_w1w3_fp8_m64"](
        1, 1, 1, 100352, w3_1_p, s3_1_p, w3_3_p, s3_3_p, act3_p, pwt3_p, smap3_p, gro3_p, om3_p, 1, k3, n3_w1, 1000.0,
    )
    g_val, u_val = 16.0, 24.0
    exp_w1w3 = (g_val / (1.0 + math.exp(-g_val))) * u_val
    assert_close("w22_hy4_moe_mma_w1w3_fp8_m64", read_bf16_buf(om3_b), [exp_w1w3] * (m3 * n3_w1), atol=4.0, rtol=1.5e-2)

    w2_m_b, w2_m_p = make_u8_buf([0x38] * (n3_w2 * k3))
    s2_m_b, s2_m_p = make_f32_buf([0.5] * n3_w2)
    om2_b, om2_p = make_bf16_buf([-55.0] * (m3 * n3_w2))
    w22fns["hy4_moe_mma_w2_fp8_m64"](
        1, 1, 1, 100352, w2_m_p, s2_m_p, act3_p, gro3_p, om2_p, 1, k3, n3_w2,
    )
    assert_close("w22_hy4_moe_mma_w2_fp8_m64", read_bf16_buf(om2_b), [16.0] * (m3 * n3_w2), atol=0.5, rtol=1e-2)

    print("  PASS wave22 std_gemm_mma_fp8_128 + std_gemm_grp_fp8_64x128 + hy4_moe_mma_{w1w3,w2}_fp8_m64 16-warp CPU-exec")
    return 4


def _test_wave23_cmetric_9423_kernels():
    _, w23fns, _ = skl2_ast_c99.compile_and_load([
        (
            "skl2/kernels/attention.skl2",
            [
                "sh_attn_latent_prefill_q16_dense",
                "sh_attn_latent_prefill_q16_sparse",
                "sh_gqa_shard_tiled_256_256_p",
                "sh_attn_latent_partial_512_64_h2",
            ],
        ),
        ("skl2/kernels/recurrent.skl2", ["sh_delta_rule_chunk_64", "sh_delta_rule_column_128"]),
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_grp_fp8_128x128"]),
        ("skl2/kernels/head.skl2", ["sample_rows_pdl_1", "sample_rows_pdl_256"]),
    ])

    # 1. 24-warp sh_attn_latent_prefill_q16_{dense,sparse}: 10 rows spanning qw=0..3 & half=0,1 (s_q16 + s_krow[64..67]).
    n_keys_q16 = 36
    kv_q16 = []
    for t in range(128):
        v = float((t % 5) + 1) if t < n_keys_q16 else 0.0
        kv_q16.extend([0.125 * ((t & 3) + 1)] * 512 + [0.25] * 64)
        kv_q16[-576] = v
    pool_q16_b, pool_q16_p = make_bf16_buf(kv_q16)
    pt_q16_b, pt_q16_p = make_u32_buf([0])
    err_q16_b, err_q16_p = make_u32_buf([0] * 16)
    blob56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", blob56, 0, pool_q16_p, pt_q16_p, 1, 1, 1, 0, err_q16_p, 1, 0, 1)
    rows_q16 = 10
    qlat_b, qlat_p = make_bf16_buf([0.25] * (rows_q16 * 4 * 512))
    qrop_b, qrop_p = make_bf16_buf([0.125] * (rows_q16 * 4 * 64))
    seq_q16_b, seq_q16_p = make_u32_buf([0] * rows_q16)
    rpos_q16_b, rpos_q16_p = make_u32_buf([10 + r * 2 for r in range(rows_q16)])
    od_q16_b, od_q16_p = make_bf16_buf([-1.0] * (rows_q16 * 4 * 512))
    os_q16_b, os_q16_p = make_bf16_buf([-1.0] * (rows_q16 * 4 * 512))
    upos_b, upos_p = make_u32_buf(list(range(n_keys_q16)) * 3)
    umsk_b, umsk_p = make_u8_buf([0x0F] * (n_keys_q16 * 3))
    ucnt_b, ucnt_p = make_u32_buf([n_keys_q16] * 3)
    w23fns["sh_attn_latent_prefill_q16_dense"](
        3, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(blob56), seq_q16_p, rpos_q16_p,
        1.0 / 64.0, od_q16_p, rows_q16, 0, 0, 0, 0, 0, 128, 128 * 1152, 1152,
    )
    w23fns["sh_attn_latent_prefill_q16_sparse"](
        3, 1, 1, 80000, qlat_p, qrop_p, ctypes.byref(blob56), seq_q16_p, rpos_q16_p,
        1.0 / 64.0, os_q16_p, rows_q16, 0, upos_p, umsk_p, ucnt_p, n_keys_q16, 128, 128 * 1152, 1152,
    )
    assert_close("w23_q16_dense_vs_sparse_all_rows", read_bf16_buf(od_q16_b), read_bf16_buf(os_q16_b), atol=2e-2, rtol=2e-2)

    # 2. 16-warp sh_gqa_shard_tiled_256_256_p: 3 rows across 2 sequence runs + block_mask slow path + deg=3 straddle store.
    kv256 = []
    for s in range(2):
        for t in range(16):
            kv256.extend([0.125] * 256 + [4.0 if s == 0 else 8.0] * 256)
    p256_b, p256_p = make_bf16_buf(kv256)
    pt256_b, pt256_p = make_u32_buf([0, 1])
    err256_b, err256_p = make_u32_buf([0] * 16)
    blob112 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", blob112, 0, p256_p, pt256_p, 1, 2, 2, 0, err256_p, 2, 0, 1)
    q256_b, q256_p = make_bf16_buf([0.25] * (3 * 3 * 256))
    seq3_b, seq3_p = make_u32_buf([0, 0, 1])
    ctx3_b, ctx3_p = make_u32_buf([8, 12, 8])
    rpos3_b, rpos3_p = make_u32_buf([7, 11, 7])
    bm_b, bm_p = make_u32_buf([0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF])
    # heads=3, VD=256, deg=2 -> width=384, sl_q = (384+255)//256 = 2, record = 384 + 6 = 390
    rec256 = 390
    send256_b, send256_p = make_f32_buf([0.0] * (2 * 3 * rec256))
    w23fns["sh_gqa_shard_tiled_256_256_p"](
        1, 1, 1, 49408, ctypes.byref(blob112), q256_p, 3, 1, seq3_p, ctx3_p, rpos3_p,
        0.125, send256_p, 3 * rec256, 3, bm_p, 1, 4, 0, 0, 0, 32, 32 * 1024, 1024,
    )
    s256 = list(send256_b)
    for r, exp_v in ((0, 4.0), (1, 4.0), (2, 8.0)):
        r0_b = r * rec256
        r1_b = 3 * rec256 + r * rec256
        rs_h0 = s256[r0_b + 384 + 1]
        rs_h1 = s256[r0_b + 384 + 3]
        assert rs_h0 > 0.0 and rs_h1 > 0.0
        # Head 0 (cols 0..255 on rank 0) & straddled Head 1 (cols 256..383 on rank 0, cols 0..127 on rank 1)
        assert_close(f"w23_gqa_256_p_r{r}_h0", [x / rs_h0 for x in s256[r0_b:r0_b + 256]], [exp_v] * 256, atol=2e-2, rtol=2e-2)
        assert_close(f"w23_gqa_256_p_r{r}_h1_rk0", [x / rs_h1 for x in s256[r0_b + 256:r0_b + 384]], [exp_v] * 128, atol=2e-2, rtol=2e-2)
        assert_close(f"w23_gqa_256_p_r{r}_h1_rk1", [x / rs_h1 for x in s256[r1_b:r1_b + 128]], [exp_v] * 128, atol=2e-2, rtol=2e-2)

    # 3. sh_attn_latent_partial_512_64_h2 (batched pk_[8] + rpk_ loads across 10 keys).
    kv_lp = []
    for t in range(32):
        kv_lp.extend(([3.0] + [0.125] * 511 + [0.25] * 64) if t < 10 else [0.0] * 576)
    plp_b, plp_p = make_bf16_buf(kv_lp)
    ptlp_b, ptlp_p = make_u32_buf([0])
    errlp_b, errlp_p = make_u32_buf([0] * 16)
    blob_lp = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", blob_lp, 0, plp_p, ptlp_p, 1, 1, 1, 0, errlp_p, 1, 0, 1)
    qlp_b, qlp_p = make_bf16_buf([0.25] * (2 * 576))
    seqlp_b, seqlp_p = make_u32_buf([0])
    ctxlp_b, ctxlp_p = make_u32_buf([10])
    part_lp_b, part_lp_p = make_f32_buf([0.0] * (2 * 514))
    w23fns["sh_attn_latent_partial_512_64_h2"](
        1, 1, 1, 1024, ctypes.byref(blob_lp), qlp_p, 2 * 576, 2, seqlp_p, ctxlp_p, 0,
        0, 0, 0, 1.0 / 32.0, part_lp_p, 2 * 514, 2, 1, 0, 0, 0, 0, 32, 32 * 1152, 1152,
    )
    plp = list(part_lp_b)
    for h in range(2):
        hb = h * 514
        assert_close(f"w23_lp_h{h}_c0", [plp[hb + 2] / plp[hb + 1]], [3.0], atol=2e-2, rtol=2e-2)
        assert_close(f"w23_lp_h{h}_tail", [plp[hb + 513] / plp[hb + 1]], [0.125], atol=1e-2, rtol=2e-2)

    # 4. sh_delta_rule_chunk_64 (half-step sh_dc_load_qk4/upd4 SMEM pipeline) vs sh_delta_rule_column_128 across 70 rows.
    rng23 = random.Random(23023)
    dr_rows = 70
    sp64_b, sp64_p = make_f32_buf([0.01 * ((i % 7) - 3) for i in range(128 * 128)])
    spref_b, spref_p = make_f32_buf(list(sp64_b))
    si64_b, si64_p = make_u32_buf([0])
    srb64_b, srb64_p = make_u32_buf([0, dr_rows])
    src64_b, src64_p = make_u32_buf(list(range(dr_rows)))
    q64_b, q64_p = make_bf16_buf([rng23.uniform(-0.25, 0.25) for _ in range(dr_rows * 128)])
    k64_b, k64_p = make_bf16_buf([rng23.uniform(-0.25, 0.25) for _ in range(dr_rows * 128)])
    v64_b, v64_p = make_bf16_buf([rng23.uniform(-0.5, 0.5) for _ in range(dr_rows * 128)])
    fg64_b, fg64_p = make_f32_buf([rng23.uniform(0.85, 0.99) for _ in range(dr_rows)])
    wg64_b, wg64_p = make_f32_buf([rng23.uniform(0.05, 0.25) for _ in range(dr_rows)])
    o64_b, o64_p = make_bf16_buf([0.0] * (dr_rows * 128))
    oref64_b, oref64_p = make_bf16_buf([0.0] * (dr_rows * 128))
    w23fns["sh_delta_rule_chunk_64"](
        1, 1, 2, 65536, sp64_p, 65536, si64_p, srb64_p, src64_p,
        q64_p, k64_p, v64_p, fg64_p, wg64_p, o64_p, 1, 1, 1, 1, 0,
    )
    w23fns["sh_delta_rule_column_128"](
        1, 1, 4, 0, spref_p, 65536, si64_p, srb64_p, src64_p,
        q64_p, k64_p, v64_p, fg64_p, wg64_p, oref64_p, 1, 1, 1, 1, 0, 0, 0, 0,
    )
    assert_close("w23_delta_rule_chunk_64_out", read_bf16_buf(o64_b), read_bf16_buf(oref64_b), atol=3e-2, rtol=3e-2)
    assert_close("w23_delta_rule_chunk_64_state", list(sp64_b), list(spref_b), atol=4e-3, rtol=3e-2)

    # 5. std_gemm_grp_fp8_128x128 (MF=8 chunked CM=2 moe_fp8_mma_k128_scale_acc): M=100 (all 4 chunks), N=80, K=256.
    m5, n5, k5 = 100, 80, 256
    w5_b, w5_p = make_u8_buf([0x38] * (n5 * k5))
    sc5 = []
    for c in range(n5):
        sc5.extend([0.5 + 0.01 * (c & 7), 1.25 + 0.01 * (c & 7)])
    sc5_b, sc5_p = make_f32_buf(sc5)
    act5 = []
    for r in range(m5):
        rv = 0.25 + 0.0625 * (r & 3)
        act5.extend([rv] * 128 + [1.5 * rv] * 128)
    act5_b, act5_p = make_bf16_buf(act5)
    gro5_b, gro5_p = make_u32_buf([0, m5])
    out5_b, out5_p = make_bf16_buf([-33.0] * (m5 * n5))
    w23fns["std_gemm_grp_fp8_128x128"](
        1, 1, 1, 98304, w5_p, act5_p, out5_p, sc5_p, gro5_p, 0,
        (n5 * k5) >> 4, n5 * 2, 1, 1, k5, n5,
    )
    exp5 = [
        128.0 * (0.25 + 0.0625 * (r & 3)) * (0.5 + 0.01 * (c & 7))
        + 128.0 * 1.5 * (0.25 + 0.0625 * (r & 3)) * (1.25 + 0.01 * (c & 7))
        for r in range(m5) for c in range(n5)
    ]
    assert_close("w23_std_gemm_grp_fp8_128x128_mf8", read_bf16_buf(out5_b), exp5, atol=1.0, rtol=1.5e-2)

    # 6. sample_rows_pdl_1 (single-warp shfl_idx reductions + single-lane top-logprobs) vs sample_rows_pdl_256 parity.
    vocab6 = 300
    lg6 = [math.sin(0.17 * i) * 3.0 + 0.01 * (i % 13) for i in range(vocab6)]
    lg6_b, lg6_p = make_f32_buf(lg6)
    rule_bytes = struct.pack("<QffII", 0x123456789ABCDEF0, 1.25, 0.75, 12, 5)
    rl6_b = (ctypes.c_uint64 * 3).from_buffer_copy(rule_bytes)
    rl6_p = ctypes.addressof(rl6_b)
    pos6_b, pos6_p = make_u32_buf([7])
    tok1_b, tok1_p = make_u32_buf([999999])
    tok256_b, tok256_p = make_u32_buf([888888])
    lgo1_b, lgo1_p = make_f32_buf([-99.0])
    lgo256_b, lgo256_p = make_f32_buf([-88.0])
    lpo1_b, lpo1_p = make_u32_buf([0] * 42)
    lpo256_b, lpo256_p = make_u32_buf([0] * 42)
    w23fns["sample_rows_pdl_1"](
        1, 1, 1, 0, lg6_p, vocab6, vocab6, vocab6, vocab6, rl6_p, pos6_p, 0, 0, 0, tok1_p, lgo1_p, lpo1_p, 1,
    )
    w23fns["sample_rows_pdl_256"](
        1, 1, 1, 0, lg6_p, vocab6, vocab6, vocab6, vocab6, rl6_p, pos6_p, 0, 0, 0, tok256_p, lgo256_p, lpo256_p, 1,
    )
    assert list(tok1_b) == list(tok256_b), (list(tok1_b), list(tok256_b))
    assert_close("w23_sample_rows_pdl_1_logit", list(lgo1_b), list(lgo256_b), atol=1e-6, rtol=1e-6)
    assert list(lpo1_b)[:10:2] == list(lpo256_b)[:10:2], (list(lpo1_b)[:10], list(lpo256_b)[:10])
    lp1_f = [struct.unpack("<f", struct.pack("<I", w))[0] for w in list(lpo1_b)[1:10:2]]
    lp256_f = [struct.unpack("<f", struct.pack("<I", w))[0] for w in list(lpo256_b)[1:10:2]]
    assert_close("w23_sample_rows_pdl_1_top_logprobs", lp1_f, lp256_f, atol=1e-5, rtol=1e-5)

    print("  PASS wave23 q16 24-warp + gqa_256_p 16-warp + lp_512_64_h2 + delta_chunk_64 + grp_fp8_128x128 + sample_rows_pdl_1 CPU-exec")
    return 9


def _test_wave24_stages2_depbar1_gemm_kernels():
    _, w24fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_bf16_128", "std_gemm_mma_fp8_128", "std_gemm_mma_mxfp8_128"]),
    ])
    gsc_b, gsc_p = make_f32_buf([1.0])

    # 1. std_gemm_mma_bf16_128 (STAGES==2 async depbar_le(1) qmma_run_pipeline): K=192 (k_tiles=3).
    mb, nb, kb = 36, 24, 192
    wb_vals = []
    for c in range(nb):
        cw = 0.25 + 0.0625 * (c & 3)
        wb_vals.extend([cw] * 64 + [0.5 * cw] * 64 + [1.5 * cw] * 64)
    wb_b, wb_p = make_bf16_buf(wb_vals)
    ab_vals = []
    for r in range(mb):
        rw = 0.5 + 0.125 * (r & 3)
        ab_vals.extend([rw] * 64 + [2.0 * rw] * 64 + [0.75 * rw] * 64)
    ab_b, ab_p = make_bf16_buf(ab_vals)
    obb_b, obb_p = make_bf16_buf([0.0] * (mb * nb))
    ofb_b, ofb_p = make_f32_buf([-99.0] * (mb * nb))
    w24fns["std_gemm_mma_bf16_128"](
        1, 1, 1, 0, wb_p, ab_p, obb_p, ofb_p, 0, 0, gsc_p, 0, 0, 0,
        (nb * kb * 2) >> 4, 0, 0, 1, 0, mb, 0, kb, nb, nb, 0,
    )
    exp_b = []
    for r in range(mb):
        rw = 0.5 + 0.125 * (r & 3)
        for c in range(nb):
            cw = 0.25 + 0.0625 * (c & 3)
            exp_b.append(64.0 * rw * cw + 64.0 * (2.0 * rw) * (0.5 * cw) + 64.0 * (0.75 * rw) * (1.5 * cw))
    assert_close("w24_std_gemm_mma_bf16_128_kt3", list(ofb_b), exp_b, atol=1e-2, rtol=1e-3)

    # 2. std_gemm_mma_fp8_128 (CODEC==1 depbar_le(1) + 2nd kb_ reload): K=256 (k_tiles=4 -> kb_=0,1).
    mf, nf, kf = 35, 18, 256
    wf_b, wf_p = make_u8_buf([0x38] * (nf * kf))
    scf = []
    for c in range(nf):
        scf.extend([0.5 + 0.02 * (c & 3), 1.25 + 0.02 * (c & 3)])
    scf_b, scf_p = make_f32_buf(scf)
    af = []
    for r in range(mf):
        rv = 0.25 + 0.0625 * (r & 3)
        af.extend([rv] * 128 + [1.5 * rv] * 128)
    af_b, af_p = make_bf16_buf(af)
    obf_b, obf_p = make_bf16_buf([0.0] * (mf * nf))
    off_b, off_p = make_f32_buf([-88.0] * (mf * nf))
    w24fns["std_gemm_mma_fp8_128"](
        1, 1, 1, 0, wf_p, af_p, obf_p, off_p, 0, scf_p, gsc_p, 0, 0, 0,
        (nf * kf) >> 4, nf * 2, 2, 1, 0, mf, 0, kf, nf, nf, 0,
    )
    exp_f = [
        128.0 * (0.25 + 0.0625 * (r & 3)) * (0.5 + 0.02 * (c & 3))
        + 128.0 * 1.5 * (0.25 + 0.0625 * (r & 3)) * (1.25 + 0.02 * (c & 3))
        for r in range(mf) for c in range(nf)
    ]
    assert_close("w24_std_gemm_mma_fp8_128_kt4", list(off_b), exp_f, atol=1e-2, rtol=1e-3)

    # 3. std_gemm_mma_mxfp8_128 (CODEC==2 STAGES==2 depbar_le(1)): K=192 (k_tiles=3, 6 UE8M0 blocks/row).
    mm, nm, km = 33, 20, 192
    wm_b, wm_p = make_u8_buf([0x38] * (nm * km))
    # UE8M0: 127 -> 2^0 = 1.0, 126 -> 0.5, 128 -> 2.0 (8 bytes/row aligned for fast_sc=1).
    scm_bytes = []
    for c in range(nm):
        e0 = 126 + (c & 1)
        scm_bytes.extend([e0, e0, 127, 127, 128, 128, 127, 127])
    scm_b, scm_p = make_u8_buf(scm_bytes)
    am = []
    for r in range(mm):
        rv = 0.25 + 0.0625 * (r & 3)
        am.extend([rv] * 64 + [1.5 * rv] * 64 + [0.5 * rv] * 64)
    am_b, am_p = make_bf16_buf(am)
    obm_b, obm_p = make_bf16_buf([0.0] * (mm * nm))
    ofm_b, ofm_p = make_f32_buf([-77.0] * (mm * nm))
    w24fns["std_gemm_mma_mxfp8_128"](
        1, 1, 1, 0, wm_p, am_p, obm_p, ofm_p, 0, scm_p, gsc_p, 0, 0, 0,
        (nm * km) >> 4, nm * 8, 8, 1, 0, mm, 0, km, nm, nm, 0,
    )
    exp_m = []
    for r in range(mm):
        rv = 0.25 + 0.0625 * (r & 3)
        for c in range(nm):
            s0 = 0.5 if (c & 1) == 0 else 1.0
            exp_m.append(64.0 * rv * s0 + 64.0 * (1.5 * rv) * 1.0 + 64.0 * (0.5 * rv) * 2.0)
    assert_close("w24_std_gemm_mma_mxfp8_128_kt3", list(ofm_b), exp_m, atol=1e-2, rtol=1e-3)

    print("  PASS wave24 std_gemm_mma_{bf16,fp8,mxfp8}_128 STAGES==2 async depbar_le(1) CPU-exec")
    return 3


def _test_wave25_skinny_fp4_and_g5n_shared_down_kernels():
    _, w25fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/linear.skl2", ["std_linear_skinny_dense_mxfp4_r16", "std_linear_skinny_dense_nvfp4_r16"]),
        ("skl2/kernels/moe_mma.skl2", ["g5n_shared_down_finalize_add_mma_m32"]),
    ])

    rows, in_dim, out_dim = 13, 64, 6
    w_bytes = []
    sc_mx_bytes = []
    sc_nv_bytes = []
    for c in range(out_dim):
        # Chunk 0 (32 weights = 16B): lo16 = 0x22 (1.0), hi16 = 0x44 (2.0); Chunk 1: lo16 = 0x33 (1.5), hi16 = 0x11 (0.5)
        w_bytes.extend([0x22] * 8 + [0x44] * 8 + [0x33] * 8 + [0x11] * 8)
        sc_mx_bytes.extend([126 + (c & 1), 128])
        sc_nv_bytes.extend([0x38 if (c & 1) else 0x30, 0x40, 0x38, 0x40])
    wb_b, wb_p = make_u8_buf(w_bytes)
    sc_mx_b, sc_mx_p = make_u8_buf(sc_mx_bytes)
    sc_nv_b, sc_nv_p = make_u8_buf(sc_nv_bytes)
    gsc_b, gsc_p = make_f32_buf([0.5])

    act_vals = []
    for r in range(rows):
        rv = 0.25 + 0.0625 * (r & 7)
        act_vals.extend([rv] * 16 + [1.5 * rv] * 16 + [0.5 * rv] * 16 + [2.0 * rv] * 16)
    act_b, act_p = make_bf16_buf(act_vals)
    ob_b, ob_p = make_bf16_buf([0.0] * (rows * out_dim))

    of_mx_b, of_mx_p = make_f32_buf([-55.0] * (rows * out_dim))
    w25fns["std_linear_skinny_dense_mxfp4_r16"](
        1, 1, 1, 0, wb_p, act_p, ob_p, of_mx_p, sc_mx_p, gsc_p,
        0, 0, 0, 0, rows, in_dim, out_dim, out_dim, 0, 2,
    )
    exp_mx = []
    for r in range(rows):
        rv = 0.25 + 0.0625 * (r & 7)
        for c in range(out_dim):
            s0 = 1.0 if (c & 1) else 0.5
            s1 = 2.0
            d0_lo, d0_hi = 16.0 * 1.0 * rv, 16.0 * 2.0 * (1.5 * rv)
            d1_lo, d1_hi = 16.0 * 1.5 * (0.5 * rv), 16.0 * 0.5 * (2.0 * rv)
            exp_mx.append(s0 * (d0_lo + d0_hi) + s1 * (d1_lo + d1_hi))
    assert_close("w25_std_linear_skinny_dense_mxfp4_r16", list(of_mx_b), exp_mx, atol=1e-4, rtol=1e-4)

    of_nv_b, of_nv_p = make_f32_buf([-44.0] * (rows * out_dim))
    w25fns["std_linear_skinny_dense_nvfp4_r16"](
        1, 1, 1, 0, wb_p, act_p, ob_p, of_nv_p, sc_nv_p, gsc_p,
        0, 0, 0, 0, rows, in_dim, out_dim, out_dim, 0, 4,
    )
    exp_nv = []
    for r in range(rows):
        rv = 0.25 + 0.0625 * (r & 7)
        for c in range(out_dim):
            ns00 = 0.5 * (1.0 if (c & 1) else 0.5)
            ns01, ns10, ns11 = 0.5 * 2.0, 0.5 * 1.0, 0.5 * 2.0
            exp_nv.append(
                ns00 * (16.0 * 1.0 * rv) + ns01 * (16.0 * 2.0 * 1.5 * rv)
                + ns10 * (16.0 * 1.5 * 0.5 * rv) + ns11 * (16.0 * 0.5 * 2.0 * rv)
            )
    assert_close("w25_std_linear_skinny_dense_nvfp4_r16", list(of_nv_b), exp_nv, atol=1e-4, rtol=1e-4)

    # 3. g5n_shared_down_finalize_add_mma_m32 (2-stage async depbar_le(1) BF16 shared down + 8-route weighted add).
    rm, hm = 20, 128
    sw2_vals = []
    for col in range(hm):
        cw = 0.125 + 0.0625 * (col & 3)
        sw2_vals.extend([cw] * 64 + [0.5 * cw] * 64)
    sw2_b, sw2_p = make_bf16_buf(sw2_vals)
    sin_vals = []
    for r in range(rm):
        rw = 0.25 + 0.125 * (r & 3)
        sin_vals.extend([rw] * 64 + [1.5 * rw] * 64)
    sin_b, sin_p = make_bf16_buf(sin_vals)
    eout_b, eout_p = make_bf16_buf([0.25 + 0.25 * (e & 3) for e in range(8) for _ in range(hm)])
    prow_b, prow_p = make_u32_buf([(r + rt) & 7 for r in range(rm) for rt in range(8)])
    rwt_b, rwt_p = make_f32_buf([0.125] * (rm * 8))
    mout_b, mout_p = make_bf16_buf([0.0] * (rm * hm))
    w25fns["g5n_shared_down_finalize_add_mma_m32"](
        1, 1, 1, 40960, sw2_p, sin_p, eout_p, prow_p, rwt_p, mout_p, rm, 0, hm,
    )
    exp_g5n = []
    for r in range(rm):
        rw = 0.25 + 0.125 * (r & 3)
        routed_sum = sum(0.125 * (0.25 + 0.25 * (((r + rt) & 7) & 3)) for rt in range(8))
        for col in range(hm):
            cw = 0.125 + 0.0625 * (col & 3)
            sh_val = 64.0 * rw * cw + 64.0 * (1.5 * rw) * (0.5 * cw)
            exp_g5n.append(routed_sum + sh_val)
    assert_close("w25_g5n_shared_down_finalize_add_mma_m32", read_bf16_buf(mout_b), exp_g5n, atol=2e-2, rtol=1e-2)

    print("  PASS wave25 std_linear_skinny_dense_{mxfp4,nvfp4}_r16 + g5n_shared_down_finalize_add_mma_m32 CPU-exec")
    return 3


def _test_wave26_batch16_kda_up_fp4_128_grp_fp8_and_cell_mma():
    _, w26fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_batch16_n8"]),
        (
            "skl2/kernels/mma_gemm.skl2",
            [
                "g5n_kda_up_decay_beta_mma_256",
                "std_gemm_mma_mxfp4_128",
                "std_gemm_mma_nvfp4_128",
                "std_gemm_grp_fp8_128x128",
            ],
        ),
        ("skl2/kernels/moe_mma.skl2", ["std_cell_mma_128"]),
    ])
    canary_bf = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. d41_mx_gemm_batch16_n8 (3-stage depbar_le(1) over 4-slot SMEM ring): in_dim=640 (k_tiles=5 wraparound), rows=11, odd out_dim=7.
    r1, k1, n1 = 11, 640, 7
    a1_b, a1_p = make_u8_buf([0x38] * (r1 * k1))
    w1_b, w1_p = make_u8_buf([0x38] * (n1 * k1))
    asc1 = []
    for r in range(r1):
        for kt in range(5):
            asc1.extend([127 + ((r + kt) & 1)] * 4)
    wsc1 = []
    for c in range(n1):
        for kt in range(5):
            wsc1.extend([126 + ((c + kt) & 1)] * 4)
    asc1_b, asc1_p = make_u8_buf(asc1)
    wsc1_b, wsc1_p = make_u8_buf(wsc1)
    out1_b, out1_p = make_bf16_buf([-777.0] * (r1 * (n1 + 1)))
    desc1 = (ctypes.c_ubyte * 272)()
    struct.pack_into("<Q", desc1, 0, a1_p)
    struct.pack_into("<Q", desc1, 32, asc1_p)
    struct.pack_into("<Q", desc1, 64, w1_p)
    struct.pack_into("<Q", desc1, 96, wsc1_p)
    struct.pack_into("<Q", desc1, 128, out1_p)
    struct.pack_into("<I", desc1, 160, k1)
    struct.pack_into("<I", desc1, 176, n1)
    struct.pack_into("<I", desc1, 192, n1 + 1)
    struct.pack_into("<I", desc1, 208, 0)
    struct.pack_into("<III", desc1, 224, 8, 8, 8)
    struct.pack_into("<I", desc1, 268, 99)
    w26fns["d41_mx_gemm_batch16_n8"](1, 1, 1, 0, ctypes.byref(desc1), r1)
    got1 = read_bf16_buf(out1_b)
    for r in range(r1):
        for c in range(n1):
            exp_v = sum(
                128.0 * (2.0 ** ((127 + ((r + kt) & 1)) - 127)) * (2.0 ** ((126 + ((c + kt) & 1)) - 127))
                for kt in range(5)
            )
            assert_close(f"w26_b16_n8_r{r}_c{c}", [got1[r * (n1 + 1) + c]], [exp_v], atol=1e-2, rtol=1e-3)
        assert got1[r * (n1 + 1) + n1] == canary_bf

    # 2. g5n_kda_up_decay_beta_mma_256 (2-stage async depbar_le(1) smem[8192]): rows=18, rank_qk=35, distinct kt=0 vs kt=1 tiles.
    r2, n2 = 18, 35
    fdg2 = []
    for r in range(r2):
        rv = 0.25 + 0.125 * (r & 3)
        fdg2.extend([rv] * 64 + [1.5 * rv] * 64 + [0.5 * rv] * 64 + [2.0 * rv] * 64)
    fdg2_b, fdg2_p = make_bf16_buf(fdg2)
    dup2_b, dup2_p = make_bf16_buf([0.125] * (n2 * 128))
    gup2 = []
    for c in range(n2):
        cv = 0.25 + 0.0625 * (c & 3)
        gup2.extend([cv] * 64 + [0.75 * cv] * 64)
    gup2_b, gup2_p = make_bf16_buf(gup2)
    db2_b, db2_p = make_f32_buf([0.0] * n2)
    hls2_b, hls2_p = make_f32_buf([0.0])
    bsrc2_b, bsrc2_p = make_bf16_buf([0.0] * (r2 * 2))
    ret2_b, ret2_p = make_f32_buf([-777.0] * (r2 * n2 + 4))
    gout2_b, gout2_p = make_bf16_buf([-777.0] * (r2 * n2 + 4))
    wg2_b, wg2_p = make_f32_buf([-777.0] * (r2 * 2))
    w26fns["g5n_kda_up_decay_beta_mma_256"](
        1, 1, 1, 0, fdg2_p, dup2_p, gup2_p, db2_p, hls2_p, bsrc2_p, 2, 0,
        ret2_p, gout2_p, wg2_p, n2, 2, r2, -100.0,
    )
    gout2_f = read_bf16_buf(gout2_b)
    exp_g2 = [
        64.0 * (0.5 * (0.25 + 0.125 * (r & 3))) * (0.25 + 0.0625 * (c & 3))
        + 64.0 * (2.0 * (0.25 + 0.125 * (r & 3))) * (0.75 * (0.25 + 0.0625 * (c & 3)))
        for r in range(r2) for c in range(n2)
    ]
    assert_close("w26_kda_up_gate_out", gout2_f[:r2 * n2], exp_g2, atol=2e-2, rtol=1e-2)
    assert gout2_f[r2 * n2:] == [canary_bf] * 4

    # 3. std_gemm_mma_mxfp4_128 & std_gemm_mma_nvfp4_128 (<=128 regs unified std_gemm_q_consume_m): K=256 (k_tiles=4), M=35, N=19.
    m3, n3, k3 = 35, 19, 256
    w3_bytes = []
    sc_mx3 = []
    sc_nv3 = []
    for c in range(n3):
        for kt in range(4):
            w3_bytes.extend([0x22] * 16 + [0x44] * 16)
            sc_mx3.extend([126 + ((c + kt) & 1), 127 + (kt & 1)])
            sc_nv3.extend([0x38, 0x40, 0x30, 0x38])
    w3_b, w3_p = make_u8_buf(w3_bytes)
    sc_mx3_b, sc_mx3_p = make_u8_buf(sc_mx3)
    sc_nv3_b, sc_nv3_p = make_u8_buf(sc_nv3)
    gsc3_b, gsc3_p = make_f32_buf([0.5])
    a3_vals = []
    for r in range(m3):
        rv = 0.25 + 0.0625 * (r & 3)
        for _ in range(4):
            a3_vals.extend([rv] * 32 + [1.5 * rv] * 32)
    a3_b, a3_p = make_bf16_buf(a3_vals)
    ob3_b, ob3_p = make_bf16_buf([0.0] * (m3 * n3))
    of_mx3_b, of_mx3_p = make_f32_buf([-99.0] * (m3 * n3))
    w26fns["std_gemm_mma_mxfp4_128"](
        1, 1, 1, 0, w3_p, a3_p, ob3_p, of_mx3_p, 0, sc_mx3_p, gsc3_p, 0, 0, 0,
        (n3 * (k3 // 2)) >> 4, n3 * 8, 8, 1, 0, m3, 0, k3, n3, n3, 0,
    )
    exp_mx3 = []
    for r in range(m3):
        rv = 0.25 + 0.0625 * (r & 3)
        for c in range(n3):
            exp_mx3.append(sum(
                32.0 * rv * 1.0 * (2.0 ** ((126 + ((c + kt) & 1)) - 127))
                + 32.0 * (1.5 * rv) * 2.0 * (2.0 ** ((127 + (kt & 1)) - 127))
                for kt in range(4)
            ))
    assert_close("w26_std_gemm_mma_mxfp4_128", list(of_mx3_b), exp_mx3, atol=2e-2, rtol=1e-3)

    of_nv3_b, of_nv3_p = make_f32_buf([-88.0] * (m3 * n3))
    w26fns["std_gemm_mma_nvfp4_128"](
        1, 1, 1, 0, w3_p, a3_p, ob3_p, of_nv3_p, 0, sc_nv3_p, gsc3_p, 0, 0, 0,
        (n3 * (k3 // 2)) >> 4, n3 * 16, 16, 1, 0, m3, 0, k3, n3, n3, 0,
    )
    exp_nv3 = [
        4.0 * (
            16.0 * (0.25 + 0.0625 * (r & 3)) * 1.0 * 0.5
            + 16.0 * (0.25 + 0.0625 * (r & 3)) * 1.0 * 1.0
            + 16.0 * (1.5 * (0.25 + 0.0625 * (r & 3))) * 2.0 * 0.25
            + 16.0 * (1.5 * (0.25 + 0.0625 * (r & 3))) * 2.0 * 0.5
        )
        for r in range(m3) for c in range(n3)
    ]
    assert_close("w26_std_gemm_mma_nvfp4_128", list(of_nv3_b), exp_nv3, atol=2e-2, rtol=1e-3)

    # 4. std_gemm_grp_fp8_128x128 (2x4 warp tiling MF=4, NF=4 at <=192 regs): M=100 (spans both wm halves), N=105 (spans all 4 wn quarters + odd tail), K=256.
    m4, n4, k4 = 100, 105, 256
    w4_b, w4_p = make_u8_buf([0x38] * (n4 * k4))
    sc4 = [v for c in range(n4) for v in (0.5 + 0.01 * (c & 7), 1.25 + 0.01 * (c & 7))]
    sc4_b, sc4_p = make_f32_buf(sc4)
    act4 = [v for r in range(m4) for v in ([0.25 + 0.0625 * (r & 3)] * 128 + [1.5 * (0.25 + 0.0625 * (r & 3))] * 128)]
    act4_b, act4_p = make_bf16_buf(act4)
    gro4_b, gro4_p = make_u32_buf([0, m4])
    out4_b, out4_p = make_bf16_buf([-33.0] * (m4 * n4))
    w26fns["std_gemm_grp_fp8_128x128"](
        1, 1, 1, 98304, w4_p, act4_p, out4_p, sc4_p, gro4_p, 0,
        (n4 * k4) >> 4, n4 * 2, 1, 1, k4, n4,
    )
    exp4 = [
        128.0 * (0.25 + 0.0625 * (r & 3)) * (0.5 + 0.01 * (c & 7))
        + 128.0 * 1.5 * (0.25 + 0.0625 * (r & 3)) * (1.25 + 0.01 * (c & 7))
        for r in range(m4) for c in range(n4)
    ]
    assert_close("w26_std_gemm_grp_fp8_128x128_2x4", read_bf16_buf(out4_b), exp4, atol=1.0, rtol=1.5e-2)

    # 5. std_cell_mma_128 (double-buffered 16KB s_a/s_b, 1-barrier K-loop, incremental seg_t==seg_lim):
    #    (a) cell_k=32, seg_tiles=2, k_tiles=3 (in_dim=96) crossing seg0->seg1 + 2 persistent row tiles (M=70, mode_flags=0x0101) + odd tail N=19.
    m5, n5, k5 = 70, 19, 96
    seg_cells5 = 2
    seg0_bytes = bytearray(2 * seg_cells5 * 272)
    seg1_bytes = bytearray(1 * seg_cells5 * 272)
    for st_i, nib, sc_u8 in ((0, 0x22, 127), (1, 0x44, 126)):
        for lc in range(seg_cells5):
            base = (st_i * seg_cells5 + lc) * 272
            for r16 in range(16):
                if lc * 16 + r16 < n5:
                    seg0_bytes[base + r16 * 16:base + (r16 + 1) * 16] = bytes([nib]) * 16
                    seg0_bytes[base + 256 + r16] = sc_u8 + ((lc + r16) & 1)
    for lc in range(seg_cells5):
        base = lc * 272
        for r16 in range(16):
            if lc * 16 + r16 < n5:
                seg1_bytes[base + r16 * 16:base + (r16 + 1) * 16] = bytes([0x33]) * 16
                seg1_bytes[base + 256 + r16] = 127
    s0_b, s0_p = make_u8_buf(list(seg0_bytes))
    s1_b, s1_p = make_u8_buf(list(seg1_bytes))
    seg_blob = (ctypes.c_ubyte * 128)()
    struct.pack_into("<QQ", seg_blob, 0, s0_p, s1_p)
    act5 = []
    for r in range(m5):
        rv = 0.25 + 0.0625 * (r & 3)
        act5.extend([rv] * 32 + [1.5 * rv] * 32 + [0.5 * rv] * 32)
    act5_b, act5_p = make_bf16_buf(act5)
    gro5_b, gro5_p = make_u32_buf([0, m5])
    ob5_b, ob5_p = make_bf16_buf([0.0] * (m5 * n5))
    of5_b, of5_p = make_f32_buf([-77.0] * (m5 * n5))
    w26fns["std_cell_mma_128"](
        1, 1, 1, 0, ctypes.byref(seg_blob), act5_p, ob5_p, of5_p, 0, gro5_p, 0, 0,
        0, 0, 0, 2, seg_cells5, 32, 0x0101, 1, 0, k5, n5, n5, 0,
    )
    exp5 = []
    for r in range(m5):
        rv = 0.25 + 0.0625 * (r & 3)
        for c in range(n5):
            lc, r16 = c // 16, c % 16
            s_t0 = 2.0 ** ((127 + ((lc + r16) & 1)) - 127)
            s_t1 = 2.0 ** ((126 + ((lc + r16) & 1)) - 127)
            exp5.append(32.0 * rv * 1.0 * s_t0 + 32.0 * (1.5 * rv) * 2.0 * s_t1 + 32.0 * (0.5 * rv) * 1.5 * 1.0)
    assert_close("w26_std_cell_mma_128_cellk32_segswitch", list(of5_b), exp5, atol=2e-2, rtol=1e-3)

    #    (b) cell_k=128, in_dim=128 (k_tiles=4 sub-tiles ks_=(r16<<2)+(kt&3)).
    m5b, n5b, k5b = 20, 17, 128
    seg128 = bytearray(seg_cells5 * 1088)
    for lc in range(seg_cells5):
        base = lc * 1088
        for r16 in range(16):
            for ksub, nib in enumerate((0x22, 0x44, 0x33, 0x11)):
                ks = (r16 << 2) + ksub
                seg128[base + ks * 16:base + (ks + 1) * 16] = bytes([nib]) * 16
                seg128[base + 1024 + ks] = 127
    s128_b, s128_p = make_u8_buf(list(seg128))
    seg128_blob = (ctypes.c_ubyte * 128)()
    struct.pack_into("<Q", seg128_blob, 0, s128_p)
    act5b_b, act5b_p = make_bf16_buf([0.5] * (m5b * k5b))
    ob5b_b, ob5b_p = make_bf16_buf([0.0] * (m5b * n5b))
    of5b_b, of5b_p = make_f32_buf([-66.0] * (m5b * n5b))
    w26fns["std_cell_mma_128"](
        1, 1, 1, 0, ctypes.byref(seg128_blob), act5b_p, ob5b_p, of5b_p, 0, 0, 0, 0,
        0, 0, 0, 0, seg_cells5, 128, 0, m5b, 0, k5b, n5b, n5b, 0,
    )
    assert_close("w26_std_cell_mma_128_cellk128", list(of5b_b), [32.0 * 0.5 * (1.0 + 2.0 + 1.5 + 0.5)] * (m5b * n5b), atol=2e-2, rtol=1e-3)

    print("  PASS wave26 d41_mx_gemm_batch16_n8 + g5n_kda_up_decay_beta_mma_256 + std_gemm_mma_{mxfp4,nvfp4}_128 + std_gemm_grp_fp8_128x128 + std_cell_mma_128 CPU-exec")
    return 6


def _test_wave27_tri16_solve_and_latent_partial_wacc_kernels():
    _, w27fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/recurrent.skl2", [
            "sh_delta_rule_chunk_32",
            "sh_delta_rule_column_128",
            "qwen_gdn_scalar_chunk_128_128_32_pdl",
            "qwen_gdn_exact_edge_post_128_128_pdl",
        ]),
        ("skl2/kernels/attention.skl2", [
            "sh_attn_latent_partial_512_64_h1",
            "sh_attn_latent_partial_512_64_h2",
            "sh_attn_latent_prefill_512_64",
        ]),
    ])
    rng27 = random.Random(27027)

    # 1. sh_delta_rule_chunk_32 (24 warps/SM at <=80 regs, tri16_solve_warp + sh_dc_solve_u prefetch) vs sh_delta_rule_column_128 across 25 rows (2 chunks).
    dr_rows = 25
    sp32_b, sp32_p = make_f32_buf([0.01 * ((i % 9) - 4) for i in range(128 * 128)])
    spref_b, spref_p = make_f32_buf(list(sp32_b))
    si_b, si_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0])
    src_b, src_p = make_u32_buf([dr_rows])
    q_dr_b, q_dr_p = make_bf16_buf([rng27.uniform(-0.3, 0.3) for _ in range(dr_rows * 128)])
    k_dr_b, k_dr_p = make_bf16_buf([rng27.uniform(-0.3, 0.3) for _ in range(dr_rows * 128)])
    v_dr_b, v_dr_p = make_bf16_buf([rng27.uniform(-0.5, 0.5) for _ in range(dr_rows * 128)])
    fg_dr_b, fg_dr_p = make_f32_buf([rng27.uniform(0.85, 0.99) for _ in range(dr_rows * 128)])
    wg_dr_b, wg_dr_p = make_f32_buf([rng27.uniform(0.05, 0.25) for _ in range(dr_rows)])
    o32_b, o32_p = make_bf16_buf([0.0] * (dr_rows * 128))
    oref_b, oref_p = make_bf16_buf([0.0] * (dr_rows * 128))
    w27fns["sh_delta_rule_chunk_32"](
        1, 1, 4, 65536, sp32_p, 65536, si_p, srb_p, src_p,
        q_dr_p, k_dr_p, v_dr_p, fg_dr_p, wg_dr_p, o32_p, 1, 1, 1, 1, 0,
    )
    w27fns["sh_delta_rule_column_128"](
        1, 1, 4, 0, spref_p, 65536, si_p, srb_p, src_p,
        q_dr_p, k_dr_p, v_dr_p, fg_dr_p, wg_dr_p, oref_p, 1, 1, 1, 1, 0, 0, 0, 0,
    )
    assert_close("w27_sh_delta_rule_chunk_32_out", read_bf16_buf(o32_b), read_bf16_buf(oref_b), atol=3e-2, rtol=3e-2)
    assert_close("w27_sh_delta_rule_chunk_32_state", list(sp32_b), list(spref_b), atol=4e-3, rtol=3e-2)

    # 2. qwen_gdn_scalar_chunk_128_128_32_pdl (gz=4, tri16_solve_warp on both wid=0 and wid=1 16x16 blocks) vs exact serial qwen_gdn_exact_edge_post_128_128_pdl (two 16-row steps).
    g_rows = 32
    gst0 = [rng27.uniform(-0.05, 0.05) for _ in range(128 * 128)]
    gsp32_b, gsp32_p = make_f32_buf(gst0)
    gsp_ser_b, gsp_ser_p = make_f32_buf(gst0)
    gsrb32_b, gsrb32_p = make_u32_buf([0, g_rows])
    gsrc32_b, gsrc32_p = make_u32_buf([g_rows])
    gq_b, gq_p = make_bf16_buf([rng27.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gk_b, gk_p = make_bf16_buf([rng27.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gv_b, gv_p = make_bf16_buf([rng27.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gba_b, gba_p = make_bf16_buf([rng27.uniform(-0.5, 0.5) for _ in range(g_rows * 2)])
    gal_b, gal_p = make_f32_buf([-1.15])
    gdt_b, gdt_p = make_f32_buf([0.12])
    go32_b, go32_p = make_bf16_buf([0.0] * (g_rows * 128))
    goser_b, goser_p = make_bf16_buf([0.0] * (g_rows * 128))
    w27fns["qwen_gdn_scalar_chunk_128_128_32_pdl"](
        1, 1, 4, 86016, gsp32_p, 65536, si_p, gsrb32_p, gsrc32_p, 0,
        gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go32_p, 1, 1, 1, 1, 0,
    )
    for half_beg in (0, 16):
        srb_h_b, srb_h_p = make_u32_buf([half_beg, half_beg + 16])
        src_h_b, src_h_p = make_u32_buf([16])
        w27fns["qwen_gdn_exact_edge_post_128_128_pdl"](
            1, 1, 4, 0, gsp_ser_p, 65536, si_p, srb_h_p, src_h_p, 0,
            gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, goser_p, 1, 1, 1, 1, 0,
        )
    assert_close("w27_qwen_gdn_chunk_32_vs_exact_serial_out", read_bf16_buf(go32_b), read_bf16_buf(goser_b), atol=2e-2, rtol=2e-2)
    assert_close("w27_qwen_gdn_chunk_32_vs_exact_serial_state", list(gsp32_b), list(gsp_ser_b), atol=3e-3, rtol=2e-2)

    # 3. sh_attn_latent_partial_512_64_h1 (32 warps/SM), sh_attn_latent_partial_512_64_h2 (24 warps/SM),
    #    and sh_attn_latent_prefill_512_64 (multi-tile ping-pong across 40 keys with trailing BAR.SYNC removed)
    #    cross-verified against each other across distinct heads and both sl_=0..255 and sl_=256..511 halves!
    n_keys = 40
    page_slots = 64
    kv_vals = []
    for t in range(page_slots):
        if t < n_keys:
            kv_vals.extend([0.05 * ((t + d) % 11 - 5) for d in range(512)] + [0.04 * ((t * 3 + r) % 9 - 4) for r in range(64)])
        else:
            kv_vals.extend([0.0] * 576)
    kv_b, kv_p = make_bf16_buf(kv_vals)
    pt_b, pt_p = make_u32_buf([0])
    err_b, err_p = make_u32_buf([0] * 16)
    cache_blob = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", cache_blob, 0, kv_p, pt_p, 1, 1, 1, 0, err_p, 1, 0, 1)

    q_h0 = [0.06 * ((d * 5 + 1) % 13 - 6) for d in range(512)] + [0.08 * ((r * 7 + 2) % 11 - 5) for r in range(64)]
    q_h1 = [0.07 * ((d * 3 + 4) % 11 - 5) for d in range(512)] + [-0.06 * ((r * 5 + 3) % 9 - 4) for r in range(64)]
    q2_b, q2_p = make_bf16_buf(q_h0 + q_h1)
    seq0_b, seq0_p = make_u32_buf([0])
    ctx40_b, ctx40_p = make_u32_buf([n_keys])
    rpos39_b, rpos39_p = make_u32_buf([n_keys - 1])
    qk_sc = 1.0 / 24.0

    part_h1_b, part_h1_p = make_f32_buf([0.0] * (2 * 514))
    w27fns["sh_attn_latent_partial_512_64_h1"](
        2, 1, 1, 0, ctypes.byref(cache_blob), q2_p, 2 * 576, 2, seq0_p, ctx40_p, rpos39_p,
        0, 0, 0, qk_sc, part_h1_p, 2 * 514, 2, 1, 0, 0, 0, 0, page_slots, page_slots * 1152, 1152,
    )
    part_h2_b, part_h2_p = make_f32_buf([0.0] * (2 * 514))
    w27fns["sh_attn_latent_partial_512_64_h2"](
        1, 1, 1, 0, ctypes.byref(cache_blob), q2_p, 2 * 576, 2, seq0_p, ctx40_p, rpos39_p,
        0, 0, 0, qk_sc, part_h2_p, 2 * 514, 2, 1, 0, 0, 0, 0, page_slots, page_slots * 1152, 1152,
    )
    ph1, ph2 = list(part_h1_b), list(part_h2_b)
    for h in range(2):
        hb = h * 514
        out_h1 = [ph1[hb + 2 + d] / ph1[hb + 1] for d in range(512)]
        out_h2 = [ph2[hb + 2 + d] / ph2[hb + 1] for d in range(512)]
        assert_close(f"w27_lp_h1_vs_h2_head{h}", out_h1, out_h2, atol=1e-4, rtol=1e-4)

    sel_blob = (ctypes.c_ubyte * 88)()
    struct.pack_into("<IIII", sel_blob, 48, 2, 1, 0, 2)
    part_pf_b, part_pf_p = make_f32_buf([0.0] * (2 * 514))
    w27fns["sh_attn_latent_prefill_512_64"](
        1, 1, 1, 86016, ctypes.byref(cache_blob), q2_p, 2 * 576, 2, seq0_p, ctx40_p, rpos39_p,
        qk_sc, part_pf_p, 2 * 514, 1, 1, 0, ctypes.byref(sel_blob), 1, page_slots, page_slots * 1152, 1152,
    )
    ppf = list(part_pf_b)
    for h in range(2):
        hb = h * 514
        out_h2 = [ph2[hb + 2 + d] / ph2[hb + 1] for d in range(512)]
        out_pf = [ppf[hb + 2 + d] / ppf[hb + 1] for d in range(512)]
        assert_close(f"w27_prefill_512_64_vs_partial_h2_head{h}", out_pf, out_h2, atol=1.5e-2, rtol=1.5e-2)

    print("  PASS wave27 sh_delta_rule_chunk_32 (24w) + qwen_gdn_scalar_chunk_32 vs exact serial + sh_attn_latent_partial_{h1(32w),h2(24w)} + sh_attn_latent_prefill_512_64 CPU-exec")
    return 6


def _test_wave28_moe_w2_async_ling_k80_wy_state_and_split_decode():
    rng28 = random.Random(20261228)
    _, w28fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/moe_mma.skl2", [
            "glm52_moe_mma_w2_k128_bf16_m64",
            "glm52_moe_mma_w2_k128_fp8_m32",
            "ling_moe_mma_w2_k80_m32",
        ]),
        ("skl2/kernels/recurrent.skl2", [
            "g5n_kda_wy_prepare_256",
            "g5n_kda_wy_state_256",
            "sh_delta_rule_column_128",
        ]),
        ("skl2/kernels/attention.skl2", [
            "d41_attend_split_decode_m1_128",
            "d41_attend_qt1_table_256",
        ]),
    ])
    canary_v = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. Multi-tile persistent (grid_x=1, total_tiles=2 experts) glm52_moe_mma_w2_k128_bf16_m64 and glm52_moe_mma_w2_k128_fp8_m32
    #    exercising has_nxt=1 async depbar_le(1) SMEM ping-pong across 2 active experts + canary tail!
    hid, k128 = 128, 128
    e0_rows, e1_rows, tot_rows = 6, 9, 18
    gro2_b, gro2_p = make_u32_buf([0, e0_rows, e0_rows + e1_rows])
    tp2_b, tp2_p = make_u32_buf([0, 1, 2])
    w2_bf2_b, w2_bf2_p = make_bf16_buf([0.25] * (hid * k128) + [-0.5] * (hid * k128))
    in_bf2_b, in_bf2_p = make_bf16_buf(
        [1.0] * (e0_rows * k128) + [2.0] * (e1_rows * k128) + [9.0] * ((tot_rows - e0_rows - e1_rows) * k128)
    )
    out_bf2_b, out_bf2_p = make_bf16_buf([-777.0] * (tot_rows * hid))
    w28fns["glm52_moe_mma_w2_k128_bf16_m64"](1, 1, 1, 49152, w2_bf2_p, in_bf2_p, gro2_p, tp2_p, out_bf2_p, 0, 1, 0, hid, 2)
    got_bf2 = read_bf16_buf(out_bf2_b)
    assert got_bf2[:e0_rows * hid] == [32.0] * (e0_rows * hid)
    assert got_bf2[e0_rows * hid:(e0_rows + e1_rows) * hid] == [-128.0] * (e1_rows * hid)
    assert got_bf2[(e0_rows + e1_rows) * hid:] == [canary_v] * ((tot_rows - e0_rows - e1_rows) * hid)

    w2_fp8_2_b, w2_fp8_2_p = make_u8_buf([f32_to_e4m3_u8(0.5)] * (hid * k128) + [f32_to_e4m3_u8(1.0)] * (hid * k128))
    s2_fp8_2_b, s2_fp8_2_p = make_f32_buf([0.5] * hid + [0.25] * hid)
    out_fp8_2_b, out_fp8_2_p = make_bf16_buf([-777.0] * (tot_rows * hid))
    w28fns["glm52_moe_mma_w2_k128_fp8_m32"](1, 1, 1, 49152, w2_fp8_2_p, s2_fp8_2_p, in_bf2_p, gro2_p, tp2_p, out_fp8_2_p, 0, 1, 0, hid, 2)
    got_fp8_2 = read_bf16_buf(out_fp8_2_b)
    assert got_fp8_2[:e0_rows * hid] == [32.0] * (e0_rows * hid)
    assert got_fp8_2[e0_rows * hid:(e0_rows + e1_rows) * hid] == [64.0] * (e1_rows * hid)
    assert got_fp8_2[(e0_rows + e1_rows) * hid:] == [canary_v] * ((tot_rows - e0_rows - e1_rows) * hid)

    # 2. ling_moe_mma_w2_k80_m32 (power-of-two 64 + 16 = 80 split with depbar_le(1)) across 2 experts with distinct K=0..63 vs K=64..79 weights!
    n_ling, k_ling = 64, 80
    w2_l80_vals = []
    for e_idx, (w_lo, w_hi) in enumerate(((0.5, 1.5), (-0.25, 0.75))):
        for _ in range(n_ling):
            w2_l80_vals.extend([w_lo] * 64 + [w_hi] * 16)
    w2_l80_b, w2_l80_p = make_bf16_buf(w2_l80_vals)
    in_l80_b, in_l80_p = make_bf16_buf(
        ([1.0] * 64 + [2.0] * 16) * e0_rows
        + ([2.0] * 64 + [-1.0] * 16) * e1_rows
        + ([9.0] * 80) * (tot_rows - e0_rows - e1_rows)
    )
    out_l80_b, out_l80_p = make_bf16_buf([-777.0] * (tot_rows * n_ling))
    w28fns["ling_moe_mma_w2_k80_m32"](1, 1, 1, 16384, w2_l80_p, in_l80_p, gro2_p, tp2_p, out_l80_p, 2, n_ling, 0, n_ling)
    got_l80 = read_bf16_buf(out_l80_b)
    # expert 0: 64*(0.5*1.0) + 16*(1.5*2.0) = 32 + 48 = 80.0; expert 1: 64*(-0.25*2.0) + 16*(0.75*-1.0) = -32 - 12 = -44.0
    assert got_l80[:e0_rows * n_ling] == [80.0] * (e0_rows * n_ling)
    assert got_l80[e0_rows * n_ling:(e0_rows + e1_rows) * n_ling] == [-44.0] * (e1_rows * n_ling)
    assert got_l80[(e0_rows + e1_rows) * n_ling:] == [canary_v] * ((tot_rows - e0_rows - e1_rows) * n_ling)

    # 3. g5n_kda_wy_prepare_256 -> g5n_kda_wy_state_256 (2-group async depbar_le(1) across 2 chunks = 40 rows) vs sh_delta_rule_column_128!
    wy_rows, wy_chunks = 40, 2
    st_init = [rng28.uniform(-0.05, 0.05) for _ in range(128 * 128)]
    sp_wy_b, sp_wy_p = make_f32_buf(st_init)
    sp_col_b, sp_col_p = make_f32_buf(st_init)
    si0_b, si0_p = make_u32_buf([0])
    srb_wy_b, srb_wy_p = make_u32_buf([0, wy_rows])
    srb_col_b, srb_col_p = make_u32_buf([0])
    src_col_b, src_col_p = make_u32_buf([wy_rows])
    q_wy_b, q_wy_p = make_bf16_buf([rng28.uniform(-0.35, 0.35) for _ in range(wy_rows * 128)])
    k_wy_b, k_wy_p = make_bf16_buf([rng28.uniform(-0.35, 0.35) for _ in range(wy_rows * 128)])
    v_wy_b, v_wy_p = make_bf16_buf([rng28.uniform(-0.35, 0.35) for _ in range(wy_rows * 128)])
    # Note g5n_kda_wy_prepare_256 takes raw log-decay forget_gate <= 0 (expf(fg)) whereas sh_delta_rule_column_128 also takes log-decay forget_gate (exp2(fg * log2e))!
    fg_wy_vals = [rng28.uniform(-0.25, -0.02) for _ in range(wy_rows * 128)]
    wg_wy_vals = [rng28.uniform(0.05, 0.35) for _ in range(wy_rows)]
    fg_wy_b, fg_wy_p = make_f32_buf(fg_wy_vals)
    wg_wy_b, wg_wy_p = make_f32_buf(wg_wy_vals)
    ws_wy_b, ws_wy_p = make_f32_buf([0.0] * (wy_chunks * 5 * 4096 + wy_chunks * 128))
    out_wy_b, out_wy_p = make_bf16_buf([0.0] * (wy_rows * 128))
    out_col_b, out_col_p = make_bf16_buf([0.0] * (wy_rows * 128))
    w28fns["g5n_kda_wy_prepare_256"](wy_chunks, 1, 1, 87040, srb_wy_p, 0, q_wy_p, k_wy_p, v_wy_p, fg_wy_p, wg_wy_p, ws_wy_p, 1, wy_chunks, wy_rows)
    w28fns["g5n_kda_wy_state_256"](1, 8, 1, 66048, sp_wy_p, 65536, si0_p, srb_wy_p, 0, ws_wy_p, out_wy_p, 1, wy_chunks, wy_rows, 1)
    w28fns["sh_delta_rule_column_128"](1, 1, 4, 0, sp_col_p, 65536, si0_p, srb_col_p, src_col_p, q_wy_p, k_wy_p, v_wy_p, fg_wy_p, wg_wy_p, out_col_p, 1, 1, 1, 1, 0, 0, 0, 0)
    assert_close("w28_g5n_kda_wy_state_256_out", read_bf16_buf(out_wy_b), read_bf16_buf(out_col_b), atol=3e-2, rtol=3e-2)
    assert_close("w28_g5n_kda_wy_state_256_state", list(sp_wy_b), list(sp_col_b), atol=4e-3, rtol=3e-2)

    # 4. d41_attend_split_decode_m1_128 (2-half swizzled depbar_le(1) stage_qk across splits=2) vs d41_attend_qt1_table_256 (hoisted loop barrier) on 20-token window!
    win_pos, ring_rows = 19, 128
    cache56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", cache56, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1)
    q16_b, q16_p = make_bf16_buf([rng28.uniform(-0.3, 0.3) for _ in range(16 * 512)])
    ring_vals = [rng28.uniform(-0.25, 0.25) if r < win_pos else 0.0 for r in range(ring_rows) for _ in range(512)]
    ring_sd_b, ring_sd_p = make_bf16_buf(ring_vals)
    ring_qt_b, ring_qt_p = make_bf16_buf(ring_vals)
    wkv_b, wkv_p = make_bf16_buf([rng28.uniform(-0.25, 0.25) for _ in range(512)])
    pos_d41_b, pos_d41_p = make_u32_buf([win_pos])
    zero_u32_b, zero_u32_p = make_u32_buf([0])
    srb_d41_b, srb_d41_p = make_u32_buf([0, 1])
    sri_d41_b, sri_d41_p = make_u32_buf([0])
    sink_b, sink_p = make_f32_buf([-2.5 + 0.1 * h for h in range(16)])
    rope_vals = []
    for p_i in range(32):
        ang = 0.03 * (p_i + 1)
        rope_vals.extend([math.sin(ang), math.cos(ang)])
    rope_b, rope_p = make_f32_buf(rope_vals)
    codes_sd_b, codes_sd_p = make_u8_buf([0] * 8448)
    codes_qt_b, codes_qt_p = make_u8_buf([0] * 8448)
    part_sd_b, part_sd_p = make_f32_buf([0.0] * (2 * 32 + 2 * 8192))
    cnt_sd_b, cnt_sd_p = make_u32_buf([0])
    qk_sc_d41 = 1.0 / math.sqrt(512.0)

    w28fns["d41_attend_split_decode_m1_128"](
        2, 1, 1, 0, ctypes.byref(cache56), 0, q16_p, zero_u32_p, zero_u32_p, zero_u32_p, 0, 0,
        wkv_p, ring_sd_p, ring_rows * 512, ring_rows, pos_d41_p, zero_u32_p, zero_u32_p, srb_d41_p, sri_d41_p,
        zero_u32_p, sink_p, qk_sc_d41, rope_p, 16, 0, codes_sd_p, part_sd_p, cnt_sd_p, 1, 2, 0, 0, 0, 0, 0, 1, 1, 1024,
    )
    w28fns["d41_attend_qt1_table_256"](
        1, 1, 1, 77632, ctypes.byref(cache56), 0, q16_p, 8192, zero_u32_p, zero_u32_p, zero_u32_p, 0, 0,
        wkv_p, ring_qt_p, ring_rows * 512, ring_rows, pos_d41_p, zero_u32_p, srb_d41_p, sri_d41_p,
        zero_u32_p, sink_p, qk_sc_d41, 0, 0, 0, rope_p, 448, 16, codes_qt_p, 8448, 1, 1, 0, 0, 0, 0, 1, 1024,
    )
    def decode_mxfp8_row(raw_u8):
        out_f = []
        for blk in range(256):
            sc = struct.unpack("<f", struct.pack("<I", raw_u8[8192 + blk] << 23))[0]
            for j in range(32):
                out_f.append(e4m3_u8_to_f32(raw_u8[blk * 32 + j]) * sc)
        return out_f
    assert_close("w28_d41_split_decode_m1_vs_attend_qt1_table", decode_mxfp8_row(list(codes_sd_b)), decode_mxfp8_row(list(codes_qt_b)), atol=6e-2, rtol=8e-2)

    print("  PASS wave28 multi-tile async MoE W2 (bf16_m64, fp8_m32) + ling_w2_k80_m32 + g5n_kda_wy_state_256 + d41_attend_split_decode_m1_128 CPU-exec")
    return 6


def _test_wave29_16warp_gqa_prefill_latent_prefill_and_2d_fp8_gemm():
    rng29 = random.Random(20261229)
    _, w29fns, _ = skl2_ast_c99.compile_and_load([
        (
            "skl2/kernels/attention.skl2",
            [
                "sh_gqa_shard_tiled_128_128_p",
                "sh_gqa_shard_tiled_128_128_d",
                "sh_gqa_shard_tiled_192_128_p",
                "sh_gqa_shard_tiled_192_128_d",
                "sh_gqa_shard_tiled_512_512_p",
                "sh_gqa_shard_tiled_512_512_d",
                "sh_attn_latent_prefill_512_64",
                "sh_attn_latent_partial_512_64_h2",
                "sh_attn_latent_prefill_512_0",
                "sh_attn_latent_partial_512_0_h2",
            ],
        ),
        (
            "skl2/kernels/mma_gemm.skl2",
            [
                "std_gemm_grp_fp8_128x128",
                "hy4_multi_linear_fp8_128x128",
            ],
        ),
    ])

    # 1. 16-warp sh_gqa_shard_tiled_{128_128,192_128,512_512}_p (branchless 0x80000000 q_off0/q_off1 m0_/m1_ L1-persist Q streaming
    #    + compile-time unroll(sub_=0..2) 32-key online-softmax sub-stepping) vs sh_gqa_shard_tiled_*_d across multi-tile KV
    #    PLUS explicit BF16 NaN (0x7FFF) canary in query_bf16[0..HD-1] proving inactive val1==0 tail lanes are 100% NaN-immune!
    for hd, vd, n_keys, page_slots, dyn_b, fn_p, fn_d in (
        (128, 128, 70, 128, 49152, "sh_gqa_shard_tiled_128_128_p", "sh_gqa_shard_tiled_128_128_d"),
        (192, 128, 70, 128, 49152, "sh_gqa_shard_tiled_192_128_p", "sh_gqa_shard_tiled_192_128_d"),
        (512, 512, 40, 64, 81920, "sh_gqa_shard_tiled_512_512_p", "sh_gqa_shard_tiled_512_512_d"),
    ):
        rows_g, heads_g = 3, 3
        slot_b = (hd + vd) * 2
        kv_vals = []
        for t in range(page_slots):
            if t < n_keys:
                kv_vals.extend([rng29.uniform(-0.25, 0.25) for _ in range(hd + vd)])
            else:
                kv_vals.extend([0.0] * (hd + vd))
        kv_b, kv_p = make_bf16_buf(kv_vals)
        pt_b, pt_p = make_u32_buf([0])
        err_b, err_p = make_u32_buf([0] * 16)
        blob112 = (ctypes.c_ubyte * 112)()
        struct.pack_into("<QQIIIIQIII", blob112, 0, kv_p, pt_p, 1, 1, 1, 0, err_p, 1, 0, 1)

        q_vals = [rng29.uniform(-0.3, 0.3) for _ in range(rows_g * heads_g * hd)]
        q_b, q_p = make_bf16_buf(q_vals)
        seq_b, seq_p = make_u32_buf([0] * rows_g)
        ctx_b, ctx_p = make_u32_buf([n_keys])
        rpos_b, rpos_p = make_u32_buf([35, 52, n_keys - 1])
        width = heads_g * vd
        sl_q = (width + vd - 1) // vd
        rec = width + ((sl_q + 1) << 1)
        dstr = rows_g * rec
        parts = vd // 256 if vd >= 512 else 1
        qk_sc = 1.0 / math.sqrt(float(hd))

        sp_b, sp_p = make_f32_buf([0.0] * dstr)
        sd_b, sd_p = make_f32_buf([0.0] * dstr)
        w29fns[fn_p](
            parts, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
            sp_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
        )
        w29fns[fn_d](
            rows_g * parts, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
            sd_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
        )
        sp_l, sd_l = list(sp_b), list(sd_b)
        for r in range(rows_g):
            rb = r * rec
            for h in range(heads_g):
                mp, rsp = sp_l[rb + width + 2 * h], sp_l[rb + width + 2 * h + 1]
                md, rsd = sd_l[rb + width + 2 * h], sd_l[rb + width + 2 * h + 1]
                assert_close(f"w29_{fn_p}_rmax_r{r}_h{h}", [mp], [md], atol=1e-4, rtol=1e-4)
                op = [sp_l[rb + h * vd + d] / rsp for d in range(vd)]
                od = [sd_l[rb + h * vd + d] / rsd for d in range(vd)]
                assert_close(f"w29_{fn_p}_vs_{fn_d}_r{r}_h{h}", op, od, atol=1.5e-2, rtol=1.5e-2)

        # Plant BF16 quiet NaNs (0x7FFF) across row 0 head 0 (elements 0..hd-1) where val1==0 lanes read & mask by 0.
        for d in range(hd):
            q_b[d] = 0x7FFF
        sp_nan_b, sp_nan_p = make_f32_buf([0.0] * dstr)
        w29fns[fn_p](
            parts, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
            sp_nan_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
        )
        sp_nan = list(sp_nan_b)
        for r in range(rows_g):
            rb = r * rec
            for h in range(heads_g):
                if r == 0 and h == 0:
                    continue
                rsp_n = sp_nan[rb + width + 2 * h + 1]
                assert math.isfinite(rsp_n) and rsp_n > 0.0, f"{fn_p} NaN leaked into (r={r}, h={h}) rsum={rsp_n}"
                op_n = [sp_nan[rb + h * vd + d] / rsp_n for d in range(vd)]
                od = [sd_l[rb + h * vd + d] / sd_l[rb + width + 2 * h + 1] for d in range(vd)]
                assert_close(f"w29_{fn_p}_nan_immune_r{r}_h{h}", op_n, od, atol=1.5e-2, rtol=1.5e-2)

    # 2. 16-warp sh_attn_latent_prefill_512_{64,0} across 40 keys (2 KV tiles) with rows=2, rows_per_block=2, heads_per_rank=16
    #    (exercising packed q_pk, r_pk, h_pk across both row 0 in wid 0..3 and row 1 in wid 4..7) vs sh_attn_latent_partial_512_{64,0}_h2!
    for rope_d, fn_pf, fn_pt in (
        (64, "sh_attn_latent_prefill_512_64", "sh_attn_latent_partial_512_64_h2"),
        (0, "sh_attn_latent_prefill_512_0", "sh_attn_latent_partial_512_0_h2"),
    ):
        dim_l = 512 + rope_d
        slot_l = dim_l * 2
        n_kl, pslots_l, rows_l, hpr_l = 40, 64, 2, 16
        kv_l = []
        for t in range(pslots_l):
            kv_l.extend([rng29.uniform(-0.25, 0.25) for _ in range(dim_l)] if t < n_kl else [0.0] * dim_l)
        kvl_b, kvl_p = make_bf16_buf(kv_l)
        ptl_b, ptl_p = make_u32_buf([0])
        errl_b, errl_p = make_u32_buf([0] * 16)
        cblob_l = (ctypes.c_ubyte * 112)()
        struct.pack_into("<QQIIIIQIII", cblob_l, 0, kvl_p, ptl_p, 1, 1, 1, 0, errl_p, 1, 0, 1)
        ql_b, ql_p = make_bf16_buf([rng29.uniform(-0.3, 0.3) for _ in range(rows_l * hpr_l * dim_l)])
        seql_b, seql_p = make_u32_buf([0, 0])
        ctxl_b, ctxl_p = make_u32_buf([n_kl])
        rposl_b, rposl_p = make_u32_buf([25, n_kl - 1])
        qk_scl = 1.0 / 24.0

        sel_l = (ctypes.c_ubyte * 88)()
        struct.pack_into("<IIII", sel_l, 48, hpr_l, 1, 0, 0)
        ppf_b, ppf_p = make_f32_buf([0.0] * (rows_l * hpr_l * 514))
        ppt_b, ppt_p = make_f32_buf([0.0] * (rows_l * hpr_l * 514))
        w29fns[fn_pf](
            1, 1, 1, 90112, ctypes.byref(cblob_l), ql_p, rows_l * hpr_l * dim_l, hpr_l, seql_p, ctxl_p, rposl_p,
            qk_scl, ppf_p, rows_l * hpr_l * 514, rows_l, 1, 0, ctypes.byref(sel_l), 2, pslots_l, pslots_l * slot_l, slot_l,
        )
        w29fns[fn_pt](
            hpr_l // 2, rows_l, 1, 0, ctypes.byref(cblob_l), ql_p, rows_l * hpr_l * dim_l, hpr_l, seql_p, ctxl_p, rposl_p,
            0, 0, 0, qk_scl, ppt_p, rows_l * hpr_l * 514, hpr_l, 1, 0, 0, 0, 0, pslots_l, pslots_l * slot_l, slot_l,
        )
        ppf_l, ppt_l = list(ppf_b), list(ppt_b)
        for rh in range(rows_l * hpr_l):
            hb = rh * 514
            opf = [ppf_l[hb + 2 + d] / ppf_l[hb + 1] for d in range(512)]
            opt = [ppt_l[hb + 2 + d] / ppt_l[hb + 1] for d in range(512)]
            assert_close(f"w29_{fn_pf}_vs_partial_rh{rh}", opf, opt, atol=1.5e-2, rtol=1.5e-2)

    # 3. 2D 2x4 warp-tiled std_gemm_grp_fp8_128x128 (rows=90 spanning wm_r0=0 & 64, out_dim=100 spanning wn_n0=0,32,64,96, in_dim=256)
    #    and hy4_multi_linear_fp8_128x128 (rows=75, out_n=101, k_dim=256) vs exact FP32 reference!
    fp8_lut = [(0x38, 1.0), (0x30, 0.5), (0x40, 2.0), (0xB8, -1.0)]
    in_g, out_g, rows_grp = 256, 100, 90
    w_codes = [fp8_lut[(n * 7 + (k >> 7) * 3) & 3][0] for n in range(out_g) for k in range(in_g)]
    w_floats = [fp8_lut[(n * 7 + (k >> 7) * 3) & 3][1] for n in range(out_g) for k in range(in_g)]
    sc_vals = [0.25 + 0.125 * ((n + kt) & 3) for kt in range(in_g >> 7) for n in range(out_g)]
    wg_b, wg_p = make_u8_buf(w_codes)
    sg_b, sg_p = make_f32_buf(sc_vals)
    act_vals = [0.125 * (((r * 5 + (k >> 6)) % 7) - 3) for r in range(rows_grp) for k in range(in_g)]
    ag_b, ag_p = make_bf16_buf(act_vals)
    smap_list = [rows_grp - 1 - r for r in range(rows_grp)]
    sm_b, sm_p = make_u32_buf(smap_list)
    gro_b, gro_p = make_u32_buf([0, rows_grp])
    canary_bf = bf16_u16_to_f32(f32_to_bf16_u16(-555.0))
    og_b, og_p = make_bf16_buf([-555.0] * (rows_grp * out_g + 8))
    w29fns["std_gemm_grp_fp8_128x128"](
        1, 1, 1, 98304, wg_p, ag_p, og_p, sg_p, gro_p, sm_p,
        (out_g * in_g) >> 4, (in_g >> 7) * out_g, 1, 1, in_g, out_g,
    )
    got_grp = read_bf16_buf(og_b)
    exp_grp = []
    for r in range(rows_grp):
        sr = smap_list[r]
        for n in range(out_g):
            acc_v = 0.0
            for kt in range(in_g >> 7):
                s_kt = sc_vals[n * (in_g >> 7) + kt]
                sub = 0.0
                for kk in range(128):
                    k = kt * 128 + kk
                    sub += act_vals[sr * in_g + k] * w_floats[n * in_g + k]
                acc_v += sub * s_kt
            exp_grp.append(acc_v)
    assert_close("w29_std_gemm_grp_fp8_128x128_2x4", got_grp[:rows_grp * out_g], exp_grp, atol=3e-2, rtol=1.5e-2)
    assert got_grp[rows_grp * out_g:] == [canary_bf] * 8

    rows_hy, out_hy = 75, 101
    wh_codes = [fp8_lut[(n * 5 + (k >> 7)) & 3][0] for n in range(out_hy) for k in range(in_g)]
    wh_floats = [fp8_lut[(n * 5 + (k >> 7)) & 3][1] for n in range(out_hy) for k in range(in_g)]
    sh_vals = [0.5 + 0.25 * ((n + kt) & 1) for kt in range(in_g >> 7) for n in range(out_hy)]
    wh_b, wh_p = make_u8_buf(wh_codes)
    sh_b, sh_p = make_f32_buf(sh_vals)
    oh_b, oh_p = make_bf16_buf([-555.0] * (rows_hy * out_hy + 8))
    args_hy = (ctypes.c_ubyte * 136)()
    struct.pack_into("<QQQQ", args_hy, 0, wh_p, 0, 0, 0)
    struct.pack_into("<QQQQ", args_hy, 32, sh_p, 0, 0, 0)
    struct.pack_into("<QQQQ", args_hy, 64, oh_p, 0, 0, 0)
    struct.pack_into("<IIII", args_hy, 96, out_hy, 0, 0, 0)
    struct.pack_into("<IIIIII", args_hy, 112, 0, 1, 1, 1, 1, 1)
    w29fns["hy4_multi_linear_fp8_128x128"](1, 1, 1, 98304, ctypes.byref(args_hy), ag_p, rows_hy, in_g)
    got_hy = read_bf16_buf(oh_b)
    exp_hy = []
    for r in range(rows_hy):
        for n in range(out_hy):
            acc_v = 0.0
            for kt in range(in_g >> 7):
                s_kt = sh_vals[n * (in_g >> 7) + kt]
                sub = sum(act_vals[r * in_g + kt * 128 + kk] * wh_floats[n * in_g + kt * 128 + kk] for kk in range(128))
                acc_v += sub * s_kt
            exp_hy.append(acc_v)
    assert_close("w29_hy4_multi_linear_fp8_128x128_2x4", got_hy[:rows_hy * out_hy], exp_hy, atol=3e-2, rtol=1.5e-2)
    assert got_hy[rows_hy * out_hy:] == [canary_bf] * 8

    print("  PASS wave29 16-warp sh_gqa_shard_tiled_{128,192,512}_p (+NaN tail immunity) + 16-warp sh_attn_latent_prefill_512_{64,0} + 2D 2x4 FP8 128x128 GEMMs CPU-exec")
    return 7


def _test_wave30_gqa256_d41_rope_bf16_tail_unaligned_scales_and_cell96():
    rng30 = random.Random(20261230)
    _, w30fns, _ = skl2_ast_c99.compile_and_load([
        (
            "skl2/kernels/attention.skl2",
            [
                "sh_gqa_shard_tiled_256_256_p",
                "sh_gqa_shard_tiled_256_256_d",
                "d41_attend_qt2_freq_256",
                "d41_attend_qt2_table_256",
            ],
        ),
        (
            "skl2/kernels/mma_gemm.skl2",
            [
                "std_gemm_mma_bf16_128",
                "std_gemm_mma_mxfp4_128",
                "std_gemm_mma_nvfp4_128",
            ],
        ),
        ("skl2/kernels/moe_mma.skl2", ["std_cell_mma_128"]),
    ])

    # 1. sh_gqa_shard_tiled_256_256_p (Q_REGS=99, 4160 B static SMEM) vs 16-warp sh_gqa_shard_tiled_256_256_d + NaN tail canary.
    hd, vd, n_keys, page_slots, dyn_b = 256, 256, 40, 64, 49408
    rows_g, heads_g = 3, 3
    slot_b = (hd + vd) * 2
    kv_vals = []
    for t in range(page_slots):
        kv_vals.extend([rng30.uniform(-0.25, 0.25) for _ in range(hd + vd)] if t < n_keys else [0.0] * (hd + vd))
    kv_b, kv_p = make_bf16_buf(kv_vals)
    pt_b, pt_p = make_u32_buf([0])
    err_b, err_p = make_u32_buf([0] * 16)
    blob112 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", blob112, 0, kv_p, pt_p, 1, 1, 1, 0, err_p, 1, 0, 1)
    q_b, q_p = make_bf16_buf([rng30.uniform(-0.3, 0.3) for _ in range(rows_g * heads_g * hd)])
    seq_b, seq_p = make_u32_buf([0] * rows_g)
    ctx_b, ctx_p = make_u32_buf([n_keys])
    rpos_b, rpos_p = make_u32_buf([17, 29, n_keys - 1])
    width = heads_g * vd
    rec = width + (((width + vd - 1) // vd + 1) << 1)
    dstr = rows_g * rec
    qk_sc = 1.0 / 16.0
    sp_b, sp_p = make_f32_buf([0.0] * dstr)
    sd_b, sd_p = make_f32_buf([0.0] * dstr)
    w30fns["sh_gqa_shard_tiled_256_256_p"](
        1, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
        sp_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
    )
    w30fns["sh_gqa_shard_tiled_256_256_d"](
        rows_g, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
        sd_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
    )
    sp_l, sd_l = list(sp_b), list(sd_b)
    for r in range(rows_g):
        rb = r * rec
        for h in range(heads_g):
            op = [sp_l[rb + h * vd + d] / sp_l[rb + width + 2 * h + 1] for d in range(vd)]
            od = [sd_l[rb + h * vd + d] / sd_l[rb + width + 2 * h + 1] for d in range(vd)]
            assert_close(f"w30_gqa_256_p_vs_d_r{r}_h{h}", op, od, atol=1.5e-2, rtol=1.5e-2)
    for d in range(hd):
        q_b[d] = 0x7FFF
    sp_nan_b, sp_nan_p = make_f32_buf([0.0] * dstr)
    w30fns["sh_gqa_shard_tiled_256_256_p"](
        1, 1, 1, dyn_b, ctypes.byref(blob112), q_p, heads_g, 1, seq_p, ctx_p, rpos_p, qk_sc,
        sp_nan_p, dstr, rows_g, 0, 0, 0, 0, 0, 0, page_slots, page_slots * slot_b, slot_b,
    )
    sp_nan = list(sp_nan_b)
    for r in range(1, rows_g):
        rb = r * rec
        for h in range(heads_g):
            rsp_n = sp_nan[rb + width + 2 * h + 1]
            assert math.isfinite(rsp_n) and rsp_n > 0.0
            op_n = [sp_nan[rb + h * vd + d] / rsp_n for d in range(vd)]
            od = [sd_l[rb + h * vd + d] / sd_l[rb + width + 2 * h + 1] for d in range(vd)]
            assert_close(f"w30_gqa_256_p_nan_r{r}_h{h}", op_n, od, atol=1.5e-2, rtol=1.5e-2)

    # 2. d41_attend_qt2_freq_256 vs d41_attend_qt2_table_256 (shared 8-pair RoPE precomputation across qt=0..1, hi=0..1).
    win_pos, ring_rows = 15, 128
    cache56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", cache56, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1)
    q32_b, q32_p = make_bf16_buf([rng30.uniform(-0.3, 0.3) for _ in range(32 * 512)])
    ring_vals = [rng30.uniform(-0.25, 0.25) if r < win_pos else 0.0 for r in range(ring_rows) for _ in range(512)]
    ring_b, ring_p = make_bf16_buf(ring_vals)
    wkv_b, wkv_p = make_bf16_buf([rng30.uniform(-0.25, 0.25) for _ in range(512)])
    pos_b, pos_p = make_u32_buf([win_pos])
    z_b, z_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0, 1])
    sri_b, sri_p = make_u32_buf([0])
    sink32_b, sink32_p = make_f32_buf([-4.0] * 32)
    freqs = [1.0 / (10000.0 ** (j / 32.0)) for j in range(32)]
    freq_b, freq_p = make_f32_buf(freqs)
    rope_tbl = []
    for f in freqs:
        ang = float(win_pos) * f
        rope_tbl.extend([math.sin(ang), math.cos(ang)])
    rope_b, rope_p = make_f32_buf(rope_tbl)
    codes_fr_b, codes_fr_p = make_u8_buf([0] * (2 * 8448))
    codes_tb_b, codes_tb_p = make_u8_buf([0] * (2 * 8448))
    qk_sc_d41 = 1.0 / math.sqrt(512.0)
    w30fns["d41_attend_qt2_freq_256"](
        1, 1, 1, 77632, ctypes.byref(cache56), 0, q32_p, 8192, z_p, z_p, z_p, 0, 0,
        wkv_p, ring_p, ring_rows * 512, ring_rows, pos_p, z_p, srb_p, sri_p,
        z_p, sink32_p, qk_sc_d41, 0, 0, freq_p, 0, 448, 16, codes_fr_p, 8448, 1, 1, 0, 0, 0, 0, 1, 1024,
    )
    w30fns["d41_attend_qt2_table_256"](
        1, 1, 1, 77632, ctypes.byref(cache56), 0, q32_p, 8192, z_p, z_p, z_p, 0, 0,
        wkv_p, ring_p, ring_rows * 512, ring_rows, pos_p, z_p, srb_p, sri_p,
        z_p, sink32_p, qk_sc_d41, 0, 0, 0, rope_p, 448, 16, codes_tb_p, 8448, 1, 1, 0, 0, 0, 0, 1, 1024,
    )
    def dec_qt2(raw_u8):
        vals = []
        for qt in range(2):
            off = qt * 8448
            for blk in range(256):
                sc = struct.unpack("<f", struct.pack("<I", raw_u8[off + 8192 + blk] << 23))[0]
                for j in range(32):
                    vals.append(e4m3_u8_to_f32(raw_u8[off + blk * 32 + j]) * sc)
        return vals
    assert_close("w30_d41_qt2_freq_vs_table_rope", dec_qt2(list(codes_fr_b)), dec_qt2(list(codes_tb_b)), atol=1e-3, rtol=1e-3)

    # 3. std_gemm_mma_bf16_128 with odd in_dim=77 (64 K64 + 13 tail exercising loop-compacted std_mma_load_bf16_vec8 for rem=8 & rem=5).
    mb, nb, kb = 19, 21, 77
    wb_vals = [0.125 * (((n * 3 + k) % 7) - 3) for n in range(nb) for k in range(kb)]
    ab_vals = [0.25 * (((r * 5 + k) % 5) - 2) for r in range(mb) for k in range(kb)]
    wb_b, wb_p = make_bf16_buf(wb_vals)
    ab_b, ab_p = make_bf16_buf([0.0] + ab_vals)
    ob_b, ob_p = make_bf16_buf([0.0] * (mb * nb))
    of_b, of_p = make_f32_buf([-99.0] * (mb * nb))
    w30fns["std_gemm_mma_bf16_128"](
        1, 1, 1, 0, wb_p, ab_p + 2, ob_p, of_p, 0, 0, 0, 0, 0, 0,
        (nb * kb * 2) >> 4, 0, 0, 1, 0, mb, 0, kb, nb, nb, 0,
    )
    exp_bf = [sum(ab_vals[r * kb + k] * wb_vals[n * kb + k] for k in range(kb)) for r in range(mb) for n in range(nb)]
    assert_close("w30_std_gemm_mma_bf16_128_odd_k77_unaln", list(of_b), exp_bf, atol=2e-2, rtol=2e-3)

    # 4. std_gemm_mma_mxfp4_128 (sc_row_stride=3) & std_gemm_mma_nvfp4_128 (sc_row_stride=6) exercising std_gemm_q_load_sc_slow.
    m4, n4, k4 = 17, 13, 96
    w4_bytes = []
    sc_mx4 = []
    sc_nv4 = []
    for c in range(n4):
        w4_bytes.extend(([0x22] * 16 + [0x44] * 16) + ([0x33] * 16))
        sc_mx4.extend([127, 126, 128])
        sc_nv4.extend([0x38, 0x40, 0x30, 0x38, 0x38, 0x30])
    w4_b, w4_p = make_u8_buf(w4_bytes)
    sc_mx4_b, sc_mx4_p = make_u8_buf(sc_mx4)
    sc_nv4_b, sc_nv4_p = make_u8_buf(sc_nv4)
    gsc4_b, gsc4_p = make_f32_buf([0.5])
    a4_b, a4_p = make_bf16_buf([0.5] * (m4 * k4))
    ob4_b, ob4_p = make_bf16_buf([0.0] * (m4 * n4))
    of_mx4_b, of_mx4_p = make_f32_buf([-99.0] * (m4 * n4))
    w30fns["std_gemm_mma_mxfp4_128"](
        1, 1, 1, 0, w4_p, a4_p, ob4_p, of_mx4_p, 0, sc_mx4_p, gsc4_p, 0, 0, 0,
        (n4 * (k4 // 2)) >> 4, n4 * 3, 3, 1, 0, m4, 0, k4, n4, n4, 0,
    )
    exp_mx4 = [16.0 * 1.0 * 1.0 + 16.0 * 2.0 * 0.5 + 16.0 * 1.5 * 2.0] * (m4 * n4)
    assert_close("w30_std_gemm_mma_mxfp4_128_sc_slow", list(of_mx4_b), exp_mx4, atol=1e-2, rtol=1e-3)

    of_nv4_b, of_nv4_p = make_f32_buf([-99.0] * (m4 * n4))
    w30fns["std_gemm_mma_nvfp4_128"](
        1, 1, 1, 0, w4_p, a4_p, ob4_p, of_nv4_p, 0, sc_nv4_p, gsc4_p, 0, 0, 0,
        (n4 * (k4 // 2)) >> 4, n4 * 6, 6, 1, 0, m4, 0, k4, n4, n4, 0,
    )
    exp_nv4 = [0.5 * (8.0 * 1.0 * 1.0 + 8.0 * 1.0 * 2.0 + 8.0 * 2.0 * 0.5 + 8.0 * 2.0 * 1.0 + 8.0 * 1.5 * 1.0 + 8.0 * 1.5 * 0.5)] * (m4 * n4)
    assert_close("w30_std_gemm_mma_nvfp4_128_sc_slow", list(of_nv4_b), exp_nv4, atol=1e-2, rtol=1e-3)

    # 5. 96-reg 20-warp std_cell_mma_128 with unaligned act pointer (+2 bytes, unaln != 0) + double-buffered std_mma_k32_consume_addr.
    mc, nc, kc = 21, 17, 64
    seg_c = bytearray(2 * 2 * 272)
    for st_i, nib in ((0, 0x22), (1, 0x44)):
        for lc in range(2):
            base = (st_i * 2 + lc) * 272
            for r16 in range(16):
                if lc * 16 + r16 < nc:
                    seg_c[base + r16 * 16:base + (r16 + 1) * 16] = bytes([nib]) * 16
                    seg_c[base + 256 + r16] = 127
    sc_b, sc_p = make_u8_buf(list(seg_c))
    seg_blob_c = (ctypes.c_ubyte * 128)()
    struct.pack_into("<Q", seg_blob_c, 0, sc_p)
    ac_vals = [0.25 + 0.125 * (r & 3) for r in range(mc) for _ in range(kc)]
    ac_b, ac_p = make_bf16_buf([0.0] + ac_vals)
    groc_b, groc_p = make_u32_buf([0, mc])
    obc_b, obc_p = make_bf16_buf([0.0] * (mc * nc))
    ofc_b, ofc_p = make_f32_buf([-55.0] * (mc * nc))
    w30fns["std_cell_mma_128"](
        1, 1, 1, 0, ctypes.byref(seg_blob_c), ac_p + 2, obc_p, ofc_p, 0, groc_p, 0, 0,
        0, 0, 0, 4, 2, 32, 0x0101, 1, 0, kc, nc, nc, 0,
    )
    exp_c = [(32.0 * 1.0 + 32.0 * 2.0) * (0.25 + 0.125 * (r & 3)) for r in range(mc) for _ in range(nc)]
    assert_close("w30_std_cell_mma_128_96reg_unaln", list(ofc_b), exp_c, atol=2e-2, rtol=1e-3)

    print("  PASS wave30 sh_gqa_256_p (+NaN canary) + d41_attend_qt2 RoPE precompute + bf16_128 odd/unaln tail + mxfp4/nvfp4 slow scales + 96-reg cell_mma unaln CPU-exec")
    return 8


def _test_wave31_fp8_mxfp8_pingpong_and_24warp_head_cert_64x64():
    _, w31fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_fp8_128", "std_gemm_mma_mxfp8_128"]),
        ("skl2/kernels/head.skl2", ["head_certified_fp8_score_mma_64x64"]),
    ])
    gsc_b, gsc_p = make_f32_buf([1.0])

    # 1. std_gemm_mma_fp8_128: distinct values across each 16-element ks_=0..3 slice to test ping-pong w0_/w1_/ac_.
    mf, nf, kf = 37, 21, 128
    e4_codes = [0x38, 0x40, 0x30, 0x3C]  # 1.0, 2.0, 0.5, 1.5
    e4_vals = [1.0, 2.0, 0.5, 1.5]
    wf_bytes = []
    for c in range(nf):
        for kt in range(2):
            for ks in range(4):
                wf_bytes.extend([e4_codes[(ks + c + kt) & 3]] * 16)
    wf_b, wf_p = make_u8_buf(wf_bytes)
    scf_b, scf_p = make_f32_buf([0.75 + 0.125 * (c & 3) for c in range(nf)])
    af_vals = []
    for r in range(mf):
        for kt in range(2):
            for ks in range(4):
                af_vals.extend([0.25 * (1 + ((r + ks + kt) & 3))] * 16)
    af_b, af_p = make_bf16_buf(af_vals)
    obf_b, obf_p = make_bf16_buf([0.0] * (mf * nf))
    off_b, off_p = make_f32_buf([-99.0] * (mf * nf))
    w31fns["std_gemm_mma_fp8_128"](
        1, 1, 1, 0, wf_p, af_p, obf_p, off_p, 0, scf_p, gsc_p, 0, 0, 0,
        (nf * kf) >> 4, nf, 1, 1, 0, mf, 0, kf, nf, nf, 0,
    )
    exp_f = []
    for r in range(mf):
        for c in range(nf):
            acc_v = 0.0
            for kt in range(2):
                for ks in range(4):
                    acc_v += 16.0 * (0.25 * (1 + ((r + ks + kt) & 3))) * e4_vals[(ks + c + kt) & 3]
            exp_f.append(acc_v * (0.75 + 0.125 * (c & 3)))
    assert_close("w31_std_gemm_mma_fp8_128_pingpong", list(off_b), exp_f, atol=1e-2, rtol=1e-3)

    # 2. std_gemm_mma_mxfp8_128: distinct ks_=0..3 slices + distinct UE8M0 scales per 32-element half.
    scm_bytes = []
    for c in range(nf):
        scm_bytes.extend([126 + (c & 1), 127 + (c & 1), 128, 126])
    scm_b, scm_p = make_u8_buf(scm_bytes)
    ofm_b, ofm_p = make_f32_buf([-88.0] * (mf * nf))
    w31fns["std_gemm_mma_mxfp8_128"](
        1, 1, 1, 0, wf_p, af_p, obf_p, ofm_p, 0, scm_p, gsc_p, 0, 0, 0,
        (nf * kf) >> 4, nf * 4, 4, 1, 0, mf, 0, kf, nf, nf, 0,
    )
    ue_map = {126: 0.5, 127: 1.0, 128: 2.0}
    exp_m = []
    for r in range(mf):
        for c in range(nf):
            scs = [ue_map[126 + (c & 1)], ue_map[127 + (c & 1)], 2.0, 0.5]
            acc_v = 0.0
            for kt in range(2):
                for ks in range(4):
                    sc_u = scs[kt * 2 + (ks >> 1)]
                    acc_v += 16.0 * (0.25 * (1 + ((r + ks + kt) & 3))) * e4_vals[(ks + c + kt) & 3] * sc_u
            exp_m.append(acc_v)
    assert_close("w31_std_gemm_mma_mxfp8_128_pingpong", list(ofm_b), exp_m, atol=1e-2, rtol=1e-3)

    # 3. head_certified_fp8_score_mma_64x64 (24-warp 80-reg batched LDS): rows=50, cand=53, hidden_dim=128 (2 tiles, 4 grps).
    mh, nh, kh, stride_h = 50, 53, 128, 64
    h_vals = [0.25 * (1 + ((r + (k >> 5)) & 3)) for r in range(mh) for k in range(kh)]
    h_b, h_p = make_bf16_buf(h_vals)
    sp_bytes = [e4_codes[(c + (k >> 4)) & 3] for c in range(nh) for k in range(kh)]
    sp_b, sp_p = make_u8_buf(sp_bytes)
    ssc_vals = [0.5 + 0.25 * ((c + g) & 3) for c in range(nh) for g in range(4)]
    ssc_b, ssc_p = make_f32_buf(ssc_vals)
    cn_vals = [0.125 * (1 + ((c + g) & 3)) for c in range(nh) for g in range(4)]
    cn_b, cn_p = make_f32_buf(cn_vals)
    hn_vals = []
    for r in range(mh):
        row_hn = [0.5 * (1 + ((r + g) & 3)) for g in range(4)] + [0.0] * (stride_h - 4)
        hn_vals.extend(row_hn)
    hn_b, hn_p = make_f32_buf(hn_vals)
    cs_b, cs_p = make_f32_buf([-1.0] * (mh * stride_h))
    bd_b, bd_p = make_f32_buf([-1.0] * (mh * stride_h))
    w31fns["head_certified_fp8_score_mma_64x64"](
        1, 1, 1, 0, h_p, sp_p, ssc_p, cn_p, hn_p, cs_p, bd_p, stride_h, mh, nh, kh,
    )
    cs_out, bd_out = list(cs_b), list(bd_b)
    exp_cs, got_cs, exp_bd, got_bd = [], [], [], []
    u_eps = 5.9604645e-8
    g_f = (10.0 * u_eps) / (1.0 - 10.0 * u_eps)
    bsc = 1.0 + g_f
    for r in range(mh):
        for c in range(nh):
            sc_tot = 0.0
            bd_tot = 0.0
            for g in range(4):
                gdot = 16.0 * (0.25 * (1 + ((r + g) & 3))) * e4_vals[(c + g * 2) & 3] + 16.0 * (0.25 * (1 + ((r + g) & 3))) * e4_vals[(c + g * 2 + 1) & 3]
                sc_tot += gdot * (0.5 + 0.25 * ((c + g) & 3))
                bd_tot += (0.125 * (1 + ((c + g) & 3))) * (0.5 * (1 + ((r + g) & 3)))
            exp_cs.append(sc_tot)
            got_cs.append(cs_out[r * stride_h + c])
            exp_bd.append(bd_tot * bsc)
            got_bd.append(bd_out[r * stride_h + c])
    assert_close("w31_head_certified_fp8_score_mma_64x64_scores", got_cs, exp_cs, atol=1e-3, rtol=1e-4)
    assert_close("w31_head_certified_fp8_score_mma_64x64_bounds", got_bd, exp_bd, atol=1e-3, rtol=1e-4)

    print("  PASS wave31 std_gemm_mma_{fp8,mxfp8}_128 ping-pong + 24-warp head_certified_fp8_score_mma_64x64 CPU-exec")
    return 3


def _test_wave32_idx_merge_topk_24warp_g5n_w2_m64_and_12warp_d41_m0():
    rng32 = random.Random(20261232)
    _, w32fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/indexer.skl2", ["idx_shard_topk_256", "idx_select_merge_256"]),
        ("skl2/kernels/moe_mma.skl2", ["g5n_moe_mma_w2_k128_fp8_m64"]),
        ("skl2/kernels/attention.skl2", ["d41_attend_split_decode_m0_128", "d41_attend_split_decode_m1_128"]),
    ])

    # 1. idx_shard_topk_256 & idx_select_merge_256 (2x unrolled ldg64_persist + ureg loops) with ties and odd keep=13!
    degree, keep, k_sel, bound_pos = 2, 13, 8, 40
    rank_stride = keep
    pairs_u32 = []
    all_items = []
    for d in range(degree):
        for j in range(keep):
            pos = d * 17 + j
            sc = 1.5 if j in (2, 7) else round(-0.5 + 0.25 * ((pos * 3) % 11), 4)
            sc_bits = struct.unpack("<I", struct.pack("<f", sc))[0]
            pairs_u32.extend([sc_bits, pos])
            if pos < bound_pos:
                all_items.append((-sc, pos))
    all_items.sort()
    exp_top = sorted(pos for _, pos in all_items[:k_sel])
    gath_b, gath_p = make_u32_buf(pairs_u32)
    sel0_b, sel0_p = make_u32_buf([999] * k_sel)
    w32fns["idx_shard_topk_256"](1, 1, 1, 0, gath_p, sel0_p, rank_stride, degree, keep, bound_pos, k_sel, 0)
    assert list(sel0_b) == exp_top, f"idx_shard_topk_256: got {list(sel0_b)}, expected {exp_top}"

    seq_b, seq_p = make_u32_buf([0])
    ctx_b, ctx_p = make_u32_buf([bound_pos])
    rp_b, rp_p = make_u32_buf([bound_pos - 1])
    err_b, err_p = make_u32_buf([0] * 16)
    sel1_b, sel1_p = make_u32_buf([999] * k_sel)
    w32fns["idx_select_merge_256"](
        1, 1, 1, 0, gath_p, sel1_p, seq_p, ctx_p, rp_p, err_p, rank_stride, degree, 1, keep, k_sel, 4, 4,
    )
    assert list(sel1_b) == exp_top, f"idx_select_merge_256: got {list(sel1_b)}, expected {exp_top}"

    # 2. 24-warp 80-reg g5n_moe_mma_w2_k128_fp8_m64 across 2 active experts (G5N_HIDDEN=4096, G5N_EXPERTS=288, n_tiles_slice=2 -> cols 0..255).
    hid_g5, k128, exps_g5 = 4096, 128, 288
    e0_r, e1_r, tot_r = 5, 7, 15
    gro_list = [0, e0_r, e0_r + e1_r] + [e0_r + e1_r] * (exps_g5 - 1)
    tp_list = [0, 2, 4] + [4] * (exps_g5 - 1)
    gro_b, gro_p = make_u32_buf(gro_list)
    tp_b, tp_p = make_u32_buf(tp_list)
    w2_b, w2_p = make_u8_buf([f32_to_e4m3_u8(0.5)] * (hid_g5 * k128) + [f32_to_e4m3_u8(1.0)] * (hid_g5 * k128))
    s2_b, s2_p = make_f32_buf([0.5] * hid_g5 + [0.25] * hid_g5)
    in_b, in_p = make_bf16_buf([1.0] * (e0_r * k128) + [2.0] * (e1_r * k128) + [9.0] * ((tot_r - e0_r - e1_r) * k128))
    canary_v = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))
    out_cols = 256
    out_b, out_p = make_bf16_buf([-777.0] * (tot_r * out_cols))
    w32fns["g5n_moe_mma_w2_k128_fp8_m64"](1, 1, 1, 65536, w2_p, s2_p, in_p, gro_p, tp_p, out_p, 0, 2, 0)
    got_g5 = read_bf16_buf(out_b)
    assert got_g5[:e0_r * out_cols] == [32.0] * (e0_r * out_cols)
    assert got_g5[e0_r * out_cols:(e0_r + e1_r) * out_cols] == [64.0] * (e1_r * out_cols)
    assert got_g5[(e0_r + e1_r) * out_cols:] == [canary_v] * ((tot_r - e0_r - e1_r) * out_cols)

    # 3. 12-warp d41_attend_split_decode_m0_128 (q_hi[4] cached in registers, 32068 B SMEM, 2-group async stage_qk)
    #    emitting BF16 output directly vs d41_attend_split_decode_m1_128 MXFP8 output on 22-token window!
    win_pos, ring_rows = 21, 64
    cache56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIIII", cache56, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1)
    q16_b, q16_p = make_bf16_buf([rng32.uniform(-0.3, 0.3) for _ in range(16 * 512)])
    ring_vals = [rng32.uniform(-0.25, 0.25) if r < win_pos else 0.0 for r in range(ring_rows) for _ in range(512)]
    r0_b, r0_p = make_bf16_buf(ring_vals)
    r1_b, r1_p = make_bf16_buf(ring_vals)
    wkv_b, wkv_p = make_bf16_buf([rng32.uniform(-0.25, 0.25) for _ in range(512)])
    pos_b, pos_p = make_u32_buf([win_pos])
    z_b, z_p = make_u32_buf([0])
    srb_b, srb_p = make_u32_buf([0, 1])
    sri_b, sri_p = make_u32_buf([0])
    sink_b, sink_p = make_f32_buf([-2.0 + 0.1 * h for h in range(16)])
    rope_b, rope_p = make_f32_buf([v for p_i in range(32) for v in (math.sin(0.02 * (p_i + 1)), math.cos(0.02 * (p_i + 1)))])
    out_m0_b, out_m0_p = make_bf16_buf([0.0] * (16 * 512))
    codes_m1_b, codes_m1_p = make_u8_buf([0] * 8448)
    p0_b, p0_p = make_f32_buf([0.0] * (2 * 32 + 2 * 8192))
    p1_b, p1_p = make_f32_buf([0.0] * (2 * 32 + 2 * 8192))
    c0_b, c0_p = make_u32_buf([0])
    c1_b, c1_p = make_u32_buf([0])
    qk_sc = 1.0 / math.sqrt(512.0)
    w32fns["d41_attend_split_decode_m0_128"](
        2, 1, 1, 0, ctypes.byref(cache56), 0, q16_p, z_p, z_p, z_p, 0, 0,
        wkv_p, r0_p, ring_rows * 512, ring_rows, pos_p, z_p, z_p, srb_p, sri_p,
        z_p, sink_p, qk_sc, rope_p, 16, out_m0_p, 0, p0_p, c0_p, 1, 2, 0, 0, 0, 0, 0, 1, 1, 1024,
    )
    w32fns["d41_attend_split_decode_m1_128"](
        2, 1, 1, 0, ctypes.byref(cache56), 0, q16_p, z_p, z_p, z_p, 0, 0,
        wkv_p, r1_p, ring_rows * 512, ring_rows, pos_p, z_p, z_p, srb_p, sri_p,
        z_p, sink_p, qk_sc, rope_p, 16, 0, codes_m1_p, p1_p, c1_p, 1, 2, 0, 0, 0, 0, 0, 1, 1, 1024,
    )
    raw1 = list(codes_m1_b)
    dec_m1 = [
        e4m3_u8_to_f32(raw1[idx]) * (0.0 if raw1[8192 + (idx >> 5)] == 0 else math.ldexp(1.0, raw1[8192 + (idx >> 5)] - 127))
        for idx in range(8192)
    ]
    assert_close("w32_d41_split_decode_m0_vs_m1_12warp", read_bf16_buf(out_m0_b), dec_m1, atol=3e-2, rtol=4e-2)

    print("  PASS wave32 idx_shard_topk_256 + idx_select_merge_256 + 24-warp g5n_moe_mma_w2_k128_fp8_m64 + 12-warp d41_attend_split_decode_m0_128 CPU-exec")
    return 4


def _test_wave33_xor_head_proj_q38_draft_gqa128_and_nvfp4_w2():
    rng33 = random.Random(20261233)
    _, w33fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/head.skl2", ["head_logits_rows_pdl_bf16", "head_candidate_256_1024_pdl_bf16", "draft_q38_greedy_table_256"]),
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_batch16_n16"]),
        ("skl2/kernels/attention.skl2", ["draft_split_gqa128_ring_256", "draft_split_gqa128_g53f_256", "sh_gqa_shard_tiled_128_128_d"]),
        ("skl2/kernels/moe_mma.skl2", ["moe_nvfp4_skinny_w2_single_l16"]),
    ])

    # 1. 24-warp XOR-swizzled head_logits_rows_pdl_bf16 + head_candidate_256_1024_pdl_bf16 (stage[8192]):
    rows_h, hid_h, voc_h = 2, 128, 150
    act_vals = [rng33.uniform(-0.4, 0.4) for _ in range(rows_h * hid_h)]
    wt_vals = [rng33.uniform(-0.3, 0.3) for _ in range(voc_h * hid_h)]
    act_b, act_p = make_bf16_buf(act_vals)
    wt_b, wt_p = make_bf16_buf(wt_vals)
    act_q, wt_q = read_bf16_buf(act_b), read_bf16_buf(wt_b)
    lg_b, lg_p = make_f32_buf([0.0] * (rows_h * voc_h))
    cs_b, cs_p = make_f32_buf([0.0] * rows_h)
    ct_b, ct_p = make_u32_buf([0] * rows_h)
    w33fns["head_logits_rows_pdl_bf16"](2, rows_h, 1, 0, act_p, wt_p, lg_p, rows_h, hid_h, voc_h, voc_h)
    w33fns["head_candidate_256_1024_pdl_bf16"](1, rows_h, 1, 0, act_p, wt_p, 0, cs_p, ct_p, rows_h, hid_h, voc_h)
    ref_lg = [sum(act_q[r * hid_h + k] * wt_q[v * hid_h + k] for k in range(hid_h)) for r in range(rows_h) for v in range(voc_h)]
    assert_close("w33_head_logits_xor_stage8192", list(lg_b), ref_lg, atol=1e-4, rtol=1e-4)
    for r in range(rows_h):
        row_slice = ref_lg[r * voc_h:(r + 1) * voc_h]
        best_v = max(range(voc_h), key=lambda i: row_slice[i])
        assert ct_b[r] == best_v, f"row {r}: got {ct_b[r]} vs {best_v}"
        assert_close(f"w33_head_cand_score_r{r}", [cs_b[r]], [row_slice[best_v]], atol=1e-4, rtol=1e-4)

    # 2. 24-warp draft_q38_greedy_table_256 (sc register-broadcast reuse) & 32-warp draft_q38_refined_256 (ref[0..1023] codes reuse):
    anc_b, anc_p = make_u32_buf([3])
    cand_b, cand_p = make_u32_buf([i & 7 for i in range(32)])
    raw_b, raw_p = make_bf16_buf([0.125] * (2 * 5120))
    rms_b, rms_p = make_f32_buf([1.0, 0.5])
    qry_b, qry_p = make_bf16_buf([0.25] * (2 * 1536))
    nrm_b, nrm_p = make_bf16_buf([1.0] * 5120)
    hd_b, hd_p = make_bf16_buf([0.05 * (t + 1) for t in range(8) for _ in range(5120)])
    tg_b, tg_p = make_bf16_buf([0.1 * (t + 1) for t in range(8) for _ in range(512)])
    tsv_b, tsv_p = make_bf16_buf([0.2] * (8 * 1024))
    bias_b, bias_p = make_bf16_buf([0.0] * 512)
    tbl_b, tbl_p = make_u32_buf([99] * 16)
    atbl_b, atbl_p = make_u32_buf([99] * 16)
    cnf_b, cnf_p = make_f32_buf([0.0] * 16)
    acnf_b, acnf_p = make_f32_buf([0.0] * 16)
    w33fns["draft_q38_greedy_table_256"](1, 1, 1, 0, anc_p, cand_p, raw_p, rms_p, qry_p, nrm_p, hd_p, tg_p, tsv_p, bias_p, tbl_p, atbl_p, cnf_p, acnf_p)
    assert all(x == 7 for x in list(tbl_b)) and all(x == 15 for x in list(atbl_b)), (list(tbl_b), list(atbl_b))

    # 4-stage depbar_le(2)/depbar_le(1) d41_mx_gemm_batch16_n16 across k_tiles=6 wraparound (in_dim=768, rows=13, odd out_dim=15):
    canary_bf33 = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))
    rmx, kmx, nmx = 13, 768, 15
    amx_b, amx_p = make_u8_buf([0x38] * (rmx * kmx))
    wmx_b, wmx_p = make_u8_buf([0x38] * (nmx * kmx))
    ascmx = [127 + ((r + kt) & 1) for r in range(rmx) for kt in range(6) for _ in range(4)]
    wscmx = [126 + ((c + kt) & 1) for c in range(nmx) for kt in range(6) for _ in range(4)]
    ascmx_b, ascmx_p = make_u8_buf(ascmx)
    wscmx_b, wscmx_p = make_u8_buf(wscmx)
    outmx_b, outmx_p = make_bf16_buf([-777.0] * (rmx * (nmx + 1)))
    descmx = (ctypes.c_ubyte * 272)()
    struct.pack_into("<Q", descmx, 0, amx_p)
    struct.pack_into("<Q", descmx, 32, ascmx_p)
    struct.pack_into("<Q", descmx, 64, wmx_p)
    struct.pack_into("<Q", descmx, 96, wscmx_p)
    struct.pack_into("<Q", descmx, 128, outmx_p)
    struct.pack_into("<I", descmx, 160, kmx)
    struct.pack_into("<I", descmx, 176, nmx)
    struct.pack_into("<I", descmx, 192, nmx + 1)
    struct.pack_into("<I", descmx, 208, 0)
    struct.pack_into("<III", descmx, 224, 16, 16, 16)
    struct.pack_into("<I", descmx, 268, 99)
    w33fns["d41_mx_gemm_batch16_n16"](1, 1, 1, 0, ctypes.byref(descmx), rmx)
    gotmx = read_bf16_buf(outmx_b)
    for r in range(rmx):
        for c in range(nmx):
            exp_mx = sum(128.0 * (2.0 ** ((r + kt) & 1)) * (2.0 ** (((c + kt) & 1) - 1)) for kt in range(6))
            assert_close(f"w33_b16_n16_r{r}_c{c}", [gotmx[r * (nmx + 1) + c]], [exp_mx], atol=1e-2, rtol=1e-3)
        assert gotmx[r * (nmx + 1) + nmx] == canary_bf33

    # 3. 24-warp draft_split_gqa128_{ring,g53f}_256 register ballot vis_m mask:
    #    36 keys (2 tiles), warp 0 sees keys where bit 0 is set, warp 1 sees keys where bit 1 is set!
    q_d_b, q_d_p = make_bf16_buf([0.25] * (2 * 4 * 128))
    kv_vals = ([0.5] * 128) * 18 + ([1.5] * 128) * 18 + ([0.25] * 128) * 18 + ([2.0] * 128) * 18
    kv_d_b, kv_d_p = make_bf16_buf(kv_vals)
    cptr_b, cptr_p = make_u64_buf([kv_d_p])
    p0_b, p0_p = make_u32_buf([0])
    pe_b, pe_p = make_u32_buf([36])
    pm_b, pm_p = make_u32_buf([1])
    val_b, val_p = make_u8_buf([1] * 18 + [2] * 18)
    part_g53_b, part_g53_p = make_f32_buf([0.0] * (4 * 1 * 2 * 130))
    w33fns["draft_split_gqa128_g53f_256"](
        1, 1, 1, 0, q_d_p, cptr_p, p0_p, pe_p, pm_p, val_p, 0, part_g53_p,
        0, 36 * 128, 4, 1, 1, 2, 36, 36, 1, 0.0625,
    )
    pg53 = list(part_g53_b)
    # warp 0 (block 0) only sees keys 0..17 (V=0.25, rsum=18) -> unnormalized acc = 18 * 0.25 = 4.5
    # warp 1 (block 1) only sees keys 18..35 (V=2.0, rsum=18) -> unnormalized acc = 18 * 2.0 = 36.0
    assert_close("w33_draft_gqa128_g53f_w0", pg53[:128] + [pg53[129]], [4.5] * 128 + [18.0], atol=1e-3, rtol=1e-3)
    assert_close("w33_draft_gqa128_g53f_w1", pg53[130:258] + [pg53[259]], [36.0] * 128 + [18.0], atol=1e-3, rtol=1e-3)

    val_ring_b, val_ring_p = make_u8_buf([1] * 18 + [0] * 18)
    part_ring_b, part_ring_p = make_f32_buf([0.0] * (4 * 1 * 2 * 130))
    w33fns["draft_split_gqa128_ring_256"](
        1, 1, 1, 0, q_d_p, cptr_p, p0_p, pe_p, pm_p, val_ring_p, 0, part_ring_p,
        0, 36 * 128, 4, 1, 1, 2, 36, 36, 1, 0.0625,
    )
    pring = list(part_ring_b)
    assert_close("w33_draft_gqa128_ring_w0", pring[:128] + [pring[129]], [4.5] * 128 + [18.0], atol=1e-3, rtol=1e-3)

    # 4. 24-warp moe_nvfp4_skinny_w2_single_l16 (odd n_w2=7 tail + canary) & sh_gqa_shard_tiled_128_128_d parity-double-buffered s_run:
    k_w2, n_w2 = 64, 7
    w2_nv_b, w2_nv_p = make_u32_buf([0x22222222] * (n_w2 * (k_w2 // 32) * 4))
    s2_nv_b, s2_nv_p = make_u8_buf([0, 0, 0x80, 0x3F] + [0x38] * (n_w2 * (k_w2 // 32) * 2))
    a2_nv_b, a2_nv_p = make_bf16_buf([1.0] * k_w2)
    gro_nv_b, gro_nv_p = make_u32_buf([0, 1])
    rm_nv_b, rm_nv_p = make_u32_buf([0])
    out_nv_b, out_nv_p = make_bf16_buf([-777.0] * (n_w2 + 1))
    w33fns["moe_nvfp4_skinny_w2_single_l16"](1, 1, 1, 0, w2_nv_p, s2_nv_p, a2_nv_p, gro_nv_p, rm_nv_p, out_nv_p, k_w2, n_w2, 1)
    got_nv = read_bf16_buf(out_nv_b)
    assert_close("w33_moe_nvfp4_skinny_w2_single_l16", got_nv[:n_w2], [64.0] * n_w2, atol=1e-3, rtol=1e-3)
    assert got_nv[n_w2] == canary_bf33

    # sh_gqa_shard_tiled_128_128_d across 3 tiles (TILE=64 -> 192 tokens, block_tokens=64):
    # block_mask = 0b101 (tile 0 live V=2.0, tile 1 DEAD V=99.0 must be skipped cleanly, tile 2 live V=6.0 -> average 4.0 over 128 live tokens)!
    kv128_vals = ([0.0] * 128 + [2.0] * 128) * 64 + ([0.0] * 128 + [99.0] * 128) * 64 + ([0.0] * 128 + [6.0] * 128) * 64
    pool128_b, pool128_p = make_bf16_buf(kv128_vals)
    pt128_b, pt128_p = make_u32_buf([0, 1, 2])
    err128_b, err128_p = make_u32_buf([0] * 16)
    kv_b112 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv_b112, 0, pool128_p, pt128_p, 3, 1, 3, 0, err128_p, 1, 0, 1)
    q128_b, q128_p = make_bf16_buf([0.25] * 128)
    seq128_b, seq128_p = make_u32_buf([0])
    ctx128_b, ctx128_p = make_u32_buf([192])
    bm128_b, bm128_p = make_u32_buf([0b101])
    send128_b, send128_p = make_f32_buf([0.0] * 256)
    w33fns["sh_gqa_shard_tiled_128_128_d"](1, 1, 1, 49152, ctypes.byref(kv_b112), q128_p, 1, 1, seq128_p, ctx128_p, 0, 0.125, send128_p, 132, 1, bm128_p, 1, 64, 0, 0, 0, 64, 64 * 512, 512)
    s128 = list(send128_b)
    assert_close("w33_sh_gqa_128_128_d_bmask_rsum", [s128[129]], [128.0], atol=1e-3, rtol=1e-3)
    assert_close("w33_sh_gqa_128_128_d_bmask_vals", [x / 128.0 for x in s128[:128]], [4.0] * 128, atol=2e-2, rtol=2e-2)

    print("  PASS wave33 24-warp XOR head_bf16_proj + 24/32-warp draft_q38 + 24-warp draft_split_gqa128 + 24-warp moe_nvfp4_skinny_w2 + parity s_run sh_gqa_128_128_d CPU-exec")
    return 8


def _test_wave34_recurrent_snapshots_xor_idx_tile12_and_skinny_32w():
    _, w34fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/recurrent.skl2", [
            "sh_delta_rule_column_128",
            "qwen_gdn_exact_edge_pre_128_128_pdl",
            "qwen_gdn_exact_edge_post_128_128_pdl",
        ]),
        ("skl2/kernels/indexer.skl2", [
            "d41_index_score_direct_256",
            "d41_index_score_ref_256",
        ]),
        ("skl2/kernels/head.skl2", [
            "head_certified_fp8_score_mma_16x64",
        ]),
        ("skl2/kernels/attention.skl2", [
            "d41_window_fold_whole_256",
        ]),
        ("skl2/kernels/linear.skl2", [
            "std_linear_skinny_cell_256",
            "std_linear_skinny_dense_fp8_r16",
            "std_linear_skinny_multi_fp8_r8",
        ]),
        ("skl2/kernels/moe_mma.skl2", [
            "glm52_moe_mma_w2_k128_nvfp4_m16",
            "moe_nvfp4_skinny_w1w3_single_l16",
        ]),
    ])
    canary_bf34 = bf16_u16_to_f32(f32_to_bf16_u16(-777.0))

    # 1. sh_delta_rule_column_128 (state_s[3584] + st_hi[16] rows 112..127) with snapshot save at step 0, poison step 1, restore at step 2 + commit=1 vs 2-step clean run!
    init_st = [0.02 * ((r % 11) - 5) + 0.005 * (c & 7) for r in range(128) for c in range(128)]
    sp_snap_b, sp_snap_p = make_f32_buf(init_st)
    sp_cln_b, sp_cln_p = make_f32_buf(init_st)
    snap_buf_b, snap_buf_p = make_f32_buf([0.0] * (2 * 16384))
    si0_b, si0_p = make_u32_buf([0])
    srb0_b, srb0_p = make_u32_buf([0])
    src3_b, src3_p = make_u32_buf([3])
    src2_b, src2_p = make_u32_buf([2])
    row0_q = [0.125 * (1 + (i & 3)) for i in range(128)]
    row0_k = [0.25 * (1 + ((i + 1) & 3)) for i in range(128)]
    row0_v = [0.5 * (1 + (i & 1)) for i in range(128)]
    row1_bad = [3.5] * 128
    row2_q = [-0.125 * (1 + ((i + 2) & 3)) for i in range(128)]
    row2_k = [0.125 * (1 + (i & 3)) for i in range(128)]
    row2_v = [-0.25 * (1 + ((i + 1) & 1)) for i in range(128)]
    q3_b, q3_p = make_bf16_buf(row0_q + row1_bad + row2_q)
    k3_b, k3_p = make_bf16_buf(row0_k + row1_bad + row2_k)
    v3_b, v3_p = make_bf16_buf(row0_v + row1_bad + row2_v)
    fg3_b, fg3_p = make_f32_buf([-0.05] * 128 + [-2.0] * 128 + [-0.10] * 128)
    wg3_b, wg3_p = make_f32_buf([0.20, 0.95, 0.30])
    sl3_b, sl3_p = make_u32_buf([0, 0, 2])
    ss3_b, ss3_p = make_u32_buf([0b10, 0, 0])
    o3_b, o3_p = make_bf16_buf([0.0] * (3 * 128))
    w34fns["sh_delta_rule_column_128"](1, 1, 4, 0, sp_snap_p, 65536, si0_p, srb0_p, src3_p, q3_p, k3_p, v3_p, fg3_p, wg3_p, o3_p, 1, 1, 1, 1, 0, sl3_p, ss3_p, snap_buf_p)

    q2_b, q2_p = make_bf16_buf(row0_q + row2_q)
    k2_b, k2_p = make_bf16_buf(row0_k + row2_k)
    v2_b, v2_p = make_bf16_buf(row0_v + row2_v)
    fg2_b, fg2_p = make_f32_buf([-0.05] * 128 + [-0.10] * 128)
    wg2_b, wg2_p = make_f32_buf([0.20, 0.30])
    o2_b, o2_p = make_bf16_buf([0.0] * (2 * 128))
    w34fns["sh_delta_rule_column_128"](1, 1, 4, 0, sp_cln_p, 65536, si0_p, srb0_p, src2_p, q2_p, k2_p, v2_p, fg2_p, wg2_p, o2_p, 1, 1, 1, 1, 0, 0, 0, 0)
    assert_close("w34_delta_col_snap_out", read_bf16_buf(o3_b)[256:], read_bf16_buf(o2_b)[128:], atol=1e-3, rtol=1e-3)
    assert_close("w34_delta_col_snap_state_all128", list(sp_snap_b), list(sp_cln_b), atol=1e-5, rtol=1e-5)

    # 2. qwen_gdn_exact_edge_pre_128_128_pdl (pos=[30], count=34 -> lead=2 rows) vs post (pos=[0], count=2 -> tail=2 rows) across all 128 state rows (including 112..127 st_hi)!
    sp_pre_b, sp_pre_p = make_f32_buf(init_st)
    sp_pst_b, sp_pst_p = make_f32_buf(init_st)
    src34_b, src34_p = make_u32_buf([34])
    pos_pre_b, pos_pre_p = make_u32_buf([30] + [0] * 33)
    pos_pst_b, pos_pst_p = make_u32_buf([0, 1])
    ba_b, ba_p = make_bf16_buf([0.25, -0.5] * 34)
    alog_b, alog_p = make_f32_buf([0.5])
    dtb_b, dtb_p = make_f32_buf([0.1])
    q34_b, q34_p = make_bf16_buf(row0_q + row2_q + [0.0] * (32 * 128))
    k34_b, k34_p = make_bf16_buf(row0_k + row2_k + [0.0] * (32 * 128))
    v34_b, v34_p = make_bf16_buf(row0_v + row2_v + [0.0] * (32 * 128))
    opre_b, opre_p = make_bf16_buf([0.0] * (34 * 128))
    opst_b, opst_p = make_bf16_buf([0.0] * (2 * 128))
    w34fns["qwen_gdn_exact_edge_pre_128_128_pdl"](1, 1, 4, 0, sp_pre_p, 65536, si0_p, srb0_p, src34_p, pos_pre_p, q34_p, k34_p, v34_p, ba_p, alog_p, dtb_p, opre_p, 1, 1, 1, 1, 0)
    w34fns["qwen_gdn_exact_edge_post_128_128_pdl"](1, 1, 4, 0, sp_pst_p, 65536, si0_p, srb0_p, src2_p, pos_pst_p, q2_p, k2_p, v2_p, ba_p, alog_p, dtb_p, opst_p, 1, 1, 1, 1, 0)
    assert_close("w34_gdn_pre_vs_post_out", read_bf16_buf(opre_b)[:256], read_bf16_buf(opst_b), atol=1e-3, rtol=1e-3)
    assert_close("w34_gdn_pre_vs_post_state_hi", list(sp_pre_b)[112 * 128:], list(sp_pst_b)[112 * 128:], atol=1e-5, rtol=1e-5)

    # 3. d41_index_score_direct_256 (32-warp XOR-swizzled s_k[4096], 13 keys = 8 + 5) vs exact d41_index_score_ref_256!
    n_keys = 13
    iq_vals = [0.125 * (((h * 7 + d * 3) % 9) - 4) for h in range(32) for d in range(128)]
    ik_vals = [0.25 * (((k * 5 + d * 2) % 7) - 3) for k in range(16) for d in range(128)]
    hw_vals = [0.25 * (1 + (h & 3)) for h in range(32)]
    iq_b, iq_p = make_bf16_buf(iq_vals)
    ik_b, ik_p = make_bf16_buf(ik_vals)
    hw_b, hw_p = make_bf16_buf(hw_vals)
    pt_idx_b, pt_idx_p = make_u32_buf([0])
    err_idx_b, err_idx_p = make_u32_buf([0] * 16)
    iv56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", iv56, 0, ik_p, pt_idx_p, 1, 1, 1, 0, err_idx_p, 1, 0, 1)
    cl_idx_b, cl_idx_p = make_u32_buf([n_keys])
    rp_idx_b, rp_idx_p = make_u32_buf([n_keys - 1])
    sc_dir_b, sc_dir_p = make_f32_buf([-99.0] * 16)
    sc_ref_b, sc_ref_p = make_f32_buf([-99.0] * n_keys)
    w34fns["d41_index_score_direct_256"](1, 1, 1, 0, iq_p, hw_p, ctypes.byref(iv56), si0_p, cl_idx_p, rp_idx_p, 0, 0, 1, 16, 1.0, sc_dir_p, 0, 0, 0, 16, 256)
    w34fns["d41_index_score_ref_256"](2, 1, 1, 0, iq_p, ik_p, hw_p, sc_ref_p, n_keys, 32, 128)
    assert_close("w34_d41_index_score_direct_xor_vs_ref", list(sc_dir_b)[:n_keys], list(sc_ref_b), atol=2e-2, rtol=1e-2)
    assert all(x < -1e30 for x in list(sc_dir_b)[n_keys:16])

    # 4. head_certified_fp8_score_mma_16x64 (28-warp L1 hidden_norm_f32, rows=11, cand=21, hidden_dim=128, row_stride=32):
    e4_codes34 = (0x38, 0x3C, 0x30, 0x40)
    e4_vals34 = (1.0, 1.5, 0.5, 2.0)
    mh34, nh34, kh34, str34 = 11, 21, 128, 32
    hb34, hp34 = make_bf16_buf([0.25 * (1 + ((r + (k >> 5)) & 3)) for r in range(mh34) for k in range(kh34)])
    spb34, spp34 = make_u8_buf([e4_codes34[(c + (k >> 4)) & 3] for c in range(nh34) for k in range(kh34)])
    sscb34, sscp34 = make_f32_buf([0.5 + 0.25 * ((c + g) & 3) for c in range(nh34) for g in range(4)])
    cnb34, cnp34 = make_f32_buf([0.125 * (1 + ((c + g) & 3)) for c in range(nh34) for g in range(4)])
    hnb34, hnp34 = make_f32_buf([x for r in range(mh34) for x in ([0.5 * (1 + ((r + g) & 3)) for g in range(4)] + [999.0] * (str34 - 4))])
    csb34, csp34 = make_f32_buf([-7.0] * (mh34 * str34))
    bdb34, bdp34 = make_f32_buf([-7.0] * (mh34 * str34))
    w34fns["head_certified_fp8_score_mma_16x64"](1, 1, 1, 0, hp34, spp34, sscp34, cnp34, hnp34, csp34, bdp34, str34, mh34, nh34, kh34)
    u_eps34 = 5.9604645e-8
    bsc34 = 1.0 + (10.0 * u_eps34) / (1.0 - 10.0 * u_eps34)
    for r in range(mh34):
        for c in range(nh34):
            es = sum((16.0 * (0.25 * (1 + ((r + g) & 3))) * (e4_vals34[(c + g * 2) & 3] + e4_vals34[(c + g * 2 + 1) & 3])) * (0.5 + 0.25 * ((c + g) & 3)) for g in range(4))
            eb = sum((0.125 * (1 + ((c + g) & 3))) * (0.5 * (1 + ((r + g) & 3))) for g in range(4)) * bsc34
            assert abs(csb34[r * str34 + c] - es) < 1e-3 and abs(bdb34[r * str34 + c] - eb) < 1e-3
        assert csb34[r * str34 + nh34] == -7.0

    # 5. d41_window_fold_whole_256 (48 warps, 12-key tile loop across 29 keys = 12 + 12 + 5 tiles, pos=28, wave_first=28):
    #    Ring keys 0..27 have V=2.0, wave key 28 has V=31.0 (all Q*K=0 with qk_scale=0 -> uniform weight 1 each -> sum=29, unnormalized acc = 28*2 + 31 = 87.0)!
    rec_w_b, rec_w_p = make_f32_buf([-1.0e30, 0.0] + [0.0] * 512)
    qw_b, qw_p = make_bf16_buf([0.25] * 512)
    wkv_b, wkv_p = make_bf16_buf([31.0] * 512)
    ring_b, ring_p = make_bf16_buf(([2.0] * 512) * 32)
    pos_w_b, pos_w_p = make_u32_buf([28])
    z_u32_b, z_u32_p = make_u32_buf([0, 0])
    w34fns["d41_window_fold_whole_256"](1, 1, 1, 0, rec_w_p, 1, qw_p, wkv_p, ring_p, pos_w_p, z_u32_p, z_u32_p, z_u32_p, z_u32_p, z_u32_p, 32 * 512, 32, 0.0, 0)
    assert_close("w34_window_fold_whole_tile12_rsum", [rec_w_b[1]], [29.0], atol=1e-4, rtol=1e-4)
    assert_close("w34_window_fold_whole_tile12_acc", list(rec_w_b)[2:514], [87.0] * 512, atol=1e-3, rtol=1e-3)

    # 6. std_linear_skinny_cell_256 (red[1024] across 5 rows = 4 + 1 tiles), std_linear_skinny_dense_fp8_r16 (13 rows), std_linear_skinny_multi_fp8_r8 (2 parts):
    kt_c, cells_c, rows_c, in_c, out_c = 2, 1, 5, 64, 16
    cell_w = bytearray(kt_c * cells_c * 272)
    for t in range(kt_c):
        cell_w[t * 272:t * 272 + 256] = bytes([0x22 if t == 0 else 0x44]) * 256
        cell_w[t * 272 + 256:t * 272 + 272] = bytes([127 + t]) * 16
    cw_b34, cw_p34 = make_u8_buf(list(cell_w))
    ca_b34, ca_p34 = make_bf16_buf([0.25 * (r + 1) for r in range(rows_c) for _ in range(in_c)])
    cgro_b34, cgro_p34 = make_u32_buf([0, rows_c])
    co_b34, co_p34 = make_bf16_buf([-777.0] * (rows_c * out_c))
    w34fns["std_linear_skinny_cell_256"](1, 1, 1, 0, cw_p34, 0, ca_p34, co_p34, cgro_p34, 0, (kt_c * 272) >> 4, 1, 1, 1, in_c, out_c, kt_c, cells_c)
    exp_co = [0.25 * (r + 1) * (32.0 * 1.0 * 1.0 + 32.0 * 2.0 * 2.0) for r in range(rows_c) for _ in range(out_c)]
    assert_close("w34_skinny_cell_256_5rows", read_bf16_buf(co_b34), exp_co, atol=1e-2, rtol=1e-3)

    r_d16, k_d16, n_d16 = 13, 32, 5
    wd16_b, wd16_p = make_u8_buf([0x38] * (n_d16 * k_d16))
    sd16_b, sd16_p = make_f32_buf([0.5 * (c + 1) for c in range(n_d16)])
    ad16_b, ad16_p = make_bf16_buf([0.25 * (r + 1) for r in range(r_d16) for _ in range(k_d16)])
    od16_b, od16_p = make_bf16_buf([-777.0] * (r_d16 * (n_d16 + 1)))
    w34fns["std_linear_skinny_dense_fp8_r16"](1, 1, 1, 0, wd16_p, ad16_p, od16_p, 0, sd16_p, 0, 0, 0, 0, 0, r_d16, k_d16, n_d16, n_d16 + 1, 0, 1)
    got_d16 = read_bf16_buf(od16_b)
    for r in range(r_d16):
        assert_close(f"w34_dense_fp8_r16_r{r}", got_d16[r * (n_d16 + 1):r * (n_d16 + 1) + n_d16], [32.0 * 0.25 * (r + 1) * 0.5 * (c + 1) for c in range(n_d16)], atol=1e-2, rtol=1e-3)
        assert got_d16[r * (n_d16 + 1) + n_d16] == canary_bf34

    wm0_b, wm0_p = make_u8_buf([0x38] * (4 * 32))
    wm1_b, wm1_p = make_u8_buf([0x40] * (3 * 32))
    sm0_b, sm0_p = make_f32_buf([1.0] * 4)
    sm1_b, sm1_p = make_f32_buf([0.5] * 3)
    om0_b, om0_p = make_bf16_buf([-777.0] * (6 * 4))
    om1_b, om1_p = make_bf16_buf([-777.0] * (6 * 3))
    mdesc = (ctypes.c_ubyte * 216)()
    struct.pack_into("<QQ", mdesc, 0, wm0_p, wm1_p)
    struct.pack_into("<QQ", mdesc, 32, om0_p, om1_p)
    struct.pack_into("<QQ", mdesc, 96, sm0_p, sm1_p)
    struct.pack_into("<II", mdesc, 128, 4, 3)
    struct.pack_into("<II", mdesc, 144, 4, 3)
    struct.pack_into("<II", mdesc, 176, 1, 1)
    struct.pack_into("<II", mdesc, 192, 0, 1)
    struct.pack_into("<II", mdesc, 208, 2, 0)
    w34fns["std_linear_skinny_multi_fp8_r8"](2, 1, 1, 0, ctypes.byref(mdesc), ad16_p, 0, 0, 0, 0, 6, 32)
    assert_close("w34_multi_fp8_r8_p0", read_bf16_buf(om0_b), [32.0 * 0.25 * (r + 1) for r in range(6) for _ in range(4)], atol=1e-2, rtol=1e-3)
    assert_close("w34_multi_fp8_r8_p1", read_bf16_buf(om1_b), [32.0 * 0.25 * (r + 1) * 2.0 * 0.5 for r in range(6) for _ in range(3)], atol=1e-2, rtol=1e-3)

    # 7. glm52_moe_mma_w2_k128_nvfp4_m16 (3-tile persistent depbar_le(1) wraparound, grid_x=1, experts=3) & 32-warp moe_nvfp4_skinny_w1w3_single_l16:
    hid_nv = 128
    w2_nv3 = [0x22] * (hid_nv * 64) + [0x44] * (hid_nv * 64) + [0x33] * (hid_nv * 64)
    w2_nv3_b, w2_nv3_p = make_u8_buf(w2_nv3)
    s2_nv3_bytes = bytearray(3 * 4 + 3 * hid_nv * 8)
    struct.pack_into("<fff", s2_nv3_bytes, 0, 1.0, 0.5, 1.0)
    s2_nv3_bytes[12:] = bytes([0x38]) * (3 * hid_nv * 8)
    s2_nv3_b, s2_nv3_p = make_u8_buf(list(s2_nv3_bytes))
    in_nv3_b, in_nv3_p = make_bf16_buf([0.5] * (3 * 128))
    gro_nv3_b, gro_nv3_p = make_u32_buf([0, 1, 2, 3])
    tp_nv3_b, tp_nv3_p = make_u32_buf([0, 1, 2, 3])
    out_nv3_b, out_nv3_p = make_bf16_buf([-777.0] * (3 * hid_nv))
    w34fns["glm52_moe_mma_w2_k128_nvfp4_m16"](1, 1, 1, 32768, w2_nv3_p, s2_nv3_p, in_nv3_p, gro_nv3_p, tp_nv3_p, out_nv3_p, 0, 1, 0, hid_nv, 3)
    got_nv3 = read_bf16_buf(out_nv3_b)
    assert_close("w34_glm52_w2_nvfp4_3tiles_e0", got_nv3[:128], [64.0] * 128, atol=1e-2, rtol=1e-2)
    assert_close("w34_glm52_w2_nvfp4_3tiles_e1", got_nv3[128:256], [64.0] * 128, atol=1e-2, rtol=1e-2)
    assert_close("w34_glm52_w2_nvfp4_3tiles_e2", got_nv3[256:384], [96.0] * 128, atol=1e-2, rtol=1e-2)

    kw1, nw1 = 64, 4
    w1_s_b, w1_s_p = make_u32_buf([0x22222222] * (nw1 * (kw1 // 32) * 4))
    w3_s_b, w3_s_p = make_u32_buf([0x44444444] * (nw1 * (kw1 // 32) * 4))
    s1_s_b, s1_s_p = make_u8_buf([0, 0, 0x80, 0x3F] + [0x38] * (nw1 * (kw1 // 32) * 2))
    a1_s_b, a1_s_p = make_bf16_buf([0.0625] * kw1)
    pw_s_b, pw_s_p = make_f32_buf([0.5])
    gro1_b, gro1_p = make_u32_buf([0, 1])
    out_w13_b, out_w13_p = make_bf16_buf([-777.0] * (nw1 + 1))
    w34fns["moe_nvfp4_skinny_w1w3_single_l16"](1, 1, 1, 0, w1_s_p, s1_s_p, w3_s_p, s1_s_p, a1_s_p, pw_s_p, gro1_p, z_u32_p, out_w13_p, kw1, nw1, 1)
    exp_g = 64.0 * 0.0625 * 1.0
    exp_u = 64.0 * 0.0625 * 2.0
    exp_w13 = (exp_g / (1.0 + math.exp(-exp_g))) * exp_u * 0.5
    got_w13 = read_bf16_buf(out_w13_b)
    assert_close("w34_moe_nvfp4_skinny_w1w3_single_l16", got_w13[:nw1], [exp_w13] * nw1, atol=3e-2, rtol=5e-3)
    assert got_w13[nw1] == canary_bf34

    print("  PASS wave34 recurrent st_hi snapshots + 32-warp XOR d41_index_score + 28-warp head_cert_16x64 + 48-warp tile-12 window_fold + 32-warp skinny/moe_nvfp4 + 3-tile w2_nvfp4 CPU-exec")
    return 10


def _test_wave35_48warp_topk_prmt_head_cert_srun_gqa_and_peeled_kloops():
    _, w35fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/route_quant.skl2", ["d41_topk_exact_chunk_reg_256", "idx_select_local_256"]),
        ("skl2/kernels/head.skl2", ["head_certified_fp8_score_mma_16x64"]),
        ("skl2/kernels/attention.skl2", ["sh_gqa_shard_tiled_128_128_d"]),
        ("skl2/kernels/mma_gemm.skl2", ["std_gemm_mma_fp8_128", "glm52_kv_b_value_mma_gate_128"]),
        ("skl2/kernels/linear.skl2", ["g4_exact_gate_up_act_r4"]),
    ])

    # 1. 48-warp (40-reg) d41_topk_exact_chunk_reg_256 & idx_select_local_256 with 8-bit ge_ bitpack + ties at threshold across IS_REG==1 (n=1500 <= 4096):
    n_tk, k_tk = 1500, 12
    sc_vals = [-5.0 + 0.001 * (i % 97) for i in range(n_tk)]
    for pos_hi, val_hi in ((17, 9.5), (311, 8.25), (1029, 7.75), (1498, 6.5)):
        sc_vals[pos_hi] = val_hi
    tie_positions = [5, 130, 512, 777, 1024, 1100, 1250, 1333, 1400, 1490]
    for tp in tie_positions:
        sc_vals[tp] = 5.0
    sc_b, sc_p = make_f32_buf(sc_vals)
    vo_b, vo_p = make_f32_buf([-999.0] * k_tk)
    po_b, po_p = make_u32_buf([0xFFFFFFFF] * k_tk)
    seq0_b, seq0_p = make_u32_buf([0])
    len_tk_b, len_tk_p = make_u32_buf([n_tk])
    bnd_no_b, bnd_no_p = make_u32_buf([0xFFFFFFFF])
    w35fns["d41_topk_exact_chunk_reg_256"](1, 1, 1, 0, sc_p, vo_p, po_p, n_tk, k_tk, 2048, 1, 0, seq0_p, len_tk_p, 0, 0, 1)
    got_pairs = sorted(zip(list(vo_b), list(po_b)), key=lambda x: (-x[0], x[1]))
    exp_top = [(9.5, 17), (8.25, 311), (7.75, 1029), (6.5, 1498)] + [(5.0, tp) for tp in tie_positions[:8]]
    assert got_pairs == exp_top, f"d41_topk_exact_chunk_reg_256 mismatch: {got_pairs} vs {exp_top}"

    cand_b, cand_p = make_u32_buf([0] * (k_tk * 2))
    err_tk_b, err_tk_p = make_u32_buf([0] * 16)
    bnd_idx_b, bnd_idx_p = make_u32_buf([n_tk - 1])
    w35fns["idx_select_local_256"](1, 1, 1, 0, sc_p, seq0_p, len_tk_p, bnd_idx_p, cand_p, err_tk_p, 2, 1, 4, n_tk, k_tk, 16)
    local_n = (n_tk // 8) * 4 + max(0, min(4, (n_tk % 8) - 4))
    got_idx = []
    for i in range(k_tk):
        fv = struct.unpack("<f", struct.pack("<I", cand_b[2 * i]))[0]
        got_idx.append((fv, cand_b[2 * i + 1]))
    got_idx.sort(key=lambda x: (-x[0], x[1]))
    exp_local = sorted(
        [(sc_b[e], ((e // 4) * 2 + 1) * 4 + (e % 4)) for e in range(local_n)],
        key=lambda x: (-x[0], x[1]),
    )[:k_tk]
    assert err_tk_b[0] == 0 and got_idx == exp_local, (err_tk_b[0], got_idx, exp_local)

    # 2. head_certified_fp8_score_mma_16x64 with native prmt_i + cvt_e4m3x4_bf16x4 across peeled k_tiles=1 (K=64) & k_tiles=3 (K=192) and odd row_stride=23:
    e4_c35 = (0x38, 0x3C, 0x30, 0x40)
    e4_v35 = (1.0, 1.5, 0.5, 2.0)
    u_eps35 = 5.9604645e-8
    for kh35 in (64, 192):
        ng35 = kh35 // 32
        mh35, nh35, str35 = 9, 19, 23
        hb35, hp35 = make_bf16_buf([0.25 * (1 + ((r + (k >> 5)) & 3)) for r in range(mh35) for k in range(kh35)])
        spb35, spp35 = make_u8_buf([e4_c35[(c + (k >> 4)) & 3] for c in range(nh35) for k in range(kh35)])
        sscb35, sscp35 = make_f32_buf([0.5 + 0.25 * ((c + g) & 3) for c in range(nh35) for g in range(ng35)])
        cnb35, cnp35 = make_f32_buf([0.125 * (1 + ((c + g) & 3)) for c in range(nh35) for g in range(ng35)])
        hnb35, hnp35 = make_f32_buf([x for r in range(mh35) for x in ([0.5 * (1 + ((r + g) & 3)) for g in range(ng35)] + [999.0] * (str35 - ng35))])
        csb35, csp35 = make_f32_buf([-7.0] * (mh35 * str35))
        bdb35, bdp35 = make_f32_buf([-7.0] * (mh35 * str35))
        w35fns["head_certified_fp8_score_mma_16x64"](1, 1, 1, 0, hp35, spp35, sscp35, cnp35, hnp35, csp35, bdp35, str35, mh35, nh35, kh35)
        n_terms = float(2 * ng35 + 6)
        bsc35 = 1.0 + (n_terms * u_eps35) / (1.0 - n_terms * u_eps35)
        for r in range(mh35):
            for c in range(nh35):
                es = sum((16.0 * (0.25 * (1 + ((r + g) & 3))) * (e4_v35[(c + g * 2) & 3] + e4_v35[(c + g * 2 + 1) & 3])) * (0.5 + 0.25 * ((c + g) & 3)) for g in range(ng35))
                eb = sum((0.125 * (1 + ((c + g) & 3))) * (0.5 * (1 + ((r + g) & 3))) for g in range(ng35)) * bsc35
                assert abs(csb35[r * str35 + c] - es) < 1e-3 and abs(bdb35[r * str35 + c] - eb) < 1e-3, (kh35, r, c, csb35[r * str35 + c], es)
            assert csb35[r * str35 + nh35] == -7.0

    # 3. sh_gqa_shard_tiled_128_128_d with partial sub-tile block_mask across sub_=0 (keys 0..31) & sub_=1 (keys 32..49) via s_run ballot bitmask:
    kv_vals35 = []
    for t in range(64):
        blk = t // 8
        v_val = 2.0 if blk == 0 else (6.0 if blk == 2 else (10.0 if blk == 4 else (18.0 if blk == 6 else 999.0)))
        kv_vals35.extend([0.0] * 128 + [v_val] * 128)
    pool35_b, pool35_p = make_bf16_buf(kv_vals35)
    pt35_b, pt35_p = make_u32_buf([0])
    err35_b, err35_p = make_u32_buf([0] * 16)
    kv35 = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", kv35, 0, pool35_p, pt35_p, 1, 1, 1, 0, err35_p, 1, 0, 1)
    q35_b, q35_p = make_bf16_buf([0.0] * (2 * 128))
    ctx50_b, ctx50_p = make_u32_buf([50])
    bm35_b, bm35_p = make_u32_buf([0b010101])
    send35_b, send35_p = make_f32_buf([-9.0] * 300)
    w35fns["sh_gqa_shard_tiled_128_128_d"](1, 1, 1, 49152, ctypes.byref(kv35), q35_p, 2, 1, seq0_p, ctx50_p, 0, 0.125, send35_p, 300, 1, bm35_p, 1, 8, 0, 0, 0, 64, 64 * 512, 512)
    s35 = list(send35_b)
    assert err35_b[0] == 0 and abs(s35[257] - 26.0) < 1e-3, (err35_b[0], s35[256:262])
    assert_close("w35_sh_gqa_128_128_d_bmask_ballot", s35[:256], [180.0] * 256, atol=2e-2, rtol=2e-2)

    # 4. Peeled std_gemm_mma_fp8_128 across k_tiles = 1, 2, 3, 5 (K = 64, 128, 192, 320), plus peeled glm52_kv_b_value_mma_gate_128 & g4_exact_gate_up_act_r4:
    for kt35 in (1, 2, 3, 5):
        k35, m35, n35 = kt35 * 64, 19, 35
        a35_b, a35_p = make_bf16_buf([0.5 * (1 + ((r + (k >> 6)) & 1)) for r in range(m35) for k in range(k35)])
        w35_b, w35_p = make_u8_buf([0x38 if ((c + (k >> 7)) & 1) == 0 else 0x40 for c in range(n35) for k in range(k35)])
        nb35 = (k35 + 127) // 128
        sc35_b, sc35_p = make_f32_buf([0.5 * (1 + (b & 1)) for _ in range(n35) for b in range(nb35)])
        gs35_b, gs35_p = make_f32_buf([1.0])
        of35_b, of35_p = make_f32_buf([-99.0] * (m35 * n35))
        w35fns["std_gemm_mma_fp8_128"](1, 1, 1, 0, w35_p, a35_p, 0, of35_p, 0, sc35_p, gs35_p, 0, 0, 0, (n35 * k35) >> 4, n35 * nb35, nb35, 1, 0, m35, 0, k35, n35, n35, 0)
        exp35 = []
        for r in range(m35):
            for c in range(n35):
                tot = 0.0
                for t in range(kt35):
                    av = 0.5 * (1 + ((r + t) & 1))
                    wv = 1.0 if ((c + (t >> 1)) & 1) == 0 else 2.0
                    sv = 0.5 * (1 + ((t >> 1) & 1))
                    tot += 64.0 * av * wv * sv
                exp35.append(tot)
        assert_close(f"w35_std_gemm_mma_fp8_128_kt{kt35}", list(of35_b), exp35, atol=1e-2, rtol=1e-3)

    for kt_kv in (1, 3):
        in_kv = kt_kv * 64
        in_b, in_p = make_bf16_buf([0.5] * (3 * 2 * in_kv))
        wk_b, wk_p = make_bf16_buf([0.25] * (2 * 17 * in_kv))
        ok_b, ok_p = make_bf16_buf([-77.0] * (3 * 2 * 17))
        w35fns["glm52_kv_b_value_mma_gate_128"](1, 2, 1, 0, in_p, wk_p, 0, ok_p, 2, 3, in_kv, 17, 17, 0, 0)
        assert_close(f"w35_glm52_kv_b_val_kt{kt_kv}", read_bf16_buf(ok_b), [0.125 * in_kv] * (3 * 2 * 17), atol=1e-2, rtol=1e-3)

    gu_k, gu_ffn, gu_m = 320, 7, 3
    gu_w_b, gu_w_p = make_bf16_buf([0.0] * (gu_ffn * gu_k) + [0.5] * (gu_ffn * gu_k))
    gu_a_b, gu_a_p = make_bf16_buf([0.25] * (gu_m * gu_k))
    gu_o_b, gu_o_p = make_bf16_buf([-77.0] * (gu_m * gu_ffn))
    w35fns["g4_exact_gate_up_act_r4"](2, 1, 1, 0, gu_w_p, gu_a_p, gu_o_p, gu_m, gu_k, gu_ffn, 0, 0.0)
    assert_close("w35_g4_exact_gate_up_act_r4", read_bf16_buf(gu_o_b), [0.0] * (gu_m * gu_ffn), atol=1e-3, rtol=1e-3)

    print("  PASS wave35 48-warp ge_ topk/idx_select + prmt head_cert_16x64 (kt=1,3 odd-stride) + s_run ballot gqa_128_d + peeled fp8/kv_b/g4_gu CPU-exec")
    return 7


def _test_wave36_mxfp_small_head_ldsm_pipeline_attnres_and_peeled_conv():
    _, w36fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_small_32x64_bf16"]),
        (
            "skl2/kernels/head.skl2",
            [
                "head_certified_rescore_f32_bf16",
                "head_certified_fp8_quantize_256",
                "head_certified_fp8_score_mma_16x64",
                "head_softmax_pdl_f32",
            ],
        ),
        ("skl2/kernels/recurrent.skl2", ["causal_conv_tiled_4_swish_bf16_pdl"]),
        ("skl2/kernels/norm_rope.skl2", ["k3_partial_add_attnres_slice_256"]),
    ])

    # 1. Peeled 2-stage depbar_le(1) d41_mx_gemm_small_32x64_bf16 across k_tiles = 1, 2, 4 (K = 128, 256, 512):
    for kt36 in (1, 2, 4):
        m36, n36, k36 = 19, 37, kt36 * 128
        ma_b, ma_p = make_u8_buf([0x38 if ((r + (k >> 5)) & 1) == 0 else 0x40 for r in range(m36) for k in range(k36)])
        as_b, as_p = make_u8_buf([127] * (m36 * (k36 // 32)))
        mw_b, mw_p = make_u8_buf([0x30] * (n36 * k36))
        ws_b, ws_p = make_u8_buf([127] * (n36 * (k36 // 32)))
        ob_b, ob_p = make_bf16_buf([-777.0] * (m36 * n36))
        w36fns["d41_mx_gemm_small_32x64_bf16"](1, 1, 1, 0, ma_p, as_p, mw_p, ws_p, ob_p, n36, 0, 0, 0, 0, m36, k36, n36, 0, 0, 0, 0, 0)
        exp_mx36 = []
        for r in range(m36):
            tot = sum(32.0 * (1.0 if ((r + g) & 1) == 0 else 2.0) * 0.5 for g in range(k36 // 32))
            exp_mx36.extend([tot] * n36)
        assert_close(f"w36_d41_mx_gemm_small_32x64_bf16_kt{kt36}", read_bf16_buf(ob_b), exp_mx36, atol=1e-2, rtol=1e-3)

    # 2. head_certified_rescore_f32_bf16 16B-aligned pipeline(2) ldg128 + tail (hd=520, 16B aligned rows):
    hd36 = 520
    h36_b, h36_p = make_bf16_buf([0.5 if (i & 1) == 0 else 0.25 for i in range(hd36)])
    w36_vals = [1.0] * hd36 + [2.0] * hd36 + [0.5] * hd36
    w36_b, w36_p = make_bf16_buf(w36_vals)
    cids36_b, cids36_p = make_u32_buf([0, 1, 2])
    ccnt36_b, ccnt36_p = make_u32_buf([3])
    ps36_b, ps36_p = make_f32_buf([0.0])
    pc36_b, pc36_p = make_u32_buf([99])
    w36fns["head_certified_rescore_f32_bf16"](1, 1, 1, hd36 * 4, h36_p, w36_p, cids36_p, ccnt36_p, ps36_p, pc36_p, hd36)
    exp_best = sum((0.5 if (i & 1) == 0 else 0.25) * 2.0 for i in range(hd36))
    assert abs(ps36_b[0] - exp_best) < 1e-2 and pc36_b[0] == 1, (ps36_b[0], exp_best, pc36_b[0])

    # 3. head_certified_fp8_quantize_256 pipeline(2) g8+=8 fast path + tail groups + head_certified_fp8_score_mma_16x64 ldsm_x4:
    hq_cand, hq_dim = 5, 320
    hq_grps = hq_dim // 32
    hq_w_b, hq_w_p = make_bf16_buf([0.5 * (1 + (c % 3)) for c in range(hq_cand) for _ in range(hq_dim)])
    sh_p_b, sh_p_p = make_u8_buf([0] * (hq_cand * hq_dim))
    sh_s_b, sh_s_p = make_f32_buf([0.0] * (hq_cand * hq_grps))
    cn_b, cn_p = make_f32_buf([0.0] * (hq_cand * hq_grps))
    w36fns["head_certified_fp8_quantize_256"](1, 1, 1, 0, hq_w_p, sh_p_p, sh_s_p, cn_p, hq_cand, hq_dim)
    assert all(s > 0.0 for s in sh_s_b), list(sh_s_b)[:12]
    mh36 = 3
    hh_b, hh_p = make_bf16_buf([0.25] * (mh36 * hq_dim))
    hn_b, hn_p = make_f32_buf([math.sqrt(32 * 0.0625)] * (mh36 * hq_grps))
    cs_b, cs_p = make_f32_buf([-99.0] * (mh36 * hq_cand))
    bn_b, bn_p = make_f32_buf([-99.0] * (mh36 * hq_cand))
    w36fns["head_certified_fp8_score_mma_16x64"](1, 1, 1, 0, hh_p, sh_p_p, sh_s_p, cn_p, hn_p, cs_p, bn_p, hq_cand, mh36, hq_cand, hq_dim)
    for r in range(mh36):
        for c in range(hq_cand):
            exact = hq_dim * 0.25 * (0.5 * (1 + (c % 3)))
            got_c = cs_b[r * hq_cand + c]
            got_b = bn_b[r * hq_cand + c]
            assert abs(got_c - exact) <= got_b and got_b < 2.0, (r, c, got_c, exact, got_b)

    # 4. head_softmax_pdl_f32 FAST==1 (16B-aligned, vocab=520) and FAST==0 (vocab=519):
    for sm_v in (520, 519):
        lg_vals = [float((i % 7) - 3) for i in range(sm_v)]
        lg_b, lg_p = make_f32_buf(lg_vals)
        w36fns["head_softmax_pdl_f32"](1, 1, 1, 0, lg_p, 1, sm_v, 2.0)
        exps = [math.exp((x * 0.5) - max(y * 0.5 for y in lg_vals)) for x in lg_vals]
        s_exps = sum(exps)
        assert_close(f"w36_head_softmax_v{sm_v}", list(lg_b), [e / s_exps for e in exps], atol=1e-4, rtol=1e-3)

    # 5. Peeled multi-tile causal_conv_tiled_4_swish_bf16_pdl across 140 rows (64 + 64 + 12) + commit=1 state writeback:
    cv_ch, cv_rows = 32, 140
    win36_b, win36_p = make_bf16_buf([0.25] * (cv_ch * 4))
    si36_b, si36_p = make_u32_buf([0])
    srb36_b, srb36_p = make_u32_buf([0])
    src36_b, src36_p = make_u32_buf([cv_rows])
    cin36_vals = [0.5 if ((r // 17) & 1) == 0 else -0.25 for r in range(cv_rows) for _ in range(cv_ch)]
    cin36_b, cin36_p = make_bf16_buf(cin36_vals)
    cw36_b, cw36_p = make_bf16_buf([0.25, 0.5, 0.25, 1.0] * cv_ch)
    cout36_b, cout36_p = make_bf16_buf([-99.0] * (cv_rows * cv_ch))
    w36fns["causal_conv_tiled_4_swish_bf16_pdl"](1, 1, 1, 0, win36_p, si36_p, srb36_p, src36_p, cin36_p, cw36_p, cout36_p, cv_ch, 1, 1, 0)
    got_cv = read_bf16_buf(cout36_b)
    hist_taps = [0.25, 0.25, 0.25] + [0.5 if ((r // 17) & 1) == 0 else -0.25 for r in range(cv_rows)]
    exp_cv = []
    for r in range(cv_rows):
        s_lin = 0.25 * hist_taps[r] + 0.5 * hist_taps[r + 1] + 0.25 * hist_taps[r + 2] + 1.0 * hist_taps[r + 3]
        sw = s_lin / (1.0 + math.exp(-s_lin))
        exp_cv.extend([sw] * cv_ch)
    assert_close("w36_causal_conv_peeled_140rows", got_cv, exp_cv, atol=2e-2, rtol=2e-2)
    win_after = read_bf16_buf(win36_b)
    assert_close("w36_causal_conv_commit_window", win_after[:4], hist_taps[-4:], atol=1e-3, rtol=1e-3)

    # 6. 48-warp k3_partial_add_attnres_slice_256 (s_sw removed, direct ldg128_persist(score_w)):
    ar_src, ar_rows, ar_hid = 2, 2, 64
    ar_bank_b, ar_bank_p = make_bf16_buf([1.0] * (ar_rows * ar_hid) + [0.0] * (ar_rows * ar_hid))
    ar_part_b, ar_part_p = make_bf16_buf([0.5] * (ar_rows * ar_hid))
    ar_io_b, ar_io_p = make_bf16_buf([0.5] * (ar_rows * ar_hid))
    ar_sw_b, ar_sw_p = make_bf16_buf([0.0] * ar_hid)
    w36fns["k3_partial_add_attnres_slice_256"](2, 1, 1, 0, ar_bank_p, ar_part_p, ar_io_p, ar_sw_p, ar_src, ar_rows, 0, ar_rows, 0, ar_hid, 1e-5)
    assert_close("w36_k3_partial_add_attnres_slice_partial", read_bf16_buf(ar_part_b), [1.0] * (ar_rows * ar_hid), atol=1e-2, rtol=1e-2)
    assert_close("w36_k3_partial_add_attnres_slice_mix", read_bf16_buf(ar_io_b), [1.0] * (ar_rows * ar_hid), atol=1e-2, rtol=1e-2)

    print("  PASS wave36 peeled 32x64 mxfp_gemm + 16B rescore/quantize/ldsm_x4/softmax head + 140-row peeled causal_conv + 48-warp attnres_slice CPU-exec")
    return 7


def _test_wave37_vec128_bf16_linear_32warp_ling_route_ldsm_bf16_mma_and_head_norm():
    _, w37fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/linear.skl2", ["d41_bf16_linear_256"]),
        ("skl2/kernels/moe_route.skl2", ["ling_group_route_small_256", "ling_group_topk_256"]),
        ("skl2/kernels/mma_gemm.skl2", ["mma_bf16_gemm_bf16", "mma_bf16_gemm_f32"]),
        ("skl2/kernels/head.skl2", ["head_certified_hidden_norm_batched_256"]),
        ("skl2/kernels/indexer.skl2", ["index_local_topk_pack_256"]),
        ("skl2/kernels/attention.skl2", ["sh_gqa_shard_tiled_128_128_p"]),
    ])

    # 1. d41_bf16_linear_256 128-bit pipeline(2) + odd scalar tail (in_dim=261 = 32*8 + 5, out_dim=5):
    in_d, out_d = 261, 5
    act_vals = [0.5 if (i & 1) == 0 else -0.25 for i in range(in_d)]
    wt_vals = [float((o + 1) * (0.25 if (i % 3) != 0 else -0.5)) for o in range(out_d) for i in range(in_d)]
    act_b, act_p = make_bf16_buf(act_vals)
    wt_b, wt_p = make_bf16_buf(wt_vals)
    of_b, of_p = make_f32_buf([-99.0] * out_d)
    ob_b, ob_p = make_bf16_buf([-99.0] * out_d)
    w37fns["d41_bf16_linear_256"](1, 1, 1, 0, wt_p, act_p, of_p, ob_p, in_d, out_d)
    exp_lin = [sum(act_vals[i] * wt_vals[o * in_d + i] for i in range(in_d)) for o in range(out_d)]
    assert_close("w37_d41_bf16_linear_f32", list(of_b), exp_lin, atol=1e-3, rtol=1e-3)
    assert_close("w37_d41_bf16_linear_bf16", read_bf16_buf(ob_b), exp_lin, atol=3e-2, rtol=1e-2)

    # 2. 32-warp ling_group_topk_256 & ling_group_route_small_256 (32 experts, 8 groups of 4, topk_groups=3):
    lg_rows = [0.0] * 64
    # Row 0: groups 1 (4..7), 3 (12..15), 6 (24..27) dominate -> top 8 come strictly from those 3 groups (12 experts).
    for g_win, base_v in ((1, 5.0), (3, 4.0), (6, 3.0)):
        for k in range(4):
            lg_rows[g_win * 4 + k] = base_v - 0.1 * k
    lg_rows[0] = 2.9  # group 0 has single high expert 2.9, but pair sum (2.9 + 0.5 = 3.4) loses to groups 1,3,6!
    for r1_i in range(32):
        lg_rows[32 + r1_i] = float(r1_i) * 0.2
    lg_b, lg_p = make_f32_buf(lg_rows)
    bi_b, bi_p = make_f32_buf([0.0] * 32)
    flt_b, flt_p = make_u32_buf([0])
    re1_b, re1_p = make_u32_buf([99] * 16)
    rw1_b, rw1_p = make_f32_buf([-1.0] * 16)
    w37fns["ling_group_topk_256"](1, 1, 1, 0, lg_p, bi_p, 2, 32, 8, 3, 0, 32, 2.0, flt_p, re1_p, rw1_p)
    r0_exps = list(re1_b[:8])
    assert set(r0_exps).issubset({4, 5, 6, 7, 12, 13, 14, 15, 24, 25, 26, 27}) and 0 not in r0_exps, r0_exps
    assert abs(sum(rw1_b[:8]) - 2.0) < 1e-3 and abs(sum(rw1_b[8:16]) - 2.0) < 1e-3, (list(rw1_b[:8]), list(rw1_b[8:]))
    re0_b, re0_p = make_u32_buf([99] * 16)
    rw0_b, rw0_p = make_f32_buf([-1.0] * 16)
    pe_b, pe_p = make_u32_buf([99] * 16)
    gro_b, gro_p = make_u32_buf([0] * 34)
    rpr_b, rpr_p = make_u32_buf([99] * 16)
    rst_b, rst_p = make_u32_buf([99] * 16)
    pw_b, pw_p = make_f32_buf([-1.0] * 16)
    ae_b, ae_p = make_u32_buf([0] * 34)
    w37fns["ling_group_route_small_256"](1, 1, 1, 0, lg_p, bi_p, 2, 32, 8, 3, 0, 32, 2.0, flt_p, re0_p, rw0_p, pe_p, gro_p, rpr_p, rst_p, pw_p, ae_p)
    assert list(re0_b) == list(re1_b), (list(re0_b), list(re1_b))
    assert_close("w37_ling_group_route_weights", list(rw0_b), list(rw1_b), atol=1e-5, rtol=1e-5)
    assert gro_b[33] == 16 and sorted(pe_b) == sorted(re0_b), (gro_b[33], list(pe_b))

    # 3. Swizzled ldgsts128_z + ldsm_x4/ldsm_x2 mma_bf16_gemm_{bf16,f32} across multi-tile K=48 (3 tiles) and 2x1 CTA grid (M=32, N=64):
    mm, mn, mk = 32, 64, 48
    ma_v = [0.25 * ((r % 5) - 2) + 0.125 * (k % 3) for r in range(mm) for k in range(mk)]
    mb_v = [0.25 * ((c % 4) - 1) - 0.125 * (k % 5) for c in range(mn) for k in range(mk)]
    ma_b, ma_p = make_bf16_buf(ma_v)
    mb_b, mb_p = make_bf16_buf(mb_v)
    mcf_b, mcf_p = make_f32_buf([-99.0] * (mm * mn))
    mcb_b, mcb_p = make_bf16_buf([-99.0] * (mm * mn))
    gx, gy = mn // 32, mm // 32
    w37fns["mma_bf16_gemm_f32"](gx, gy, 1, 0, ma_p, mb_p, mcf_p, mm, mn, mk)
    w37fns["mma_bf16_gemm_bf16"](gx, gy, 1, 0, ma_p, mb_p, mcb_p, mm, mn, mk)
    maf, mbf = read_bf16_buf(ma_b), read_bf16_buf(mb_b)
    exp_mm = [sum(maf[r * mk + k] * mbf[c * mk + k] for k in range(mk)) for r in range(mm) for c in range(mn)]
    assert_close("w37_mma_bf16_gemm_f32", list(mcf_b), exp_mm, atol=1e-4, rtol=1e-4)
    assert_close("w37_mma_bf16_gemm_bf16", read_bf16_buf(mcb_b), exp_mm, atol=2e-2, rtol=2e-2)

    # 4. head_certified_hidden_norm_batched_256 16B-aligned fast path + +2B unaligned scalar fallback:
    hn_vals = [0.0] + [0.5 * (1 + (r & 1)) for r in range(2) for _ in range(64)]
    hn_in_b, hn_in_p = make_bf16_buf(hn_vals)
    hn_fast_b, hn_fast_p = make_f32_buf([0.0] * 4)
    hn_slow_b, hn_slow_p = make_f32_buf([0.0] * 4)
    w37fns["head_certified_hidden_norm_batched_256"](1, 2, 1, 0, hn_in_p + 2, hn_slow_p, 2, 64, 2)
    hn_al_b, hn_al_p = make_bf16_buf(hn_vals[1:])
    w37fns["head_certified_hidden_norm_batched_256"](1, 2, 1, 0, hn_al_p, hn_fast_p, 2, 64, 2)
    assert_close("w37_head_cert_hnorm_fast_vs_slow", list(hn_fast_b), list(hn_slow_b), atol=1e-4, rtol=1e-4)

    # 5. index_local_topk_pack_256 with sts128 w_hist zeroing & ureg radix passes:
    sc_idx = [float(i % 19) + (0.5 if i in (7, 33, 51, 62) else 0.0) for i in range(64)]
    sc_b, sc_p = make_f32_buf(sc_idx)
    sor_b, sor_p = make_u32_buf([0])
    cl_b, cl_p = make_u32_buf([64])
    pos_b, pos_p = make_u32_buf([63])
    ls_b, ls_p = make_u32_buf([999] * 8)
    cd_b, cd_p = make_u32_buf([0] * 16)
    w37fns["index_local_topk_pack_256"](1, 1, 1, 0, 1, 0, 1, sc_p, 64, sor_p, cl_p, pos_p, ls_p, cd_p, 1, 8)
    top8_ref = sorted(range(64), key=lambda i: (-sc_idx[i], i))[:8]
    assert sorted(ls_b) == sorted(top8_ref), (sorted(ls_b), sorted(top8_ref))

    # 6. sh_gqa_shard_tiled_128_128_p across 2 sequences in one CTA (while r_cur <= r_end with hoisted rsp_u):
    kv_gqa = ([1.0] * 128 + [2.0] * 128) + ([1.0] * 128 + [6.0] * 128) + ([0.0] * 256) * 62
    kv_gqa += ([1.0] * 128 + [10.0] * 128) + ([0.0] * 256) * 63
    pg_b, pg_p = make_bf16_buf(kv_gqa)
    ptg_b, ptg_p = make_u32_buf([0, 1])
    errg_b, errg_p = make_u32_buf([0])
    seqg_b, seqg_p = make_u32_buf([0, 1])
    ctxg_b, ctxg_p = make_u32_buf([2, 1])
    blobg = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", blobg, 0, pg_p, ptg_p, 1, 2, 2, 0, errg_p, 1, 0, 1)
    qg_b, qg_p = make_bf16_buf([0.0] * 256)
    sg_b, sg_p = make_f32_buf([0.0] * 1024)
    w37fns["sh_gqa_shard_tiled_128_128_p"](
        1, 1, 1, 49152, ctypes.byref(blobg), qg_p, 1, 1, seqg_p, ctxg_p, 0, 0.125,
        sg_p, 512, 2, 0, 0, 0, 0, 0, 0, 64, 64 * 512, 512,
    )
    rec = 128 + 4
    assert abs(sg_b[0] / sg_b[128 + 1] - 4.0) < 1e-2 and abs(sg_b[rec] / sg_b[rec + 128 + 1] - 10.0) < 1e-2, (
        sg_b[0], sg_b[129], sg_b[rec], sg_b[rec + 129]
    )

    print("  PASS wave37 vec128 d41_bf16_linear + 32-warp ling_group_route/topk + swizzled ldsm mma_bf16_gemm + head_hnorm + idx_topk + multi-seq gqa_p CPU-exec")
    return 8


def _test_wave38_16warp_mxfp_dense_cell_exp_c4_hy4_m96_and_topk_gather():
    _, w38fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mxfp_gemm.skl2", ["d41_mx_gemm_dense_128x128", "d41_cell_mx_exp_c4"]),
        ("skl2/kernels/moe_mma.skl2", ["hy4_moe_mma_w1w3_mxfp8_m96"]),
        ("skl2/kernels/route_quant.skl2", ["d41_topk_exact_gather_reg_256"]),
    ])

    # 1. 16-warp d41_mx_gemm_dense_128x128 (single-buffered bvp[2] MF=4 NF=4 loop, M=99, N=101, K=256):
    m_d, n_d, k_d = 99, 101, 256
    da_b, da_p = make_u8_buf([0x38 if ((r + (k >> 7)) & 1) == 0 else 0x40 for r in range(m_d) for k in range(k_d)])
    das_b, das_p = make_u8_buf([127] * (m_d * (k_d // 32)))
    dw_b, dw_p = make_u8_buf([0x30] * (n_d * k_d))
    dws_b, dws_p = make_u8_buf([127] * (n_d * (k_d // 32)))
    dout_b, dout_p = make_bf16_buf([-777.0] * (m_d * n_d))
    desc_d = (ctypes.c_ubyte * 296)()
    struct.pack_into("<Q", desc_d, 0, da_p)
    struct.pack_into("<Q", desc_d, 64, das_p)
    struct.pack_into("<Q", desc_d, 128, dw_p)
    struct.pack_into("<Q", desc_d, 192, dws_p)
    struct.pack_into("<I", desc_d, 256, 0)
    struct.pack_into("<I", desc_d, 288, 1)
    w38fns["d41_mx_gemm_dense_128x128"](1, 1, 1, 101376, ctypes.byref(desc_d), dout_p, m_d, k_d, n_d, n_d)
    exp_d = []
    for r in range(m_d):
        v = 128.0 * (1.0 if (r & 1) == 0 else 2.0) * 0.5 + 128.0 * (1.0 if ((r + 1) & 1) == 0 else 2.0) * 0.5
        exp_d.extend([v] * n_d)
    assert_close("w38_d41_mx_gemm_dense_128x128", read_bf16_buf(dout_b), exp_d, atol=1e-2, rtol=1e-3)

    # 2. 16-warp d41_cell_mx_exp_c4 (ureg WARP_CHUNKS=4 path across M=70 routed rows, out_dim=64, in_dim=256):
    m_c, n_c, k_c = 70, 64, 256
    tcells = n_c // 16
    ktiles_c = k_c // 32
    wcells_b, wcells_p = make_u8_buf(([0x22] * 256 + [127] * 16) * (tcells * ktiles_c))
    ac_b, ac_p = make_u8_buf([0x38 if (r & 1) == 0 else 0x30 for r in range(m_c) for _ in range(k_c)])
    as_c_b, as_c_p = make_u8_buf([127] * (m_c * ktiles_c))
    gro_c_b, gro_c_p = make_u32_buf([0, m_c])
    rst_c_b, rst_c_p = make_u32_buf(list(range(m_c)))
    orow_c_b, orow_c_p = make_u32_buf(list(range(m_c)))
    oc_b, oc_p = make_bf16_buf([-555.0] * (m_c * n_c))
    w38fns["d41_cell_mx_exp_c4"](
        1, 1, 1, 81920, wcells_p, 0, 0, ac_p, as_c_p, k_c, ktiles_c,
        oc_p, orow_c_p, oc_p, gro_c_p, rst_c_p, 1, 0, k_c, n_c,
    )
    exp_c = [x for r in range(m_c) for x in ([256.0 if (r & 1) == 0 else 128.0] * n_c)]
    assert_close("w38_d41_cell_mx_exp_c4", read_bf16_buf(oc_b), exp_c, atol=1e-2, rtol=1e-3)

    # 3. 16-warp hy4_moe_mma_w1w3_mxfp8_m96 (128 regs, ureg TILE_M=96 across M=75 rows, N=48, K=128):
    m_h, n_h, k_h = 75, 48, 128
    wh1_b, wh1_p = make_u8_buf([0x38] * (n_h * k_h))
    wh3_b, wh3_p = make_u8_buf([0x38] * (n_h * k_h))
    sh1_b, sh1_p = make_u32_buf([0x7E7E7E7E] * n_h)
    sh3_b, sh3_p = make_u32_buf([0x7F7F7F7F] * n_h)
    ah_b, ah_p = make_bf16_buf([0.25] * (m_h * k_h))
    pw_h_b, pw_h_p = make_f32_buf([1.0] * m_h)
    rs_h_b, rs_h_p = make_u32_buf(list(range(m_h)))
    gro_h_b, gro_h_p = make_u32_buf([0, m_h])
    oh_b, oh_p = make_bf16_buf([-99.0] * (m_h * n_h))
    w38fns["hy4_moe_mma_w1w3_mxfp8_m96"](
        1, 1, 1, 86016, wh1_p, sh1_p, wh3_p, sh3_p, ah_p, pw_h_p, rs_h_p, gro_h_p, oh_p, 1, k_h, n_h, 1000.0,
    )
    gv_h, uv_h = 16.0, 32.0
    exp_h = (gv_h / (1.0 + math.exp(-gv_h))) * uv_h
    assert_close("w38_hy4_moe_mma_w1w3_mxfp8_m96", read_bf16_buf(oh_b), [exp_h] * (m_h * n_h), atol=4.0, rtol=1.5e-2)

    # 4. ureg sh_ radix pass in d41_topk_exact_gather_reg_256 (3 chunks x k=8 -> exact top-8 indices):
    ac_g, k_g = 3, 8
    n_g = ac_g * k_g
    cand_ids = [1000 + i * 7 for i in range(n_g)]
    sc_g = [float((i * 17) % 97) * 0.25 for i in range(n_g)]
    sc_g[2], sc_g[11], sc_g[17], sc_g[22] = 88.0, 77.5, 66.25, 55.0
    scg_b, scg_p = make_f32_buf(sc_g)
    cid_b, cid_p = make_u32_buf(cand_ids)
    out_g_b, out_g_p = make_u32_buf([0xFFFFFFFF] * k_g)
    seq_g_b, seq_g_p = make_u32_buf([0])
    len_g_b, len_g_p = make_u32_buf([1500])
    w38fns["d41_topk_exact_gather_reg_256"](1, 1, 1, 0, 0, scg_p, cid_p, 1500, k_g, 512, 4, out_g_p, seq_g_p, len_g_p, 0, 0, 1)
    exp_g = sorted([cand_ids[i] for i in sorted(range(n_g), key=lambda i: (-sc_g[i], cand_ids[i]))[:k_g]])
    assert sorted(out_g_b) == exp_g, f"d41_topk_exact_gather_reg_256 mismatch: {sorted(out_g_b)} vs {exp_g}"

    print("  PASS wave38 16-warp d41_mx_gemm_dense_128x128 + d41_cell_mx_exp_c4 + hy4_moe_mma_w1w3_mxfp8_m96 + ureg d41_topk_exact_gather CPU-exec")
    return 4


def _test_wave39_delta_decode1_gdn16_mimo_ldsm_moe_bf16_ping_and_k3_expanded():
    rng39 = random.Random(20261239)
    _, w39fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/recurrent.skl2", [
            "delta_rule_decode1_256_128_128_4_pdl",
            "qwen_gdn_scalar_chunk_128_128_16_pdl",
            "qwen_gdn_scalar_chunk_128_128_64_pdl",
        ]),
        ("skl2/kernels/moe_mma.skl2", [
            "mimo_mxfp4_experts_m1_w13_256",
            "mimo_mxfp4_experts_m4_w2_256",
            "glm52_moe_mma_w2_k128_bf16_m32",
        ]),
        ("skl2/kernels/attention.skl2", ["k3_expanded_gather_prefill_256"]),
    ])

    # 1. 28-warp delta_rule_decode1_256_128_128_4_pdl (s[48] in regs for g<12 + L1 ldg32_persist for g>=12, count==1 vs count==2 step 0):
    st_init = [((k * 13 + c * 7) % 41 - 20) * 0.02 for k in range(128) for c in range(128)]
    sp_d1_b, sp_d1_p = make_f32_buf(st_init)
    si_d1_b, si_d1_p = make_u32_buf([0])
    srb_d1_b, srb_d1_p = make_u32_buf([0, 1])
    q_raw = [((i * 5 + 3) % 19 - 9) * 0.1 for i in range(128)]
    k_raw = [((i * 11 + 1) % 23 - 11) * 0.1 for i in range(128)]
    v_raw = [((i * 3 + 7) % 17 - 8) * 0.125 for i in range(128)]
    fg_raw = [0.85 + (i % 13) * 0.01 for i in range(128)]
    wg_raw = [0.22]
    qd_b, qd_p = make_bf16_buf(q_raw)
    kd_b, kd_p = make_bf16_buf(k_raw)
    vd_b, vd_p = make_bf16_buf(v_raw)
    fgd_b, fgd_p = make_f32_buf(fg_raw)
    wgd_b, wgd_p = make_f32_buf(wg_raw)
    od_b, od_p = make_bf16_buf([-99.0] * 128)
    w39fns["delta_rule_decode1_256_128_128_4_pdl"](
        1, 1, 1, 0, sp_d1_p, 65536, si_d1_p, srb_d1_p, qd_p, kd_p, vd_p, fgd_p, wgd_p, od_p, 1, 1, 1, 1, 0,
    )
    qb = read_bf16_buf(qd_b)
    kb = read_bf16_buf(kd_b)
    vb = read_bf16_buf(vd_b)
    qn = [x * (1.0 / math.sqrt(sum(t * t for t in qb) + 1e-6)) * 0.08838834613561630249 for x in qb]
    kn = [x * (1.0 / math.sqrt(sum(t * t for t in kb) + 1e-6)) for x in kb]
    exp_st = [0.0] * (128 * 128)
    exp_od = [0.0] * 128
    for c in range(128):
        pred = sum(st_init[k * 128 + c] * kn[k] * fg_raw[k] for k in range(128))
        coeff = wg_raw[0] * (vb[c] - pred)
        tot = 0.0
        for k in range(128):
            nv = fg_raw[k] * st_init[k * 128 + c] + coeff * kn[k]
            exp_st[k * 128 + c] = nv
            tot += nv * qn[k]
        exp_od[c] = tot
    assert_close("w39_delta_rule_decode1_out", read_bf16_buf(od_b), exp_od, atol=2e-2, rtol=2e-2)
    assert_close("w39_delta_rule_decode1_state_all128", list(sp_d1_b), exp_st, atol=1e-4, rtol=1e-3)

    # 2. 24-warp qwen_gdn_scalar_chunk_128_128_16_pdl (gz=8, gdn_scalar_run16 + unroll ch=0..4) vs 64_pdl (gz=2):
    g_rows = 32
    gst0 = [rng39.uniform(-0.06, 0.06) for _ in range(128 * 128)]
    gsp16_b, gsp16_p = make_f32_buf(gst0)
    gsp64_b, gsp64_p = make_f32_buf(gst0)
    gsrb_b, gsrb_p = make_u32_buf([0, g_rows])
    gsrc_b, gsrc_p = make_u32_buf([g_rows])
    gq_b, gq_p = make_bf16_buf([rng39.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gk_b, gk_p = make_bf16_buf([rng39.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gv_b, gv_p = make_bf16_buf([rng39.uniform(-0.4, 0.4) for _ in range(g_rows * 128)])
    gba_b, gba_p = make_bf16_buf([rng39.uniform(-0.5, 0.5) for _ in range(g_rows * 2)])
    gal_b, gal_p = make_f32_buf([-1.2])
    gdt_b, gdt_p = make_f32_buf([0.1])
    go16_b, go16_p = make_bf16_buf([0.0] * (g_rows * 128))
    go64_b, go64_p = make_bf16_buf([0.0] * (g_rows * 128))
    w39fns["qwen_gdn_scalar_chunk_128_128_16_pdl"](
        1, 1, 8, 98304, gsp16_p, 65536, si_d1_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go16_p, 1, 1, 1, 1, 0,
    )
    w39fns["qwen_gdn_scalar_chunk_128_128_64_pdl"](
        1, 1, 2, 70656, gsp64_p, 65536, si_d1_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go64_p, 1, 1, 1, 1, 0,
    )
    assert_close("w39_qwen_gdn_chunk_16_vs_64_out", read_bf16_buf(go16_b), read_bf16_buf(go64_b), atol=1.5e-2, rtol=1.5e-2)
    assert_close("w39_qwen_gdn_chunk_16_vs_64_state", list(gsp16_b), list(gsp64_b), atol=5e-4, rtol=5e-3)

    # 3. mimo_mxfp4_experts_m1_w13_256 and mimo_mxfp4_experts_m4_w2_256 (per-K-element & per-neuron non-constant MXFP4 weights + swizzled ldsm_x4 across K=256):
    m_mm, n_w13, n_w2, k_mm = 20, 64, 128, 256
    e2m1_lut = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    act_row = [0.25 * (1 + ((k * 7 + 3) % 11)) for k in range(k_mm)]
    act_mm_b, act_mm_p = make_bf16_buf([x * (1.0 if (r & 1) == 0 else 0.5) for r in range(m_mm) for x in act_row])

    def build_mx4_mat(rows_n, seed):
        w_bytes, s_bytes, f_mat = [], [], []
        for n in range(rows_n):
            s_row = [126 + ((n + sg + seed) % 3) for sg in range(k_mm // 32)]
            s_bytes.extend(s_row)
            f_row = []
            for kp in range(k_mm // 2):
                k0, k1 = 2 * kp, 2 * kp + 1
                c0 = 1 + ((n + k0 * 3 + seed) % 4)
                c1 = 1 + ((n * 5 + k1 * 7 + seed) % 4)
                w_bytes.append(c0 | (c1 << 4))
                sc = math.ldexp(1.0, s_row[k0 // 32] - 127)
                f_row.append(e2m1_lut[c0] * sc)
                f_row.append(e2m1_lut[c1] * sc)
            f_mat.append(f_row)
        return w_bytes, s_bytes, f_mat

    w1_raw, s1_raw, w1_f = build_mx4_mat(n_w13, 0)
    w3_raw, s3_raw, w3_f = build_mx4_mat(n_w13, 2)
    w1_mm_b, w1_mm_p = make_u8_buf(w1_raw)
    s1_mm_b, s1_mm_p = make_u8_buf(s1_raw)
    w3_mm_b, w3_mm_p = make_u8_buf(w3_raw)
    s3_mm_b, s3_mm_p = make_u8_buf(s3_raw)
    gro_mm_b, gro_mm_p = make_u32_buf([0, m_mm])
    rst_mm_b, rst_mm_p = make_u32_buf(list(range(m_mm)))
    out_w13_b, out_w13_p = make_bf16_buf([-77.0] * (m_mm * n_w13))
    w39fns["mimo_mxfp4_experts_m1_w13_256"](
        1, 1, 1, 32768, w1_mm_p, s1_mm_p, w3_mm_p, s3_mm_p, act_mm_p, out_w13_p, gro_mm_p, rst_mm_p, 1, k_mm, n_w13,
    )
    exp_w13 = []
    for r in range(m_mm):
        rf = 1.0 if (r & 1) == 0 else 0.5
        for n in range(n_w13):
            g_v = rf * sum(act_row[k] * w1_f[n][k] for k in range(k_mm))
            u_v = rf * sum(act_row[k] * w3_f[n][k] for k in range(k_mm))
            exp_w13.append((g_v / (1.0 + math.exp(-g_v))) * u_v)
    assert_close("w39_mimo_m1_w13_256", read_bf16_buf(out_w13_b), exp_w13, atol=2.5, rtol=1.5e-2)

    w2_raw, s2_raw, w2_f = build_mx4_mat(n_w2, 1)
    w2_mm_b, w2_mm_p = make_u8_buf(w2_raw)
    s2_mm_b, s2_mm_p = make_u8_buf(s2_raw)
    out_w2_b, out_w2_p = make_bf16_buf([-77.0] * (m_mm * n_w2))
    w39fns["mimo_mxfp4_experts_m4_w2_256"](
        1, 1, 1, 65536, w2_mm_p, s2_mm_p, w2_mm_p, s2_mm_p, act_mm_p, out_w2_p, gro_mm_p, rst_mm_p, 1, k_mm, n_w2,
    )
    exp_w2 = [(1.0 if (r & 1) == 0 else 0.5) * sum(act_row[k] * w2_f[n][k] for k in range(k_mm)) for r in range(m_mm) for n in range(n_w2)]
    assert_close("w39_mimo_m4_w2_256", read_bf16_buf(out_w2_b), exp_w2, atol=0.5, rtol=1e-2)

    # 4. 32-warp glm52_moe_mma_w2_k128_bf16_m32 (PING=1 jh_&1 bc_/bn_ ping-pong across distinct NF=4 column blocks):
    hid32, k128 = 128, 128
    gro32_b, gro32_p = make_u32_buf([0, 7])
    tp32_b, tp32_p = make_u32_buf([0, 1])
    w2_p32_b, w2_p32_p = make_bf16_buf([0.25 * (1 + (col // 16)) for col in range(hid32) for _ in range(k128)])
    in_p32_b, in_p32_p = make_bf16_buf([0.5] * (7 * k128))
    out_p32_b, out_p32_p = make_bf16_buf([-99.0] * (7 * hid32))
    w39fns["glm52_moe_mma_w2_k128_bf16_m32"](1, 1, 1, 40960, w2_p32_p, in_p32_p, gro32_p, tp32_p, out_p32_p, 0, 1, 0, hid32, 1)
    exp_p32 = [16.0 * (1 + (col // 16)) for _ in range(7) for col in range(hid32)]
    assert_close("w39_glm52_moe_mma_w2_k128_bf16_m32", read_bf16_buf(out_p32_b), exp_p32, atol=1e-2, rtol=1e-3)

    # 5. 16-warp k3_expanded_gather_prefill_256 (128 regs, ureg win_begin/lim/key_origin/tile_first/tiles_u):
    n_k3, hpr_k3, nkeys_k3 = 4, 2, 20
    keys_k3_b, keys_k3_p = make_bf16_buf([0.25] * (nkeys_k3 * 576))
    vals_k3_b, vals_k3_p = make_bf16_buf([1.5 if h == 0 else -0.75 for _ in range(nkeys_k3) for h in range(hpr_k3) for _ in range(128)])
    q_k3_b, q_k3_p = make_bf16_buf([0.25] * (n_k3 * hpr_k3 * 576))
    sor_k3_b, sor_k3_p = make_u32_buf([0] * n_k3)
    ctx_k3_b, ctx_k3_p = make_u32_buf([nkeys_k3])
    rpos_k3_b, rpos_k3_p = make_u32_buf([nkeys_k3 - 1] * n_k3)
    ko_arr_b, ko_arr_p = make_u32_buf([0])
    av_arr_b, av_arr_p = make_u32_buf([nkeys_k3])
    err_k3_b, err_k3_p = make_u32_buf([0] * 8)
    cache_k3 = (ctypes.c_ubyte * 88)()
    struct.pack_into("<QQIII", cache_k3, 0, keys_k3_p, ko_arr_p, 1, 1, 1)
    struct.pack_into("<QIII", cache_k3, 32, err_k3_p, 1, 0, 1)
    struct.pack_into("<QQQII", cache_k3, 56, keys_k3_p, ko_arr_p, av_arr_p, 0, nkeys_k3)
    part_k3_b, part_k3_p = make_f32_buf([0.0] * (n_k3 * hpr_k3 * 130))
    w39fns["k3_expanded_gather_prefill_256"](
        1, 1, 1, 65536, ctypes.byref(cache_k3), vals_k3_p, q_k3_p, hpr_k3,
        sor_k3_p, ctx_k3_p, rpos_k3_p, 0.125, part_k3_p, n_k3, nkeys_k3 * 1152, nkeys_k3 * hpr_k3 * 256, n_k3 * hpr_k3 * 130,
    )
    pk3 = list(part_k3_b)
    for r in range(n_k3):
        for h, ev in enumerate((1.5, -0.75)):
            base_i = (r * hpr_k3 + h) * 130
            s_den = pk3[base_i + 1]
            assert abs(s_den - float(nkeys_k3)) < 5e-2, f"k3_expanded r={r} h={h} sum={s_den}"
            assert_close(f"w39_k3_expanded_r{r}_h{h}", [pk3[base_i + 2 + d] / s_den for d in range(128)], [ev] * 128, atol=2e-2, rtol=2e-2)

    print("  PASS wave39 28w delta_rule_decode1 + 24w qwen_gdn_chunk_16 + swizzled ldsm mimo_mxfp4 + 32w glm52_w2_bf16_m32 + 16w k3_expanded_gather_prefill CPU-exec")
    return 6


def _test_wave40_nvfp4_w1w3_batched_idx_topk_conv_unroll_and_vec128_latent():
    rng40 = random.Random(20261240)
    _, w40fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/moe_mma.skl2", [
            "moe_nvfp4_skinny_w1w3_batched_l16",
            "moe_nvfp4_skinny_w1w3_single_l16",
        ]),
        ("skl2/kernels/indexer.skl2", [
            "idx_shard_topk_256",
            "idx_select_merge_256",
        ]),
        ("skl2/kernels/recurrent.skl2", [
            "causal_conv_tiled_4_swish_bf16_pdl",
            "causal_conv_serial_256_4_swish_bf16_pdl",
            "sh_causal_conv_tiled_4_d3_swish_bf16",
            "sh_causal_conv_serial_4_d3_swish_bf16",
        ]),
        ("skl2/kernels/attention.skl2", [
            "sh_attn_latent_partial_512_64_h1",
            "sh_gqa_shard_tiled_128_128_p",
        ]),
    ])

    # 1. 24-warp moe_nvfp4_skinny_w1w3_batched_l16 (5 rows = batch4 + cnt==1 tail, scattered row_map) vs single_l16:
    k_nv, n_nv, m_nv = 128, 12, 5
    chunks_nv = k_nv // 32
    w1_nv_b, w1_nv_p = make_u32_buf([0x32222322] * (n_nv * chunks_nv * 4))
    w3_nv_b, w3_nv_p = make_u32_buf([0x22322232] * (n_nv * chunks_nv * 4))
    s1_nv_b, s1_nv_p = make_u8_buf([0, 0, 0x80, 0x3F] + [0x38, 0x30] * (n_nv * chunks_nv))
    s3_nv_b, s3_nv_p = make_u8_buf([0, 0, 0x00, 0x3F] + [0x38, 0x38] * (n_nv * chunks_nv))
    act_nv_b, act_nv_p = make_bf16_buf([((r * 7 + c) % 9 - 4) * 0.25 for r in range(m_nv + 2) for c in range(k_nv)])
    pw_nv_b, pw_nv_p = make_f32_buf([0.5 + 0.125 * p for p in range(m_nv)])
    gro_nv_b, gro_nv_p = make_u32_buf([0, m_nv])
    rm_b_b, rm_b_p = make_u32_buf([4, 1, 6, 0, 3])
    out_bat_b, out_bat_p = make_bf16_buf([-99.0] * (m_nv * n_nv))
    w40fns["moe_nvfp4_skinny_w1w3_batched_l16"](
        1, 1, 1, 0, w1_nv_p, s1_nv_p, w3_nv_p, s3_nv_p, act_nv_p, pw_nv_p, gro_nv_p, rm_b_p, out_bat_p, k_nv, n_nv, 1,
    )
    exp_bat = []
    for p_idx, src_r in enumerate([4, 1, 6, 0, 3]):
        a1r_b, a1r_p = make_bf16_buf(read_bf16_buf(act_nv_b)[src_r * k_nv : (src_r + 1) * k_nv])
        pw1_b, pw1_p = make_f32_buf([0.5 + 0.125 * p_idx])
        gro1_b, gro1_p = make_u32_buf([0, 1])
        rm1_b, rm1_p = make_u32_buf([0])
        o1_b, o1_p = make_bf16_buf([-99.0] * n_nv)
        w40fns["moe_nvfp4_skinny_w1w3_single_l16"](
            1, 1, 1, 0, w1_nv_p, s1_nv_p, w3_nv_p, s3_nv_p, a1r_p, pw1_p, gro1_p, rm1_p, o1_p, k_nv, n_nv, 1,
        )
        exp_bat.extend(read_bf16_buf(o1_b))
    assert_close("w40_moe_nvfp4_w1w3_batched_vs_single", read_bf16_buf(out_bat_b), exp_bat, atol=1e-3, rtol=1e-3)

    # 2. Unified 16-pass idx_shard_topk_256 (with ties + fill=1 + odd keep=19) & idx_select_merge_256 (lds128 radix16_hist_reduce):
    deg_i, keep_i, k_i, pos_i = 2, 19, 12, 40
    cand_u32 = []
    valid_pairs = []
    for d in range(deg_i):
        for j in range(keep_i):
            pos = d * keep_i + j
            # Include ties (same score 1.5 across multiple positions) and negative scores + 2 invalid entries:
            if j >= 5:
                sc_f, p_u = -1e30, 0xFFFFFFFF
            else:
                sc_f = 1.5 if (pos in (1, 3, 19, 21)) else float((pos * 17) % 29 - 10) * 0.25
                p_u = pos
                valid_pairs.append((sc_f, p_u))
            sc_u = struct.unpack("<I", struct.pack("<f", sc_f))[0]
            cand_u32.extend([sc_u, p_u])
    gath_b, gath_p = make_u32_buf(cand_u32)
    sel0_b, sel0_p = make_u32_buf([999] * k_i)
    # Only 10 valid items < k_i=12 with fill=1 -> exercises sort -> idx_merge_fill_missing -> second sort!
    w40fns["idx_shard_topk_256"](1, 1, 1, 0, gath_p, sel0_p, keep_i * 1, deg_i, keep_i, pos_i, k_i, 1)
    chosen_set = {p for _, p in valid_pairs}
    missing_fill = [v for v in range(pos_i) if v not in chosen_set][: k_i - len(valid_pairs)]
    exp_fill = sorted(list(chosen_set) + missing_fill)
    assert list(sel0_b) == exp_fill, f"idx_shard_topk_256 fill mismatch: {list(sel0_b)} vs {exp_fill}"

    # Tie-broken top-k=6 (6 < 10 valid items -> exercises score radix + tie-break pos radix + collect + sort):
    k_t = 6
    seq_i_b, seq_i_p = make_u32_buf([0])
    ctx_i_b, ctx_i_p = make_u32_buf([pos_i])
    rp_i_b, rp_i_p = make_u32_buf([pos_i - 1])
    err_i_b, err_i_p = make_u32_buf([0] * 8)
    sel1_b, sel1_p = make_u32_buf([999] * k_t)
    w40fns["idx_select_merge_256"](
        1, 1, 1, 0, gath_p, sel1_p, seq_i_p, ctx_i_p, rp_i_p, err_i_p, keep_i, deg_i, 1, keep_i, k_t, 4, 2,
    )
    exp_tie = sorted([p for _, p in sorted(valid_pairs, key=lambda x: (-x[0], x[1]))[:k_t]])
    assert list(sel1_b) == exp_tie, f"idx_select_merge_256 tie mismatch: {list(sel1_b)} vs {exp_tie}"

    # 3. 2x/4x unrolled causal_conv_tiled vs causal_conv_serial for DIL=1 (71 rows) and DIL=3 (71 rows) + committed state:
    for dil, fn_tiled, fn_serial in (
        (1, "causal_conv_tiled_4_swish_bf16_pdl", "causal_conv_serial_256_4_swish_bf16_pdl"),
        (3, "sh_causal_conv_tiled_4_d3_swish_bf16", "sh_causal_conv_serial_4_d3_swish_bf16"),
    ):
        n_r, n_ch = 71, 35
        span_w = 3 * dil + 1
        w_init = [rng40.uniform(-0.4, 0.4) for _ in range(n_ch * span_w)]
        win_t_b, win_t_p = make_bf16_buf(w_init)
        win_s_b, win_s_p = make_bf16_buf(w_init)
        si_c_b, si_c_p = make_u32_buf([0])
        srb_c_b, srb_c_p = make_u32_buf([0, n_r])
        src_c_b, src_c_p = make_u32_buf([n_r])
        inp_c_b, inp_c_p = make_bf16_buf([rng40.uniform(-0.5, 0.5) for _ in range(n_r * n_ch)])
        wt_c_b, wt_c_p = make_bf16_buf([rng40.uniform(-0.4, 0.4) for _ in range(n_ch * 4)])
        out_t_b, out_t_p = make_bf16_buf([-55.0] * (n_r * n_ch))
        out_s_b, out_s_p = make_bf16_buf([-66.0] * (n_r * n_ch))
        w40fns[fn_tiled](1, 2, 1, 0, win_t_p, si_c_p, srb_c_p, src_c_p, inp_c_p, wt_c_p, out_t_p, n_ch, 1, 1, 0)
        w40fns[fn_serial](1, 1, 1, 0, win_s_p, si_c_p, srb_c_p, src_c_p, inp_c_p, wt_c_p, out_s_p, n_ch, 1, 1, 0, 0)
        assert_close(f"w40_conv_d{dil}_tiled_vs_serial_out", read_bf16_buf(out_t_b), read_bf16_buf(out_s_b), atol=1e-3, rtol=1e-3)
        assert_close(f"w40_conv_d{dil}_tiled_vs_serial_win", read_bf16_buf(win_t_b), read_bf16_buf(win_s_b), atol=1e-3, rtol=1e-3)

    # 4. 128-bit sh_attn_latent_partial_512_64_h1 with distinct per-channel values across all 512 latent + 64 rope dims:
    n_k = 11
    q_lat = [((c * 13 + 5) % 31 - 15) * 0.05 for c in range(576)]
    kv_lat = [(((t * 7 + c * 3) % 29) - 14) * 0.05 for t in range(n_k) for c in range(576)]
    ql_b, ql_p = make_bf16_buf(q_lat)
    kvl_b, kvl_p = make_bf16_buf(kv_lat)
    ptl_b, ptl_p = make_u32_buf([0])
    errl_b, errl_p = make_u32_buf([0] * 16)
    c_lat = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", c_lat, 0, kvl_p, ptl_p, 1, 1, 1, 0, errl_p, 1, 0, 1)
    sor_l_b, sor_l_p = make_u32_buf([0])
    ctx_l_b, ctx_l_p = make_u32_buf([n_k])
    part_l_b, part_l_p = make_f32_buf([0.0] * 514)
    qks = 0.0625
    w40fns["sh_attn_latent_partial_512_64_h1"](
        1, 1, 1, 0, ctypes.byref(c_lat), ql_p, 576, 1, sor_l_p, ctx_l_p, 0, 0, 0, 1024,
        qks, part_l_p, 514, 1, 1, 0, 0, 0, 0, 64, 64 * 1152, 1152,
    )
    qb_f = read_bf16_buf(ql_b)
    kvb_f = read_bf16_buf(kvl_b)
    scs = [sum(qb_f[c] * kvb_f[t * 576 + c] for c in range(576)) * qks for t in range(n_k)]
    mx_s = max(scs)
    wts = [math.exp(s - mx_s) for s in scs]
    sm_s = sum(wts)
    exp_lat = [sum(bf16_u16_to_f32(f32_to_bf16_u16(wts[t])) * kvb_f[t * 576 + c] for t in range(n_k)) for c in range(512)]
    got_lat = list(part_l_b)
    assert_close("w40_latent_partial_h1_max_sum", got_lat[:2], [mx_s, sm_s], atol=2e-3, rtol=2e-3)
    assert_close("w40_latent_partial_h1_512ch", got_lat[2:514], exp_lat, atol=2e-2, rtol=2e-2)

    # 5. Branchless prefetched sh_gqa_shard_tiled_128_128_p across 3 query rows (1 partial tail warp lane) and 70 keys:
    n_qr, n_kv = 3, 70
    q_gp_b, q_gp_p = make_bf16_buf([0.125 * (1 + (r % 3)) for r in range(n_qr) for _ in range(128)])
    kv_gp_b, kv_gp_p = make_bf16_buf(([0.0] * 128 + [2.5] * 128) * 64 + ([0.0] * 128 + [-1.5] * 128) * 64)
    pt_gp_b, pt_gp_p = make_u32_buf([0, 1])
    err_gp_b, err_gp_p = make_u32_buf([0] * 16)
    c_gp = (ctypes.c_ubyte * 112)()
    struct.pack_into("<QQIIIIQIII", c_gp, 0, kv_gp_p, pt_gp_p, 2, 1, 2, 0, err_gp_p, 1, 0, 1)
    sor_gp_b, sor_gp_p = make_u32_buf([0] * n_qr)
    ctx_gp_b, ctx_gp_p = make_u32_buf([n_kv])
    rp_gp_b, rp_gp_p = make_u32_buf([n_kv - 1] * n_qr)
    send_gp_b, send_gp_p = make_f32_buf([0.0] * (n_qr * 132))
    w40fns["sh_gqa_shard_tiled_128_128_p"](
        1, 1, 1, 49152, ctypes.byref(c_gp), q_gp_p, 1, 1, sor_gp_p, ctx_gp_p, rp_gp_p,
        0.125, send_gp_p, n_qr * 132, n_qr, 0, 0, 0, 0, 0, 0, 64, 64 * 512, 512,
    )
    sgp = list(send_gp_b)
    exp_v_gp = (64.0 * 2.5 + 6.0 * (-1.5)) / 70.0
    for r in range(n_qr):
        den_r = sgp[r * 132 + 129]
        assert_close(f"w40_sh_gqa_128_128_p_r{r}_den", [den_r], [70.0], atol=5e-2, rtol=2e-3)
        assert_close(f"w40_sh_gqa_128_128_p_r{r}_val", [sgp[r * 132 + d] / den_r for d in range(128)], [exp_v_gp] * 128, atol=2e-2, rtol=2e-2)

    print("  PASS wave40 24w moe_nvfp4_w1w3_batched + unified 16-pass idx_topk + 2x/4x causal_conv_d1/d3 + 128b sh_attn_latent_partial + prefetched sh_gqa_128_128_p CPU-exec")
    return 10


def _test_wave41_16warp_mxfp_mla_32_40warp_idx_and_branchless_mimo_route():
    rng41 = random.Random(20261241)
    _, w41fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/moe_route.skl2", [
            "mimo_sigmoid_topk_local_e384_256",
            "mimo_sigmoid_route_small_e256_256",
        ]),
        ("skl2/kernels/indexer.skl2", [
            "glm52_index_score_skip_h32_r1",
            "glm52_index_score_skip_h32_r8",
        ]),
        ("skl2/kernels/mma_gemm.skl2", [
            "std_gemm_multi_mxfp8_128x128",
        ]),
        ("skl2/kernels/head.skl2", [
            "head_certified_fp8_score_mma_32x64",
        ]),
        ("skl2/kernels/attention.skl2", [
            "k3_mla_gather_prefill_sparse_256",
            "hy4_gather_prefill_sparse_256",
            "motif_mla_local_prefill_256",
            "sh_attn_decode_256",
        ]),
    ])

    # 1. Branchless mimo_sigmoid_topk_local_e384_256 (with tie-breaking on e=25 vs e=90) & mimo_sigmoid_route_small_e256_256:
    rows_m, exp_m, efirst_m, eloc_m = 3, 384, 10, 128
    logits_m = []
    bias_m = [0.125 if (e % 7 == 0) else -0.0625 for e in range(exp_m)]
    bias_m[25] = 0.25
    bias_m[90] = 0.25
    exp_re, exp_rw = [], []
    for r in range(rows_m):
        row_l = [-4.0 + 0.005 * ((r * 31 + e * 17) % 97) for e in range(exp_m)]
        boosted = [12 + r, 25, 33 + r, 48, 61 + r, 74, 83 + r, 90, 105 + r]
        for idx_b, eb in enumerate(boosted):
            row_l[eb] = 0.2 if eb in (25, 90) else (3.5 - 0.15 * idx_b)
        logits_m.extend(row_l)
        sc_r = [1.0 / (1.0 + math.exp(-x)) for x in row_l]
        top8 = sorted(range(exp_m), key=lambda e: (-(sc_r[e] + bias_m[e]), e))[:8]
        assert 25 in top8 and 90 not in top8, f"expected tie-break 25 < 90 in {top8}"
        tot_s = sum(sc_r[e] for e in top8)
        exp_re.extend([e - efirst_m for e in top8])
        exp_rw.extend([sc_r[e] / tot_s for e in top8])
    lg_m_b, lg_m_p = make_f32_buf(logits_m)
    bi_m_b, bi_m_p = make_f32_buf(bias_m)
    flt_m_b, flt_m_p = make_u32_buf([0])
    re_m_b, re_m_p = make_u32_buf([999] * (rows_m * 8))
    rw_m_b, rw_m_p = make_f32_buf([0.0] * (rows_m * 8))
    w41fns["mimo_sigmoid_topk_local_e384_256"](
        1, 1, 1, 0, lg_m_p, bi_m_p, rows_m, exp_m, efirst_m, eloc_m, flt_m_p, re_m_p, rw_m_p,
    )
    assert list(re_m_b) == exp_re, f"mimo_sigmoid_topk_local_e384_256 experts: {list(re_m_b)} vs {exp_re}"
    assert_close("w41_mimo_topk_e384_weights", list(rw_m_b), exp_rw, atol=1e-5, rtol=1e-5)

    rows_s, exp_s, eloc_s = 2, 256, 32
    lg_s_b, lg_s_p = make_f32_buf([2.5 if e < 8 else -5.0 for _ in range(rows_s) for e in range(exp_s)])
    re_s_b, re_s_p = make_u32_buf([999] * (rows_s * 8))
    rw_s_b, rw_s_p = make_f32_buf([0.0] * (rows_s * 8))
    pe_s_b, pe_s_p = make_u32_buf([999] * (rows_s * 8))
    gro_s_b, gro_s_p = make_u32_buf([0] * (eloc_s + 2))
    rpr_s_b, rpr_s_p = make_u32_buf([0] * (rows_s * 8))
    rst_s_b, rst_s_p = make_u32_buf([0] * (rows_s * 8))
    tpu_s_b, tpu_s_p = make_u32_buf([0] * (eloc_s + 2))
    tpd_s_b, tpd_s_p = make_u32_buf([0] * (eloc_s + 2))
    w41fns["mimo_sigmoid_route_small_e256_256"](
        1, 1, 1, 0, lg_s_p, 0, rows_s, exp_s, 0, eloc_s, flt_m_p, re_s_p, rw_s_p,
        pe_s_p, gro_s_p, rpr_s_p, rst_s_p, 16, 2, tpu_s_p, 1, tpd_s_p,
    )
    assert list(re_s_b) == list(range(8)) * rows_s
    assert gro_s_b[eloc_s] == rows_s * 8

    # 2. 40-warp pre-swizzled lds128 glm52_index_score_skip_h32_r1 vs r8 & exact FP32 reference:
    rows_g, keys_g, stride_g = 2, 11, 16
    iq_vals = [((r * 19 + h * 7 + d * 3) % 17 - 8) * 0.125 for r in range(rows_g) for h in range(32) for d in range(128)]
    ik_vals = [((t * 11 + d * 5) % 15 - 7) * 0.125 for t in range(16) for d in range(128)]
    hw_vals = [0.25 + 0.03125 * ((r * 5 + h) % 9) for r in range(rows_g) for h in range(32)]
    iq_b, iq_p = make_bf16_buf(iq_vals)
    ik_b, ik_p = make_bf16_buf(ik_vals)
    hw_b, hw_p = make_f32_buf(hw_vals)
    pt_g_b, pt_g_p = make_u32_buf([0])
    err_g_b, err_g_p = make_u32_buf([0] * 16)
    c_idx = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", c_idx, 0, ik_p, pt_g_p, 1, 1, 1, 0, err_g_p, 1, 0, 1)
    sor_g_b, sor_g_p = make_u32_buf([0] * rows_g)
    ctx_g_b, ctx_g_p = make_u32_buf([keys_g])
    rp_g_b, rp_g_p = make_u32_buf([keys_g - 1] * rows_g)
    sc_r1_b, sc_r1_p = make_f32_buf([0.0] * (rows_g * stride_g))
    sc_r8_b, sc_r8_p = make_f32_buf([0.0] * (rows_g * stride_g))
    w41fns["glm52_index_score_skip_h32_r1"](
        1, rows_g, 1, 0, iq_p, hw_p, ctypes.byref(c_idx), sor_g_p, ctx_g_p, rp_g_p,
        rows_g, stride_g, 0.125, sc_r1_p, 0, 0, 0,
    )
    w41fns["glm52_index_score_skip_h32_r8"](
        1, 1, 1, 0, iq_p, hw_p, ctypes.byref(c_idx), sor_g_p, ctx_g_p, rp_g_p,
        rows_g, stride_g, 0.125, sc_r8_p, 0, 0, 0,
    )
    iq_f, ik_f = read_bf16_buf(iq_b), read_bf16_buf(ik_b)
    for r in range(rows_g):
        got1 = [sc_r1_b[r * stride_g + t] for t in range(keys_g)]
        got8 = [sc_r8_b[r * stride_g + t] for t in range(keys_g)]
        exp_g = []
        for t in range(keys_g):
            acc_t = 0.0
            for h in range(32):
                dot_h = sum(iq_f[(r * 32 + h) * 128 + d] * ik_f[t * 128 + d] for d in range(128))
                acc_t += hw_vals[r * 32 + h] * max(dot_h, 0.0)
            exp_g.append(acc_t * 0.125)
        assert_close(f"w41_glm52_idx_r1_vs_r8_row{r}", got1, got8, atol=1e-5, rtol=1e-5)
        assert_close(f"w41_glm52_idx_r1_vs_ref_row{r}", got1, exp_g, atol=2e-2, rtol=1e-2)
        assert math.isinf(sc_r1_b[r * stride_g + keys_g]) and sc_r1_b[r * stride_g + keys_g] < 0.0

    # 3. 16-warp std_gemm_multi_mxfp8_128x128 (2 targets, out_n=[64, 64], k_dim=128):
    m_ml, k_ml = 5, 128
    w0_ml_b, w0_ml_p = make_u8_buf([0x38] * (64 * k_ml))
    w1_ml_b, w1_ml_p = make_u8_buf([0xB0] * (64 * k_ml))
    s0_ml_b, s0_ml_p = make_u8_buf([127] * (64 * (k_ml // 32)))
    s1_ml_b, s1_ml_p = make_u8_buf([128] * (64 * (k_ml // 32)))
    act_ml_b, act_ml_p = make_bf16_buf([0.5 * (1 + (r % 2)) for r in range(m_ml) for _ in range(k_ml)])
    o0_ml_b, o0_ml_p = make_bf16_buf([-99.0] * (m_ml * 64))
    o1_ml_b, o1_ml_p = make_bf16_buf([-99.0] * (m_ml * 64))
    args_ml = (ctypes.c_ubyte * 136)()
    struct.pack_into("<QQQQ", args_ml, 0, w0_ml_p, w1_ml_p, 0, 0)
    struct.pack_into("<QQQQ", args_ml, 32, s0_ml_p, s1_ml_p, 0, 0)
    struct.pack_into("<QQQQ", args_ml, 64, o0_ml_p, o1_ml_p, 0, 0)
    struct.pack_into("<IIII", args_ml, 96, 64, 64, 0, 0)
    struct.pack_into("<IIIIII", args_ml, 112, 0, 1, 2, 2, 2, 2)
    w41fns["std_gemm_multi_mxfp8_128x128"](1, 2, 1, 102400, ctypes.byref(args_ml), act_ml_p, m_ml, k_ml)
    assert_close("w41_multi_mxfp8_t0", read_bf16_buf(o0_ml_b), [64.0 * (1 + (r % 2)) for r in range(m_ml) for _ in range(64)], atol=1e-2, rtol=1e-2)
    assert_close("w41_multi_mxfp8_t1", read_bf16_buf(o1_ml_b), [-64.0 * (1 + (r % 2)) for r in range(m_ml) for _ in range(64)], atol=1e-2, rtol=1e-2)

    # 4. 32-warp lds128 head_certified_fp8_score_mma_32x64 (rows=5, cand=19, hid=64):
    r_hc, c_hc, h_hc, str_hc = 5, 19, 64, 20
    hid_hc_b, hid_hc_p = make_bf16_buf([0.5] * (r_hc * h_hc))
    sp_hc_b, sp_hc_p = make_u8_buf([0x38] * (c_hc * h_hc))
    ss_hc_b, ss_hc_p = make_f32_buf([1.5, 0.5] * c_hc)
    cn_hc_b, cn_hc_p = make_f32_buf([2.0, 3.0] * c_hc)
    hn_hc_b, hn_hc_p = make_f32_buf(([0.25, 0.5] + [0.0] * (str_hc - 2)) * r_hc)
    cs_hc_b, cs_hc_p = make_f32_buf([-1.0] * (r_hc * str_hc))
    bd_hc_b, bd_hc_p = make_f32_buf([-1.0] * (r_hc * str_hc))
    w41fns["head_certified_fp8_score_mma_32x64"](
        1, 1, 1, 0, hid_hc_p, sp_hc_p, ss_hc_p, cn_hc_p, hn_hc_p, cs_hc_p, bd_hc_p, str_hc, r_hc, c_hc, h_hc,
    )
    for r in range(r_hc):
        assert_close(f"w41_head_cert_32x64_scores_r{r}", [cs_hc_b[r * str_hc + c] for c in range(c_hc)], [32.0] * c_hc, atol=1e-3, rtol=1e-3)
        for c in range(c_hc):
            assert 2.0 <= bd_hc_b[r * str_hc + c] <= 2.01, f"unexpected cert bound {bd_hc_b[r * str_hc + c]}"

    # 5. 16-warp MLA gather/local prefill (k3_mla_gather_prefill_sparse_256, hy4_gather_prefill_sparse_256, motif_mla_local_prefill_256) + sh_attn_decode_256:
    kv_mla = ([1.5] * 512 + [0.25] * 64) * 6 + ([-0.5] * 512 + [0.25] * 64) * 6
    kv_mla_b, kv_mla_p = make_bf16_buf(kv_mla)
    q_mla_b, q_mla_p = make_bf16_buf(([0.0] * 512 + [0.25] * 64) * 16)
    sor_mla_b, sor_mla_p = make_u32_buf([0] * 12)
    ctx_mla_b, ctx_mla_p = make_u32_buf([12])
    rp_mla_b, rp_mla_p = make_u32_buf([11] * 12)
    upos_b, upos_p = make_u32_buf([0, 2, 4, 6, 8, 10])
    umsk_b, umsk_p = make_u8_buf([0xFF] * 6)
    ucnt_b, ucnt_p = make_u32_buf([6])
    out_k3s_b, out_k3s_p = make_bf16_buf([-99.0] * (4 * 2 * 512))
    w41fns["k3_mla_gather_prefill_sparse_256"](
        1, 1, 1, 98304, q_mla_p, kv_mla_p, sor_mla_p, ctx_mla_p, rp_mla_p,
        0.125, out_k3s_p, 4, 2, 12, upos_p, umsk_p, ucnt_p, 6,
    )
    exp_mla_v = (3.0 * 1.5 + 3.0 * (-0.5)) / 6.0
    assert_close("w41_k3_mla_gather_sparse_256", read_bf16_buf(out_k3s_b), [exp_mla_v] * (4 * 2 * 512), atol=2e-2, rtol=2e-2)

    sinks_hy_b, sinks_hy_p = make_f32_buf([-1e30] * 4)
    c_hy = (ctypes.c_ubyte * 104)()
    out_hys_b, out_hys_p = make_bf16_buf([-99.0] * (12 * 4 * 512))
    w41fns["hy4_gather_prefill_sparse_256"](
        1, 1, 1, 98304, q_mla_p, ctypes.byref(c_hy), kv_mla_p, 0, sor_mla_p, rp_mla_p,
        sinks_hy_p, 0.125, out_hys_p, 12, upos_p, umsk_p, ucnt_p, 6,
    )
    assert_close("w41_hy4_gather_sparse_256", read_bf16_buf(out_hys_b)[: 4 * 4 * 512], [exp_mla_v] * (4 * 4 * 512), atol=2e-2, rtol=2e-2)

    out_mop_b, out_mop_p = make_bf16_buf([-99.0] * (3 * 1 * 512))
    pos_mop_b, pos_mop_p = make_u32_buf([6, 7, 8])
    w41fns["motif_mla_local_prefill_256"](
        1, 1, 1, 98304, q_mla_p, kv_mla_p, kv_mla_p, pos_mop_p, 3, 1, 0, 6, 0, 0.0, out_mop_p,
    )
    assert_close("w41_motif_mla_local_prefill_256", read_bf16_buf(out_mop_b), [1.5] * (3 * 512), atol=2e-2, rtol=2e-2)

    pt_dec_b, pt_dec_p = make_u32_buf([0])
    err_dec_b, err_dec_p = make_u32_buf([0] * 16)
    c_dec = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", c_dec, 0, kv_mla_p, pt_dec_p, 1, 1, 1, 0, err_dec_p, 1, 0, 1)
    out_dec_b, out_dec_p = make_bf16_buf([-99.0] * 512)
    w41fns["sh_attn_decode_256"](
        1, 1, 1, 0, q_mla_p, ctypes.byref(c_dec), sor_mla_p, ctx_mla_p, upos_p, 6, 1, 0.0,
        out_dec_p, 0, 0, 0, 64, 64 * 1152, 1152,
    )
    assert_close("w41_sh_attn_decode_256", read_bf16_buf(out_dec_b), [exp_mla_v] * 512, atol=2e-2, rtol=2e-2)

    print("  PASS wave41 branchless mimo_sigmoid + 40w lds128 glm52_idx + 16w multi_mxfp8 + 32w head_cert + 16w k3/hy4/motif MLA prefill + sh_attn_decode CPU-exec")
    return 10


def _test_wave42_16_24_32warp_prefill_delta_index_hc_moe_and_conv():
    _, w42fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/mma_gemm.skl2", ["qwen_hc_up_mix_mma_32", "qwen_hc_up_mix_mma_128"]),
        ("skl2/kernels/moe_mma.skl2", ["glm52_moe_mma_w1_act_nvfp4_m16", "glm52_moe_mma_w1_act_nvfp4_m64"]),
        ("skl2/kernels/indexer.skl2", ["glm52_index_q_exact_skip_fp8_128", "hy4_index_q_exact_skip_mxfp8_128"]),
        ("skl2/kernels/attention.skl2", [
            "qwen_local_prefill_attn_4_256_direct",
            "qwen_local_prefill_attn_gen_256",
            "g4_local_prefill_attn_128_q4",
            "g4_local_prefill_attn_256_q4",
            "g4_local_prefill_attn_512_q2_c",
        ]),
    ])

    # 1. qwen_hc_up_mix_mma_128 (16 warps/SM) vs qwen_hc_up_mix_mma_32 across 2 K-tiles (low_rank=128) and partial rows=35:
    rows_hc, streams_hc, width_hc, lr_hc = 35, 4, 128, 128
    up_vals = [v for s in (0.25, 0.5, -0.25, 1.0) for _ in range(width_hc * lr_hc) for v in (s,)]
    up_b, up_p = make_bf16_buf(up_vals)
    low_b, low_p = make_bf16_buf([0.5] * (rows_hc * lr_hc))
    norm_in = [float(((r + s) % 5) - 2) for r in range(rows_hc) for s in range(streams_hc) for _ in range(width_hc)]
    n32_b, n32_p = make_bf16_buf(list(norm_in))
    n128_b, n128_p = make_bf16_buf(list(norm_in))
    m32_b, m32_p = make_bf16_buf([-99.0] * (rows_hc * width_hc))
    m128_b, m128_p = make_bf16_buf([-99.0] * (rows_hc * width_hc))
    w42fns["qwen_hc_up_mix_mma_32"](4, 1, 1, 0, up_p, low_p, n32_p, m32_p, rows_hc, streams_hc, width_hc, lr_hc)
    w42fns["qwen_hc_up_mix_mma_128"](2, 1, 1, 0, up_p, low_p, n128_p, m128_p, rows_hc, streams_hc, width_hc, lr_hc)
    assert_close("w42_qwen_hc_up_mix_128_normed", read_bf16_buf(n128_b), read_bf16_buf(n32_b), atol=1e-2, rtol=1e-2)
    assert_close("w42_qwen_hc_up_mix_128_mixed", read_bf16_buf(m128_b), read_bf16_buf(m32_b), atol=1e-2, rtol=1e-2)

    # 2. glm52_moe_mma_w1_act_nvfp4_m64 (16 warps/SM) vs glm52_moe_mma_w1_act_nvfp4_m16 (hidden=256, 20 routed rows):
    hid_m, exp_m, rows_m = 256, 1, 20
    w1_b, w1_p = make_u8_buf([0x22] * (exp_m * 256 * (hid_m // 2)))
    s1_raw = bytearray(struct.pack("<f", 0.5) + bytes([0x38] * (exp_m * 256 * (hid_m // 16))))
    s1_b = (ctypes.c_ubyte * len(s1_raw)).from_buffer(s1_raw)
    s1_p = ctypes.addressof(s1_b)
    act_m_b, act_m_p = make_bf16_buf([0.25 if (i & 1) == 0 else 0.125 for i in range(rows_m * hid_m)])
    gro_b, gro_p = make_u32_buf([0, rows_m])
    rsrc_b, rsrc_p = make_u32_buf(list(range(rows_m - 1, -1, -1)))
    tp16_b, tp16_p = make_u32_buf([0, 4])
    tp64_b, tp64_p = make_u32_buf([0, 2])
    out16_b, out16_p = make_bf16_buf([-77.0] * (rows_m * 128))
    out64_b, out64_p = make_bf16_buf([-77.0] * (rows_m * 128))
    w42fns["glm52_moe_mma_w1_act_nvfp4_m16"](4, 1, 1, 49152, w1_p, s1_p, act_m_p, gro_p, tp16_p, rsrc_p, out16_p, hid_m, exp_m)
    w42fns["glm52_moe_mma_w1_act_nvfp4_m64"](2, 1, 1, 49152, w1_p, s1_p, act_m_p, gro_p, tp64_p, rsrc_p, out64_p, hid_m, exp_m)
    assert_close("w42_glm52_moe_mma_w1_m64_vs_m16", read_bf16_buf(out64_b), read_bf16_buf(out16_b), atol=1e-2, rtol=1e-2)

    # 3. glm52_index_q_exact_skip_fp8_128 & hy4_index_q_exact_skip_mxfp8_128 (24 warps/SM, odd n_dim=5 + skipped row):
    rows_ix, hid_ix, nd_ix = 4, 128, 5
    w_ix_b, w_ix_p = make_u8_buf([0x38] * (nd_ix * hid_ix))
    sc_fp8_raw = bytearray(struct.pack("<5f", 1.0, 0.5, 2.0, -1.0, 1.5))
    sc_fp8_b = (ctypes.c_ubyte * len(sc_fp8_raw)).from_buffer(sc_fp8_raw)
    sc_mx_b, sc_mx_p = make_u8_buf([127] * 4 + [126] * 4 + [128] * 4 + [127] * 4 + [128] * 4)
    act_ix_b, act_ix_p = make_bf16_buf([0.25] * (rows_ix * hid_ix))
    sor_ix_b, sor_ix_p = make_u32_buf([0, 0, 0, 0])
    ctx_ix_b, ctx_ix_p = make_u32_buf([32])
    pos_ix_b, pos_ix_p = make_u32_buf([5, 1, 8, 6])
    out_g_b, out_g_p = make_bf16_buf([-9.0] * (rows_ix * nd_ix))
    out_h_b, out_h_p = make_bf16_buf([-9.0] * (rows_ix * nd_ix))
    w42fns["glm52_index_q_exact_skip_fp8_128"](1, 1, 1, 0, w_ix_p, ctypes.addressof(sc_fp8_b), act_ix_p, out_g_p, sor_ix_p, ctx_ix_p, pos_ix_p, rows_ix, hid_ix, nd_ix, 3)
    w42fns["hy4_index_q_exact_skip_mxfp8_128"](1, 1, 1, 0, w_ix_p, sc_mx_p, act_ix_p, out_h_p, sor_ix_p, ctx_ix_p, pos_ix_p, rows_ix, hid_ix, nd_ix, 3)
    got_g, got_h = read_bf16_buf(out_g_b), read_bf16_buf(out_h_b)
    assert got_g[nd_ix : 2 * nd_ix] == [-9.0] * nd_ix and got_h[nd_ix : 2 * nd_ix] == [-9.0] * nd_ix
    for r in (0, 2, 3):
        assert_close(f"w42_glm52_idx_fp8_r{r}", got_g[r * nd_ix : (r + 1) * nd_ix], [32.0, 16.0, 64.0, -32.0, 48.0], atol=1e-2, rtol=1e-2)
        assert_close(f"w42_hy4_idx_mxfp8_r{r}", got_h[r * nd_ix : (r + 1) * nd_ix], [32.0, 16.0, 64.0, 32.0, 64.0], atol=1e-2, rtol=1e-2)

    # 4. qwen_local_prefill_attn_gen_256 (12 warps/SM) vs qwen_local_prefill_attn_4_256_direct (paged KV + gate):
    rows_qp = 5
    q_qp_b, q_qp_p = make_bf16_buf([0.125] * (rows_qp * 2 * 256))
    kv_qp_b, kv_qp_p = make_bf16_buf(([0.125] * (4 * 256) + [1.5] * (4 * 256)) * 8)
    kvc_qp_b, kvc_qp_p = make_bf16_buf(([0.125] * 256 + [1.5] * 256) * (4 * rows_qp))
    pt_qp_b, pt_qp_p = make_u32_buf([0])
    err_qp_b, err_qp_p = make_u32_buf([0] * 8)
    kv_view_qp = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", kv_view_qp, 0, kv_qp_p, pt_qp_p, 8, 1, 1, 0, err_qp_p, 1, 0, 1)
    sor_qp_b, sor_qp_p = make_u32_buf([0] * rows_qp)
    gate_qp_b, gate_qp_p = make_bf16_buf([0.0] * (rows_qp * 4 * 256))
    pos_qp_b, pos_qp_p = make_u32_buf([2, 3, 4, 5, 6])
    plan_qp = (ctypes.c_ubyte * 1804)()
    struct.pack_into("<II", plan_qp, 0, 1, 2)
    struct.pack_into("<I", plan_qp, 12, 0)
    struct.pack_into("<I", plan_qp, 268, 0)
    struct.pack_into("<I", plan_qp, 524, rows_qp)
    struct.pack_into("<I", plan_qp, 780, 2)
    struct.pack_into("<I", plan_qp, 1036, 0)
    bm_qp_b, bm_qp_p = make_u32_buf([0xFFFFFFFF] * 8)
    odir_b, odir_p = make_bf16_buf([-99.0] * (rows_qp * 2 * 256))
    ogen_b, ogen_p = make_bf16_buf([-99.0] * (rows_qp * 2 * 256))
    w42fns["qwen_local_prefill_attn_4_256_direct"](
        2, 1, 1, 49152, q_qp_p, kv_qp_p, kvc_qp_p, ctypes.byref(kv_view_qp), sor_qp_p, gate_qp_p, 4 * 256, pos_qp_p,
        ctypes.byref(plan_qp), rows_qp, 2, 0, 2, 0, 0, 2 * 256, 0.0625, bm_qp_p, 1, 4, 16, odir_p,
    )
    w42fns["qwen_local_prefill_attn_gen_256"](
        2, 1, 1, 49152, q_qp_p, kv_qp_p, kvc_qp_p, ctypes.byref(kv_view_qp), sor_qp_p, gate_qp_p, 4 * 256, pos_qp_p,
        ctypes.byref(plan_qp), rows_qp, 2, 0, 2, 0, 0, 2 * 256, 0.0625, bm_qp_p, 1, 4, 16, ogen_p, 4, 6,
    )
    assert_close("w42_qwen_local_prefill_gen_vs_direct", read_bf16_buf(ogen_b), read_bf16_buf(odir_b), atol=1e-2, rtol=1e-2)
    assert_close("w42_qwen_local_prefill_gen_val", read_bf16_buf(ogen_b), [0.75] * (rows_qp * 2 * 256), atol=2e-2, rtol=2e-2)

    # 5. Q-streamed g4_local_prefill_attn_{128_q4, 256_q4, 512_q2_c} (12-16 warps/SM, prior + cur KV + partial tail rows):
    for kname, hd, chunked, smem_b in (
        ("g4_local_prefill_attn_128_q4", 128, 0, 49152),
        ("g4_local_prefill_attn_256_q4", 256, 0, 65536),
        ("g4_local_prefill_attn_512_q2_c", 512, 1, 81920),
    ):
        rows_g4, prior_g4 = 5, 3
        q_g4_b, q_g4_p = make_bf16_buf([0.0625] * (rows_g4 * hd))
        kvp_b, kvp_p = make_bf16_buf(([0.0] * hd + [2.0] * hd) * prior_g4)
        kvc_b, kvc_p = make_bf16_buf(([0.0] * hd + [2.0] * hd) * rows_g4)
        pos_g4_b, pos_g4_p = make_u32_buf([prior_g4 + r for r in range(rows_g4)])
        plan_g4 = (ctypes.c_ubyte * 2572)()
        struct.pack_into("<II", plan_g4, 0, 1, prior_g4)
        struct.pack_into("<I", plan_g4, 268, 0)
        struct.pack_into("<I", plan_g4, 524, rows_g4)
        struct.pack_into("<I", plan_g4, 1036, 0)
        struct.pack_into("<I", plan_g4, 1548, 0)
        struct.pack_into("<I", plan_g4, 1804, prior_g4)
        gl_b, gl_p = make_bf16_buf([0.0] * (rows_g4 * hd))
        mout_b, mout_p = make_bf16_buf([-55.0] * (rows_g4 * hd))
        part_b, part_p = make_f32_buf([-55.0] * (rows_g4 * (hd + 2)))
        w42fns[kname](
            1, 1, 1, smem_b, q_g4_p, kvp_p, kvc_p, pos_g4_p, ctypes.byref(plan_g4),
            rows_g4, 1, 0, 1, 0, 0, 0.0625, gl_p, hd, 0, mout_p, 4, 1, part_p,
        )
        if chunked == 0:
            assert_close(f"w42_{kname}", read_bf16_buf(mout_b), [2.0] * (rows_g4 * hd), atol=2e-2, rtol=2e-2)
        else:
            for r in range(rows_g4):
                base_r = r * (hd + 2)
                rsum_r = part_b[base_r + 1]
                assert_close(f"w42_{kname}_r{r}", [part_b[base_r + 2 + c] / rsum_r for c in range(hd)], [2.0] * hd, atol=2e-2, rtol=2e-2)

    print("  PASS wave42 16w qwen_hc_up_mix_128 + 16w glm52_moe_w1_m64 + 24w glm52/hy4_idx_fp8 + 12w qwen_local_prefill_gen + 12/16w Q-streamed g4_local_prefill_{128,256,512} CPU-exec")
    return 8


def _test_wave43_idx_unroll_skinny_r16_sparse_union_and_norm_rope():
    _, w43fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/indexer.skl2", ["idx_score_bf16_packed_f32_w16", "idx_score_fp8_256"]),
        ("skl2/kernels/linear.skl2", ["std_linear_skinny_multi_fp8_r16"]),
        ("skl2/kernels/attention.skl2", ["sh_attn_prefill_sparse_union_256"]),
        ("skl2/kernels/norm_rope.skl2", ["fused_residual_rmsnorm_bf16x8", "g5n_kda_norm_gate_prefill_256"]),
    ])

    # 1. 4-way HMMA-unrolled idx_score_bf16_packed_f32_w16 & idx_score_fp8_256 across 11 keys (1 full all_ok==1 warp tile of 8 + 3-key partial all_ok==0 tail):
    n_k43, str_k43, nh_k43, hd_k43 = 11, 16, 32, 96
    iq_bf_vals = [((h * 5 + d * 3) % 11 - 5) * 0.125 for h in range(nh_k43) for d in range(hd_k43)]
    ik_bf_vals = [((t * 7 + d * 2) % 9 - 4) * 0.25 for t in range(str_k43) for d in range(hd_k43)]
    hw_bf_vals = [0.25 * (1 + (h & 3)) for h in range(nh_k43)]
    iq_bf_b, iq_bf_p = make_bf16_buf(iq_bf_vals)
    ik_bf_b, ik_bf_p = make_bf16_buf(ik_bf_vals)
    hw_bf_b, hw_bf_p = make_bf16_buf(hw_bf_vals)
    pt_43_b, pt_43_p = make_u32_buf([0])
    err_43_b, err_43_p = make_u32_buf([0] * 16)
    iv_43 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", iv_43, 0, ik_bf_p, pt_43_p, 1, 1, 1, 0, err_43_p, 1, 0, 1)
    sor_43_b, sor_43_p = make_u32_buf([0])
    ctx_43_b, ctx_43_p = make_u32_buf([n_k43])
    rp_43_b, rp_43_p = make_u32_buf([n_k43 - 1])
    sc_bf_b, sc_bf_p = make_f32_buf([-99.0] * str_k43)
    w43fns["idx_score_bf16_packed_f32_w16"](
        1, 1, 1, 0, iq_bf_p, hw_bf_p, ctypes.byref(iv_43), ik_bf_p, sor_43_p, ctx_43_p, rp_43_p,
        1, str_k43, 0.5, sc_bf_p, 0, 0, 0, nh_k43, hd_k43, 16, hd_k43 * 2,
    )
    iq_f43, ik_f43, hw_f43 = read_bf16_buf(iq_bf_b), read_bf16_buf(ik_bf_b), read_bf16_buf(hw_bf_b)
    exp_idx_bf = [
        sum(hw_f43[h] * max(sum(iq_f43[h * hd_k43 + d] * ik_f43[t * hd_k43 + d] for d in range(hd_k43)), 0.0) for h in range(nh_k43)) * 0.5
        for t in range(n_k43)
    ]
    assert err_43_b[0] == 0
    assert_close("w43_idx_score_bf16_packed_f32_w16", list(sc_bf_b)[:n_k43], exp_idx_bf, atol=2e-2, rtol=1e-2)
    assert all(math.isinf(x) and x < 0.0 for x in list(sc_bf_b)[n_k43:str_k43])

    iq_e4_b, iq_e4_p = make_u8_buf([0x38 if ((h + (d >> 4)) & 1) == 0 else 0xB8 for h in range(nh_k43) for d in range(hd_k43)])
    ik_e4_b, ik_e4_p = make_u8_buf([0x38 if ((t + (d >> 4)) & 1) == 0 else 0x40 for t in range(str_k43) for d in range(hd_k43)])
    ksc_b, ksc_p = make_f32_buf([0.25 + 0.125 * (t & 3) for t in range(str_k43)])
    hw_f32_b, hw_f32_p = make_f32_buf(hw_bf_vals)
    sc_e4_b, sc_e4_p = make_f32_buf([-99.0] * str_k43)
    w43fns["idx_score_fp8_256"](
        1, 1, 1, 0, iq_e4_p, hw_f32_p, ctypes.byref(iv_43), ik_e4_p, ksc_p, sor_43_p, ctx_43_p, rp_43_p,
        1, str_k43, sc_e4_p, nh_k43, hd_k43,
    )
    exp_idx_fp8 = []
    for t in range(n_k43):
        acc_t = 0.0
        for h in range(nh_k43):
            dot_h = 0.0
            for d in range(hd_k43):
                qv = 1.0 if ((h + (d >> 4)) & 1) == 0 else -1.0
                kv = 1.0 if ((t + (d >> 4)) & 1) == 0 else 2.0
                dot_h += qv * kv
            acc_t += hw_bf_vals[h] * max(dot_h, 0.0)
        exp_idx_fp8.append(acc_t * (0.25 + 0.125 * (t & 3)))
    assert_close("w43_idx_score_fp8_256", list(sc_e4_b)[:n_k43], exp_idx_fp8, atol=2e-2, rtol=1e-2)
    assert all(math.isinf(x) and x < 0.0 for x in list(sc_e4_b)[n_k43:str_k43])

    # 2. 32-warp std_linear_skinny_multi_fp8_r16 (ureg cnt, 13 rows across 2 parts):
    r_m16, k_m16 = 13, 32
    wm0_b, wm0_p = make_u8_buf([0x38] * (4 * k_m16))
    wm1_b, wm1_p = make_u8_buf([0x40] * (3 * k_m16))
    sm0_b, sm0_p = make_f32_buf([1.0] * 4)
    sm1_b, sm1_p = make_f32_buf([0.5] * 3)
    am16_b, am16_p = make_bf16_buf([0.25 * (r + 1) for r in range(r_m16) for _ in range(k_m16)])
    om0_b, om0_p = make_bf16_buf([-777.0] * (r_m16 * 4))
    om1_b, om1_p = make_bf16_buf([-777.0] * (r_m16 * 3))
    mdesc16 = (ctypes.c_ubyte * 216)()
    struct.pack_into("<QQ", mdesc16, 0, wm0_p, wm1_p)
    struct.pack_into("<QQ", mdesc16, 32, om0_p, om1_p)
    struct.pack_into("<QQ", mdesc16, 96, sm0_p, sm1_p)
    struct.pack_into("<II", mdesc16, 128, 4, 3)
    struct.pack_into("<II", mdesc16, 144, 4, 3)
    struct.pack_into("<II", mdesc16, 176, 1, 1)
    struct.pack_into("<II", mdesc16, 192, 0, 1)
    struct.pack_into("<II", mdesc16, 208, 2, 0)
    w43fns["std_linear_skinny_multi_fp8_r16"](2, 1, 1, 0, ctypes.byref(mdesc16), am16_p, 0, 0, 0, 0, r_m16, k_m16)
    assert_close("w43_multi_fp8_r16_p0", read_bf16_buf(om0_b), [32.0 * 0.25 * (r + 1) for r in range(r_m16) for _ in range(4)], atol=1e-2, rtol=1e-3)
    assert_close("w43_multi_fp8_r16_p1", read_bf16_buf(om1_b), [32.0 * 0.25 * (r + 1) for r in range(r_m16) for _ in range(3)], atol=1e-2, rtol=1e-3)

    # 3. sh_attn_prefill_sparse_union_256 (sts128 zeroing + 2-deep ballot + unroll prefix across odd chunks_=3 & 2nd 4096-window):
    sel_r0 = [5, 260, 519, 4110]
    sel_r1 = [5, 519, 600, 4110]
    sel_r2 = [12, 260, 4200, 9999]
    sel_u_b, sel_u_p = make_u32_buf(sel_r0 + sel_r1 + sel_r2)
    rpos_u_b, rpos_u_p = make_u32_buf([5000, 5000, 4500])
    upos_b, upos_p = make_u32_buf([0] * 32)
    umsk_b, umsk_p = make_u8_buf([0] * 32)
    ucnt_b, ucnt_p = make_u32_buf([0])
    w43fns["sh_attn_prefill_sparse_union_256"](1, 1, 1, 0, sel_u_p, rpos_u_p, 3, 0, 32, upos_p, umsk_p, ucnt_p, 4, 4)
    exp_map = {}
    for r_i, (s_list, rp) in enumerate(((sel_r0, 5000), (sel_r1, 5000), (sel_r2, 4500))):
        for p_v in s_list:
            if p_v <= rp:
                exp_map[p_v] = exp_map.get(p_v, 0) | (1 << r_i)
    exp_pos = sorted(exp_map.keys())
    assert ucnt_b[0] == len(exp_pos) and list(upos_b)[: len(exp_pos)] == exp_pos, (ucnt_b[0], list(upos_b)[:10], exp_pos)
    assert [umsk_b[i] for i in range(len(exp_pos))] == [exp_map[p_v] for p_v in exp_pos]

    # 4. fused_residual_rmsnorm_bf16x8 (2 rows x chunks16=4 = 64 dims) & g5n_kda_norm_gate_prefill_256 (19 tasks across 2 CTAs):
    rows_nr, ch16_nr = 2, 4
    dim_nr = ch16_nr * 16
    x_nr = [0.25 * (1 + (r & 1)) for r in range(rows_nr) for _ in range(dim_nr)]
    res_nr = [0.75 * (1 + (r & 1)) for r in range(rows_nr) for _ in range(dim_nr)]
    w_nr = [0.5 + 0.5 * (c & 1) for c in range(dim_nr)]
    x_nr_b, x_nr_p = make_bf16_buf(x_nr)
    res_nr_b, res_nr_p = make_bf16_buf(res_nr)
    w_nr_b, w_nr_p = make_bf16_buf(w_nr)
    out_nr_b, out_nr_p = make_bf16_buf([-99.0] * (rows_nr * dim_nr))
    w43fns["fused_residual_rmsnorm_bf16x8"](rows_nr, 1, 1, 0, x_nr_p, res_nr_p, w_nr_p, out_nr_p, rows_nr, ch16_nr, 0.0, 1.0 / dim_nr)
    assert_close("w43_fused_res_rmsnorm_res", read_bf16_buf(res_nr_b), [1.0 * (1 + (r & 1)) for r in range(rows_nr) for _ in range(dim_nr)], atol=1e-2, rtol=1e-2)
    assert_close("w43_fused_res_rmsnorm_out", read_bf16_buf(out_nr_b), w_nr * rows_nr, atol=1e-2, rtol=1e-2)

    tasks_g5 = 19
    in_g5_b, in_g5_p = make_bf16_buf([2.0] * (tasks_g5 * 128))
    gt_g5_b, gt_g5_p = make_bf16_buf([0.0] * (tasks_g5 * 128))
    wt_g5_b, wt_g5_p = make_f32_buf([1.5 if (d & 1) == 0 else 0.5 for d in range(128)])
    out_g5_b, out_g5_p = make_bf16_buf([-77.0] * (tasks_g5 * 128))
    w43fns["g5n_kda_norm_gate_prefill_256"](2, 1, 1, 0, in_g5_p, gt_g5_p, wt_g5_p, out_g5_p, 0.0, tasks_g5)
    assert_close("w43_g5n_kda_norm_gate_prefill_256", read_bf16_buf(out_g5_b), [0.75 if (d & 1) == 0 else 0.25 for _ in range(tasks_g5) for d in range(128)], atol=1e-2, rtol=1e-2)

    print("  PASS wave43 4x-HMMA idx_score_{bf16,fp8} + 32w skinny_multi_fp8_r16 + sts128 sparse_union + fused_res_rmsnorm & g5n_kda_norm_gate CPU-exec")
    return 6


def _test_wave44_qstream_d41_mla_48warp_conv_split_and_24warp_gdn32():
    rng44 = random.Random(20261244)
    _, w44fns, _ = skl2_ast_c99.compile_and_load([
        (
            "skl2/kernels/recurrent.skl2",
            [
                "gdn_conv_split_tiled_4_128_pdl",
                "ling_kda_conv_split_tiled_256",
                "sh_causal_conv_tiled_4_swish_f32",
                "qwen_gdn_scalar_chunk_128_128_16_pdl",
                "qwen_gdn_scalar_chunk_128_128_32_pdl",
                "qwen_gdn_scalar_chunk_128_128_64_pdl",
            ],
        ),
        (
            "skl2/kernels/attention.skl2",
            [
                "d41_attend_tree_qt1_256",
                "d41_attend_qt1_freq_256",
                "d41_attend_qt1_table_256",
                "d41_attend_qt2_freq_256",
                "d41_attend_qt2_table_256",
                "g5n_mla_gather_prefill_dense_256",
                "g5n_mla_gather_prefill_sparse_256",
                "hy4_gather_prefill_dense_256",
                "draft_k31_ctx_attn_256",
            ],
        ),
    ])

    # 1. 48-warp gdn_conv_split_tiled_4_128_pdl (repeat=2 Q/K + 1x V + replay_qkv), ling_kda_conv_split_tiled_256, and sh_causal_conv_tiled_4_swish_f32 across 83 rows (64 full + 19 tail):
    rows_cv = 83
    gdn_qk, gdn_v, gdn_heads = 128, 128, 2
    gdn_ch = 2 * gdn_qk + gdn_v
    win_g_b, win_g_p = make_bf16_buf([0.25] * (gdn_ch * 4))
    si_c_b, si_c_p = make_u32_buf([0])
    srb_c_b, srb_c_p = make_u32_buf([0, rows_cv])
    src_c_b, src_c_p = make_u32_buf([rows_cv])
    in_vals = [0.5 if ((r * 7) % 5 < 3) else -0.25 for r in range(rows_cv) for _ in range(gdn_ch)]
    in_g_b, in_g_p = make_bf16_buf(in_vals)
    w_bf_b, w_bf_p = make_bf16_buf([0.25, 0.5, 0.25, 1.0] * gdn_ch)
    qh_g_b, qh_g_p = make_bf16_buf([-99.0] * (rows_cv * gdn_heads * 128))
    kh_g_b, kh_g_p = make_bf16_buf([-99.0] * (rows_cv * gdn_heads * 128))
    vh_g_b, vh_g_p = make_bf16_buf([-99.0] * (rows_cv * gdn_v))
    rep_g_b, rep_g_p = make_bf16_buf([-99.0] * (rows_cv * gdn_ch))
    w44fns["gdn_conv_split_tiled_4_128_pdl"](
        1, gdn_ch // 32, 1, 0, win_g_p, si_c_p, srb_c_p, src_c_p, in_g_p, w_bf_p,
        qh_g_p, kh_g_p, vh_g_p, rep_g_p, gdn_qk, gdn_v, gdn_heads, gdn_ch, 1, 1, 0,
    )
    taps_ref = [0.25, 0.25, 0.25] + [0.5 if ((r * 7) % 5 < 3) else -0.25 for r in range(rows_cv)]
    exp_row_sw = []
    for r in range(rows_cv):
        sl = 0.25 * taps_ref[r] + 0.5 * taps_ref[r + 1] + 0.25 * taps_ref[r + 2] + 1.0 * taps_ref[r + 3]
        exp_row_sw.append(sl / (1.0 + math.exp(-sl)))
    assert_close("w44_gdn_conv_split_qh_rep2", read_bf16_buf(qh_g_b), [v for v in exp_row_sw for _ in range(gdn_heads * 128)], atol=2e-2, rtol=2e-2)
    assert_close("w44_gdn_conv_split_kh_rep2", read_bf16_buf(kh_g_b), [v for v in exp_row_sw for _ in range(gdn_heads * 128)], atol=2e-2, rtol=2e-2)
    assert_close("w44_gdn_conv_split_vh", read_bf16_buf(vh_g_b), [v for v in exp_row_sw for _ in range(gdn_v)], atol=2e-2, rtol=2e-2)
    assert_close("w44_gdn_conv_split_replay", read_bf16_buf(rep_g_b), in_vals, atol=1e-3, rtol=1e-3)

    kda_w, kda_ch = 32, 96
    win_l_b, win_l_p = make_bf16_buf([0.25] * (kda_ch * 4))
    in_l_b, in_l_p = make_bf16_buf([0.5 if ((r * 7) % 5 < 3) else -0.25 for r in range(rows_cv) for _ in range(kda_ch)])
    w_l_b, w_l_p = make_bf16_buf([0.25, 0.5, 0.25, 1.0] * kda_ch)
    ql_b, ql_p = make_bf16_buf([-99.0] * (rows_cv * kda_w))
    kl_b, kl_p = make_bf16_buf([-99.0] * (rows_cv * kda_w))
    vl_b, vl_p = make_bf16_buf([-99.0] * (rows_cv * kda_w))
    repl_b, repl_p = make_bf16_buf([-99.0] * (rows_cv * kda_ch))
    w44fns["ling_kda_conv_split_tiled_256"](
        1, 3, 1, 0, win_l_p, si_c_p, srb_c_p, src_c_p, in_l_p, w_l_p,
        ql_p, kl_p, vl_p, repl_p, kda_ch, kda_w, 1, 1, 1, 0,
    )
    assert_close("w44_ling_kda_conv_q", read_bf16_buf(ql_b), [v for v in exp_row_sw for _ in range(kda_w)], atol=2e-2, rtol=2e-2)
    assert_close("w44_ling_kda_conv_k", read_bf16_buf(kl_b), [v for v in exp_row_sw for _ in range(kda_w)], atol=2e-2, rtol=2e-2)
    assert_close("w44_ling_kda_conv_v", read_bf16_buf(vl_b), [v for v in exp_row_sw for _ in range(kda_w)], atol=2e-2, rtol=2e-2)
    assert_close("w44_ling_kda_conv_window", read_bf16_buf(win_l_b)[:4], taps_ref[-4:], atol=1e-3, rtol=1e-3)

    f32_ch = 32
    win_f_b, win_f_p = make_bf16_buf([0.25] * (f32_ch * 4))
    in_f_b, in_f_p = make_bf16_buf([0.5 if ((r * 7) % 5 < 3) else -0.25 for r in range(rows_cv) for _ in range(f32_ch)])
    w_f32_b, w_f32_p = make_f32_buf([0.25, 0.5, 0.25, 1.0] * f32_ch)
    out_f_b, out_f_p = make_bf16_buf([-99.0] * (rows_cv * f32_ch))
    w44fns["sh_causal_conv_tiled_4_swish_f32"](
        1, 1, 1, 0, win_f_p, si_c_p, srb_c_p, src_c_p, in_f_p, w_f32_p, out_f_p, f32_ch, 1, 1, 0,
    )
    assert_close("w44_sh_causal_conv_f32_83rows", read_bf16_buf(out_f_b), [v for v in exp_row_sw for _ in range(f32_ch)], atol=2e-2, rtol=2e-2)

    # 2. 24-warp qwen_gdn_scalar_chunk_128_128_32_pdl & 96-reg 64_pdl vs 16_pdl across 2 chunks (64 rows) + commit=1 state:
    g_rows = 64
    gst0 = [rng44.uniform(-0.05, 0.05) for _ in range(128 * 128)]
    gsp16_b, gsp16_p = make_f32_buf(gst0)
    gsp32_b, gsp32_p = make_f32_buf(gst0)
    gsp64_b, gsp64_p = make_f32_buf(gst0)
    gsrb_b, gsrb_p = make_u32_buf([0, g_rows])
    gsrc_b, gsrc_p = make_u32_buf([g_rows])
    gq_b, gq_p = make_bf16_buf([rng44.uniform(-0.25, 0.25) for _ in range(g_rows * 128)])
    gk_b, gk_p = make_bf16_buf([rng44.uniform(-0.25, 0.25) for _ in range(g_rows * 128)])
    gv_b, gv_p = make_bf16_buf([rng44.uniform(-0.25, 0.25) for _ in range(g_rows * 128)])
    gba_b, gba_p = make_bf16_buf([rng44.uniform(-0.4, 0.4) for _ in range(g_rows * 2)])
    gal_b, gal_p = make_f32_buf([-1.2])
    gdt_b, gdt_p = make_f32_buf([0.1])
    go16_b, go16_p = make_bf16_buf([0.0] * (g_rows * 128))
    go32_b, go32_p = make_bf16_buf([0.0] * (g_rows * 128))
    go64_b, go64_p = make_bf16_buf([0.0] * (g_rows * 128))
    w44fns["qwen_gdn_scalar_chunk_128_128_16_pdl"](1, 1, 8, 98304, gsp16_p, 65536, si_c_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go16_p, 1, 1, 1, 1, 0)
    w44fns["qwen_gdn_scalar_chunk_128_128_32_pdl"](1, 1, 4, 86016, gsp32_p, 65536, si_c_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go32_p, 1, 1, 1, 1, 0)
    w44fns["qwen_gdn_scalar_chunk_128_128_64_pdl"](1, 1, 2, 70656, gsp64_p, 65536, si_c_p, gsrb_p, gsrc_p, 0, gq_p, gk_p, gv_p, gba_p, gal_p, gdt_p, go64_p, 1, 1, 1, 1, 0)
    assert_close("w44_gdn_chunk_32_vs_16_out", read_bf16_buf(go32_b), read_bf16_buf(go16_b), atol=1.5e-2, rtol=1.5e-2)
    assert_close("w44_gdn_chunk_32_vs_16_state", list(gsp32_b), list(gsp16_b), atol=6e-4, rtol=5e-3)
    assert_close("w44_gdn_chunk_64_vs_16_out", read_bf16_buf(go64_b), read_bf16_buf(go16_b), atol=1.5e-2, rtol=1.5e-2)
    assert_close("w44_gdn_chunk_64_vs_16_state", list(gsp64_b), list(gsp16_b), atol=6e-4, rtol=5e-3)

    # 3. Q-streamed g5n_mla_gather_prefill_{dense,sparse}_256 (16w), hy4_gather_prefill_dense_256 (24w, odd rows=3), and draft_k31_ctx_attn_256 (16w, 45 keys = 2 tiles):
    kv_g5 = ([1.5] * 512) * 4 + ([-0.5] * 512) * 4
    kv_g5_b, kv_g5_p = make_bf16_buf(kv_g5)
    q_g5_b, q_g5_p = make_bf16_buf([0.0] * (5 * 4 * 512))
    sor_g5_b, sor_g5_p = make_u32_buf([0] * 5)
    ctx_g5_b, ctx_g5_p = make_u32_buf([8])
    rp_g5_b, rp_g5_p = make_u32_buf([7] * 5)
    up_g5_b, up_g5_p = make_u32_buf(list(range(8)))
    um_g5_b, um_g5_p = make_u8_buf([0xFF] * 8)
    uc_g5_b, uc_g5_p = make_u32_buf([8])
    out_g5d_b, out_g5d_p = make_bf16_buf([-99.0] * (5 * 4 * 512))
    out_g5s_b, out_g5s_p = make_bf16_buf([-99.0] * (5 * 4 * 512))
    w44fns["g5n_mla_gather_prefill_dense_256"](1, 1, 1, 98304, q_g5_p, kv_g5_p, sor_g5_p, ctx_g5_p, rp_g5_p, 0.125, out_g5d_p, 5, 8, up_g5_p, um_g5_p, uc_g5_p, 8)
    w44fns["g5n_mla_gather_prefill_sparse_256"](1, 1, 1, 98304, q_g5_p, kv_g5_p, sor_g5_p, ctx_g5_p, rp_g5_p, 0.125, out_g5s_p, 5, 8, up_g5_p, um_g5_p, uc_g5_p, 8)
    assert_close("w44_g5n_mla_gather_dense_5rows", read_bf16_buf(out_g5d_b), [0.5] * (5 * 4 * 512), atol=2e-2, rtol=2e-2)
    assert_close("w44_g5n_mla_gather_sparse_vs_dense", read_bf16_buf(out_g5s_b), read_bf16_buf(out_g5d_b), atol=1e-3, rtol=1e-3)

    kv_hy_b, kv_hy_p = make_bf16_buf(([1.5] * 512 + [0.0] * 64) * 2 + ([-0.6] * 512 + [0.0] * 64))
    q_hy_b, q_hy_p = make_bf16_buf([0.0] * (3 * 4 * 576))
    rp_hy_b, rp_hy_p = make_u32_buf([0, 1, 2])
    sinks_hy_b, sinks_hy_p = make_f32_buf([-1e30] * 4)
    c_hy = (ctypes.c_ubyte * 104)()
    out_hyd_b, out_hyd_p = make_bf16_buf([-77.0] * (3 * 4 * 512))
    w44fns["hy4_gather_prefill_dense_256"](
        1, 1, 1, 98304, q_hy_p, ctypes.byref(c_hy), kv_hy_p, 0, sor_g5_p, rp_hy_p,
        sinks_hy_p, 0.125, out_hyd_p, 3, up_g5_p, um_g5_p, uc_g5_p, 3,
    )
    exp_hyd = [1.5] * (4 * 512) + [1.5] * (4 * 512) + [0.8] * (4 * 512)
    assert_close("w44_hy4_gather_dense_odd3rows", read_bf16_buf(out_hyd_b), exp_hyd, atol=2e-2, rtol=2e-2)

    held_k31 = 45
    pg_k31_b, pg_k31_p = make_bf16_buf(([2.0] * 512 + [0.0] * 64) * 30 + ([-1.0] * 512 + [0.0] * 64) * 15)
    pages_k31 = (ctypes.c_uint64 * 1)(pg_k31_p)
    q_k31_b, q_k31_p = make_bf16_buf([0.0] * (32 * 576))
    held_b, held_p = make_u32_buf([held_k31])
    srows_b, srows_p = make_u32_buf([64])
    runs_b, runs_p = make_u32_buf([1])
    rf_b, rf_p = make_u32_buf([0])
    rpos_b, rpos_p = make_u32_buf([0])
    part_k31_b, part_k31_p = make_f32_buf([-99.0] * (32 * 512))
    stat_k31_b, stat_k31_p = make_f32_buf([0.0] * 64)
    w44fns["draft_k31_ctx_attn_256"](
        1, 1, 1, 98304, q_k31_p, ctypes.addressof(pages_k31), held_p, srows_p, runs_p,
        rf_p, rpos_p, part_k31_p, stat_k31_p, 0, 0.125,
    )
    for q_i in range(32):
        rsum_q = stat_k31_b[2 * q_i + 1]
        assert_close(f"w44_draft_k31_ctx_attn_q{q_i}", [part_k31_b[q_i * 512 + c] / rsum_q for c in range(512)], [1.0] * 512, atol=2e-2, rtol=2e-2)

    # 4. 24-warp d41_attend_{tree_qt1,qt1_freq,qt1_table}_256 & 16-warp d41_attend_{qt2_freq,qt2_table}_256 (compressed=1 paged tile t==4 + multi-group group_heads=4 + codes==NULL BF16 fallback):
    win_pos, ring_rows, pg_keys = 15, 128, 12
    pg_pool_vals = [rng44.uniform(-0.25, 0.25) for _ in range(16 * 512)]
    pg_pool_b, pg_pool_p = make_bf16_buf(pg_pool_vals)
    pt_d41_b, pt_d41_p = make_u32_buf([0])
    err_d41_b, err_d41_p = make_u32_buf([0] * 16)
    cache56 = (ctypes.c_ubyte * 56)()
    struct.pack_into("<QQIIIIQIII", cache56, 0, pg_pool_p, pt_d41_p, 1, 1, 1, 0, err_d41_p, 1, 0, 1)
    q32_b, q32_p = make_bf16_buf([rng44.uniform(-0.3, 0.3) for _ in range(32 * 512)])
    ring_b, ring_p = make_bf16_buf([rng44.uniform(-0.25, 0.25) if r < win_pos else 0.0 for r in range(ring_rows) for _ in range(512)])
    wkv_b, wkv_p = make_bf16_buf([rng44.uniform(-0.25, 0.25) for _ in range(512)])
    pos_b, pos_p = make_u32_buf([win_pos])
    len_b, len_p = make_u32_buf([pg_keys])
    bnd_b, bnd_p = make_u32_buf([pg_keys - 1])
    z_b, z_p = make_u32_buf([0])
    sink32_b, sink32_p = make_f32_buf([-3.0] * 32)
    freq_vals = [0.01 * (i + 1) for i in range(32)]
    freq_b, freq_p = make_f32_buf(freq_vals)
    rope_tbl = []
    for fv in freq_vals:
        ang = win_pos * fv
        rope_tbl.extend([math.sin(ang), math.cos(ang)])
    rope_b, rope_p = make_f32_buf(rope_tbl)
    qk_sc = 1.0 / math.sqrt(512.0)

    out_tree_b, out_tree_p = make_bf16_buf([-99.0] * (16 * 512))
    out_qt2_bf_b, out_qt2_bf_p = make_bf16_buf([-99.0] * (32 * 512))
    c_qt1_fr_b, c_qt1_fr_p = make_u8_buf([0] * 8448)
    c_qt1_tb_b, c_qt1_tb_p = make_u8_buf([0] * 8448)
    c_qt2_fr_b, c_qt2_fr_p = make_u8_buf([0] * (2 * 8448))
    c_qt2_tb_b, c_qt2_tb_p = make_u8_buf([0] * (2 * 8448))

    w44fns["d41_attend_tree_qt1_256"](
        1, 1, 1, 77632, ctypes.byref(cache56), 1, q32_p, 8192, z_p, len_p, bnd_p, 0, 0,
        wkv_p, ring_p, ring_rows * 512, ring_rows, pos_p, z_p, z_p, z_p,
        z_p, sink32_p, qk_sc, out_tree_p, 8192, 0, 0, 448, 4, 0, 0, 1, 1, 0, 0, 0, 0, 16, 1024,
    )
    w44fns["d41_attend_qt2_table_256"](
        1, 1, 1, 77632, ctypes.byref(cache56), 1, q32_p, 8192, z_p, len_p, bnd_p, 0, 0,
        wkv_p, ring_p, ring_rows * 512, ring_rows, pos_p, z_p, z_p, z_p,
        z_p, sink32_p, qk_sc, out_qt2_bf_p, 8192, 0, rope_p, 448, 4, 0, 0, 1, 1, 0, 0, 0, 0, 16, 1024,
    )
    assert_close("w44_d41_tree_qt1_vs_qt2_bf16_paged", read_bf16_buf(out_tree_b), read_bf16_buf(out_qt2_bf_b)[: 16 * 512], atol=1e-2, rtol=1e-2)

    for kname, f_p, r_p, cb_p in (
        ("d41_attend_qt1_freq_256", freq_p, 0, c_qt1_fr_p),
        ("d41_attend_qt1_table_256", 0, rope_p, c_qt1_tb_p),
        ("d41_attend_qt2_freq_256", freq_p, 0, c_qt2_fr_p),
        ("d41_attend_qt2_table_256", 0, rope_p, c_qt2_tb_p),
    ):
        w44fns[kname](
            1, 1, 1, 77632, ctypes.byref(cache56), 1, q32_p, 8192, z_p, len_p, bnd_p, 0, 0,
            wkv_p, ring_p, ring_rows * 512, ring_rows, pos_p, z_p, z_p, z_p,
            z_p, sink32_p, qk_sc, 0, 0, f_p, r_p, 448, 4, cb_p, 8448, 1, 1, 0, 0, 0, 0, 16, 1024,
        )

    def dec_mxfp8_part(raw_u8):
        return [
            e4m3_u8_to_f32(raw_u8[i]) * (0.0 if raw_u8[8192 + (i >> 5)] == 0 else math.ldexp(1.0, raw_u8[8192 + (i >> 5)] - 127))
            for i in range(8192)
        ]

    d_qt1_fr = dec_mxfp8_part(list(c_qt1_fr_b))
    d_qt1_tb = dec_mxfp8_part(list(c_qt1_tb_b))
    d_qt2_fr0 = dec_mxfp8_part(list(c_qt2_fr_b)[:8448])
    d_qt2_fr1 = dec_mxfp8_part(list(c_qt2_fr_b)[8448:])
    d_qt2_tb0 = dec_mxfp8_part(list(c_qt2_tb_b)[:8448])
    d_qt2_tb1 = dec_mxfp8_part(list(c_qt2_tb_b)[8448:])
    assert_close("w44_d41_qt1_freq_vs_table", d_qt1_fr, d_qt1_tb, atol=2e-2, rtol=2e-2)
    assert_close("w44_d41_qt1_vs_qt2_part0", d_qt1_fr, d_qt2_fr0, atol=2e-2, rtol=2e-2)
    assert_close("w44_d41_qt2_freq_vs_table_p0", d_qt2_fr0, d_qt2_tb0, atol=2e-2, rtol=2e-2)
    assert_close("w44_d41_qt2_freq_vs_table_p1", d_qt2_fr1, d_qt2_tb1, atol=2e-2, rtol=2e-2)

    print("  PASS wave44 48w conv_split/swish_f32 (83 rows) + 24w gdn_chunk_32 (64 rows) + Q-streamed g5n/hy4/draft_k31 + 24w/16w d41_attend_{tree,qt1,qt2} paged CPU-exec")
    return 15


def _test_gumbel_23bit_and_d41_whole_block_max_pin():
    _, fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/head.skl2", ["sample_rows_pdl_1", "sample_rows_pdl_256"]),
        ("skl2/kernels/stage_mem.skl2", ["d41_whole_block_max_256"]),
    ])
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

    target_bits = 0xFFFFFFFF00000000
    seed = inv_sm64(target_bits) ^ sm64(1)
    assert sm64(seed ^ sm64(1)) == target_bits
    lg_b, lg_p = make_f32_buf([100.0, -100.0])
    rl_b = (ctypes.c_uint64 * 3).from_buffer_copy(struct.pack("<QffII", seed, 1.0, 0.0, 0, 0))
    rl_p = ctypes.addressof(rl_b)
    pos_b, pos_p = make_u32_buf([0])
    tok1_b, tok1_p = make_u32_buf([99])
    tok256_b, tok256_p = make_u32_buf([99])
    lgo1_b, lgo1_p = make_f32_buf([-999.0])
    lgo256_b, lgo256_p = make_f32_buf([-999.0])
    fns["sample_rows_pdl_1"](1, 1, 1, 0, lg_p, 2, 2, 2, 2, rl_p, pos_p, 0, 0, 0, tok1_p, lgo1_p, 0, 1)
    fns["sample_rows_pdl_256"](1, 1, 1, 0, lg_p, 2, 2, 2, 2, rl_p, pos_p, 0, 0, 0, tok256_p, lgo256_p, 0, 1)
    assert tok1_b[0] == 0 and tok256_b[0] == 0, (tok1_b[0], tok256_b[0])
    assert lgo1_b[0] == 100.0 and lgo256_b[0] == 100.0, (lgo1_b[0], lgo256_b[0])

    seq_b, seq_p = make_u32_buf([0])
    raw_fast = (ctypes.c_ubyte * ((2056 + 8) * 4))()
    fast_p = (ctypes.addressof(raw_fast) + 15) & ~15
    fast_arr = (ctypes.c_float * 2056).from_address(fast_p)
    for i in range(2056):
        fast_arr[i] = 10.0 if i < 8 else (-5.0 if i < 2048 else (-50.0 if i < 2051 else 999.0))
    len_fast_b, len_fast_p = make_u32_buf([2051])
    blk_fast_b, blk_fast_p = make_f32_buf([-123.0] * 260)
    fns["d41_whole_block_max_256"](2, 1, 1, 8192, fast_p, 2056, seq_p, len_fast_p, 0, blk_fast_p, 260, 8, 2048)
    assert blk_fast_b[0] == 10.0, blk_fast_b[0]
    assert all(v == -5.0 for v in list(blk_fast_b)[1:256])
    assert math.isinf(blk_fast_b[256]) and blk_fast_b[256] > 0, blk_fast_b[256]
    assert all(math.isinf(v) and v < 0 for v in list(blk_fast_b)[257:260]), list(blk_fast_b)[256:260]

    slow_vals = [10.0] * 16 + [-5.0] * 16 + [-50.0] * 3 + [999.0] * 13
    slow_b, slow_p = make_f32_buf(slow_vals)
    len_slow_b, len_slow_p = make_u32_buf([35])
    blk_slow_b, blk_slow_p = make_f32_buf([-123.0] * 4)
    fns["d41_whole_block_max_256"](1, 1, 1, 8192, slow_p, 48, seq_p, len_slow_p, 0, blk_slow_p, 4, 16, 16)
    assert blk_slow_b[0] == 10.0 and blk_slow_b[1] == -5.0, list(blk_slow_b)
    assert math.isinf(blk_slow_b[2]) and blk_slow_b[2] > 0, list(blk_slow_b)
    assert math.isinf(blk_slow_b[3]) and blk_slow_b[3] < 0, list(blk_slow_b)

    print("  PASS gumbel_noise_f32 23-bit upper-tail finiteness + d41_whole_block_max_256 fast/slow partial-block +inf pin CPU-exec")
    return 3


def _test_centralized_kllm_train_enhancements():
    _, tfns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/train/train_elem_bwd.skl2", ["embed_ktok_engram_fwd", "embed_ktok_engram_bwd"]),
        ("skl2/train/train_optim.skl2", ["grad_norm_sq_f32", "adamw_step_bf16_shadow"]),
        ("skl2/train/train_attn_bwd.skl2", ["gqa_spectree_fwd", "gqa_spectree_bwd_dq", "gqa_spectree_bwd_dkv"]),
        ("skl2/train/train_gemm_bwd.skl2", [
            "bf16_pack_pad64", "f32_trans_pack_pad64_bf16", "bf16_trans_pad64",
            "qmma_nt_bf16_f32", "graft_gemm_fp8_e4m3_nt_fwd", "graft_gemm_int4_group_nt_fwd",
        ]),
        ("skl2/train/train_collective.skl2", ["ar_pack_f32_to_bf16_sys", "ar_accum_bf16_sys", "ar_unpack_bf16_sys_to_f32"]),
    ])
    rng = random.Random(20261218)
    eps_fd = 1e-4

    # 1. embed_ktok_engram_fwd + embed_ktok_engram_bwd vs central finite differences.
    nr, dm, kh_mask, e_mask = 3, 8, 3, 7
    k_sc, e_sc = 0.5, 0.25
    toks = [1, 3, 1]
    meta = [5, 2, 7, 11, 0, 3, 1, 6, 5, 1, 2, 11]
    wtok = [rng.uniform(-1.0, 1.0) for _ in range(5 * dm)]
    wktok = [rng.uniform(-1.0, 1.0) for _ in range(12 * dm)]
    weng = [rng.uniform(-1.0, 1.0) for _ in range(8 * dm)]
    dx_em = [rng.uniform(-0.8, 0.8) for _ in range(nr * dm)]
    tok_b, tok_p = make_u32_buf(toks)
    met_b, met_p = make_u32_buf(meta)
    wt_b, wt_p = make_f32_buf(wtok)
    wk_b, wk_p = make_f32_buf(wktok)
    we_b, we_p = make_f32_buf(weng)
    ox_b, ox_p = make_f32_buf([0.0] * (nr * dm))
    dx_b, dx_p = make_f32_buf(dx_em)
    dwt_b, dwt_p = make_f32_buf([0.0] * len(wtok))
    dwk_b, dwk_p = make_f32_buf([0.0] * len(wktok))
    dwe_b, dwe_p = make_f32_buf([0.0] * len(weng))
    tfns["embed_ktok_engram_fwd"](nr, 1, 1, 0, tok_p, met_p, wt_p, wk_p, we_p, ox_p, nr, dm, 5, kh_mask, e_mask, k_sc, e_sc)
    tfns["embed_ktok_engram_bwd"](nr, 1, 1, 0, tok_p, met_p, dx_p, dwt_p, dwk_p, dwe_p, nr, dm, 5, kh_mask, e_mask, k_sc, e_sc)

    def _emb_row(wt_v, wk_v, we_v, r):
        half = kh_mask + 1
        b1 = meta[4 * r] & kh_mask
        b2 = half + (meta[4 * r + 1] & kh_mask)
        bf = (half << 1) + (meta[4 * r + 2] & kh_mask)
        beh = meta[4 * r + 3] & e_mask
        return [
            wt_v[toks[r] * dm + c]
            + k_sc * (wk_v[b1 * dm + c] + wk_v[b2 * dm + c] + wk_v[bf * dm + c])
            + e_sc * we_v[beh * dm + c]
            for c in range(dm)
        ]

    exp_ox = [v for r in range(nr) for v in _emb_row(wtok, wktok, weng, r)]
    assert_close("embed_ktok_engram_fwd", list(ox_b), exp_ox, atol=1e-6, rtol=1e-6)

    def _emb_obj(wt_v, wk_v, we_v):
        return sum(v * dx_em[i] for i, v in enumerate(x for r in range(nr) for x in _emb_row(wt_v, wk_v, we_v, r)))

    fd_wt = [(_emb_obj(wtok[:i] + [wtok[i] + eps_fd] + wtok[i + 1:], wktok, weng) - _emb_obj(wtok[:i] + [wtok[i] - eps_fd] + wtok[i + 1:], wktok, weng)) / (2 * eps_fd) for i in range(len(wtok))]
    fd_wk = [(_emb_obj(wtok, wktok[:i] + [wktok[i] + eps_fd] + wktok[i + 1:], weng) - _emb_obj(wtok, wktok[:i] + [wktok[i] - eps_fd] + wktok[i + 1:], weng)) / (2 * eps_fd) for i in range(len(wktok))]
    fd_we = [(_emb_obj(wtok, wktok, weng[:i] + [weng[i] + eps_fd] + weng[i + 1:]) - _emb_obj(wtok, wktok, weng[:i] + [weng[i] - eps_fd] + weng[i + 1:])) / (2 * eps_fd) for i in range(len(weng))]
    assert_close("embed_ktok_engram_bwd_dwt", list(dwt_b), fd_wt, atol=1e-4, rtol=1e-4)
    assert_close("embed_ktok_engram_bwd_dwk", list(dwk_b), fd_wk, atol=1e-4, rtol=1e-4)
    assert_close("embed_ktok_engram_bwd_dwe", list(dwe_b), fd_we, atol=1e-4, rtol=1e-4)

    # 2. grad_norm_sq_f32 (2 blocks + odd tail) & adamw_step_bf16_shadow (vectorized + tail + zero-grad + BF16 shadow).
    gn_n = 1031
    gn_vals = [rng.uniform(-0.7, 0.7) for _ in range(gn_n)]
    gn_b, gn_p = make_f32_buf(gn_vals)
    gsq_b, gsq_p = make_f32_buf([0.0])
    tfns["grad_norm_sq_f32"]((gn_n + 1023) >> 10, 1, 1, 0, gn_p, gsq_p, gn_n)
    assert_close("grad_norm_sq_f32", [gsq_b[0]], [sum(v * v for v in gn_vals)], atol=1e-3, rtol=1e-4)

    aw_n = 39
    aw_w0 = [rng.uniform(-1.5, 1.5) for _ in range(aw_n)]
    aw_g0 = [rng.uniform(-0.5, 0.5) for _ in range(aw_n)]
    aw_m0 = [rng.uniform(-0.1, 0.1) for _ in range(aw_n)]
    aw_v0 = [rng.uniform(0.01, 0.2) for _ in range(aw_n)]
    lr, b1, b2, bc1i, bc2i, aeps, wd, gsc = 1e-2, 0.9, 0.95, 10.0, 20.0, 1e-8, 0.1, 0.5
    wb, wp = make_f32_buf(aw_w0); gb, gp = make_f32_buf(aw_g0)
    mb, mp = make_f32_buf(aw_m0); vb, vp = make_f32_buf(aw_v0)
    sh_b, sh_p = make_bf16_buf([0.0] * (aw_n + 1))
    tfns["adamw_step_bf16_shadow"](1, 1, 1, 0, wp, gp, mp, vp, sh_p, aw_n, lr, b1, b2, bc1i, bc2i, aeps, wd, gsc)
    exp_aw = []
    for i in range(aw_n):
        gi = aw_g0[i] * gsc
        mn = b1 * aw_m0[i] + (1.0 - b1) * gi
        vn = b2 * aw_v0[i] + (1.0 - b2) * gi * gi
        exp_aw.append(aw_w0[i] * (1.0 - lr * wd) - lr * (mn * bc1i) / (math.sqrt(vn * bc2i) + aeps))
    assert_close("adamw_bf16_master", list(wb), exp_aw, atol=1e-5, rtol=1e-5)
    assert list(gb) == [0.0] * aw_n
    assert_close("adamw_bf16_shadow", read_bf16_buf(sh_b)[:aw_n], [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in exp_aw], atol=1e-6, rtol=1e-6)

    # 3. gqa_spectree_fwd + gqa_spectree_bwd_dq + gqa_spectree_bwd_dkv (mode=1 64-bit SpecTree DAG, batch=2, GQA 4/2).
    bsz, ql, kvl, nh, nkvh, gsh, plen, hd = 2, 4, 6, 4, 2, 1, 2, 64
    asc = 1.0 / math.sqrt(hd)
    # SpecTree on suffix [2..5]: node 0->[bit0], node 1->[bit0,bit1], node 2->[bit0,bit2] (branch!), node 3->[bit0,bit2,bit3].
    tmasks = [0b0001, 0, 0b0011, 0, 0b0101, 0, 0b1101, 0]
    sq_v = [rng.uniform(-0.5, 0.5) for _ in range(bsz * ql * nh * hd)]
    sk_v = [rng.uniform(-0.5, 0.5) for _ in range(bsz * kvl * nkvh * hd)]
    sv_v = [rng.uniform(-0.5, 0.5) for _ in range(bsz * kvl * nkvh * hd)]
    sdo_v = [rng.uniform(-0.5, 0.5) for _ in range(bsz * ql * nh * hd)]
    sq_b, sq_p = make_f32_buf(sq_v); sk_b, sk_p = make_f32_buf(sk_v); sv_b, sv_p = make_f32_buf(sv_v)
    sdo_b, sdo_p = make_f32_buf(sdo_v); tm_b, tm_p = make_u32_buf(tmasks)
    so_b, so_p = make_f32_buf([0.0] * len(sq_v))
    slse_b, slse_p = make_f32_buf([0.0] * (bsz * ql * nh))
    sdd_b, sdd_p = make_f32_buf([0.0] * (bsz * ql * nh))
    sdq_b, sdq_p = make_f32_buf([0.0] * len(sq_v))
    sdk_b, sdk_p = make_f32_buf([0.0] * len(sk_v))
    sdv_b, sdv_p = make_f32_buf([0.0] * len(sv_v))
    tfns["gqa_spectree_fwd"](1, nh, bsz, 0, sq_p, sk_p, sv_p, tm_p, so_p, slse_p, ql, kvl, nh, nkvh, gsh, plen, 1, asc)
    tfns["gqa_spectree_bwd_dq"](1, nh, bsz, 0, sq_p, sk_p, sv_p, tm_p, so_p, slse_p, sdo_p, sdq_p, sdd_p, ql, kvl, nh, nkvh, gsh, plen, 1, asc)
    tfns["gqa_spectree_bwd_dkv"](1, nkvh, bsz, 0, sq_p, sk_p, sv_p, sdo_p, slse_p, sdd_p, tm_p, sdk_p, sdv_p, ql, kvl, nh, nkvh, gsh, plen, 1, asc)

    def _st_allowed(tq, tk):
        return tk < plen or (((tmasks[2 * tq] >> (tk - plen)) & 1) != 0)

    def _st_obj(qv, kv, vv):
        tot = 0.0
        for b in range(bsz):
            for tq in range(ql):
                ks = [tk for tk in range(kvl) if _st_allowed(tq, tk)]
                for h in range(nh):
                    kvh = h >> gsh
                    qbase = ((b * ql + tq) * nh + h) * hd
                    scs = [sum(qv[qbase + d] * kv[((b * kvl + tk) * nkvh + kvh) * hd + d] for d in range(hd)) * asc for tk in ks]
                    mx = max(scs)
                    ex = [math.exp(s - mx) for s in scs]
                    sm = sum(ex)
                    for d in range(hd):
                        od = sum(ex[idx] * vv[((b * kvl + tk) * nkvh + kvh) * hd + d] for idx, tk in enumerate(ks)) / sm
                        tot += od * sdo_v[qbase + d]
        return tot

    for ic in (0, 79, 257, 513, len(sq_v) - 1):
        fd = (_st_obj(sq_v[:ic] + [sq_v[ic] + eps_fd] + sq_v[ic + 1:], sk_v, sv_v) - _st_obj(sq_v[:ic] + [sq_v[ic] - eps_fd] + sq_v[ic + 1:], sk_v, sv_v)) / (2 * eps_fd)
        assert abs(sdq_b[ic] - fd) < 3e-4, (ic, sdq_b[ic], fd)
    for ic in (0, 65, 193, 411, len(sk_v) - 1):
        fdk = (_st_obj(sq_v, sk_v[:ic] + [sk_v[ic] + eps_fd] + sk_v[ic + 1:], sv_v) - _st_obj(sq_v, sk_v[:ic] + [sk_v[ic] - eps_fd] + sk_v[ic + 1:], sv_v)) / (2 * eps_fd)
        fdv = (_st_obj(sq_v, sk_v, sv_v[:ic] + [sv_v[ic] + eps_fd] + sv_v[ic + 1:]) - _st_obj(sq_v, sk_v, sv_v[:ic] + [sv_v[ic] - eps_fd] + sv_v[ic + 1:])) / (2 * eps_fd)
        assert abs(sdk_b[ic] - fdk) < 3e-4 and abs(sdv_b[ic] - fdv) < 3e-4, (ic, sdk_b[ic], fdk, sdv_b[ic], fdv)

    # 4. bf16_pack_pad64 + f32_trans_pack_pad64_bf16 + bf16_trans_pad64 + qmma_nt_bf16_f32 (HMMA16816 2-stage pipeline).
    qm, qn, qk_raw, qk_pad = 19, 21, 70, 128
    qa_f = [0.25 * ((r * 3 + k) % 7 - 3) for r in range(qm) for k in range(qk_raw)]
    qb_t_f = [0.25 * ((k * 5 + n) % 5 - 2) for k in range(qk_raw) for n in range(qn)]
    qa_fb, qa_fp = make_f32_buf(qa_f)
    qbt_fb, qbt_fp = make_f32_buf(qb_t_f)
    qbt_bfb, qbt_bfp = make_bf16_buf(qb_t_f)
    ap_b, ap_p = make_u32_buf([0xDEADBEEF] * (qm * (qk_pad >> 1)))
    bp1_b, bp1_p = make_u32_buf([0xDEADBEEF] * (qn * (qk_pad >> 1)))
    bp2_b, bp2_p = make_u32_buf([0xDEADBEEF] * (qn * (qk_pad >> 1)))
    tfns["bf16_pack_pad64"](1, qm, 1, 0, qa_fp, ap_p, qm, qk_raw, qk_pad >> 1)
    tfns["f32_trans_pack_pad64_bf16"](1, 4, 1, 0, qbt_fp, bp1_p, qk_raw, qn, qk_pad >> 1)
    tfns["bf16_trans_pad64"](1, 4, 1, 0, qbt_bfp, bp2_p, qk_raw, qn, qk_pad >> 1)
    assert list(bp1_b) == list(bp2_b)
    qc_init = [0.5 * ((i % 9) - 4) for i in range(qm * qn)]
    qc_b, qc_p = make_f32_buf(qc_init)
    tfns["qmma_nt_bf16_f32"](1, 1, 1, 0, ap_p, bp1_p, qc_p, qm, qn, qk_pad, 1.25, 0.5)
    exp_qc = [
        1.25 * sum(qa_f[r * qk_raw + k] * qb_t_f[k * qn + n] for k in range(qk_raw)) + 0.5 * qc_init[r * qn + n]
        for r in range(qm) for n in range(qn)
    ]
    assert_close("qmma_nt_bf16_f32", list(qc_b), exp_qc, atol=1e-5, rtol=1e-5)

    # 5. graft_gemm_fp8_e4m3_nt_fwd (tail K=38, BF16 X) & graft_gemm_int4_group_nt_fwd (signed INT4, K=40).
    gm, gn, gk8 = 7, 19, 38
    gx_vals = [0.5 * ((r + k) % 5 - 2) for r in range(gm) for k in range(gk8)]
    gx_bfb, gx_bfp = make_bf16_buf(gx_vals)
    kw8 = (gk8 + 3) >> 2
    kb8 = (gk8 + 15) >> 4
    gw8_words = []
    gw8_f = [[0.0] * gk8 for _ in range(gn)]
    for col in range(gn):
        for w_i in range(kw8):
            word = 0
            for b_i in range(4):
                kk = w_i * 4 + b_i
                val = 0.5 * (((col + kk) % 5) - 2) if kk < gk8 else 1.5
                code = f32_to_e4m3_u8(val)
                word |= code << (8 * b_i)
                if kk < gk8:
                    gw8_f[col][kk] = e4m3_u8_to_f32(code)
            gw8_words.append(word)
    gsc8 = [0.25 + 0.25 * ((col + blk) & 3) for col in range(gn) for blk in range(kb8)]
    gw8_b, gw8_p = make_u32_buf(gw8_words)
    gsc8_b, gsc8_p = make_f32_buf(gsc8)
    gy8_b, gy8_p = make_f32_buf([2.0] * (gm * gn))
    tfns["graft_gemm_fp8_e4m3_nt_fwd"](2, 1, 1, 0, gx_bfp, gw8_p, gsc8_p, gy8_p, gm, gn, gk8, 4, 1, 1.5, -0.5)
    exp_gy8 = [
        1.5 * sum(gx_vals[r * gk8 + k] * gw8_f[c][k] * gsc8[c * kb8 + (k >> 4)] for k in range(gk8)) - 1.0
        for r in range(gm) for c in range(gn)
    ]
    assert_close("graft_gemm_fp8_e4m3_nt_fwd", list(gy8_b), exp_gy8, atol=1e-5, rtol=1e-5)

    gk4 = 40
    kw4, kg4 = (gk4 + 7) >> 3, (gk4 + 31) >> 5
    gx4 = [0.25 * ((r * 2 + k) % 7 - 3) for r in range(gm) for k in range(gk4)]
    gw4_words = []
    gw4_sint = [[0] * gk4 for _ in range(gn)]
    for col in range(gn):
        for w_i in range(kw4):
            word = 0
            for j in range(8):
                kk = w_i * 8 + j
                sv = ((col * 3 + kk) % 15) - 7
                gw4_sint[col][kk] = sv
                word |= (sv & 0xF) << (4 * j)
            gw4_words.append(word)
    gsc4 = [0.125 * (1 + ((col + grp) & 3)) for col in range(gn) for grp in range(kg4)]
    gx4_b, gx4_p = make_f32_buf(gx4)
    gw4_b, gw4_p = make_u32_buf(gw4_words)
    gsc4_b, gsc4_p = make_f32_buf(gsc4)
    gy4_b, gy4_p = make_f32_buf([4.0] * (gm * gn))
    tfns["graft_gemm_int4_group_nt_fwd"](2, 1, 1, 0, gx4_p, gw4_p, gsc4_p, gy4_p, gm, gn, gk4, 1, 0.0, 0.5, 0.25)
    exp_gy4 = [
        0.5 * sum(gx4[r * gk4 + k] * gw4_sint[c][k] * gsc4[c * kg4 + (k >> 5)] for k in range(gk4)) + 1.0
        for r in range(gm) for c in range(gn)
    ]
    assert_close("graft_gemm_int4_group_nt_fwd", list(gy4_b), exp_gy4, atol=1e-5, rtol=1e-5)

    # 6. ar_pack_f32_to_bf16_sys -> ar_accum_bf16_sys -> ar_unpack_bf16_sys_to_f32 (odd n_elem=37, pad_elem=40).
    ar_n, ar_pad = 37, 40
    r0_f = [0.25 * ((i % 11) - 5) for i in range(ar_n)]
    r1_f = [0.5 * ((i % 7) - 3) for i in range(ar_n)]
    r0_fb, r0_fp = make_f32_buf(r0_f); r1_fb, r1_fp = make_f32_buf(r1_f)
    b0_b, b0_p = make_bf16_buf([-99.0] * ar_pad); b1_b, b1_p = make_bf16_buf([-88.0] * ar_pad)
    out_ar_b, out_ar_p = make_f32_buf([-77.0] * (ar_n + 3))
    tfns["ar_pack_f32_to_bf16_sys"](1, 1, 1, 0, r0_fp, b0_p, ar_n, ar_pad)
    tfns["ar_pack_f32_to_bf16_sys"](1, 1, 1, 0, r1_fp, b1_p, ar_n, ar_pad)
    assert read_bf16_buf(b0_b)[ar_n:] == [0.0] * (ar_pad - ar_n)
    tfns["ar_accum_bf16_sys"](1, 1, 1, 0, b0_p, b1_p, ar_pad >> 3)
    tfns["ar_unpack_bf16_sys_to_f32"](1, 1, 1, 0, b0_p, out_ar_p, ar_n, 0.5)
    assert_close("ar_bf16_sys_ring", list(out_ar_b)[:ar_n], [0.5 * (r0_f[i] + r1_f[i]) for i in range(ar_n)], atol=1e-6, rtol=1e-6)
    assert list(out_ar_b)[ar_n:] == [-77.0] * 3

    print("  PASS centralized kLLM skl2/train enhancements (embed kTOK/Engram, grad_norm_sq, AdamW BF16 shadow, SpecTree GQA fwd/bwd, BF16 QMMA + FP8/INT4 graft GEMMs, sys BF16 AllReduce) CPU-exec")
    return 16


if __name__ == "__main__":
    main()
