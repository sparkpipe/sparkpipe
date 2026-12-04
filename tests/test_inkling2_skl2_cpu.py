#!/usr/bin/env python3
import ctypes
import math
import pathlib
import random
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import skl2_ast_c99
from test_skl2_cpu_exec import (
    assert_close,
    bf16_u16_to_f32,
    e4m3_u8_to_f32,
    f32_to_bf16_u16,
    f32_to_e4m3_u8,
    make_bf16_buf,
    make_f32_buf,
    make_u32_buf,
    make_u8_buf,
    read_bf16_buf,
)

FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def make_kv_view_blob(base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages):
    raw = struct.pack("<QQIIIIQIIII", base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages, 0, 0, 1, 0, 1, 0)
    assert len(raw) == 56
    buf = (ctypes.c_uint8 * 56).from_buffer_copy(raw)
    return buf, ctypes.addressof(buf)


def rmsnorm_vec(xs, eps=1e-6):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / len(xs) + eps)
    return [v * inv for v in xs]


def softmax(vals):
    mx = max(vals)
    ex = [math.exp(v - mx) for v in vals]
    s = sum(ex)
    return [v / s for v in ex]


def main():
    rng = random.Random(20261130)
    all_kernels = [
        "ink2_attn_res_f32",
        "ink2_msg_gate_prep_f32",
        "ink2_msg_gate_mix_f32",
        "ink2_rmsnorm_bf16_to_f32",
        "ink2_rmsnorm_f32_to_bf16",
        "ink2_rmsnorm_f32_to_f32",
        "ink2_qkvr_norm_bf16",
        "ink2_sconv_static",
        "ink2_sconv_dynamic",
        "ink2_sconv_static_par",
        "ink2_sconv_dynamic_par",
        "ink2_sconv_save_state",
        "ink2_gqa_rel_sink",
        "ink2_gqa_rel_sink_tree",
        "ink2_sconv_static_tree",
        "ink2_sconv_dynamic_tree",
        "ink2_gqa_rel_sink_splitk",
        "ink2_gqa_rel_sink_reduce",
        "ink2_gqa_rel_sink_prefill",
        "ink2_fa_prefill_tc",
        "ink2_moe_route_f32",
        "ink2_softcap_swiglu_bf16",
        "ink2_add_f32_bf16",
        "ink2_bf16_to_f32",
        "ink2_copy_f32",
        "ink2_kv_store_bf16",
        "ink2_moe_nvfp4_w1w3",
        "ink2_moe_nvfp4_w2_acc",
        "ink2_moe_mxfp8_w1w3",
        "ink2_moe_mxfp8_w2_acc",
        "ink2_moe_nvfp4_mma_w1w3_m16",
        "ink2_moe_nvfp4_mma_w2_m16",
        "ink2_moe_nvfp4_mma_w1w3_m32",
        "ink2_moe_nvfp4_mma_w2_m32",
        "ink2_moe_nvfp4_mma_w1w3_m64",
        "ink2_moe_nvfp4_mma_w2_m64",
        "ink2_moe_mxfp8_mma_w1w3_m16",
        "ink2_moe_mxfp8_mma_w2_m16",
        "ink2_moe_mxfp8_mma_w1w3_m32",
        "ink2_moe_mxfp8_mma_w2_m32",
        "ink2_moe_mxfp8_mma_w1w3_m64",
        "ink2_moe_mxfp8_mma_w2_m64",
        "ink2_kv1_gqa_rel_sink",
        "ink2_kv1_gqa_rel_sink_tree",
        "ink2_kv1_gqa_rel_sink_splitk",
        "ink2_kv1_gqa_rel_sink_reduce",
        "ink2_kv1_gqa_rel_sink_prefill",
        "ink2_kv1_fa_prefill_tc",
        "ink2_moe_route_e384_ep_f32",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/inkling2.skl2", all_kernels)])
    assert len(fns) == 49

    # 1. ink2_rmsnorm_{bf16_to_f32,f32_to_bf16,f32_to_f32}
    rows, hidden, eps = 3, 256, 1e-6
    x_bf16, x_bf16_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    w_f32, w_f32_p = make_f32_buf([rng.uniform(0.5, 1.5) for _ in range(hidden)])
    o_f32, o_f32_p = make_f32_buf([0.0] * (rows * hidden))
    fns["ink2_rmsnorm_bf16_to_f32"](rows, 1, 1, 0, x_bf16_p, w_f32_p, o_f32_p, rows, hidden, eps)
    xf = read_bf16_buf(x_bf16)
    exp = []
    for r in range(rows):
        nr = rmsnorm_vec(xf[r * hidden:(r + 1) * hidden], eps)
        exp.extend(a * w_f32[c] for c, a in enumerate(nr))
    assert_close("ink2_rmsnorm_bf16_to_f32", list(o_f32), exp, atol=1e-4, rtol=1e-4)

    o_bf16, o_bf16_p = make_bf16_buf([0.0] * (rows * hidden))
    fns["ink2_rmsnorm_f32_to_bf16"](rows, 1, 1, 0, o_f32_p, w_f32_p, o_bf16_p, rows, hidden, eps)
    exp2 = []
    for r in range(rows):
        nr = rmsnorm_vec(list(o_f32)[r * hidden:(r + 1) * hidden], eps)
        exp2.extend(a * w_f32[c] for c, a in enumerate(nr))
    assert_close("ink2_rmsnorm_f32_to_bf16", read_bf16_buf(o_bf16), exp2, atol=2e-2, rtol=2e-2)

    o_f32_2, o_f32_2_p = make_f32_buf([0.0] * (rows * hidden))
    fns["ink2_rmsnorm_f32_to_f32"](rows, 1, 1, 0, o_f32_p, w_f32_p, o_f32_2_p, rows, hidden, eps)
    assert_close("ink2_rmsnorm_f32_to_f32", list(o_f32_2), exp2, atol=1e-4, rtol=1e-4)
    print("  PASS ink2_rmsnorm_{bf16_to_f32,f32_to_bf16,f32_to_f32}")

    # 2. ink2_attn_res_f32 (test n_blocks=3, n_queries=4, rows_stride=4 > rows=3)
    rows_stride, n_blocks, n_queries = 4, 3, 4
    bs_vals = [rng.uniform(-2.0, 2.0) for _ in range(n_blocks * rows_stride * hidden)]
    pt_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    q_vals = [rng.uniform(-1.0, 1.0) for _ in range(n_queries * hidden)]
    bs_b, bs_p = make_f32_buf(bs_vals)
    pt_b, pt_p = make_f32_buf(pt_vals)
    q_b, q_p = make_f32_buf(q_vals)
    ao_b, ao_p = make_f32_buf([0.0] * (n_queries * rows_stride * hidden))
    inv_sqrt_h = 1.0 / math.sqrt(hidden)
    fns["ink2_attn_res_f32"](rows, 1, 1, 0, bs_p, pt_p, q_p, ao_p, rows, rows_stride, hidden, n_blocks, n_queries, eps, inv_sqrt_h)
    for r in range(rows):
        states = []
        for b in range(n_blocks):
            off = (b * rows_stride + r) * hidden
            states.append(rmsnorm_vec(bs_vals[off:off + hidden], eps))
        states.append(rmsnorm_vec(pt_vals[r * hidden:(r + 1) * hidden], eps))
        for q in range(n_queries):
            qv = q_vals[q * hidden:(q + 1) * hidden]
            logits = [sum(qv[c] * st[c] for c in range(hidden)) * inv_sqrt_h for st in states]
            wts = softmax(logits)
            exp_q = [sum(wts[b] * states[b][c] for b in range(n_blocks + 1)) for c in range(hidden)]
            off = (q * rows_stride + r) * hidden
            assert_close(f"ink2_attn_res_f32[r={r},q={q}]", list(ao_b)[off:off + hidden], exp_q, atol=1e-4, rtol=1e-4)
    print("  PASS ink2_attn_res_f32")

    # 3. ink2_msg_gate_prep_f32 + ink2_msg_gate_mix_f32
    h_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    m_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    h_b, h_p = make_f32_buf(h_vals)
    m_b, m_p = make_f32_buf(m_vals)
    cat_b, cat_p = make_bf16_buf([0.0] * (rows * 2 * hidden))
    fns["ink2_msg_gate_prep_f32"](rows, 1, 1, 0, h_p, m_p, cat_p, rows, hidden, eps)
    exp_cat = []
    for r in range(rows):
        exp_cat.extend(rmsnorm_vec(h_vals[r * hidden:(r + 1) * hidden], eps))
        exp_cat.extend(rmsnorm_vec(m_vals[r * hidden:(r + 1) * hidden], eps))
    assert_close("ink2_msg_gate_prep_f32", read_bf16_buf(cat_b), exp_cat, atol=2e-2, rtol=2e-2)

    fg_b, fg_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    mg_b, mg_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    mx_b, mx_p = make_f32_buf([0.0] * (rows * hidden))
    cnt = rows * hidden
    fns["ink2_msg_gate_mix_f32"]((cnt + 255) // 256, 1, 1, 0, h_p, m_p, fg_p, mg_p, mx_p, cnt)
    fgf, mgf = read_bf16_buf(fg_b), read_bf16_buf(mg_b)
    exp_mx = [(1.0 - math.tanh(fgf[i])) * h_vals[i] + math.tanh(mgf[i]) * m_vals[i] for i in range(cnt)]
    assert_close("ink2_msg_gate_mix_f32", list(mx_b), exp_mx, atol=1e-4, rtol=1e-4)
    print("  PASS ink2_msg_gate_{prep,mix}_f32")

    # 4. ink2_qkvr_norm_bf16 (modes 0, 1, 3, 4 and head_dim=128 + head_dim=16)
    pos_b, pos_p = make_u32_buf([5, 16384])
    for name, heads, hd, mode, thresh in [
        ("k_clip", 4, 128, 0, 20.0),
        ("q_clip_sliding", 4, 128, 1, 20.0),
        ("q_clip_full", 4, 128, 3, 20.0),
        ("v_rmsnorm", 4, 128, 4, 20.0),
        ("rel_clip_full", 4, 16, 3, 5.0),
    ]:
        io_b, io_p = make_bf16_buf([rng.uniform(-5.0, 5.0) for _ in range(2 * heads * hd)])
        sc_vals = [rng.uniform(0.5, 2.0) for _ in range(heads * hd)]
        sc_b, sc_p = make_f32_buf(sc_vals)
        orig = read_bf16_buf(io_b)
        fns["ink2_qkvr_norm_bf16"](2, heads, 1, 0, io_p, sc_p, pos_p, 2, heads, hd, mode, thresh, 0.1, 8192.0, eps)
        exp_qk = []
        for r in range(2):
            pos = [5, 16384][r]
            for h in range(heads):
                vec = orig[(r * heads + h) * hd:(r * heads + h + 1) * hd]
                if mode & 1:
                    vec = [vec[i] * sc_vals[h * hd + i] for i in range(hd)]
                if mode & 4:
                    vec = rmsnorm_vec(vec, eps)
                else:
                    nrm = math.sqrt(sum(v * v for v in vec))
                    fac = min(thresh / (nrm + 1e-6), 1.0)
                    vec = [v * fac for v in vec]
                vec = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in vec]
                if mode & 2:
                    tau = 1.0 + 0.1 * math.log(max((pos + 1) / 8192.0, 1.0))
                    vec = [v * tau for v in vec]
                exp_qk.extend(vec)
        assert_close(f"ink2_qkvr_norm_bf16.{name}", read_bf16_buf(io_b), exp_qk, atol=3e-2, rtol=2e-2)
    print("  PASS ink2_qkvr_norm_bf16 (all 5 modes)")

    # 5. ink2_sconv_static & ink2_sconv_dynamic (prefill 4 tokens + kept_rows=3 + decode 1 token)
    w_dim, kv_h, hd_c = 128, 4, 32
    x_s_b, x_s_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(4 * w_dim)])
    sw_vals = [rng.uniform(-0.5, 0.5) for _ in range(w_dim * 4)]
    sw_b, sw_p = make_f32_buf(sw_vals)
    st_b, st_p = make_f32_buf([0.0] * (2 * w_dim * 3))
    srb_b, srb_p = make_u32_buf([0, 4])
    sri_b, sri_p = make_u32_buf([0, 1, 2, 3])
    rs_b, rs_p = make_u32_buf([1])
    kr_b, kr_p = make_u32_buf([3])
    so_b, so_p = make_bf16_buf([0.0] * (4 * w_dim))
    inv_s5 = 1.0 / math.sqrt(5.0)
    fns["ink2_sconv_static"]((w_dim + 255) // 256, 1, 1, 0, x_s_p, sw_p, st_p, srb_p, sri_p, rs_p, kr_p, so_p, 1, w_dim, 1, inv_s5)
    xsf = read_bf16_buf(x_s_b)
    exp_sc = [0.0] * (4 * w_dim)
    exp_st = [0.0] * (w_dim * 3)
    for c in range(w_dim):
        h0 = h1 = h2 = 0.0
        w0, w1, w2, w3 = sw_vals[c * 4:c * 4 + 4]
        for t in range(4):
            x = xsf[t * w_dim + c]
            exp_sc[t * w_dim + c] = (h0 * w0 + h1 * w1 + h2 * w2 + x * w3 + x) * inv_s5
            h0, h1, h2 = h1, h2, x
            if t + 1 == 3:
                exp_st[c * 3:c * 3 + 3] = [h0, h1, h2]
    assert_close("ink2_sconv_static.out", read_bf16_buf(so_b), exp_sc, atol=2e-2, rtol=2e-2)
    assert_close("ink2_sconv_static.state", list(st_b)[w_dim * 3:2 * w_dim * 3], exp_st, atol=1e-5, rtol=1e-5)

    # Dynamic short conv: static_w shape [4, w_dim], dyn_w shape [4, kv_h * 4]
    dsw_vals = [rng.uniform(-0.5, 0.5) for _ in range(4 * w_dim)]
    dsw_b, dsw_p = make_f32_buf(dsw_vals)
    dw_b, dw_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(4 * kv_h * 4)])
    dst_b, dst_p = make_f32_buf([0.0] * (2 * w_dim * 3))
    dso_b, dso_p = make_bf16_buf([0.0] * (4 * w_dim))
    inv_s9 = 1.0 / math.sqrt(9.0)
    fns["ink2_sconv_dynamic"]((w_dim + 255) // 256, 1, 1, 0, x_s_p, dsw_p, dw_p, dst_p, srb_p, sri_p, rs_p, 0, dso_p, 1, w_dim, kv_h, hd_c, 1, inv_s9)
    dwf = read_bf16_buf(dw_b)
    exp_dsc = [0.0] * (4 * w_dim)
    for c in range(w_dim):
        h0 = h1 = h2 = 0.0
        hi = c // hd_c
        ws = [dsw_vals[t * w_dim + c] for t in range(4)]
        for t in range(4):
            x = xsf[t * w_dim + c]
            ds = [ws[k] + dwf[t * kv_h * 4 + hi * 4 + k] for k in range(4)]
            exp_dsc[t * w_dim + c] = (x * ds[0] + h2 * ds[1] + h1 * ds[2] + h0 * ds[3] + x) * inv_s9
            h0, h1, h2 = h1, h2, x
    assert_close("ink2_sconv_dynamic.out", read_bf16_buf(dso_b), exp_dsc, atol=2e-2, rtol=2e-2)
    # 5b. Parallel sconv (40 tokens -> 2 tiles of 32 + 8) + save_state
    p_len = 40
    px_b, px_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(p_len * w_dim)])
    pdw_b, pdw_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(p_len * kv_h * 4)])
    psrb_b, psrb_p = make_u32_buf([0, p_len])
    psri_b, psri_p = make_u32_buf(list(range(p_len)))
    pst_ref_b, pst_ref_p = make_f32_buf([rng.uniform(-0.5, 0.5) for _ in range(2 * w_dim * 3)])
    pst_par_b, pst_par_p = make_f32_buf(list(pst_ref_b))
    pso_ref_b, pso_ref_p = make_bf16_buf([0.0] * (p_len * w_dim))
    pso_par_b, pso_par_p = make_bf16_buf([0.0] * (p_len * w_dim))
    fns["ink2_sconv_static"]((w_dim + 255) // 256, 1, 1, 0, px_p, sw_p, pst_ref_p, psrb_p, psri_p, rs_p, 0, pso_ref_p, 1, w_dim, 1, inv_s5)
    fns["ink2_sconv_static_par"]((w_dim + 255) // 256, (p_len + 31) // 32, 1, 0, px_p, sw_p, pst_par_p, psrb_p, psri_p, rs_p, pso_par_p, w_dim, inv_s5)
    fns["ink2_sconv_save_state"]((w_dim + 255) // 256, 1, 1, 0, px_p, pst_par_p, psrb_p, psri_p, rs_p, w_dim, 1)
    assert_close("ink2_sconv_static_par.out", read_bf16_buf(pso_par_b), read_bf16_buf(pso_ref_b), atol=1e-4, rtol=1e-4)
    assert_close("ink2_sconv_save_state", list(pst_par_b), list(pst_ref_b), atol=1e-5, rtol=1e-5)
    pdst_ref_b, pdst_ref_p = make_f32_buf([rng.uniform(-0.5, 0.5) for _ in range(2 * w_dim * 3)])
    pdst_par_b, pdst_par_p = make_f32_buf(list(pdst_ref_b))
    pdso_ref_b, pdso_ref_p = make_bf16_buf([0.0] * (p_len * w_dim))
    pdso_par_b, pdso_par_p = make_bf16_buf([0.0] * (p_len * w_dim))
    fns["ink2_sconv_dynamic"]((w_dim + 255) // 256, 1, 1, 0, px_p, dsw_p, pdw_p, pdst_ref_p, psrb_p, psri_p, rs_p, 0, pdso_ref_p, 1, w_dim, kv_h, hd_c, 1, inv_s9)
    fns["ink2_sconv_dynamic_par"]((w_dim + 255) // 256, (p_len + 31) // 32, 1, 0, px_p, dsw_p, pdw_p, pdst_par_p, psrb_p, psri_p, rs_p, pdso_par_p, w_dim, kv_h, hd_c, inv_s9)
    assert_close("ink2_sconv_dynamic_par.out", read_bf16_buf(pdso_par_b), read_bf16_buf(pdso_ref_b), atol=1e-4, rtol=1e-4)
    # 5c. Multi-sequence parallel sconv + save_state (lengths 36, 2, 1)
    ms_len = 39
    mx_b, mx_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(ms_len * w_dim)])
    msrb_b, msrb_p = make_u32_buf([0, 36, 38, 39])
    msri_b, msri_p = make_u32_buf(list(range(ms_len)))
    mrs_b, mrs_p = make_u32_buf([0, 1, 2])
    mst_ref_b, mst_ref_p = make_f32_buf([rng.uniform(-0.5, 0.5) for _ in range(3 * w_dim * 3)])
    mst_par_b, mst_par_p = make_f32_buf(list(mst_ref_b))
    mso_ref_b, mso_ref_p = make_bf16_buf([0.0] * (ms_len * w_dim))
    mso_par_b, mso_par_p = make_bf16_buf([0.0] * (ms_len * w_dim))
    fns["ink2_sconv_static"]((w_dim + 255) // 256, 3, 1, 0, mx_p, sw_p, mst_ref_p, msrb_p, msri_p, mrs_p, 0, mso_ref_p, 3, w_dim, 1, inv_s5)
    fns["ink2_sconv_static_par"]((w_dim + 255) // 256, (ms_len + 31) // 32, 3, 0, mx_p, sw_p, mst_par_p, msrb_p, msri_p, mrs_p, mso_par_p, w_dim, inv_s5)
    fns["ink2_sconv_save_state"]((w_dim + 255) // 256, 3, 1, 0, mx_p, mst_par_p, msrb_p, msri_p, mrs_p, w_dim, 1)
    assert_close("ink2_sconv_static_par.multiseq", read_bf16_buf(mso_par_b), read_bf16_buf(mso_ref_b), atol=1e-4, rtol=1e-4)
    assert_close("ink2_sconv_save_state.multiseq", list(mst_par_b), list(mst_ref_b), atol=1e-5, rtol=1e-5)
    # 5d. Tree sconv static & dynamic: root=0, branch A: 0->1->2, branch B: 0->3->4
    tx_b, tx_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(5 * w_dim)])
    tdw_b, tdw_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(5 * kv_h * 4)])
    tsrb_b, tsrb_p = make_u32_buf([0, 5])
    tsri_b, tsri_p = make_u32_buf([0, 1, 2, 3, 4])
    tpar_b, tpar_p = make_u32_buf([0xFFFFFFFF, 0, 1, 0, 3])
    tst_init = [rng.uniform(-0.5, 0.5) for _ in range(2 * w_dim * 3)]
    tst_b, tst_p = make_f32_buf(tst_init)
    tso_b, tso_p = make_bf16_buf([0.0] * (5 * w_dim))
    tdso_b, tdso_p = make_bf16_buf([0.0] * (5 * w_dim))
    fns["ink2_sconv_static_tree"]((w_dim + 255) // 256, 1, 1, 0, tx_p, sw_p, tst_p, tsrb_p, tsri_p, rs_p, tpar_p, tso_p, w_dim, inv_s5)
    fns["ink2_sconv_dynamic_tree"]((w_dim + 255) // 256, 1, 1, 0, tx_p, dsw_p, tdw_p, tst_p, tsrb_p, tsri_p, rs_p, tpar_p, tdso_p, w_dim, kv_h, hd_c, inv_s9)
    for b_idx, b_rows in enumerate([[0, 1, 2], [0, 3, 4]]):
        bsrb_b, bsrb_p = make_u32_buf([0, 3])
        bsri_b, bsri_p = make_u32_buf(b_rows)
        bst_b, bst_p = make_f32_buf(tst_init)
        bso_b, bso_p = make_bf16_buf([0.0] * (5 * w_dim))
        bdso_b, bdso_p = make_bf16_buf([0.0] * (5 * w_dim))
        fns["ink2_sconv_static"]((w_dim + 255) // 256, 1, 1, 0, tx_p, sw_p, bst_p, bsrb_p, bsri_p, rs_p, 0, bso_p, 1, w_dim, 0, inv_s5)
        fns["ink2_sconv_dynamic"]((w_dim + 255) // 256, 1, 1, 0, tx_p, dsw_p, tdw_p, bst_p, bsrb_p, bsri_p, rs_p, 0, bdso_p, 1, w_dim, kv_h, hd_c, 0, inv_s9)
        t_got, b_ref = read_bf16_buf(tso_b), read_bf16_buf(bso_b)
        td_got, bd_ref = read_bf16_buf(tdso_b), read_bf16_buf(bdso_b)
        for r in b_rows:
            assert_close(f"ink2_sconv_static_tree.b{b_idx}.r{r}", t_got[r * w_dim:(r + 1) * w_dim], b_ref[r * w_dim:(r + 1) * w_dim], atol=1e-4, rtol=1e-4)
            assert_close(f"ink2_sconv_dynamic_tree.b{b_idx}.r{r}", td_got[r * w_dim:(r + 1) * w_dim], bd_ref[r * w_dim:(r + 1) * w_dim], atol=1e-4, rtol=1e-4)
    print("  PASS ink2_sconv_{static,dynamic} (+ parallel multiseq + save_state + tree)")

    # 6. ink2_kv_store_bf16 + ink2_gqa_rel_sink
    seq_len = 5
    kv_w = 8 * 128
    kv_pool = (ctypes.c_uint16 * (64 * 2 * kv_w))()
    pt_arr, pt_p = make_u32_buf([0])
    kv_blob, kv_blob_p = make_kv_view_blob(ctypes.addressof(kv_pool), pt_p, 1, 1, 1)
    k_b, k_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(seq_len * kv_w)])
    v_b, v_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(seq_len * kv_w)])
    sor_b, sor_p = make_u32_buf([0] * seq_len)
    rpos_b, rpos_p = make_u32_buf(list(range(seq_len)))
    ctx_b, ctx_p = make_u32_buf([seq_len])
    fns["ink2_kv_store_bf16"](seq_len, 1, 1, 0, kv_blob_p, k_p, v_p, sor_p, rpos_p, seq_len, kv_w)

    q_a_b, q_a_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(seq_len * 24 * 128)])
    rel_b, rel_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(seq_len * 24 * 16)])
    rel_ext = 3
    rp_vals = [rng.uniform(-0.5, 0.5) for _ in range(rel_ext * 16)]
    rp_b, rp_p = make_f32_buf(rp_vals)
    sink_b, sink_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_len * 24)])
    gate_b, gate_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_len * 24 * 128)])
    ao_a_b, ao_a_p = make_bf16_buf([0.0] * (seq_len * 24 * 128))
    qk_scale = 1.0 / math.sqrt(128.0)
    win = 4
    fns["ink2_gqa_rel_sink"](seq_len, 8, 1, 0, kv_blob_p, q_a_p, rel_p, rp_p, sink_p, gate_p, sor_p, ctx_p, rpos_p, ao_a_p, seq_len, win, rel_ext, qk_scale)
    qf, kf, vf = read_bf16_buf(q_a_b), read_bf16_buf(k_b), read_bf16_buf(v_b)
    relf, sinkf, gatef = read_bf16_buf(rel_b), read_bf16_buf(sink_b), read_bf16_buf(gate_b)
    exp_att = [0.0] * (seq_len * 24 * 128)
    for r in range(seq_len):
        lim = r + 1
        start = max(0, lim - win)
        for h in range(24):
            kvh = h // 3
            qv = qf[(r * 24 + h) * 128:(r * 24 + h + 1) * 128]
            rv = relf[(r * 24 + h) * 16:(r * 24 + h + 1) * 16]
            logits = []
            for p in range(start, lim):
                kv = kf[(p * 8 + kvh) * 128:(p * 8 + kvh + 1) * 128]
                sc = sum(qv[d] * kv[d] for d in range(128)) * qk_scale
                dist = r - p
                if dist < rel_ext:
                    sc += sum(rv[j] * rp_vals[dist * 16 + j] for j in range(16))
                logits.append(sc)
            logits.append(sinkf[r * 24 + h])
            probs = softmax(logits)[:-1]
            for d in range(128):
                o = sum(probs[i] * vf[((start + i) * 8 + kvh) * 128 + d] for i in range(len(probs)))
                g = gatef[(r * 24 + h) * 128 + d]
                exp_att[(r * 24 + h) * 128 + d] = o / (1.0 + math.exp(-g))
    assert_close("ink2_kv_store_bf16 + ink2_gqa_rel_sink", read_bf16_buf(ao_a_b), exp_att, atol=2e-2, rtol=2e-2)
    # 6b. ink2_gqa_rel_sink_splitk + reduce (seq_len=5 -> partial empty splits, SPLITS=32)
    sp_buf, sp_p = make_f32_buf([0.0] * (seq_len * 24 * 32 * 130))
    ao_sk_b, ao_sk_p = make_bf16_buf([0.0] * (seq_len * 24 * 128))
    fns["ink2_gqa_rel_sink_splitk"](seq_len, 8, 32, 0, kv_blob_p, q_a_p, rel_p, rp_p, sor_p, ctx_p, rpos_p, sp_p, seq_len, win, rel_ext, qk_scale)
    fns["ink2_gqa_rel_sink_reduce"](seq_len, 24, 1, 0, sp_p, sink_p, gate_p, ao_sk_p, seq_len)
    assert_close("ink2_gqa_rel_sink_splitk+reduce (short)", read_bf16_buf(ao_sk_b), exp_att, atol=2e-2, rtol=2e-2)

    # 6c. ink2_gqa_rel_sink_prefill + ink2_fa_prefill_tc (REAL hmma16816_bf16!) across 2 KV pages (ctx=70)!
    ao_pf_b, ao_pf_p = make_bf16_buf([0.0] * (seq_len * 24 * 128))
    fns["ink2_gqa_rel_sink_prefill"]((seq_len + 3) // 4, 8, 1, 0, kv_blob_p, q_a_p, rel_p, rp_p, sink_p, gate_p, sor_p, ctx_p, rpos_p, ao_pf_p, seq_len, win, rel_ext, qk_scale)
    assert_close("ink2_gqa_rel_sink_prefill (rows=5)", read_bf16_buf(ao_pf_b), exp_att, atol=2e-2, rtol=2e-2)

    seq_l2 = 70
    pt_arr2, pt_p2 = make_u32_buf([0, 1, 2, 0])
    kv_pool2_3p = (ctypes.c_uint16 * (3 * 64 * 2 * kv_w))()
    kv_blob2, kv_blob_p2 = make_kv_view_blob(ctypes.addressof(kv_pool2_3p), pt_p2, 2, 2, 3)
    k2_b, k2_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * kv_w)])
    v2_b, v2_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * kv_w)])
    sor2_b, sor2_p = make_u32_buf([0] * seq_l2)
    rpos2_b, rpos2_p = make_u32_buf(list(range(seq_l2)))
    ctx2_b, ctx2_p = make_u32_buf([seq_l2, 3])
    fns["ink2_kv_store_bf16"](seq_l2, 1, 1, 0, kv_blob_p2, k2_p, v2_p, sor2_p, rpos2_p, seq_l2, kv_w)
    q2_b, q2_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * 24 * 128)])
    rel2_b, rel2_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * 24 * 16)])
    sink2_b, sink2_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_l2 * 24)])
    gate2_b, gate2_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_l2 * 24 * 128)])
    rp2_b, rp2_p = make_f32_buf([rng.uniform(-0.3, 0.3) for _ in range(1024 * 16)])
    for label, w_sz in [("full", 0), ("sliding20", 20)]:
        ao2_ref_b, ao2_ref_p = make_bf16_buf([0.0] * (seq_l2 * 24 * 128))
        ao2_tc_b, ao2_tc_p = make_bf16_buf([0.0] * (seq_l2 * 24 * 128))
        fns["ink2_gqa_rel_sink"](seq_l2, 8, 1, 0, kv_blob_p2, q2_p, rel2_p, rp2_p, sink2_p, gate2_p, sor2_p, ctx2_p, rpos2_p, ao2_ref_p, seq_l2, w_sz, 1024, qk_scale)
        fns["ink2_fa_prefill_tc"](24, (seq_l2 + 63) // 64, 1, 0, kv_blob_p2, q2_p, rel2_p, rp2_p, sink2_p, gate2_p, sor2_p, ctx2_p, rpos2_p, ao2_tc_p, seq_l2, w_sz, 1024, qk_scale)
        assert_close(f"ink2_fa_prefill_tc (ctx=70 rel1024, {label})", read_bf16_buf(ao2_tc_b), read_bf16_buf(ao2_ref_b), atol=3e-2, rtol=3e-2)
    # Test splitk across 2 pages on last 2 rows
    sp2_buf, sp2_p = make_f32_buf([0.0] * (2 * 24 * 32 * 130))
    ao2_sk_b, ao2_sk_p = make_bf16_buf([0.0] * (2 * 24 * 128))
    ao2_sk_ref_b, ao2_sk_ref_p = make_bf16_buf([0.0] * (2 * 24 * 128))
    rpos_tail_b, rpos_tail_p = make_u32_buf([68, 69])
    sor_tail_b, sor_tail_p = make_u32_buf([0, 0])
    fns["ink2_gqa_rel_sink"](2, 8, 1, 0, kv_blob_p2, q2_p, rel2_p, rp_p, sink2_p, gate2_p, sor_tail_p, ctx2_p, rpos_tail_p, ao2_sk_ref_p, 2, 0, rel_ext, qk_scale)
    fns["ink2_gqa_rel_sink_splitk"](2, 8, 32, 0, kv_blob_p2, q2_p, rel2_p, rp_p, sor_tail_p, ctx2_p, rpos_tail_p, sp2_p, 2, 0, rel_ext, qk_scale)
    fns["ink2_gqa_rel_sink_reduce"](2, 24, 1, 0, sp2_p, sink2_p, gate2_p, ao2_sk_p, 2)
    assert_close("ink2_gqa_rel_sink_splitk+reduce (ctx=70 2-page)", read_bf16_buf(ao2_sk_b), read_bf16_buf(ao2_sk_ref_b), atol=2e-2, rtol=2e-2)
    # 6d. ink2_gqa_rel_sink_tree: prefix [0,1,2], branch A at slots [3,4], branch B at slots [5,6] (pos [3,4], fork=3, off=2)
    tkv_pool = (ctypes.c_uint16 * (64 * 2 * kv_w))()
    tkv_blob, tkv_blob_p = make_kv_view_blob(ctypes.addressof(tkv_pool), pt_p, 1, 1, 1)
    tk_b, tk_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(7 * kv_w)])
    tv_b, tv_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(7 * kv_w)])
    tsor7_b, tsor7_p = make_u32_buf([0] * 7)
    tslot7_b, tslot7_p = make_u32_buf([0, 1, 2, 3, 4, 5, 6])
    fns["ink2_kv_store_bf16"](7, 1, 1, 0, tkv_blob_p, tk_p, tv_p, tsor7_p, tslot7_p, 7, kv_w)
    tq_b, tq_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(2 * 24 * 128)])
    trel_b, trel_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(2 * 24 * 16)])
    tsink_b, tsink_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(2 * 24)])
    tgate_b, tgate_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(2 * 24 * 128)])
    tsor2_b, tsor2_p = make_u32_buf([0, 0])
    tctx_b, tctx_p = make_u32_buf([5])
    trpos2_b, trpos2_p = make_u32_buf([3, 4])
    tfk2_b, tfk2_p = make_u32_buf([3, 3])
    tsoff2_b, tsoff2_p = make_u32_buf([2, 2])
    tao_b, tao_p = make_bf16_buf([0.0] * (2 * 24 * 128))
    fns["ink2_gqa_rel_sink_tree"](2, 8, 1, 0, tkv_blob_p, tq_p, trel_p, rp_p, tsink_p, tgate_p, tsor2_p, tctx_p, trpos2_p, tfk2_p, tsoff2_p, tao_p, 2, win, rel_ext, qk_scale)
    # Compare against linear KV containing slots [0,1,2,5,6] at [0,1,2,3,4]
    tkf, tvf = read_bf16_buf(tk_b), read_bf16_buf(tv_b)
    lk_b, lk_p = make_bf16_buf([tkf[s * kv_w + i] for s in [0, 1, 2, 5, 6] for i in range(kv_w)])
    lv_b, lv_p = make_bf16_buf([tvf[s * kv_w + i] for s in [0, 1, 2, 5, 6] for i in range(kv_w)])
    lkv_pool = (ctypes.c_uint16 * (64 * 2 * kv_w))()
    lkv_blob, lkv_blob_p = make_kv_view_blob(ctypes.addressof(lkv_pool), pt_p, 1, 1, 1)
    fns["ink2_kv_store_bf16"](5, 1, 1, 0, lkv_blob_p, lk_p, lv_p, sor_p, rpos_p, 5, kv_w)
    lao_b, lao_p = make_bf16_buf([0.0] * (2 * 24 * 128))
    fns["ink2_gqa_rel_sink"](2, 8, 1, 0, lkv_blob_p, tq_p, trel_p, rp_p, tsink_p, tgate_p, tsor2_p, tctx_p, trpos2_p, lao_p, 2, win, rel_ext, qk_scale)
    assert_close("ink2_gqa_rel_sink_tree", read_bf16_buf(tao_b), read_bf16_buf(lao_b), atol=1e-4, rtol=1e-4)
    print("  PASS ink2_kv_store_bf16 + ink2_gqa_rel_sink (+ splitk32 2-page + tree + REAL hmma16816 ink2_fa_prefill_tc!)")

    # 7. ink2_moe_route_f32
    exps, tk, rscale = 128, 8, 8.0
    rl_b, rl_p = make_bf16_buf([rng.uniform(-3.0, 3.0) for _ in range(rows * exps)])
    rb_vals = [rng.uniform(-0.5, 0.5) for _ in range(exps)]
    rb_b, rb_p = make_f32_buf(rb_vals)
    ri_b, ri_p = make_u32_buf([0] * (rows * tk))
    rw_b, rw_p = make_f32_buf([0.0] * (rows * tk))
    fns["ink2_moe_route_f32"](rows, 1, 1, 0, rl_p, rb_p, ri_p, rw_p, rows, exps, tk, rscale)
    rlf = read_bf16_buf(rl_b)
    for r in range(rows):
        raw = [1.0 / (1.0 + math.exp(-rlf[r * exps + e])) for e in range(exps)]
        scored = [(raw[e] + rb_vals[e], e) for e in range(exps)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        top_idx = [e for _, e in scored[:tk]]
        top_raw = [raw[e] for e in top_idx]
        s = sum(top_raw) + 1e-20
        top_wt = [w / s * rscale for w in top_raw]
        assert list(ri_b)[r * tk:(r + 1) * tk] == top_idx, f"route idx mismatch row {r}"
        assert_close(f"ink2_moe_route_f32.wt[{r}]", list(rw_b)[r * tk:(r + 1) * tk], top_wt, atol=1e-4, rtol=1e-4)
    print("  PASS ink2_moe_route_f32")

    # 8. ink2_softcap_swiglu_bf16 + ink2_add_f32_bf16 + ink2_bf16_to_f32
    g_b, g_p = make_bf16_buf([rng.uniform(-10.0, 10.0) for _ in range(256)])
    u_b, u_p = make_bf16_buf([rng.uniform(-40.0, 40.0) for _ in range(256)])
    sg_b, sg_p = make_bf16_buf([0.0] * 256)
    fns["ink2_softcap_swiglu_bf16"](1, 1, 1, 0, g_p, u_p, sg_p, 256, 4.0, 25.0)
    gf, uf = read_bf16_buf(g_b), read_bf16_buf(u_b)
    exp_sw = [4.0 * math.tanh(gf[i] / 4.0) / (1.0 + math.exp(-gf[i])) * 25.0 * math.tanh(uf[i] / 25.0) for i in range(256)]
    assert_close("ink2_softcap_swiglu_bf16", read_bf16_buf(sg_b), exp_sw, atol=3e-2, rtol=2e-2)

    a_b, a_p = make_f32_buf([rng.uniform(-2.0, 2.0) for _ in range(256)])
    add_b, add_p = make_f32_buf([0.0] * 256)
    fns["ink2_add_f32_bf16"](1, 1, 1, 0, a_p, g_p, add_p, 256)
    assert_close("ink2_add_f32_bf16", list(add_b), [a_b[i] + gf[i] for i in range(256)], atol=1e-5, rtol=1e-5)

    f_b, f_p = make_f32_buf([0.0] * 256)
    fns["ink2_bf16_to_f32"](1, 1, 1, 0, g_p, f_p, 256)
    assert_close("ink2_bf16_to_f32", list(f_b), gf, atol=1e-6, rtol=1e-6)
    cp_b, cp_p = make_f32_buf([0.0] * 256)
    fns["ink2_copy_f32"](1, 1, 1, 0, f_p, cp_p, 256)
    assert_close("ink2_copy_f32", list(cp_b), gf, atol=1e-6, rtol=1e-6)
    print("  PASS ink2_softcap_swiglu_bf16 + ink2_add_f32_bf16 + ink2_bf16_to_f32 + ink2_copy_f32")

    # 9. ink2_moe_nvfp4_w1w3 + ink2_moe_nvfp4_w2_acc
    m_rows, m_exps, m_tk, m_h, m_i = 2, 4, 2, 64, 32
    def rand_nvfp4(n_exp, out_d, in_d):
        gs = [rng.uniform(0.05, 0.25) for _ in range(n_exp)]
        n_b = in_d // 16
        w_bytes = [rng.randrange(256) for _ in range(n_exp * out_d * (in_d // 2))]
        sc_bytes = [f32_to_e4m3_u8(rng.uniform(0.125, 4.0)) for _ in range(n_exp * out_d * n_b)]
        blob = list(struct.pack(f"<{n_exp}f", *gs)) + sc_bytes
        wb, wp = make_u8_buf(w_bytes)
        sb, sp = make_u8_buf(blob)
        return (wb, wp, sb, sp, gs, w_bytes, sc_bytes)

    def nvfp4_matvec(gs, w_bytes, sc_bytes, exp_id, out_d, in_d, x_vec):
        n_b = in_d // 16
        rb = in_d // 2
        g = gs[exp_id]
        out = []
        for o in range(out_d):
            row = exp_id * out_d + o
            acc = 0.0
            for b in range(n_b):
                sc = e4m3_u8_to_f32(sc_bytes[row * n_b + b]) * g
                dot = 0.0
                for j in range(8):
                    byte = w_bytes[row * rb + b * 8 + j]
                    dot += FP4_LUT[byte & 0xF] * x_vec[b * 16 + j * 2]
                    dot += FP4_LUT[(byte >> 4) & 0xF] * x_vec[b * 16 + j * 2 + 1]
                acc += dot * sc
            out.append(acc)
        return out

    w1 = rand_nvfp4(m_exps, m_i, m_h)
    w3 = rand_nvfp4(m_exps, m_i, m_h)
    w2 = rand_nvfp4(m_exps, m_h, m_i)
    act_b, act_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(m_rows * m_h)])
    ridx = [0, 3, 2, 1]
    rwt = [5.0, 3.0, 2.5, 5.5]
    ridx_b, ridx_p = make_u32_buf(ridx)
    rwt_b, rwt_p = make_f32_buf(rwt)
    inter_b, inter_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_i))
    moe_o_b, moe_o_p = make_bf16_buf([0.0] * (m_rows * m_h))

    fns["ink2_moe_nvfp4_w1w3"](m_rows * m_tk, (m_i + 31) // 32, 1, 0, w1[1], w1[3], w3[1], w3[3], act_p, ridx_p, inter_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
    actf = read_bf16_buf(act_b)
    exp_inter = []
    for r in range(m_rows):
        xv = actf[r * m_h:(r + 1) * m_h]
        for k in range(m_tk):
            e = ridx[r * m_tk + k]
            gv = nvfp4_matvec(w1[4], w1[5], w1[6], e, m_i, m_h, xv)
            uv = nvfp4_matvec(w3[4], w3[5], w3[6], e, m_i, m_h, xv)
            for j in range(m_i):
                g, u = gv[j], uv[j]
                exp_inter.append(4.0 * math.tanh(g / 4.0) / (1.0 + math.exp(-g)) * 25.0 * math.tanh(u / 25.0))
    assert_close("ink2_moe_nvfp4_w1w3", read_bf16_buf(inter_b), exp_inter, atol=3e-2, rtol=2e-2)

    fns["ink2_moe_nvfp4_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, w2[1], w2[3], inter_p, ridx_p, rwt_p, moe_o_p, m_rows, m_exps, m_tk, m_h, m_i)
    interf = read_bf16_buf(inter_b)
    exp_moe = []
    for r in range(m_rows):
        acc = [0.0] * m_h
        for k in range(m_tk):
            slot = r * m_tk + k
            e = ridx[slot]
            w = rwt[slot]
            yv = nvfp4_matvec(w2[4], w2[5], w2[6], e, m_h, m_i, interf[slot * m_i:(slot + 1) * m_i])
            for c in range(m_h):
                acc[c] += yv[c] * w
        exp_moe.extend(acc)
    assert_close("ink2_moe_nvfp4_w2_acc", read_bf16_buf(moe_o_b), exp_moe, atol=3e-2, rtol=2e-2)
    print("  PASS ink2_moe_nvfp4_w1w3 + ink2_moe_nvfp4_w2_acc")

    # 10. ink2_moe_mxfp8_w1w3 + ink2_moe_mxfp8_w2_acc (UE8M0 block=32 + FP8 E4M3!)
    def rand_mxfp8(n_exp, out_d, in_d):
        n_b = in_d // 32
        w_bytes = [f32_to_e4m3_u8(rng.uniform(-4.0, 4.0)) for _ in range(n_exp * out_d * in_d)]
        sc_bytes = [rng.choice([124, 125, 126, 127, 128]) for _ in range(n_exp * out_d * n_b)]
        wb, wp = make_u8_buf(w_bytes)
        sb, sp = make_u8_buf(sc_bytes)
        return (wb, wp, sb, sp, w_bytes, sc_bytes)

    def mxfp8_matvec(w_bytes, sc_bytes, exp_id, out_d, in_d, x_vec):
        n_b = in_d // 32
        out = []
        for o in range(out_d):
            row = exp_id * out_d + o
            acc = 0.0
            for b in range(n_b):
                sc = math.ldexp(1.0, sc_bytes[row * n_b + b] - 127)
                dot = sum(e4m3_u8_to_f32(w_bytes[row * in_d + b * 32 + j]) * x_vec[b * 32 + j] for j in range(32))
                acc += dot * sc
            out.append(acc)
        return out

    mw1 = rand_mxfp8(m_exps, m_i, m_h)
    mw3 = rand_mxfp8(m_exps, m_i, m_h)
    mw2 = rand_mxfp8(m_exps, m_h, m_i)
    m_inter_b, m_inter_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_i))
    m_moe_b, m_moe_p = make_bf16_buf([0.0] * (m_rows * m_h))
    fns["ink2_moe_mxfp8_w1w3"](m_rows * m_tk, (m_i + 31) // 32, 1, 0, mw1[1], mw1[3], mw3[1], mw3[3], act_p, ridx_p, m_inter_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
    exp_mi = []
    for r in range(m_rows):
        xv = actf[r * m_h:(r + 1) * m_h]
        for k in range(m_tk):
            e = ridx[r * m_tk + k]
            gv = mxfp8_matvec(mw1[4], mw1[5], e, m_i, m_h, xv)
            uv = mxfp8_matvec(mw3[4], mw3[5], e, m_i, m_h, xv)
            for j in range(m_i):
                g, u = gv[j], uv[j]
                exp_mi.append(4.0 * math.tanh(g / 4.0) / (1.0 + math.exp(-g)) * 25.0 * math.tanh(u / 25.0))
    assert_close("ink2_moe_mxfp8_w1w3", read_bf16_buf(m_inter_b), exp_mi, atol=3e-2, rtol=2e-2)

    fns["ink2_moe_mxfp8_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, mw2[1], mw2[3], m_inter_p, ridx_p, rwt_p, m_moe_p, m_rows, m_exps, m_tk, m_h, m_i)
    minterf = read_bf16_buf(m_inter_b)
    exp_mm2 = []
    for r in range(m_rows):
        acc = [0.0] * m_h
        for k in range(m_tk):
            slot = r * m_tk + k
            e = ridx[slot]
            w = rwt[slot]
            yv = mxfp8_matvec(mw2[4], mw2[5], e, m_h, m_i, minterf[slot * m_i:(slot + 1) * m_i])
            for c in range(m_h):
                acc[c] += yv[c] * w
        exp_mm2.extend(acc)
    assert_close("ink2_moe_mxfp8_w2_acc", read_bf16_buf(m_moe_b), exp_mm2, atol=3e-2, rtol=2e-2)
    print("  PASS ink2_moe_mxfp8_w1w3 + ink2_moe_mxfp8_w2_acc")

    # 11. Grouped Tensor Core MMA MoE (all 12 kernels: NVFP4 + MXFP8, w1w3 + w2, m16 + m32 + m64!)
    g_cnt, g_k, g_n = 3, 128, 128
    # Group row counts: grp0=0 (empty), grp1=5 (partial <16), grp2=70 (multi-tile >64!)
    grp_offs = [0, 0, 5, 75]
    packed_rows = grp_offs[-1]
    src_tokens = [rng.randrange(20) for _ in range(packed_rows)]
    grp_offs_b, grp_offs_p = make_u32_buf(grp_offs)
    src_tok_b, src_tok_p = make_u32_buf(src_tokens)
    mma_act_b, mma_act_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(20 * g_k)])
    mma_actf = read_bf16_buf(mma_act_b)

    # 11a. NVFP4 MMA (m16, m32, m64)
    nw1 = rand_nvfp4(g_cnt, g_n, g_k)
    nw3 = rand_nvfp4(g_cnt, g_n, g_k)
    nw2 = rand_nvfp4(g_cnt, g_n, g_k)
    exp_n_w1w3 = []
    for g in range(g_cnt):
        for pk in range(grp_offs[g], grp_offs[g + 1]):
            xv = mma_actf[src_tokens[pk] * g_k:(src_tokens[pk] + 1) * g_k]
            gv = nvfp4_matvec(nw1[4], nw1[5], nw1[6], g, g_n, g_k, xv)
            uv = nvfp4_matvec(nw3[4], nw3[5], nw3[6], g, g_n, g_k, xv)
            for j in range(g_n):
                exp_n_w1w3.append(4.0 * math.tanh(gv[j] / 4.0) / (1.0 + math.exp(-gv[j])) * 25.0 * math.tanh(uv[j] / 25.0))
    for kname in ("ink2_moe_nvfp4_mma_w1w3_m16", "ink2_moe_nvfp4_mma_w1w3_m32", "ink2_moe_nvfp4_mma_w1w3_m64"):
        out_b, out_p = make_bf16_buf([0.0] * (packed_rows * g_n))
        fns[kname](g_cnt * (g_n // 64), 1, 1, 0, nw1[1], nw1[3], nw3[1], nw3[3], mma_act_p, out_p, grp_offs_p, src_tok_p, g_cnt, g_k, g_n, 4.0, 25.0)
        assert_close(kname, read_bf16_buf(out_b), exp_n_w1w3, atol=6e-2, rtol=3e-2)
    inter_pk_b, inter_pk_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(packed_rows * g_k)])
    inter_pkf = read_bf16_buf(inter_pk_b)
    exp_n_w2 = []
    for g in range(g_cnt):
        for pk in range(grp_offs[g], grp_offs[g + 1]):
            xv = inter_pkf[pk * g_k:(pk + 1) * g_k]
            exp_n_w2.extend(nvfp4_matvec(nw2[4], nw2[5], nw2[6], g, g_n, g_k, xv))
    for kname in ("ink2_moe_nvfp4_mma_w2_m16", "ink2_moe_nvfp4_mma_w2_m32", "ink2_moe_nvfp4_mma_w2_m64"):
        out_b, out_p = make_bf16_buf([0.0] * (packed_rows * g_n))
        fns[kname](g_cnt * (g_n // 128), 1, 1, 0, nw2[1], nw2[3], nw2[1], nw2[3], inter_pk_p, out_p, grp_offs_p, src_tok_p, g_cnt, g_k, g_n, 0.0, 0.0)
        assert_close(kname, read_bf16_buf(out_b), exp_n_w2, atol=6e-2, rtol=3e-2)
    print("  PASS ink2_moe_nvfp4_mma_{w1w3,w2}_{m16,m32,m64} (REAL hmma16816_bf16!)")

    # 11b. MXFP8 MMA (m16, m32, m64)
    xw1 = rand_mxfp8(g_cnt, g_n, g_k)
    xw3 = rand_mxfp8(g_cnt, g_n, g_k)
    xw2 = rand_mxfp8(g_cnt, g_n, g_k)
    exp_x_w1w3 = []
    for g in range(g_cnt):
        for pk in range(grp_offs[g], grp_offs[g + 1]):
            xv = mma_actf[src_tokens[pk] * g_k:(src_tokens[pk] + 1) * g_k]
            gv = mxfp8_matvec(xw1[4], xw1[5], g, g_n, g_k, xv)
            uv = mxfp8_matvec(xw3[4], xw3[5], g, g_n, g_k, xv)
            for j in range(g_n):
                exp_x_w1w3.append(4.0 * math.tanh(gv[j] / 4.0) / (1.0 + math.exp(-gv[j])) * 25.0 * math.tanh(uv[j] / 25.0))
    for kname in ("ink2_moe_mxfp8_mma_w1w3_m16", "ink2_moe_mxfp8_mma_w1w3_m32", "ink2_moe_mxfp8_mma_w1w3_m64"):
        out_b, out_p = make_bf16_buf([0.0] * (packed_rows * g_n))
        fns[kname](g_cnt * (g_n // 64), 1, 1, 0, xw1[1], xw1[3], xw3[1], xw3[3], mma_act_p, out_p, grp_offs_p, src_tok_p, g_cnt, g_k, g_n, 4.0, 25.0)
        assert_close(kname, read_bf16_buf(out_b), exp_x_w1w3, atol=6e-2, rtol=3e-2)
    exp_x_w2 = []
    for g in range(g_cnt):
        for pk in range(grp_offs[g], grp_offs[g + 1]):
            xv = inter_pkf[pk * g_k:(pk + 1) * g_k]
            exp_x_w2.extend(mxfp8_matvec(xw2[4], xw2[5], g, g_n, g_k, xv))
    for kname in ("ink2_moe_mxfp8_mma_w2_m16", "ink2_moe_mxfp8_mma_w2_m32", "ink2_moe_mxfp8_mma_w2_m64"):
        out_b, out_p = make_bf16_buf([0.0] * (packed_rows * g_n))
        fns[kname](g_cnt * (g_n // 128), 1, 1, 0, xw2[1], xw2[3], xw2[1], xw2[3], inter_pk_p, out_p, grp_offs_p, src_tok_p, g_cnt, g_k, g_n, 0.0, 0.0)
        assert_close(kname, read_bf16_buf(out_b), exp_x_w2, atol=6e-2, rtol=3e-2)
    print("  PASS ink2_moe_mxfp8_mma_{w1w3,w2}_{m16,m32,m64} (REAL hmma16816_bf16!)")

    # 12. Inkling-2-Small TP16 extensions: 8-block AttnRes (total_s=9), kv1 attention (3Q/1KV), e384 EP router, and 0xFFFFFFFF MoE guards
    nb8, nq3 = 8, 3
    bs8_vals = [rng.uniform(-2.0, 2.0) for _ in range(nb8 * rows * hidden)]
    pt8_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    q3_vals = [rng.uniform(-1.0, 1.0) for _ in range(nq3 * hidden)]
    bs8_b, bs8_p = make_f32_buf(bs8_vals)
    pt8_b, pt8_p = make_f32_buf(pt8_vals)
    q3_b, q3_p = make_f32_buf(q3_vals)
    ao8_b, ao8_p = make_f32_buf([0.0] * (nq3 * rows * hidden))
    fns["ink2_attn_res_f32"](rows, 1, 1, 0, bs8_p, pt8_p, q3_p, ao8_p, rows, rows, hidden, nb8, nq3, eps, inv_sqrt_h)
    for r in range(rows):
        sts = [rmsnorm_vec(bs8_vals[(b * rows + r) * hidden:(b * rows + r + 1) * hidden], eps) for b in range(nb8)]
        sts.append(rmsnorm_vec(pt8_vals[r * hidden:(r + 1) * hidden], eps))
        for q in range(nq3):
            qv = q3_vals[q * hidden:(q + 1) * hidden]
            wts = softmax([sum(qv[c] * st[c] for c in range(hidden)) * inv_sqrt_h for st in sts])
            exp_q = [sum(wts[b] * sts[b][c] for b in range(nb8 + 1)) for c in range(hidden)]
            off = (q * rows + r) * hidden
            assert_close(f"ink2_attn_res_f32.8block[r={r},q={q}]", list(ao8_b)[off:off + hidden], exp_q, atol=1e-4, rtol=1e-4)

    # 12b. kv1 attention (3 Q heads, 1 KV head, 512-byte slot) across 2 pages (ctx=70)
    kv1_w = 128
    kv1_pool = (ctypes.c_uint16 * (3 * 64 * 2 * kv1_w))()
    kv1_blob, kv1_blob_p = make_kv_view_blob(ctypes.addressof(kv1_pool), pt_p2, 2, 2, 3)
    k1_b, k1_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * kv1_w)])
    v1_b, v1_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * kv1_w)])
    fns["ink2_kv_store_bf16"](seq_l2, 1, 1, 0, kv1_blob_p, k1_p, v1_p, sor2_p, rpos2_p, seq_l2, kv1_w)
    q1_b, q1_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * 3 * 128)])
    rel1_b, rel1_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(seq_l2 * 3 * 16)])
    sink1_b, sink1_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_l2 * 3)])
    gate1_b, gate1_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(seq_l2 * 3 * 128)])
    ao1_ref_b, ao1_ref_p = make_bf16_buf([0.0] * (seq_l2 * 3 * 128))
    ao1_tc_b, ao1_tc_p = make_bf16_buf([0.0] * (seq_l2 * 3 * 128))
    ao1_pf_b, ao1_pf_p = make_bf16_buf([0.0] * (seq_l2 * 3 * 128))
    fns["ink2_kv1_gqa_rel_sink"](seq_l2, 1, 1, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sink1_p, gate1_p, sor2_p, ctx2_p, rpos2_p, ao1_ref_p, seq_l2, 20, 1024, qk_scale)
    fns["ink2_kv1_fa_prefill_tc"](3, (seq_l2 + 63) // 64, 1, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sink1_p, gate1_p, sor2_p, ctx2_p, rpos2_p, ao1_tc_p, seq_l2, 20, 1024, qk_scale)
    fns["ink2_kv1_gqa_rel_sink_prefill"]((seq_l2 + 3) // 4, 1, 1, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sink1_p, gate1_p, sor2_p, ctx2_p, rpos2_p, ao1_pf_p, seq_l2, 20, 1024, qk_scale)
    assert_close("ink2_kv1_fa_prefill_tc (ctx=70)", read_bf16_buf(ao1_tc_b), read_bf16_buf(ao1_ref_b), atol=3e-2, rtol=3e-2)
    assert_close("ink2_kv1_gqa_rel_sink_prefill (ctx=70)", read_bf16_buf(ao1_pf_b), read_bf16_buf(ao1_ref_b), atol=2e-2, rtol=2e-2)
    sp1_buf, sp1_p = make_f32_buf([0.0] * (2 * 3 * 32 * 130))
    ao1_sk_b, ao1_sk_p = make_bf16_buf([0.0] * (2 * 3 * 128))
    ao1_sk_ref_b, ao1_sk_ref_p = make_bf16_buf([0.0] * (2 * 3 * 128))
    fns["ink2_kv1_gqa_rel_sink"](2, 1, 1, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sink1_p, gate1_p, sor_tail_p, ctx2_p, rpos_tail_p, ao1_sk_ref_p, 2, 0, 1024, qk_scale)
    fns["ink2_kv1_gqa_rel_sink_splitk"](2, 1, 32, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sor_tail_p, ctx2_p, rpos_tail_p, sp1_p, 2, 0, 1024, qk_scale)
    fns["ink2_kv1_gqa_rel_sink_reduce"](2, 3, 1, 0, sp1_p, sink1_p, gate1_p, ao1_sk_p, 2)
    assert_close("ink2_kv1_gqa_rel_sink_splitk+reduce", read_bf16_buf(ao1_sk_b), read_bf16_buf(ao1_sk_ref_b), atol=2e-2, rtol=2e-2)
    ao1_tr_b, ao1_tr_p = make_bf16_buf([0.0] * (2 * 3 * 128))
    fk0_b, fk0_p = make_u32_buf([70, 70])
    so0_b, so0_p = make_u32_buf([0, 0])
    fns["ink2_kv1_gqa_rel_sink_tree"](2, 1, 1, 0, kv1_blob_p, q1_p, rel1_p, rp2_p, sink1_p, gate1_p, sor_tail_p, ctx2_p, rpos_tail_p, fk0_p, so0_p, ao1_tr_p, 2, 0, 1024, qk_scale)
    assert_close("ink2_kv1_gqa_rel_sink_tree", read_bf16_buf(ao1_tr_b), read_bf16_buf(ao1_sk_ref_b), atol=2e-2, rtol=2e-2)

    # 12c. ink2_moe_route_e384_ep_f32 (384 experts, EP rank 5: experts 120..143) + EP-filtered 0xFFFFFFFF w1w3/w2_acc
    exps384, first_e, loc_e = 384, 120, 24
    rl384_b, rl384_p = make_bf16_buf([rng.uniform(-3.0, 3.0) for _ in range(rows * exps384)])
    rb384_vals = [rng.uniform(-0.5, 0.5) for _ in range(exps384)]
    rb384_b, rb384_p = make_f32_buf(rb384_vals)
    ri384_b, ri384_p = make_u32_buf([0] * (rows * tk))
    rw384_b, rw384_p = make_f32_buf([0.0] * (rows * tk))
    fns["ink2_moe_route_e384_ep_f32"](rows, 1, 1, 0, rl384_p, rb384_p, ri384_p, rw384_p, rows, exps384, tk, rscale, first_e, loc_e)
    rl384f = read_bf16_buf(rl384_b)
    for r in range(rows):
        raw = [1.0 / (1.0 + math.exp(-rl384f[r * exps384 + e])) for e in range(exps384)]
        scored = sorted([(raw[e] + rb384_vals[e], e) for e in range(exps384)], key=lambda x: (-x[0], x[1]))
        top_g = [e for _, e in scored[:tk]]
        top_ep = [e - first_e if first_e <= e < first_e + loc_e else 0xFFFFFFFF for e in top_g]
        top_raw = [raw[e] for e in top_g]
        s = sum(top_raw) + 1e-20
        top_wt = [w / s * rscale for w in top_raw]
        assert list(ri384_b)[r * tk:(r + 1) * tk] == top_ep, f"e384 ep route idx mismatch row {r}"
        assert_close(f"ink2_moe_route_e384_ep_f32.wt[{r}]", list(rw384_b)[r * tk:(r + 1) * tk], top_wt, atol=1e-4, rtol=1e-4)

    ep_idx = [0xFFFFFFFF, 3, 0xFFFFFFFF, 0xFFFFFFFF]
    ep_idx_b, ep_idx_p = make_u32_buf(ep_idx)
    ep_i_b, ep_i_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_i))
    ep_o_b, ep_o_p = make_bf16_buf([0.0] * (m_rows * m_h))
    fns["ink2_moe_nvfp4_w1w3"](m_rows * m_tk, (m_i + 31) // 32, 1, 0, w1[1], w1[3], w3[1], w3[3], act_p, ep_idx_p, ep_i_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
    fns["ink2_moe_nvfp4_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, w2[1], w2[3], ep_i_p, ep_idx_p, rwt_p, ep_o_p, m_rows, m_exps, m_tk, m_h, m_i)
    got_ep = read_bf16_buf(ep_o_b)
    assert all(v == 0.0 for v in got_ep[m_h:]), "row 1 with all 0xFFFFFFFF experts must output exact zeros"
    ep_mi_b, ep_mi_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_i))
    ep_mo_b, ep_mo_p = make_bf16_buf([0.0] * (m_rows * m_h))
    fns["ink2_moe_mxfp8_w1w3"](m_rows * m_tk, (m_i + 31) // 32, 1, 0, mw1[1], mw1[3], mw3[1], mw3[3], act_p, ep_idx_p, ep_mi_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
    fns["ink2_moe_mxfp8_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, mw2[1], mw2[3], ep_mi_p, ep_idx_p, rwt_p, ep_mo_p, m_rows, m_exps, m_tk, m_h, m_i)
    got_ep_mx = read_bf16_buf(ep_mo_b)
    assert all(v == 0.0 for v in got_ep_mx[m_h:]), "mxfp8 row 1 with all 0xFFFFFFFF experts must output exact zeros"
    print("  PASS Inkling-2-Small TP16 (8-block AttnRes, kv1 attention+FA2-TC+SplitK+Tree, e384 EP route, 0xFFFFFFFF MoE guards)")
    print("ALL 49 Inkling-2 skl2 kernels (Mini TP1 + Small TP16 NVFP4/MXFP8) CPU-VERIFIED!")


if __name__ == "__main__":
    main()
