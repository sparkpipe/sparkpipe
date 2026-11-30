#!/usr/bin/env python3
import ctypes
import math
import pathlib
import random
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "skl2" / "compiler" / "skl2c"))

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
        "ink2_gqa_rel_sink",
        "ink2_moe_route_f32",
        "ink2_softcap_swiglu_bf16",
        "ink2_add_f32_bf16",
        "ink2_bf16_to_f32",
        "ink2_kv_store_bf16",
        "ink2_moe_nvfp4_w1w3",
        "ink2_moe_nvfp4_w2_acc",
        "ink2_moe_mxfp8_w1w3",
        "ink2_moe_mxfp8_w2_acc",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/inkling2.skl2", all_kernels)])
    assert len(fns) == 19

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
    print("  PASS ink2_sconv_{static,dynamic}")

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
    print("  PASS ink2_kv_store_bf16 + ink2_gqa_rel_sink (sliding + rel_bias + sink + gate)")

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
    print("  PASS ink2_softcap_swiglu_bf16 + ink2_add_f32_bf16 + ink2_bf16_to_f32")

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

    fns["ink2_moe_nvfp4_w1w3"](m_rows * m_tk, (m_i + 7) // 8, 1, 0, w1[1], w1[3], w3[1], w3[3], act_p, ridx_p, inter_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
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

    fns["ink2_moe_nvfp4_w2_acc"](m_rows, (m_h + 7) // 8, 1, 0, w2[1], w2[3], inter_p, ridx_p, rwt_p, moe_o_p, m_rows, m_exps, m_tk, m_h, m_i)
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
    fns["ink2_moe_mxfp8_w1w3"](m_rows * m_tk, (m_i + 7) // 8, 1, 0, mw1[1], mw1[3], mw3[1], mw3[3], act_p, ridx_p, m_inter_p, m_rows, m_exps, m_tk, m_h, m_i, 4.0, 25.0)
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

    fns["ink2_moe_mxfp8_w2_acc"](m_rows, (m_h + 7) // 8, 1, 0, mw2[1], mw2[3], m_inter_p, ridx_p, rwt_p, m_moe_p, m_rows, m_exps, m_tk, m_h, m_i)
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
    print("ALL 19 Inkling-2 skl2 kernels (NVFP4 + MXFP8) CPU-VERIFIED!")


if __name__ == "__main__":
    main()
