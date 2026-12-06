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


def rbf16(x):
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def re4m3(x):
    return e4m3_u8_to_f32(f32_to_e4m3_u8(max(-448.0, min(448.0, x))))


def sigmoid(x):
    return 0.0 if x < -88.0 else 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def clamped_swiglu(g, u, limit=7.0):
    return min(silu(g), limit) * max(-limit, min(limit, u))


def zc_rmsnorm(xs, ws, eps=1e-5, round_in=False):
    vals = [rbf16(v) if round_in else v for v in xs]
    inv = 1.0 / math.sqrt(sum(v * v for v in vals) / len(vals) + eps)
    return [rbf16((vals[i] * inv) * (ws[i] + 1.0)) for i in range(len(vals))]


def layernorm_vec(xs, ws, bs, eps=1e-5):
    n = len(xs)
    mean = sum(xs) / n
    var = max(0.0, sum(v * v for v in xs) / n - mean * mean)
    rstd = 1.0 / math.sqrt(var + eps)
    return [rbf16((xs[i] - mean) * rstd * ws[i] + bs[i]) for i in range(n)]


def neox_rope(vec, pos, inv_freq, rotary_half):
    out = list(vec)
    for d in range(rotary_half):
        ang = float(pos) * inv_freq[d]
        cs = rbf16(math.cos(ang))
        sn = rbf16(math.sin(ang))
        v0, v1 = vec[d], vec[d + rotary_half]
        out[d] = rbf16(v0 * cs - v1 * sn)
        out[d + rotary_half] = rbf16(v0 * sn + v1 * cs)
    return out


def softmax(vals):
    mx = max(vals)
    ex = [math.exp(v - mx) for v in vals]
    s = sum(ex)
    return [v / s for v in ex]


def make_kv_view_blob(base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages):
    raw = struct.pack("<QQIIIIQIIII", base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages, 0, 0, 1, 0, 1, 0)
    assert len(raw) == 56
    buf = (ctypes.c_uint8 * 56).from_buffer_copy(raw)
    return buf, ctypes.addressof(buf)


def main():
    rng = random.Random(20261203)
    all_kernels = [
        "step5_bf16_to_f32",
        "step5_add_f32_bf16",
        "step5_add_bf16_bf16",
        "step5_clamped_swiglu_bf16",
        "step5_rmsnorm_f32_to_bf16",
        "step5_add_rmsnorm_f32_to_bf16",
        "step5_mtp_norm_concat_bf16",
        "step5_qknorm_rope_192",
        "step5_kv_store_192",
        "step5_kv_ring_store_192",
        "step5_headwise_gate_192",
        "step5_swa_attn_192",
        "step5_ring_swa_attn_192",
        "step5_csa_sparse_attn_192",
        "step5_indexer_q_norm_rope",
        "step5_indexer_k_ln_rope",
        "step5_csa_compress_regions",
        "step5_csa_tail_update",
        "step5_indexer_score_regions",
        "step5_indexer_topk_regions",
        "step5_moe_route_f32",
        "step5_moe_fp8_b128_w1w3",
        "step5_moe_bf16_w1w3",
        "step5_moe_fp8_b128_w2_acc",
        "step5_moe_bf16_w2_acc",
        "step5_embed_gather_shard",
        "step5_argmax_f32",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/step5.skl2", all_kernels)])
    assert len(fns) == 27

    # 1. Elementwise ops + clamped SwiGLU (limit=7.0)
    cnt = 512
    a_bf, a_p = make_bf16_buf([rng.uniform(-12.0, 12.0) for _ in range(cnt)])
    b_bf, b_p = make_bf16_buf([rng.uniform(-12.0, 12.0) for _ in range(cnt)])
    f_out, f_out_p = make_f32_buf([0.0] * cnt)
    fns["step5_bf16_to_f32"]((cnt // 4 + 255) // 256, 1, 1, 0, a_p, f_out_p, cnt)
    af = read_bf16_buf(a_bf)
    bf = read_bf16_buf(b_bf)
    assert_close("step5_bf16_to_f32", list(f_out), af, atol=1e-6, rtol=1e-6)

    f_add, f_add_p = make_f32_buf([0.0] * cnt)
    fns["step5_add_f32_bf16"]((cnt // 4 + 255) // 256, 1, 1, 0, f_out_p, b_p, f_add_p, cnt)
    assert_close("step5_add_f32_bf16", list(f_add), [af[i] + bf[i] for i in range(cnt)], atol=1e-5, rtol=1e-5)

    bf_add, bf_add_p = make_bf16_buf([0.0] * cnt)
    fns["step5_add_bf16_bf16"]((cnt // 4 + 255) // 256, 1, 1, 0, a_p, b_p, bf_add_p, cnt)
    assert_close("step5_add_bf16_bf16", read_bf16_buf(bf_add), [rbf16(af[i] + bf[i]) for i in range(cnt)], atol=1e-5, rtol=1e-5)

    sw_out, sw_out_p = make_bf16_buf([0.0] * cnt)
    fns["step5_clamped_swiglu_bf16"]((cnt + 255) // 256, 1, 1, 0, a_p, b_p, sw_out_p, cnt, 7.0)
    exp_sw = [rbf16(clamped_swiglu(af[i], bf[i], 7.0)) for i in range(cnt)]
    assert_close("step5_clamped_swiglu_bf16", read_bf16_buf(sw_out), exp_sw, atol=2e-2, rtol=2e-2)
    print("  PASS step5_{bf16_to_f32,add_f32_bf16,add_bf16_bf16,clamped_swiglu_bf16}")

    # 2. Zero-centered RMSNorm (round_in=0, round_in=1, fused add, MTP norm-concat)
    rows, hidden, eps = 3, 256, 1e-5
    x_f32_vals = [rng.uniform(-3.0, 3.0) for _ in range(rows * hidden)]
    add_bf_vals = [rng.uniform(-1.0, 1.0) for _ in range(rows * hidden)]
    w_f32_vals = [rng.uniform(-0.3, 0.3) for _ in range(hidden)]
    w2_f32_vals = [rng.uniform(-0.3, 0.3) for _ in range(hidden)]
    x_f32, x_f32_p = make_f32_buf(x_f32_vals)
    add_bf, add_bf_p = make_bf16_buf(add_bf_vals)
    w_f32, w_f32_p = make_f32_buf(w_f32_vals)
    w2_f32, w2_f32_p = make_f32_buf(w2_f32_vals)
    n_out, n_out_p = make_bf16_buf([0.0] * (rows * hidden))

    for round_in in (0, 1):
        fns["step5_rmsnorm_f32_to_bf16"](rows, 1, 1, 0, x_f32_p, w_f32_p, n_out_p, rows, hidden, eps, round_in)
        exp_n = []
        for r in range(rows):
            exp_n.extend(zc_rmsnorm(x_f32_vals[r * hidden:(r + 1) * hidden], w_f32_vals, eps, round_in=bool(round_in)))
        assert_close(f"step5_rmsnorm_f32_to_bf16(round_in={round_in})", read_bf16_buf(n_out), exp_n, atol=2e-2, rtol=2e-2)

    res_out, res_out_p = make_f32_buf([0.0] * (rows * hidden))
    fns["step5_add_rmsnorm_f32_to_bf16"](rows, 1, 1, 0, x_f32_p, add_bf_p, w_f32_p, res_out_p, n_out_p, rows, hidden, eps)
    add_bf_f = read_bf16_buf(add_bf)
    exp_res = [x_f32_vals[i] + add_bf_f[i] for i in range(rows * hidden)]
    exp_an = []
    for r in range(rows):
        exp_an.extend(zc_rmsnorm(exp_res[r * hidden:(r + 1) * hidden], w_f32_vals, eps, round_in=False))
    assert_close("step5_add_rmsnorm_f32_to_bf16.res", list(res_out), exp_res, atol=1e-5, rtol=1e-5)
    assert_close("step5_add_rmsnorm_f32_to_bf16.norm", read_bf16_buf(n_out), exp_an, atol=2e-2, rtol=2e-2)

    cat_out, cat_out_p = make_bf16_buf([0.0] * (rows * 2 * hidden))
    fns["step5_mtp_norm_concat_bf16"](rows, 1, 1, 0, add_bf_p, x_f32_p, w_f32_p, w2_f32_p, cat_out_p, rows, hidden, eps)
    exp_cat = []
    for r in range(rows):
        exp_cat.extend(zc_rmsnorm(add_bf_f[r * hidden:(r + 1) * hidden], w_f32_vals, eps, round_in=False))
        exp_cat.extend(zc_rmsnorm(x_f32_vals[r * hidden:(r + 1) * hidden], w2_f32_vals, eps, round_in=True))
    assert_close("step5_mtp_norm_concat_bf16", read_bf16_buf(cat_out), exp_cat, atol=2e-2, rtol=2e-2)
    print("  PASS step5_{rmsnorm,add_rmsnorm,mtp_norm_concat}")

    # 3. head_dim=192 QK-norm + NeoX RoPE (both sliding rotary_half=96 and full rotary_half=32)
    qh, kvh, hd = 4, 2, 192
    pos_vals = [0, 7, 139]
    pos_b, pos_p = make_u32_buf(pos_vals)
    qn_vals = [rng.uniform(-0.2, 0.2) for _ in range(hd)]
    kn_vals = [rng.uniform(-0.2, 0.2) for _ in range(hd)]
    qn_b, qn_p = make_f32_buf(qn_vals)
    kn_b, kn_p = make_f32_buf(kn_vals)
    for rot_half, theta in ((96, 10000.0), (32, 10000000.0)):
        inv_f = [1.0 / (theta ** (2.0 * i / (2.0 * rot_half))) for i in range(rot_half)]
        inv_b, inv_p = make_f32_buf(inv_f)
        q_raw = [rng.uniform(-2.0, 2.0) for _ in range(rows * qh * hd)]
        k_raw = [rng.uniform(-2.0, 2.0) for _ in range(rows * kvh * hd)]
        q_b, q_p = make_bf16_buf(q_raw)
        k_b, k_p = make_bf16_buf(k_raw)
        qf0, kf0 = read_bf16_buf(q_b), read_bf16_buf(k_b)
        fns["step5_qknorm_rope_192"](rows, qh + kvh, 1, 0, q_p, k_p, qn_p, kn_p, inv_p, pos_p, rows, qh, kvh, rot_half, eps)
        exp_q, exp_k = [], []
        for r in range(rows):
            for h in range(qh):
                sl = qf0[(r * qh + h) * hd:(r * qh + h + 1) * hd]
                exp_q.extend(neox_rope(zc_rmsnorm(sl, qn_vals, eps), pos_vals[r], inv_f, rot_half))
            for h in range(kvh):
                sl = kf0[(r * kvh + h) * hd:(r * kvh + h + 1) * hd]
                exp_k.extend(neox_rope(zc_rmsnorm(sl, kn_vals, eps), pos_vals[r], inv_f, rot_half))
        assert_close(f"step5_qknorm_rope_192.Q(rot={rot_half})", read_bf16_buf(q_b), exp_q, atol=3e-2, rtol=3e-2)
        assert_close(f"step5_qknorm_rope_192.K(rot={rot_half})", read_bf16_buf(k_b), exp_k, atol=3e-2, rtol=3e-2)
    print("  PASS step5_qknorm_rope_192 (sliding rot=96 & full rot=32)")

    # 4. KV store + SWA attention + ring SWA attention + ssmax_s + head-wise gate
    n_tok = 14
    window = 6
    page_slots = 8
    slot_bytes = kvh * hd * 2 * 2
    pool_pages = 4
    kv_pool = (ctypes.c_uint8 * (pool_pages * page_slots * slot_bytes))()
    pt_b, pt_p = make_u32_buf([0, 1, 2, 3])
    kv_blob, kv_blob_p = make_kv_view_blob(ctypes.addressof(kv_pool), pt_p, 4, 1, pool_pages)

    all_k_b, all_k_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * kvh * hd)])
    all_v_b, all_v_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * kvh * hd)])
    all_k, all_v = read_bf16_buf(all_k_b), read_bf16_buf(all_v_b)
    seq_all_b, seq_all_p = make_u32_buf([0] * n_tok)
    pos_all_b, pos_all_p = make_u32_buf(list(range(n_tok)))
    fns["step5_kv_store_192"](n_tok, 1, 1, 0, kv_blob_p, all_k_p, all_v_p, seq_all_p, pos_all_p, n_tok, kvh, page_slots, slot_bytes)

    ring_b, ring_p = make_bf16_buf([0.0] * (window * kvh * 2 * hd))
    rtag_b, rtag_p = make_u32_buf([0] * window)
    fns["step5_kv_ring_store_192"](n_tok, 1, 1, 0, ring_p, rtag_p, all_k_p, all_v_p, seq_all_p, pos_all_p, n_tok, kvh, window)

    q_dec_b, q_dec_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(2 * qh * hd)])
    g_dec_b, g_dec_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(2 * qh)])
    ssmax_vals = [0.0, 0.15, 0.3, 0.05]
    ssmax_b, ssmax_p = make_f32_buf(ssmax_vals)
    q_dec, g_dec = read_bf16_buf(q_dec_b), read_bf16_buf(g_dec_b)
    d_seq_b, d_seq_p = make_u32_buf([0, 0])
    d_ctx_b, d_ctx_p = make_u32_buf([n_tok])
    d_pos_b, d_pos_p = make_u32_buf([n_tok - 2, n_tok - 1])
    out_swa_b, out_swa_p = make_bf16_buf([0.0] * (2 * qh * hd))
    qk_scale = 1.0 / math.sqrt(hd)
    fns["step5_swa_attn_192"](2, qh, 1, 0, kv_blob_p, q_dec_p, g_dec_p, ssmax_p, d_seq_p, d_ctx_p, d_pos_p, out_swa_p, 2, qh, kvh, window, page_slots, slot_bytes, qk_scale)

    exp_swa = []
    for r, qp in enumerate([n_tok - 2, n_tok - 1]):
        lim = min(qp + 1, n_tok)
        st = max(0, lim - window)
        active = lim - st
        for h in range(qh):
            kvh_i = h // (qh // kvh)
            qv = q_dec[(r * qh + h) * hd:(r * qh + h + 1) * hd]
            eff_sc = qk_scale * (1.0 + ssmax_vals[h] * math.log(active))
            logits = [sum(qv[d] * all_k[(t * kvh + kvh_i) * hd + d] for d in range(hd)) * eff_sc for t in range(st, lim)]
            ws = softmax(logits)
            sg = sigmoid(g_dec[r * qh + h])
            for d in range(hd):
                acc = sum(ws[i] * all_v[((st + i) * kvh + kvh_i) * hd + d] for i in range(active))
                exp_swa.append(rbf16(acc * sg))
    assert_close("step5_swa_attn_192(+ssmax+gate)", read_bf16_buf(out_swa_b), exp_swa, atol=3e-2, rtol=3e-2)

    # Ring SWA check at final position (no ssmax)
    r_seq_b, r_seq_p = make_u32_buf([0])
    r_pos_b, r_pos_p = make_u32_buf([n_tok - 1])
    out_ring_b, out_ring_p = make_bf16_buf([0.0] * (qh * hd))
    fns["step5_ring_swa_attn_192"](1, qh, 1, 0, ring_p, rtag_p, q_dec_p, g_dec_p, r_seq_p, d_ctx_p, r_pos_p, out_ring_p, 1, qh, kvh, window, qk_scale)
    exp_ring = []
    st = n_tok - window
    for h in range(qh):
        kvh_i = h // (qh // kvh)
        qv = q_dec[h * hd:(h + 1) * hd]
        logits = [sum(qv[d] * all_k[(t * kvh + kvh_i) * hd + d] for d in range(hd)) * qk_scale for t in range(st, n_tok)]
        ws = softmax(logits)
        sg = sigmoid(g_dec[h])
        for d in range(hd):
            acc = sum(ws[i] * all_v[((st + i) * kvh + kvh_i) * hd + d] for i in range(window))
            exp_ring.append(rbf16(acc * sg))
    assert_close("step5_ring_swa_attn_192", read_bf16_buf(out_ring_b), exp_ring, atol=3e-2, rtol=3e-2)

    # Ring SWA tag-gating check: unpopulated slots (tag == 0) must be skipped instead of diluting softmax
    sparse_ring_b, sparse_ring_p = make_bf16_buf([0.0] * (window * kvh * 2 * hd))
    sparse_tag_b, sparse_tag_p = make_u32_buf([0] * window)
    last_k_b, last_k_p = make_bf16_buf(all_k[(n_tok - 1) * kvh * hd:n_tok * kvh * hd])
    last_v_b, last_v_p = make_bf16_buf(all_v[(n_tok - 1) * kvh * hd:n_tok * kvh * hd])
    fns["step5_kv_ring_store_192"](1, 1, 1, 0, sparse_ring_p, sparse_tag_p, last_k_p, last_v_p, r_seq_p, r_pos_p, 1, kvh, window)
    out_sparse_b, out_sparse_p = make_bf16_buf([0.0] * (qh * hd))
    fns["step5_ring_swa_attn_192"](1, qh, 1, 0, sparse_ring_p, sparse_tag_p, q_dec_p, g_dec_p, r_seq_p, d_ctx_p, r_pos_p, out_sparse_p, 1, qh, kvh, window, qk_scale)
    exp_sparse = []
    for h in range(qh):
        kvh_i = h // (qh // kvh)
        sg = sigmoid(g_dec[h])
        for d in range(hd):
            exp_sparse.append(rbf16(all_v[((n_tok - 1) * kvh + kvh_i) * hd + d] * sg))
    assert_close("step5_ring_swa_attn_192(tag-gated)", read_bf16_buf(out_sparse_b), exp_sparse, atol=3e-2, rtol=3e-2)

    # Standalone headwise gate
    gw_out_b, gw_out_p = make_bf16_buf([0.0] * (2 * qh * hd))
    fns["step5_headwise_gate_192"](2, qh, 1, 0, q_dec_p, g_dec_p, gw_out_p, 2, qh)
    exp_gw = [rbf16(q_dec[(r * qh + h) * hd + d] * sigmoid(g_dec[r * qh + h])) for r in range(2) for h in range(qh) for d in range(hd)]
    assert_close("step5_headwise_gate_192", read_bf16_buf(gw_out_b), exp_gw, atol=2e-2, rtol=2e-2)
    print("  PASS step5_{kv_store,kv_ring_store,swa_attn,ring_swa_attn,headwise_gate}_192")

    # 5. CSA Indexer Q RMSNorm+RoPE, K LayerNorm+RoPE, Region Compression, Tail Ring Update, Scoring, TopK, Sparse Attn
    pdim, ih_pg, kvg = 256, 4, 2
    idx_inv = [1.0 / (10000000.0 ** (2.0 * i / 32.0)) for i in range(16)]
    idx_inv_b, idx_inv_p = make_f32_buf(idx_inv)
    iq_raw = [rng.uniform(-2.0, 2.0) for _ in range(2 * ih_pg * kvg * pdim)]
    iq_b, iq_p = make_bf16_buf(iq_raw)
    iq0 = read_bf16_buf(iq_b)
    iqn_vals = [rng.uniform(-0.2, 0.2) for _ in range(pdim)]
    iqn_b, iqn_p = make_f32_buf(iqn_vals)
    ipos_b, ipos_p = make_u32_buf([5, 19])
    fns["step5_indexer_q_norm_rope"](2, ih_pg * kvg, 1, 0, iq_p, iqn_p, idx_inv_p, ipos_p, 2, ih_pg * kvg, 16, eps)
    exp_iq = []
    for r, p in enumerate([5, 19]):
        for h in range(ih_pg * kvg):
            sl = iq0[(r * ih_pg * kvg + h) * pdim:(r * ih_pg * kvg + h + 1) * pdim]
            exp_iq.extend(neox_rope(zc_rmsnorm(sl, iqn_vals, eps), p, idx_inv, 16))
    assert_close("step5_indexer_q_norm_rope", read_bf16_buf(iq_b), exp_iq, atol=3e-2, rtol=3e-2)

    ik_raw = [rng.uniform(-2.0, 2.0) for _ in range(2 * pdim)]
    ik_b, ik_p = make_bf16_buf(ik_raw)
    ik0 = read_bf16_buf(ik_b)
    ikw_vals = [rng.uniform(0.5, 1.5) for _ in range(pdim)]
    ikb_vals = [rng.uniform(-0.3, 0.3) for _ in range(pdim)]
    ikw_b, ikw_p = make_f32_buf(ikw_vals)
    ikb_b, ikb_p = make_f32_buf(ikb_vals)
    fns["step5_indexer_k_ln_rope"](2, 1, 1, 0, ik_p, ikw_p, ikb_p, idx_inv_p, ipos_p, 2, 1, 16, eps)
    exp_ik = []
    for r, p in enumerate([5, 19]):
        sl = ik0[r * pdim:(r + 1) * pdim]
        exp_ik.extend(neox_rope(layernorm_vec(sl, ikw_vals, ikb_vals, eps), p, idx_inv, 16))
    assert_close("step5_indexer_k_ln_rope", read_bf16_buf(ik_b), exp_ik, atol=3e-2, rtol=3e-2)

    # Region compression + tail ring update across 2 full regions (16 tokens) + 3 partial tokens = 19 tokens
    nt_csa = 19
    csa_k_b, csa_k_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(nt_csa * pdim)])
    csa_z_b, csa_z_p = make_bf16_buf([rng.uniform(-3.0, 3.0) for _ in range(nt_csa * pdim)])
    csa_kf, csa_zf = read_bf16_buf(csa_k_b), read_bf16_buf(csa_z_b)
    t_starts_b, t_starts_p = make_u32_buf([0, 8])
    t_counts_b, t_counts_p = make_u32_buf([8, 8])
    sum_f32_b, sum_f32_p = make_f32_buf([0.0] * (2 * pdim))
    sum_fp8_b, sum_fp8_p = make_u8_buf([0] * (2 * pdim))
    fns["step5_csa_compress_regions"](2, 1, 1, 0, csa_k_p, csa_z_p, t_starts_p, t_counts_p, sum_f32_p, sum_fp8_p, 2)

    exp_sum_f32, exp_sum_fp8 = [], []
    for reg in range(2):
        s0 = reg * 8
        shift = max(csa_zf[(s0 + t) * pdim + d] for t in range(8) for d in range(pdim))
        for d in range(pdim):
            ws = [math.exp(csa_zf[(s0 + t) * pdim + d] - shift) for t in range(8)]
            num = sum(ws[t] * csa_kf[(s0 + t) * pdim + d] for t in range(8))
            den = max(sum(ws), 1e-20)
            val = num / den
            exp_sum_f32.append(val)
            exp_sum_fp8.append(re4m3(rbf16(val)))
    assert_close("step5_csa_compress_regions.f32", list(sum_f32_b), exp_sum_f32, atol=1e-4, rtol=1e-4)
    assert_close("step5_csa_compress_regions.fp8", [e4m3_u8_to_f32(b) for b in sum_fp8_b], exp_sum_fp8, atol=1e-4, rtol=1e-4)

    # Tail ring update produces identical FP8 summaries!
    ring_cap, max_regs = 16, 16
    tail_ring_b, tail_ring_p = make_bf16_buf([0.0] * (ring_cap * 2 * pdim))
    tail_sum_b, tail_sum_p = make_u8_buf([0] * (max_regs * pdim))
    srb_b, srb_p = make_u32_buf([0, nt_csa])
    sri_b, sri_p = make_u32_buf(list(range(nt_csa)))
    rpos_b, rpos_p = make_u32_buf(list(range(nt_csa)))
    fns["step5_csa_tail_update"](1, 1, 1, 0, csa_k_p, csa_z_p, srb_p, sri_p, rpos_p, tail_ring_p, tail_sum_p, 1, ring_cap, max_regs)
    assert_close("step5_csa_tail_update", [e4m3_u8_to_f32(tail_sum_b[i]) for i in range(2 * pdim)], exp_sum_fp8, atol=1e-4, rtol=1e-4)

    # Indexer region scoring (1 row, 2 kv groups, 4 heads/group, 10 history regions -> pos=82)
    n_hregs = 10
    sc_sum_vals = [rng.uniform(-2.0, 2.0) for _ in range(n_hregs * pdim)]
    sc_sum_b, sc_sum_p = make_u8_buf([f32_to_e4m3_u8(v) for v in sc_sum_vals])
    sc_q_b, sc_q_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(kvg * ih_pg * pdim)])
    sc_w_vals = [rng.uniform(0.1, 1.5) for _ in range(kvg * ih_pg)]
    sc_w_b, sc_w_p = make_f32_buf(sc_w_vals)
    sc_seq_b, sc_seq_p = make_u32_buf([0])
    sc_pos_b, sc_pos_p = make_u32_buf([n_hregs * 8 + 2])
    scores_b, scores_p = make_f32_buf([0.0] * (kvg * n_hregs))
    fns["step5_indexer_score_regions"](kvg, (n_hregs + 7) // 8, 1, 0, sc_q_p, sc_w_p, sc_sum_p, sc_seq_p, sc_pos_p, scores_p, 1, kvg, ih_pg, n_hregs, n_hregs, 0.5)
    sc_qf = read_bf16_buf(sc_q_b)
    exp_sc = []
    for g in range(kvg):
        for reg in range(n_hregs):
            tot = 0.0
            for h in range(ih_pg):
                qh_i = g * ih_pg + h
                dot = sum(re4m3(sc_qf[qh_i * pdim + d]) * e4m3_u8_to_f32(sc_sum_b[reg * pdim + d]) for d in range(pdim))
                tot += max(dot, 0.0) * (sc_w_vals[qh_i] * 0.5)
            exp_sc.append(tot)
    assert_close("step5_indexer_score_regions", list(scores_b), exp_sc, atol=1e-2, rtol=1e-3)

    # Indexer top-K regions: test both dense fast path AND sparse radix path with exact ties!
    topk_k = 4
    sc_tie = [1.0, 5.0, 3.0, 5.0, 2.0, 5.0, 0.5, 4.0, 5.0, 1.5]
    sc_tie_b, sc_tie_p = make_f32_buf(sc_tie)
    sel_reg_b, sel_reg_p = make_u32_buf([0] * (topk_k + 1))
    sel_cnt_b, sel_cnt_p = make_u32_buf([0])
    fns["step5_indexer_topk_regions"](1, 1, 1, 0, sc_tie_p, sc_pos_p, sel_reg_p, sel_cnt_p, 1, 1, n_hregs, topk_k)
    assert sel_cnt_b[0] == topk_k + 1
    got_set = list(sel_reg_b)[:topk_k]
    assert sorted(got_set) == [1, 3, 5, 8], f"expected [1,3,5,8], got {got_set}"
    assert sel_reg_b[topk_k] == n_hregs

    # Also test tiebreak when more ties than remaining slots: topk=3 over four 5.0s at {1,3,5,8} -> must pick {1,3,5}!
    sel_reg3_b, sel_reg3_p = make_u32_buf([0] * 4)
    sel_cnt3_b, sel_cnt3_p = make_u32_buf([0])
    fns["step5_indexer_topk_regions"](1, 1, 1, 0, sc_tie_p, sc_pos_p, sel_reg3_p, sel_cnt3_p, 1, 1, n_hregs, 3)
    assert sorted(list(sel_reg3_b)[:3]) == [1, 3, 5], f"tiebreak failed: {list(sel_reg3_b)}"
    assert sel_reg3_b[3] == n_hregs

    # Dense fast path: pos=13 -> cur_reg=1 <= topk=4 -> regions [0, 1]
    pos_small_b, pos_small_p = make_u32_buf([13])
    fns["step5_indexer_topk_regions"](1, 1, 1, 0, sc_tie_p, pos_small_p, sel_reg_p, sel_cnt_p, 1, 1, n_hregs, topk_k)
    assert sel_cnt_b[0] == 2 and list(sel_reg_b)[:2] == [0, 1]

    # CSA sparse attention over selected regions [0, 1] on our 14-token KV pool (region 0 = 0..7, region 1 = 8..13)
    csa_sel_b, csa_sel_p = make_u32_buf([0, 1, 0xFFFFFFFF, 0, 1, 0xFFFFFFFF])
    csa_cnt_b, csa_cnt_p = make_u32_buf([2, 2])
    out_csa_b, out_csa_p = make_bf16_buf([0.0] * (qh * hd))
    fns["step5_csa_sparse_attn_192"](1, qh, 1, 0, kv_blob_p, q_dec_p, g_dec_p, ssmax_p, csa_sel_p, csa_cnt_p, r_seq_p, d_ctx_p, r_pos_p, out_csa_p, 1, qh, kvh, 3, page_slots, slot_bytes, qk_scale)
    exp_csa = []
    for h in range(qh):
        kvh_i = h // (qh // kvh)
        qv = q_dec[h * hd:(h + 1) * hd]
        eff_sc = qk_scale * (1.0 + ssmax_vals[h] * math.log(n_tok))
        logits = [sum(qv[d] * all_k[(t * kvh + kvh_i) * hd + d] for d in range(hd)) * eff_sc for t in range(n_tok)]
        ws = softmax(logits)
        sg = sigmoid(g_dec[h])
        for d in range(hd):
            acc = sum(ws[t] * all_v[(t * kvh + kvh_i) * hd + d] for t in range(n_tok))
            exp_csa.append(rbf16(acc * sg))
    assert_close("step5_csa_sparse_attn_192", read_bf16_buf(out_csa_b), exp_csa, atol=3e-2, rtol=3e-2)
    print("  PASS step5_csa_{indexer_q,indexer_k,compress,tail_update,score,topk,sparse_attn}")

    # 6. 352-expert MoE router (sigmoid + bias -> top-8 -> unbiased renorm * 3.0 -> EP local index)
    n_exp, topk_e, first_e, loc_e = 352, 8, 88, 88
    r_logits = [rng.uniform(-4.0, 4.0) for _ in range(2 * n_exp)]
    r_bias = [rng.uniform(-0.5, 0.5) for _ in range(n_exp)]
    rl_b, rl_p = make_f32_buf(r_logits)
    rb_b, rb_p = make_f32_buf(r_bias)
    ri_b, ri_p = make_u32_buf([0] * (2 * topk_e))
    rw_b, rw_p = make_f32_buf([0.0] * (2 * topk_e))
    fns["step5_moe_route_f32"](2, 1, 1, 0, rl_p, rb_p, ri_p, rw_p, 2, n_exp, topk_e, 3.0, first_e, loc_e)
    for r in range(2):
        probs = [sigmoid(r_logits[r * n_exp + e]) for e in range(n_exp)]
        scored = [(-(probs[e] + r_bias[e]), e) for e in range(n_exp)]
        scored.sort()
        chosen = [e for _, e in scored[:topk_e]]
        wsum = sum(probs[e] for e in chosen)
        exp_idx = [(e - first_e) if (first_e <= e < first_e + loc_e) else 0xFFFFFFFF for e in chosen]
        exp_wt = [(probs[e] / (wsum + 1e-20)) * 3.0 for e in chosen]
        assert list(ri_b)[r * topk_e:(r + 1) * topk_e] == exp_idx
        assert_close(f"step5_moe_route_f32.wt[r={r}]", list(rw_b)[r * topk_e:(r + 1) * topk_e], exp_wt, atol=1e-4, rtol=1e-4)
    print("  PASS step5_moe_route_f32 (352 experts, top-8, EP shard)")

    # 7. FP8 block-128 MoE (w1w3 + w2_acc) & BF16 MoE (w1w3 + w2_acc)
    m_rows, m_loc, m_tk, m_h, m_inter = 2, 4, 2, 256, 128
    act_b, act_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(m_rows * m_h)])
    act_f = read_bf16_buf(act_b)
    sh_b, sh_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(m_rows * m_h)])
    sh_f = read_bf16_buf(sh_b)
    m_ridx_vals = [1, 0xFFFFFFFF, 3, 0]
    m_rwt_vals = [1.8, 1.2, 2.1, 0.9]
    m_ridx_b, m_ridx_p = make_u32_buf(m_ridx_vals)
    m_rwt_b, m_rwt_p = make_f32_buf(m_rwt_vals)

    # FP8 block-128
    nb13, kb13 = m_inter // 128, m_h // 128
    nb2, kb2 = m_h // 128, m_inter // 128
    w1_fp8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(m_loc * m_inter * m_h)]
    w3_fp8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(m_loc * m_inter * m_h)]
    w2_fp8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(m_loc * m_h * m_inter)]
    s1_f32 = [rng.uniform(0.05, 0.25) for _ in range(m_loc * nb13 * kb13)]
    s3_f32 = [rng.uniform(0.05, 0.25) for _ in range(m_loc * nb13 * kb13)]
    s2_f32 = [rng.uniform(0.05, 0.25) for _ in range(m_loc * nb2 * kb2)]
    w1_b, w1_p = make_u8_buf(w1_fp8)
    w3_b, w3_p = make_u8_buf(w3_fp8)
    w2_b, w2_p = make_u8_buf(w2_fp8)
    s1_b, s1_p = make_f32_buf(s1_f32)
    s3_b, s3_p = make_f32_buf(s3_f32)
    s2_b, s2_p = make_f32_buf(s2_f32)
    inter_b, inter_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_inter))
    mout_b, mout_p = make_bf16_buf([0.0] * (m_rows * m_h))
    fns["step5_moe_fp8_b128_w1w3"](m_rows * m_tk, (m_inter + 31) // 32, 1, 0, w1_p, s1_p, w3_p, s3_p, act_p, m_ridx_p, inter_p, m_rows, m_loc, m_tk, m_h, m_inter, 7.0)
    fns["step5_moe_fp8_b128_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, w2_p, s2_p, inter_p, m_ridx_p, m_rwt_p, sh_p, mout_p, m_rows, m_loc, m_tk, m_h, m_inter)

    exp_inter = [0.0] * (m_rows * m_tk * m_inter)
    for slot in range(m_rows * m_tk):
        e = m_ridx_vals[slot]
        if e >= m_loc:
            continue
        r = slot // m_tk
        for o in range(m_inter):
            ag, au = 0.0, 0.0
            for c in range(m_h):
                sc1 = s1_f32[(e * nb13 + o // 128) * kb13 + c // 128]
                sc3 = s3_f32[(e * nb13 + o // 128) * kb13 + c // 128]
                ag += sc1 * e4m3_u8_to_f32(w1_fp8[(e * m_inter + o) * m_h + c]) * act_f[r * m_h + c]
                au += sc3 * e4m3_u8_to_f32(w3_fp8[(e * m_inter + o) * m_h + c]) * act_f[r * m_h + c]
            exp_inter[slot * m_inter + o] = rbf16(clamped_swiglu(ag, au, 7.0))
    assert_close("step5_moe_fp8_b128_w1w3", read_bf16_buf(inter_b), exp_inter, atol=3e-2, rtol=3e-2)

    exp_mout = []
    for r in range(m_rows):
        for o in range(m_h):
            tot = 0.0
            for k in range(m_tk):
                slot = r * m_tk + k
                e = m_ridx_vals[slot]
                if e >= m_loc:
                    continue
                dot = 0.0
                for c in range(m_inter):
                    sc2 = s2_f32[(e * nb2 + o // 128) * kb2 + c // 128]
                    dot += sc2 * e4m3_u8_to_f32(w2_fp8[(e * m_h + o) * m_inter + c]) * exp_inter[slot * m_inter + c]
                tot += rbf16(dot) * m_rwt_vals[slot]
            exp_mout.append(rbf16(rbf16(tot) + sh_f[r * m_h + o]))
    assert_close("step5_moe_fp8_b128_w2_acc", read_bf16_buf(mout_b), exp_mout, atol=4e-2, rtol=4e-2)

    # BF16 MoE (layers 88..90)
    w1_bf_b, w1_bf_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(m_loc * m_inter * m_h)])
    w3_bf_b, w3_bf_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(m_loc * m_inter * m_h)])
    w2_bf_b, w2_bf_p = make_bf16_buf([rng.uniform(-0.3, 0.3) for _ in range(m_loc * m_h * m_inter)])
    w1_bf, w3_bf, w2_bf = read_bf16_buf(w1_bf_b), read_bf16_buf(w3_bf_b), read_bf16_buf(w2_bf_b)
    inter2_b, inter2_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_inter))
    mout2_b, mout2_p = make_bf16_buf([0.0] * (m_rows * m_h))
    fns["step5_moe_bf16_w1w3"](m_rows * m_tk, (m_inter + 31) // 32, 1, 0, w1_bf_p, w3_bf_p, act_p, m_ridx_p, inter2_p, m_rows, m_loc, m_tk, m_h, m_inter, 7.0)
    fns["step5_moe_bf16_w2_acc"](m_rows, (m_h + 15) // 16, 1, 0, w2_bf_p, inter2_p, m_ridx_p, m_rwt_p, sh_p, mout2_p, m_rows, m_loc, m_tk, m_h, m_inter)
    exp_i2 = [0.0] * (m_rows * m_tk * m_inter)
    for slot in range(m_rows * m_tk):
        e = m_ridx_vals[slot]
        if e >= m_loc:
            continue
        r = slot // m_tk
        for o in range(m_inter):
            ag = sum(w1_bf[(e * m_inter + o) * m_h + c] * act_f[r * m_h + c] for c in range(m_h))
            au = sum(w3_bf[(e * m_inter + o) * m_h + c] * act_f[r * m_h + c] for c in range(m_h))
            exp_i2[slot * m_inter + o] = rbf16(clamped_swiglu(ag, au, 7.0))
    exp_m2 = []
    for r in range(m_rows):
        for o in range(m_h):
            tot = 0.0
            for k in range(m_tk):
                slot = r * m_tk + k
                e = m_ridx_vals[slot]
                if e >= m_loc:
                    continue
                dot = sum(w2_bf[(e * m_h + o) * m_inter + c] * exp_i2[slot * m_inter + c] for c in range(m_inter))
                tot += rbf16(dot) * m_rwt_vals[slot]
            exp_m2.append(rbf16(rbf16(tot) + sh_f[r * m_h + o]))
    assert_close("step5_moe_bf16_w1w3", read_bf16_buf(inter2_b), exp_i2, atol=3e-2, rtol=3e-2)
    assert_close("step5_moe_bf16_w2_acc", read_bf16_buf(mout2_b), exp_m2, atol=4e-2, rtol=4e-2)
    print("  PASS step5_moe_{fp8_b128,bf16}_{w1w3,w2_acc}")

    # 8. Sharded embedding gather + vocab argmax
    vocab_off, vocab_cnt, eh = 100, 16, 64
    emb_b, emb_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(vocab_cnt * eh)])
    emb_f = read_bf16_buf(emb_b)
    toks_b, toks_p = make_u32_buf([105, 42])
    eout_b, eout_p = make_bf16_buf([0.0] * (2 * eh))
    fns["step5_embed_gather_shard"](2, 1, 1, 0, emb_p, toks_p, eout_p, 2, eh, vocab_off, vocab_cnt)
    exp_eout = emb_f[5 * eh:6 * eh] + [0.0] * eh
    assert_close("step5_embed_gather_shard", read_bf16_buf(eout_b), exp_eout, atol=1e-6, rtol=1e-6)

    vlen = 600
    lg_vals = [rng.uniform(-5.0, 5.0) for _ in range(2 * vlen)]
    lg_vals[311] = 9.5
    lg_vals[420] = 9.5
    lg_vals[vlen + 505] = 12.25
    lg_b, lg_p = make_f32_buf(lg_vals)
    am_tok_b, am_tok_p = make_u32_buf([0, 0])
    am_val_b, am_val_p = make_f32_buf([0.0, 0.0])
    fns["step5_argmax_f32"](2, 1, 1, 0, lg_p, am_tok_p, am_val_p, 2, vlen, 1000)
    assert list(am_tok_b) == [1311, 1505], f"argmax mismatch: {list(am_tok_b)}"
    assert_close("step5_argmax_f32.vals", list(am_val_b), [9.5, 12.25], atol=1e-5, rtol=1e-5)
    print("  PASS step5_{embed_gather_shard,argmax_f32}")
    print("ALL 27 STEP5 SKL2 CPU KERNEL PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
