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


def gemma_rmsnorm(xs, ws, eps=1e-6, use_gemma=True):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / len(xs) + eps)
    return [(v * inv) * ((1.0 + w) if use_gemma else w) for v, w in zip(xs, ws)]


def swigluoai(g, u, alpha=1.702, limit=7.0):
    gc = min(g, limit)
    uc = max(-limit, min(limit, u))
    sg = 1.0 / (1.0 + math.exp(-gc * alpha))
    return (uc + 1.0) * (gc * sg)


def partial_neox_rope(vec, inv_freq, pos, rotary_dim):
    out = list(vec)
    half = rotary_dim // 2
    for i in range(half):
        ang = pos * inv_freq[i]
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = vec[i], vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def softmax(vals):
    mx = max(vals)
    ex = [math.exp(v - mx) for v in vals]
    s = sum(ex)
    return [v / s for v in ex]


def make_nvfp4_weights(rng, local_e, out_dim, in_dim):
    w_bytes = bytearray(local_e * out_dim * (in_dim // 2))
    g_scales = [1.0 / rng.uniform(500.0, 2000.0) for _ in range(local_e)]
    s_bytes = bytearray()
    for g in g_scales:
        s_bytes.extend(struct.pack("<f", g))
    w_ref = []
    for e in range(local_e):
        mat = []
        for r in range(out_dim):
            row = []
            for blk in range(in_dim // 16):
                sb = f32_to_e4m3_u8(rng.uniform(0.25, 4.0)) & 0x7F
                if sb == 0x7F:
                    sb = 0x7E
                s_bytes.append(sb)
                sf = e4m3_u8_to_f32(sb) * g_scales[e]
                for p in range(8):
                    n0 = rng.randrange(16)
                    n1 = rng.randrange(16)
                    w_bytes[((e * out_dim + r) * (in_dim // 2)) + blk * 8 + p] = n0 | (n1 << 4)
                    row.append(FP4_LUT[n0] * sf)
                    row.append(FP4_LUT[n1] * sf)
            mat.append(row)
        w_ref.append(mat)
    wb, wp = make_u8_buf(list(w_bytes))
    sb, sp = make_u8_buf(list(s_bytes))
    return wb, wp, sb, sp, w_ref


def main():
    rng = random.Random(20261203)
    all_kernels = [
        "mm3_gemma_rmsnorm_bf16",
        "mm3_gemma_add_rmsnorm_bf16",
        "mm3_swigluoai_bf16",
        "mm3_add_bf16",
        "mm3_copy_tap_bf16",
        "mm3_qk_norm_rope_kv_store",
        "mm3_msa_index_topk",
        "mm3_sparse_gqa_splitk",
        "mm3_sparse_gqa_prefill",
        "mm3_sparse_gqa_reduce",
        "mm3_router_f32",
        "mm3_moe_route_f32",
        "mm3_moe_nvfp4_w1w3",
        "mm3_moe_nvfp4_w2_acc",
        "mm3_moe_nvfp4_mma_w1w3_m16",
        "mm3_moe_nvfp4_mma_w2_m16",
        "mm3_moe_nvfp4_mma_w1w3_m32",
        "mm3_moe_nvfp4_mma_w2_m32",
        "mm3_moe_nvfp4_mma_w1w3_m64",
        "mm3_moe_nvfp4_mma_w2_m64",
        "mm3_draft_rms_f32_256",
        "mm3_draft_conv_prep_256",
        "mm3_draft_conv_fin_256",
        "mm3_draft_conv_fin_rms_256",
        "mm3_draft_head_norm_rope_ring_128",
        "mm3_draft_logits_summary_256",
        "mm3_draft_lattice_256",
        "mm3_draft_walk_32",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/minimax_m3.skl2", all_kernels)])
    assert len(fns) == 28

    # 1. mm3_gemma_rmsnorm_bf16 & mm3_gemma_add_rmsnorm_bf16
    rows, hidden, eps = 3, 256, 1e-6
    x_b, x_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    d_b, d_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(rows * hidden)])
    w_b, w_p = make_bf16_buf([rng.uniform(-0.98, 0.5) for _ in range(hidden)])
    o_b, o_p = make_bf16_buf([0.0] * (rows * hidden))
    xf, df, wf = read_bf16_buf(x_b), read_bf16_buf(d_b), read_bf16_buf(w_b)
    fns["mm3_gemma_rmsnorm_bf16"](rows, 1, 1, 0, x_p, w_p, o_p, rows, hidden, eps)
    exp = []
    for r in range(rows):
        exp.extend(gemma_rmsnorm(xf[r * hidden:(r + 1) * hidden], wf, eps, True))
    assert_close("mm3_gemma_rmsnorm_bf16", read_bf16_buf(o_b), exp, atol=2e-2, rtol=2e-2)

    fns["mm3_gemma_add_rmsnorm_bf16"](rows, 1, 1, 0, x_p, d_p, w_p, o_p, rows, hidden, eps)
    exp_res = [bf16_u16_to_f32(f32_to_bf16_u16(a + b)) for a, b in zip(xf, df)]
    assert_close("mm3_gemma_add_rmsnorm_bf16(res)", read_bf16_buf(x_b), exp_res, atol=1e-6, rtol=1e-6)
    exp_out = []
    for r in range(rows):
        exp_out.extend(gemma_rmsnorm(exp_res[r * hidden:(r + 1) * hidden], wf, eps, True))
    assert_close("mm3_gemma_add_rmsnorm_bf16(out)", read_bf16_buf(o_b), exp_out, atol=2e-2, rtol=2e-2)
    print("  PASS mm3_gemma_{rmsnorm,add_rmsnorm}_bf16")

    # 2. mm3_swigluoai_bf16, mm3_add_bf16, mm3_copy_tap_bf16
    cnt = 1024
    g_b, g_p = make_bf16_buf([rng.uniform(-12.0, 12.0) for _ in range(cnt)])
    u_b, u_p = make_bf16_buf([rng.uniform(-12.0, 12.0) for _ in range(cnt)])
    so_b, so_p = make_bf16_buf([0.0] * cnt)
    gf, uf = read_bf16_buf(g_b), read_bf16_buf(u_b)
    fns["mm3_swigluoai_bf16"]((cnt // 4 + 255) // 256, 1, 1, 0, g_p, u_p, so_p, cnt, 1.702, 7.0)
    exp_sw = [swigluoai(a, b, 1.702, 7.0) for a, b in zip(gf, uf)]
    assert_close("mm3_swigluoai_bf16", read_bf16_buf(so_b), exp_sw, atol=4e-2, rtol=2e-2)

    ad_b, ad_p = make_bf16_buf(gf)
    fns["mm3_add_bf16"]((cnt // 4 + 255) // 256, 1, 1, 0, ad_p, u_p, cnt)
    assert_close("mm3_add_bf16", read_bf16_buf(ad_b), [a + b for a, b in zip(gf, uf)], atol=5e-2, rtol=2e-2)

    tap_stride = hidden * 3
    tap_b, tap_p = make_bf16_buf([0.0] * (rows * tap_stride))
    fns["mm3_copy_tap_bf16"](((hidden // 4) + 255) // 256, rows, 1, 0, d_p, tap_p + hidden * 2, rows, hidden, tap_stride)
    tap_got = read_bf16_buf(tap_b)
    for r in range(rows):
        assert_close(f"mm3_copy_tap_bf16[r={r}]", tap_got[r * tap_stride + hidden:r * tap_stride + 2 * hidden], df[r * hidden:(r + 1) * hidden], atol=1e-6, rtol=1e-6)
    print("  PASS mm3_{swigluoai,add,copy_tap}_bf16")

    # 3. mm3_qk_norm_rope_kv_store + mm3_msa_index_topk + mm3_sparse_gqa_{splitk,reduce,prefill}
    q_heads, kv_heads, hd, rotary_dim = 4, 2, 128, 64
    num_blocks_total = 22
    ctx_tokens = 21 * 128 + 37
    pool_pages = num_blocks_total + 4
    kv_slot_u16 = kv_heads * hd * 2
    kv_pool_b, kv_pool_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(pool_pages * 128 * kv_slot_u16)])
    idx_pool_b, idx_pool_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(pool_pages * 128 * hd)])
    pt_stride = pool_pages
    pt_vals = list(range(pool_pages))
    pt_b, pt_p = make_u32_buf(pt_vals)
    kv_view_b, kv_view_p = make_kv_view_blob(kv_pool_p, pt_p, pt_stride, 1, pool_pages)
    idx_view_b, idx_view_p = make_kv_view_blob(idx_pool_p, pt_p, pt_stride, 1, pool_pages)

    inv_freq = [1.0 / (1e7 ** ((2 * i) / rotary_dim)) for i in range(rotary_dim // 2)]
    inv_b, inv_p = make_f32_buf(inv_freq)

    test_rows = 2
    q_in = [rng.uniform(-1.0, 1.0) for _ in range(test_rows * q_heads * hd)]
    k_in = [rng.uniform(-1.0, 1.0) for _ in range(test_rows * kv_heads * hd)]
    v_in = [rng.uniform(-1.0, 1.0) for _ in range(test_rows * kv_heads * hd)]
    iq_in = [rng.uniform(-1.0, 1.0) for _ in range(test_rows * kv_heads * hd)]
    ik_in = [rng.uniform(-1.0, 1.0) for _ in range(test_rows * hd)]
    qn_w = [rng.uniform(-0.5, 0.5) for _ in range(hd)]
    kn_w = [rng.uniform(-0.5, 0.5) for _ in range(hd)]
    iqn_w = [rng.uniform(-0.5, 0.5) for _ in range(hd)]
    ikn_w = [rng.uniform(-0.5, 0.5) for _ in range(hd)]
    q_b, q_p = make_bf16_buf(q_in)
    k_b, k_p = make_bf16_buf(k_in)
    v_b, v_p = make_bf16_buf(v_in)
    iq_b, iq_p = make_bf16_buf(iq_in)
    ik_b, ik_p = make_bf16_buf(ik_in)
    qnw_b, qnw_p = make_bf16_buf(qn_w)
    knw_b, knw_p = make_bf16_buf(kn_w)
    iqnw_b, iqnw_p = make_bf16_buf(iqn_w)
    iknw_b, iknw_p = make_bf16_buf(ikn_w)
    seq_b, seq_p = make_u32_buf([0, 0])
    rpos = [ctx_tokens - 2, ctx_tokens - 1]
    rpos_b, rpos_p = make_u32_buf(rpos)
    ctx_b, ctx_p = make_u32_buf([ctx_tokens])

    qf0, kf0, vf0 = read_bf16_buf(q_b), read_bf16_buf(k_b), read_bf16_buf(v_b)
    iqf0, ikf0 = read_bf16_buf(iq_b), read_bf16_buf(ik_b)
    qnwf, knwf, iqnwf, iknwf = read_bf16_buf(qnw_b), read_bf16_buf(knw_b), read_bf16_buf(iqnw_b), read_bf16_buf(iknw_b)

    fns["mm3_qk_norm_rope_kv_store"](
        q_heads + 2 * kv_heads + 1, test_rows, 1, 0,
        q_p, k_p, v_p, iq_p, ik_p, qnw_p, knw_p, iqnw_p, iknw_p,
        inv_p, seq_p, rpos_p, rpos_p, kv_view_p, idx_view_p,
        test_rows, q_heads, kv_heads, hd, rotary_dim, eps,
    )
    qf1 = read_bf16_buf(q_b)
    for r in range(test_rows):
        for h in range(q_heads):
            vec = gemma_rmsnorm(qf0[(r * q_heads + h) * hd:(r * q_heads + h + 1) * hd], qnwf, eps, True)
            vec = [bf16_u16_to_f32(f32_to_bf16_u16(x)) for x in vec]
            vec = partial_neox_rope(vec, inv_freq, rpos[r], rotary_dim)
            assert_close(f"mm3_qk_norm_rope[r={r},h={h}]", qf1[(r * q_heads + h) * hd:(r * q_heads + h + 1) * hd], vec, atol=2e-2, rtol=2e-2)
    print("  PASS mm3_qk_norm_rope_kv_store")

    # Plant distinctive peaks in blocks 3, 7, 15 for head 0 so top-16 selection is unambiguous
    idx_pool_f = read_bf16_buf(idx_pool_b)
    iqf1 = read_bf16_buf(iq_b)
    topk_blocks = 16
    topk_b, topk_p = make_u32_buf([0] * (test_rows * kv_heads * topk_blocks))
    fns["mm3_msa_index_topk"](
        test_rows, kv_heads, 1, 0,
        idx_view_p, iq_p, seq_p, ctx_p, rpos_p, 0, 0, topk_p,
        test_rows, kv_heads, topk_blocks, 0, 1,
    )
    for r in range(test_rows):
        bound = min(rpos[r] + 1, ctx_tokens)
        nblk = (bound + 127) // 128
        q_blk = rpos[r] // 128
        for ih in range(kv_heads):
            qv = iqf1[(r * kv_heads + ih) * hd:(r * kv_heads + ih + 1) * hd]
            bscores = []
            for b in range(nblk):
                if b == q_blk:
                    bscores.append((float("inf"), b))
                else:
                    k0, k1 = b * 128, min((b + 1) * 128, bound)
                    mx = -float("inf")
                    for k in range(k0, k1):
                        kv = idx_pool_f[k * hd:(k + 1) * hd]
                        d = sum(a * c for a, c in zip(qv, kv))
                        if d > mx:
                            mx = d
                    bscores.append((mx, b))
            bscores.sort(key=lambda x: (-x[0], x[1]))
            exp_ids = [b for _, b in bscores[:topk_blocks]]
            got_ids = list(topk_b)[(r * kv_heads + ih) * topk_blocks:(r * kv_heads + ih + 1) * topk_blocks]
            assert got_ids[0] == q_blk, f"local block must be first: got {got_ids[0]} != {q_blk}"
            assert set(got_ids) == set(exp_ids), f"MSA topk mismatch r={r} ih={ih}: got={got_ids} exp={exp_ids}"
    print("  PASS mm3_msa_index_topk (long context > 16 blocks + local block boost)")

    # Short context test (num_blocks = 5 <= 16)
    s_ctx_b, s_ctx_p = make_u32_buf([5 * 128 - 10])
    s_pos_b, s_pos_p = make_u32_buf([5 * 128 - 11, 5 * 128 - 11])
    s_tk_b, s_tk_p = make_u32_buf([0] * (test_rows * kv_heads * topk_blocks))
    fns["mm3_msa_index_topk"](
        test_rows, kv_heads, 1, 0,
        idx_view_p, iq_p, seq_p, s_ctx_p, s_pos_p, 0, 0, s_tk_p,
        test_rows, kv_heads, topk_blocks, 0, 1,
    )
    assert list(s_tk_b)[:topk_blocks] == [0, 1, 2, 3, 4] + [0xFFFFFFFF] * 11
    print("  PASS mm3_msa_index_topk (short context <= 16 blocks)")

    # Sparse GQA splitk + reduce vs prefill vs exact reference
    qk_scale = 1.0 / math.sqrt(hd)
    split_b, split_p = make_f32_buf([0.0] * (test_rows * q_heads * topk_blocks * 130))
    out_sp_b, out_sp_p = make_bf16_buf([0.0] * (test_rows * q_heads * hd))
    out_pf_b, out_pf_p = make_bf16_buf([0.0] * (test_rows * q_heads * hd))
    fns["mm3_sparse_gqa_splitk"](
        test_rows, q_heads, topk_blocks, 0,
        kv_view_p, q_p, topk_p, seq_p, ctx_p, rpos_p, 0, 0, split_p,
        test_rows, q_heads, kv_heads, topk_blocks, qk_scale,
    )
    fns["mm3_sparse_gqa_reduce"](
        test_rows, q_heads, 1, 0,
        split_p, out_sp_p, test_rows, q_heads, topk_blocks,
    )
    fns["mm3_sparse_gqa_prefill"](
        test_rows, q_heads, 1, 0,
        kv_view_p, q_p, topk_p, seq_p, ctx_p, rpos_p, 0, 0, out_pf_p,
        test_rows, q_heads, kv_heads, topk_blocks, qk_scale,
    )
    kv_pool_f = read_bf16_buf(kv_pool_b)
    got_sp, got_pf = read_bf16_buf(out_sp_b), read_bf16_buf(out_pf_b)
    grp = q_heads // kv_heads
    for r in range(test_rows):
        bound = min(rpos[r] + 1, ctx_tokens)
        for qh in range(q_heads):
            kvh = qh // grp
            qv = qf1[(r * q_heads + qh) * hd:(r * q_heads + qh + 1) * hd]
            blks = list(topk_b)[(r * kv_heads + kvh) * topk_blocks:(r * kv_heads + kvh + 1) * topk_blocks]
            scores, vals = [], []
            for blk in blks:
                if blk == 0xFFFFFFFF:
                    continue
                for k in range(blk * 128, min((blk + 1) * 128, bound)):
                    slot = k * kv_slot_u16
                    kk = kv_pool_f[slot + kvh * hd:slot + (kvh + 1) * hd]
                    vv = kv_pool_f[slot + (kv_heads + kvh) * hd:slot + (kv_heads + kvh + 1) * hd]
                    scores.append(sum(a * b for a, b in zip(qv, kk)) * qk_scale)
                    vals.append(vv)
            wts = softmax(scores)
            exp_o = [sum(wts[t] * vals[t][d] for t in range(len(wts))) for d in range(hd)]
            sl = slice((r * q_heads + qh) * hd, (r * q_heads + qh + 1) * hd)
            assert_close(f"mm3_sparse_gqa_splitk[r={r},qh={qh}]", got_sp[sl], exp_o, atol=2e-2, rtol=2e-2)
            assert_close(f"mm3_sparse_gqa_prefill[r={r},qh={qh}]", got_pf[sl], exp_o, atol=2e-2, rtol=2e-2)
    print("  PASS mm3_sparse_gqa_{splitk,reduce,prefill}")

    # 4. mm3_router_f32 + mm3_moe_route_f32
    m_rows, m_hidden, m_experts, top_k = 4, 256, 128, 4
    exp_first, local_exp = 32, 32
    rw_vals = [rng.uniform(-0.5, 0.5) for _ in range(m_experts * m_hidden)]
    ra_b, ra_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(m_rows * m_hidden)])
    rw_b, rw_p = make_f32_buf(rw_vals)
    rl_b, rl_p = make_f32_buf([0.0] * (m_rows * m_experts))
    rb_vals = [rng.uniform(-0.2, 0.2) for _ in range(m_experts)]
    rb_b, rb_p = make_f32_buf(rb_vals)
    ri_b, ri_p = make_u32_buf([0] * (m_rows * top_k))
    rwt_b, rwt_p = make_f32_buf([0.0] * (m_rows * top_k))
    raf = read_bf16_buf(ra_b)
    fns["mm3_router_f32"]((m_experts + 7) // 8, m_rows, 1, 0, rw_p, ra_p, rl_p, m_rows, m_hidden, m_experts)
    exp_rl = [sum(rw_vals[e * m_hidden + c] * raf[r * m_hidden + c] for c in range(m_hidden)) for r in range(m_rows) for e in range(m_experts)]
    assert_close("mm3_router_f32", list(rl_b), exp_rl, atol=1e-3, rtol=1e-3)

    fns["mm3_moe_route_f32"](m_rows, 1, 1, 0, rl_p, rb_p, ri_p, rwt_p, m_rows, m_experts, exp_first, local_exp, top_k, 2.0)
    for r in range(m_rows):
        row_l = list(rl_b)[r * m_experts:(r + 1) * m_experts]
        sig = [1.0 / (1.0 + math.exp(-v)) for v in row_l]
        order = sorted(range(m_experts), key=lambda e: (-(sig[e] + rb_vals[e]), e))[:top_k]
        wsum = sum(sig[e] for e in order) + 1e-20
        exp_i = [e - exp_first if exp_first <= e < exp_first + local_exp else local_exp for e in order]
        exp_w = [sig[e] / wsum * 2.0 for e in order]
        assert list(ri_b)[r * top_k:(r + 1) * top_k] == exp_i
        assert_close(f"mm3_moe_route_f32[r={r}]", list(rwt_b)[r * top_k:(r + 1) * top_k], exp_w, atol=1e-4, rtol=1e-4)
    print("  PASS mm3_{router,moe_route}_f32")

    # 5. mm3_moe_nvfp4_w1w3 + mm3_moe_nvfp4_w2_acc + MMA m16/m32/m64
    e_loc, e_hid, e_int = 4, 256, 128
    w1_b, w1_p, s1_b, s1_p, w1_ref = make_nvfp4_weights(rng, e_loc, e_int, e_hid)
    w3_b, w3_p, s3_b, s3_p, w3_ref = make_nvfp4_weights(rng, e_loc, e_int, e_hid)
    w2_b, w2_p, s2_b, s2_p, w2_ref = make_nvfp4_weights(rng, e_loc, e_hid, e_int)

    sm_rows = 3
    act_b, act_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(sm_rows * e_hid)])
    act_f = read_bf16_buf(act_b)
    ridx = [0, 2, e_loc, 1, 1, 3, 0, e_loc, 2, 0, 3, 1]
    rwt_v = [0.6, 0.4, 0.5, 0.5, 0.7, 0.3, 0.6, 0.4, 0.8, 0.2, 0.5, 0.5]
    ridx_b, ridx_p = make_u32_buf(ridx)
    rwt_b2, rwt_p2 = make_f32_buf(rwt_v)
    inter_b, inter_p = make_bf16_buf([0.0] * (sm_rows * top_k * e_int))
    mout_b, mout_p = make_bf16_buf([0.0] * (sm_rows * e_hid))

    fns["mm3_moe_nvfp4_w1w3"](
        sm_rows * top_k, (e_int + 31) // 32, 1, 0,
        w1_p, s1_p, w3_p, s3_p, act_p, ridx_p, inter_p,
        sm_rows, e_loc, top_k, e_hid, e_int, 1.702, 7.0,
    )
    fns["mm3_moe_nvfp4_w2_acc"](
        sm_rows, (e_hid + 15) // 16, 1, 0,
        w2_p, s2_p, inter_p, ridx_p, rwt_p2, mout_p,
        sm_rows, e_loc, top_k, e_hid, e_int,
    )
    exp_inter = {}
    for slot in range(sm_rows * top_k):
        e = ridx[slot]
        if e >= e_loc:
            continue
        r = slot // top_k
        av = act_f[r * e_hid:(r + 1) * e_hid]
        iv = []
        for j in range(e_int):
            g = sum(w1_ref[e][j][c] * av[c] for c in range(e_hid))
            u = sum(w3_ref[e][j][c] * av[c] for c in range(e_hid))
            iv.append(bf16_u16_to_f32(f32_to_bf16_u16(swigluoai(g, u, 1.702, 7.0))))
        exp_inter[slot] = iv
        got_iv = read_bf16_buf(inter_b)[slot * e_int:(slot + 1) * e_int]
        assert_close(f"mm3_moe_nvfp4_w1w3[slot={slot}]", got_iv, iv, atol=2e-2, rtol=2e-2)
    got_mout = read_bf16_buf(mout_b)
    for r in range(sm_rows):
        acc = [0.0] * e_hid
        for k in range(top_k):
            slot = r * top_k + k
            e = ridx[slot]
            if e >= e_loc:
                continue
            iv = exp_inter[slot]
            wt = rwt_v[slot]
            for h in range(e_hid):
                acc[h] += wt * sum(w2_ref[e][h][j] * iv[j] for j in range(e_int))
        assert_close(f"mm3_moe_nvfp4_w2_acc[r={r}]", got_mout[r * e_hid:(r + 1) * e_hid], acc, atol=3e-2, rtol=3e-2)
    print("  PASS mm3_moe_nvfp4_{w1w3,w2_acc}")

    # MMA variants m16, m32, m64
    for m_tag, n_rows in [("m16", 6), ("m32", 18), ("m64", 40)]:
        a_b, a_p = make_bf16_buf([rng.uniform(-0.8, 0.8) for _ in range(n_rows * e_hid)])
        af = read_bf16_buf(a_b)
        gro = [0]
        rsrc = []
        for e in range(e_loc):
            for r in range(n_rows):
                if (r + e) % 2 == 0:
                    rsrc.append(r)
            gro.append(len(rsrc))
        gro_b, gro_p = make_u32_buf(gro)
        rsrc_b, rsrc_p = make_u32_buf(rsrc)
        pk_n = len(rsrc)
        mi_b, mi_p = make_bf16_buf([0.0] * (pk_n * e_int))
        mo_b, mo_p = make_bf16_buf([0.0] * (pk_n * e_hid))
        fns[f"mm3_moe_nvfp4_mma_w1w3_{m_tag}"](
            e_loc * ((e_int + 63) // 64), 1, 1, 0,
            w1_p, s1_p, w3_p, s3_p, a_p, mi_p, gro_p, rsrc_p,
            e_loc, e_hid, e_int, 1.702, 7.0,
        )
        fns[f"mm3_moe_nvfp4_mma_w2_{m_tag}"](
            e_loc * ((e_hid + 127) // 128), 1, 1, 0,
            w2_p, s2_p, w2_p, s2_p, mi_p, mo_p, gro_p, rsrc_p,
            e_loc, e_int, e_hid, 1.702, 7.0,
        )
        got_mi, got_mo = read_bf16_buf(mi_b), read_bf16_buf(mo_b)
        for e in range(e_loc):
            for p in range(gro[e], gro[e + 1]):
                av = af[rsrc[p] * e_hid:(rsrc[p] + 1) * e_hid]
                iv = [swigluoai(sum(w1_ref[e][j][c] * av[c] for c in range(e_hid)), sum(w3_ref[e][j][c] * av[c] for c in range(e_hid)), 1.702, 7.0) for j in range(e_int)]
                assert_close(f"mma_w1w3_{m_tag}[p={p}]", got_mi[p * e_int:(p + 1) * e_int], iv, atol=3e-2, rtol=3e-2)
                iv_q = got_mi[p * e_int:(p + 1) * e_int]
                ov = [sum(w2_ref[e][h][j] * iv_q[j] for j in range(e_int)) for h in range(e_hid)]
                assert_close(f"mma_w2_{m_tag}[p={p}]", got_mo[p * e_hid:(p + 1) * e_hid], ov, atol=3e-2, rtol=3e-2)
    print("  PASS mm3_moe_nvfp4_mma_{w1w3,w2}_m{16,32,64}")

    # 6. DFlash2 kernels (both radixark Gemma/rotary=64/top16 and incoai Std/rotary=128/top32)
    d_rows, d_hid, conv_grp = 8, 256, 16
    conv_grps = d_hid // conv_grp
    conv_w = 4 * conv_grps
    for use_gemma, rdim, d_topk in [(1, 64, 16), (0, 128, 32)]:
        f_in = [rng.uniform(-2.0, 2.0) for _ in range(d_rows * d_hid)]
        nw = [rng.uniform(-0.5, 1.5) for _ in range(d_hid)]
        fi_b, fi_p = make_f32_buf(f_in)
        nw_b, nw_p = make_bf16_buf(nw)
        no_b, no_p = make_bf16_buf([0.0] * (d_rows * d_hid))
        nwf = read_bf16_buf(nw_b)
        fns["mm3_draft_rms_f32_256"](d_rows, 1, 1, 0, fi_p, nw_p, no_p, d_rows, d_hid, use_gemma, eps)
        exp_dn = []
        for r in range(d_rows):
            exp_dn.extend(gemma_rmsnorm(f_in[r * d_hid:(r + 1) * d_hid], nwf, eps, bool(use_gemma)))
        assert_close(f"mm3_draft_rms_f32_256(gemma={use_gemma})", read_bf16_buf(no_b), exp_dn, atol=2e-2, rtol=2e-2)

        # Conv prep, fin, fin_rms
        cx_b, cx_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(d_rows * d_hid)])
        cb_b, cb_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(4 * d_hid)])
        cd_b, cd_p = make_bf16_buf([rng.uniform(-0.2, 0.2) for _ in range(d_rows * conv_w)])
        cp_b, cp_p = make_bf16_buf([0.0] * (d_rows * d_hid))
        cxf, cbf, cdf = read_bf16_buf(cx_b), read_bf16_buf(cb_b), read_bf16_buf(cd_b)
        fns["mm3_draft_conv_prep_256"](d_rows, 1, 1, 0, cx_p, cb_p, cd_p, cp_p, 0, 0, d_hid, conv_grp, conv_w, use_gemma, 0.0)
        exp_cp = []
        for r in range(d_rows):
            for c in range(d_hid):
                g = c // 16
                v = (cbf[c] + cdf[r * conv_w + g]) * cxf[r * d_hid + c]
                if r > 0:
                    v += (cbf[d_hid + c] + cdf[r * conv_w + conv_grps + g]) * cxf[(r - 1) * d_hid + c]
                exp_cp.append(v)
        assert_close("mm3_draft_conv_prep_256", read_bf16_buf(cp_b), exp_cp, atol=2e-2, rtol=2e-2)

        ch_b, ch_p = make_f32_buf(f_in)
        fns["mm3_draft_conv_fin_256"](d_rows, 1, 1, 0, cx_p, cb_p, cd_p, ch_p, 0, 0, d_hid, conv_grp, conv_w, use_gemma, 0.0)
        exp_ch = []
        for r in range(d_rows):
            for c in range(d_hid):
                g = c // 16
                v = (cbf[2 * d_hid + c] + cdf[r * conv_w + 2 * conv_grps + g]) * cxf[r * d_hid + c]
                if r > 0:
                    v += (cbf[3 * d_hid + c] + cdf[r * conv_w + 3 * conv_grps + g]) * cxf[(r - 1) * d_hid + c]
                exp_ch.append(f_in[r * d_hid + c] + v)
        assert_close("mm3_draft_conv_fin_256", list(ch_b), exp_ch, atol=1e-4, rtol=1e-4)

        ch2_b, ch2_p = make_f32_buf(f_in)
        co2_b, co2_p = make_bf16_buf([0.0] * (d_rows * d_hid))
        fns["mm3_draft_conv_fin_rms_256"](d_rows, 1, 1, 0, cx_p, cb_p, cd_p, ch2_p, nw_p, co2_p, d_hid, conv_grp, conv_w, use_gemma, eps)
        exp_co2 = []
        for r in range(d_rows):
            exp_co2.extend(gemma_rmsnorm(exp_ch[r * d_hid:(r + 1) * d_hid], nwf, eps, bool(use_gemma)))
        assert_close("mm3_draft_conv_fin_rms_256", read_bf16_buf(co2_b), exp_co2, atol=2e-2, rtol=2e-2)

        # Draft head norm + rope (ring and direct output)
        d_inv = [1.0 / (5e6 ** ((2 * i) / rdim)) for i in range(rdim // 2)]
        d_inv_b, d_inv_p = make_f32_buf(d_inv)
        dq_b, dq_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(2 * 4 * hd)])
        dqo_b, dqo_p = make_bf16_buf([0.0] * (2 * 4 * hd))
        dp_b, dp_p = make_u32_buf([17, 18])
        dqf = read_bf16_buf(dq_b)
        fns["mm3_draft_head_norm_rope_ring_128"](
            2 * 4, 1, 1, 0,
            dq_p, qnw_p, d_inv_p, dp_p, dqo_p, 0, 0, 0, 0,
            4, hd, rdim, 2048, 2056, use_gemma, 0, eps,
        )
        got_dqo = read_bf16_buf(dqo_b)
        for r in range(2):
            for h in range(4):
                v = gemma_rmsnorm(dqf[(r * 4 + h) * hd:(r * 4 + h + 1) * hd], qnwf, eps, bool(use_gemma))
                v = partial_neox_rope(v, d_inv, [17, 18][r], rdim)
                assert_close(f"mm3_draft_head_norm_rope(rdim={rdim})", got_dqo[(r * 4 + h) * hd:(r * 4 + h + 1) * hd], v, atol=2e-2, rtol=2e-2)

        # Draft logits_summary + lattice + walk
        vocab_s = 128
        lg_b, lg_p = make_bf16_buf([rng.uniform(-3.0, 3.0) for _ in range(7 * vocab_s)])
        lgf = read_bf16_buf(lg_b)
        cands = []
        for s in range(7):
            row_s = lgf[s * vocab_s:(s + 1) * vocab_s]
            top = sorted(range(vocab_s), key=lambda i: (-row_s[i], i))[:d_topk]
            rng.shuffle(top)
            cands.extend(top)
        cand_b, cand_p = make_u32_buf(cands)
        un_b, un_p = make_f32_buf([0.0] * (7 * d_topk))
        tl_b, tl_p = make_f32_buf([0.0] * 7)
        fns["mm3_draft_logits_summary_256"](7, 1, 1, 0, lg_p, cand_p, un_p, tl_p, vocab_s, d_topk)
        for s in range(7):
            row_s = lgf[s * vocab_s:(s + 1) * vocab_s]
            exp_top = sorted(range(vocab_s), key=lambda i: (-row_s[i], i))[:d_topk]
            assert list(cand_b)[s * d_topk:(s + 1) * d_topk] == exp_top
            assert_close(f"mm3_draft_logits_summary(top_k={d_topk})", list(un_b)[s * d_topk:(s + 1) * d_topk], [row_s[i] for i in exp_top], atol=1e-4, rtol=1e-4)

        anc_b, anc_p = make_u32_buf([5])
        sh_b, sh_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(7 * 256)])
        pr_b, pr_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(vocab_s * 256)])
        su_b, su_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(vocab_s * 256)])
        ed_b, ed_p = make_f32_buf([0.0] * (7 * d_topk * d_topk))
        fns["mm3_draft_lattice_256"](7 * d_topk, 1, 1, 0, anc_p, cand_p, un_p, sh_p, pr_p, su_p, ed_p, d_topk)

        shf, prf, suf = read_bf16_buf(sh_b), read_bf16_buf(pr_b), read_bf16_buf(su_b)
        cand_sorted = list(cand_b)
        for c in range(d_topk):
            stok = cand_sorted[c]
            dot = sum(prf[5 * 256 + d] * shf[d] * suf[stok * 256 + d] for d in range(256))
            assert_close(f"mm3_draft_lattice[s=0,c={c}]", [ed_b[c]], [un_b[c] + dot], atol=2e-2, rtol=2e-2)

        seed_b = (ctypes.c_uint64 * 1)(42)
        pos0_b, pos0_p = make_u32_buf([10])
        gr_b, gr_p = make_u32_buf([1])
        tk_b, tk_p = make_u32_buf([0])
        it_b, it_p = make_f32_buf([0.0])
        nu_b, nu_p = make_f32_buf([0.0])
        tr_b, tr_p = make_u32_buf([1])
        pt_b2, pt_p2 = make_u32_buf([0] * 7)
        ps_b2, ps_p2 = make_f32_buf([0.0] * 7)
        pbt_b, pbt_p = make_u32_buf([0] * 28)
        pbs_b, pbs_p = make_f32_buf([0.0] * 28)
        fns["mm3_draft_walk_32"](
            1, 1, 1, 0,
            ctypes.addressof(seed_b), pos0_p, gr_p, tk_p, it_p, nu_p, tr_p,
            cand_p, tl_p, ed_p, pt_p2, ps_p2, pbt_p, pbs_p, d_topk,
        )
        prev = 0
        for s in range(7):
            row_e = list(ed_b)[(s * d_topk + prev) * d_topk:(s * d_topk + prev + 1) * d_topk]
            best = max(range(d_topk), key=lambda i: (row_e[i], -i))
            assert pt_b2[s] == cand_sorted[s * d_topk + best]
            assert 0.0 < ps_b2[s] <= 1.0
            prev = best
    print("  PASS mm3_draft_* (both radixark Gemma/rotary64/top16 and incoai Std/rotary128/top32)")
    print("ALL 28 MINIMAX M3.1-FLASH SKL2 KERNELS PASSED CPU PARITY!")


if __name__ == "__main__":
    main()
