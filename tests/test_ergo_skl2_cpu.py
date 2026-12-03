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
    f32_to_bf16_u16,
    make_bf16_buf,
    make_f32_buf,
    make_u32_buf,
    make_u8_buf,
    read_bf16_buf,
)

FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def bf16_round(x: float) -> float:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def rmsnorm_f32(xs, ws, eps=1e-12):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / len(xs) + eps)
    return [v * inv * w for v, w in zip(xs, ws)]


def softplus_ref(w: float) -> float:
    if w > 20.0:
        return w
    if w < -20.0:
        return math.exp(w)
    return math.log1p(math.exp(w))


def residual_gate_ref(branch_normed, residual, gw):
    bg = 1.0 / (1.0 + math.exp(-gw))
    sp = softplus_ref(gw)
    rg = math.sqrt(1.0 + bg) * math.exp(-0.5 * sp)
    return bg * branch_normed + rg * residual


def rope_turns_hi_lo(head_dim=128, theta=1_000_000.0):
    hi, lo, inv_f32 = [], [], []
    for p in range(head_dim // 2):
        inv = struct.unpack("<f", struct.pack("<f", 1.0 / (theta ** ((2.0 * p) / head_dim))))[0]
        inv_f32.append(inv)
        turns = float(inv) / (2.0 * math.pi)
        h = struct.unpack("<f", struct.pack("<f", turns))[0]
        l = struct.unpack("<f", struct.pack("<f", turns - float(h)))[0]
        hi.append(h)
        lo.append(l)
    return hi, lo, inv_f32


def make_kv_view_blob(base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages):
    raw = struct.pack("<QQIIIIQIIII", base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages, 0, 0, 1, 0, 1, 0)
    assert len(raw) == 56
    buf = (ctypes.c_uint8 * 56).from_buffer_copy(raw)
    return buf, ctypes.addressof(buf)


def ue8m0_to_f32(u: int) -> float:
    return math.ldexp(1.0, u - 127)


def pack_mxfp4_row(rng, k_dim):
    raw_u8 = []
    sc_u8 = []
    vals = []
    for _ in range(k_dim // 32):
        exp = rng.randint(120, 129)
        sc_u8.append(exp)
        sc = ue8m0_to_f32(exp)
        for _ in range(16):
            lo = rng.randint(0, 15)
            hi = rng.randint(0, 15)
            raw_u8.append(lo | (hi << 4))
            vals.append(FP4_LUT[lo] * sc)
            vals.append(FP4_LUT[hi] * sc)
    return raw_u8, sc_u8, vals


def main():
    rng = random.Random(20261203)
    ergo_kernels = [
        "ergo_bf16_to_f32",
        "ergo_f32_to_bf16_strided",
        "ergo_relu2_bf16",
        "ergo_rmsnorm_f32_to_bf16",
        "ergo_post_norm_res_gate_f32",
        "ergo_shared_norm_add_bf16",
        "ergo_expert_rmsnorm_packed_256",
        "ergo_attn_prep_store_rope",
        "ergo_attn_prep_store_nope",
        "ergo_attn_prep_store_local_rope",
        "ergo_attn_prep_store_local_nope",
        "ergo_moe_weighted_finalize_256",
    ]
    mma_kernels = [
        "ergo_moe_fast_up_relu2_128",
        "ergo_mxfp4_experts_m1_up_relu2_256",
        "ergo_mxfp4_experts_m4_up_relu2_256",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/ergo.skl2", ergo_kernels),
        ("skl2/kernels/moe_mma.skl2", mma_kernels),
    ])
    assert len(fns) == len(ergo_kernels) + len(mma_kernels)

    # 1. ergo_bf16_to_f32 & ergo_f32_to_bf16_strided
    rows, hidden = 3, 256
    src_vals = [rng.uniform(-3.0, 3.0) for _ in range(rows * hidden)]
    src_bf16, src_bf16_p = make_bf16_buf(src_vals)
    dst_f32, dst_f32_p = make_f32_buf([0.0] * (rows * hidden))
    fns["ergo_bf16_to_f32"](((rows * hidden) // 4 + 255) // 256, 1, 1, 0, src_bf16_p, dst_f32_p, rows * hidden)
    assert_close("ergo_bf16_to_f32", list(dst_f32), read_bf16_buf(src_bf16), atol=1e-6, rtol=1e-6)

    stride = hidden * 5
    tap_buf, tap_p = make_bf16_buf([0.0] * (rows * stride))
    tap_offset = 2 * hidden
    fns["ergo_f32_to_bf16_strided"]((hidden // 4 + 255) // 256, rows, 1, 0, dst_f32_p, tap_p + tap_offset * 2, rows, hidden, stride)
    tap_read = read_bf16_buf(tap_buf)
    for r in range(rows):
        got_slice = tap_read[r * stride + tap_offset : r * stride + tap_offset + hidden]
        exp_slice = read_bf16_buf(src_bf16)[r * hidden : (r + 1) * hidden]
        assert_close(f"ergo_f32_to_bf16_strided_r{r}", got_slice, exp_slice, atol=1e-5, rtol=1e-5)

    # 2. ergo_relu2_bf16
    r2_in = [rng.uniform(-4.0, 4.0) for _ in range(rows * hidden)]
    r2_buf, r2_p = make_bf16_buf(r2_in)
    r2_in_bf = read_bf16_buf(r2_buf)
    fns["ergo_relu2_bf16"](((rows * hidden) // 8 + 255) // 256, 1, 1, 0, r2_p, r2_p, rows * hidden)
    r2_exp = [bf16_round(max(v, 0.0) ** 2) for v in r2_in_bf]
    assert_close("ergo_relu2_bf16", read_bf16_buf(r2_buf), r2_exp, atol=2e-2, rtol=2e-2)

    # 3. ergo_rmsnorm_f32_to_bf16
    eps = 1e-12
    x_f32_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    w_f32_vals = [rng.uniform(-0.5, 4.0) for _ in range(hidden)]
    x_f32, x_f32_p = make_f32_buf(x_f32_vals)
    w_f32, w_f32_p = make_f32_buf(w_f32_vals)
    norm_out, norm_out_p = make_bf16_buf([0.0] * (rows * hidden))
    fns["ergo_rmsnorm_f32_to_bf16"](rows, 1, 1, 0, x_f32_p, w_f32_p, norm_out_p, rows, hidden, eps)
    norm_exp = []
    for r in range(rows):
        norm_exp.extend(bf16_round(v) for v in rmsnorm_f32(x_f32_vals[r * hidden : (r + 1) * hidden], w_f32_vals, eps))
    assert_close("ergo_rmsnorm_f32_to_bf16", read_bf16_buf(norm_out), norm_exp, atol=2e-2, rtol=2e-2)

    # 4. ergo_post_norm_res_gate_f32 (covering extreme Ergo scale logits -15.4..+17.8)
    br_vals = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    br_bf16, br_p = make_bf16_buf(br_vals)
    br_q = read_bf16_buf(br_bf16)
    pn_w = [rng.uniform(-0.6, 8.5) for _ in range(hidden)]
    rg_w = [rng.uniform(-15.5, 17.9) for _ in range(hidden)]
    res_init = [rng.uniform(-3.0, 3.0) for _ in range(rows * hidden)]
    pn_buf, pn_p = make_f32_buf(pn_w)
    rg_buf, rg_p = make_f32_buf(rg_w)
    res_buf, res_p = make_f32_buf(res_init)
    fns["ergo_post_norm_res_gate_f32"](rows, 1, 1, 0, br_p, pn_p, rg_p, res_p, rows, hidden, eps)
    res_exp = []
    for r in range(rows):
        bn = rmsnorm_f32(br_q[r * hidden : (r + 1) * hidden], pn_w, eps)
        for c in range(hidden):
            res_exp.append(residual_gate_ref(bn[c], res_init[r * hidden + c], rg_w[c]))
    assert_close("ergo_post_norm_res_gate_f32", list(res_buf), res_exp, atol=1e-4, rtol=1e-4)

    # 5. ergo_attn_prep_store_{rope,nope,local_rope,local_nope} including 1M context positions
    tp_deg, heads, kvh, hd = 4, 8, 2, 128
    fused = (heads + 2 * kvh) * hd
    local_rows = fused // tp_deg
    local_v4 = local_rows // 4
    arows = 4
    positions_list = [0, 17, 524287, 1000001]
    store_pos_list = [0, 1, 2, 3]
    seq_list = [0, 0, 0, 0]
    logical_qkv = [[rng.uniform(-2.0, 2.0) for _ in range(fused)] for _ in range(arows)]
    gathered_flat = [0.0] * (tp_deg * arows * local_rows)
    for rk in range(tp_deg):
        for r in range(arows):
            dst0 = (rk * arows + r) * local_rows
            src0 = rk * local_rows
            gathered_flat[dst0 : dst0 + local_rows] = logical_qkv[r][src0 : src0 + local_rows]
    gath_bf16, gath_p = make_bf16_buf(gathered_flat)
    gath_q = read_bf16_buf(gath_bf16)
    logical_q = [[0.0] * fused for _ in range(arows)]
    for rk in range(tp_deg):
        for r in range(arows):
            dst0 = (rk * arows + r) * local_rows
            logical_q[r][rk * local_rows : (rk + 1) * local_rows] = gath_q[dst0 : dst0 + local_rows]

    qn_w = [rng.uniform(0.4, 2.6) for _ in range(hd)]
    kn_w = [rng.uniform(0.2, 2.2) for _ in range(hd)]
    qn_buf, qn_p = make_f32_buf(qn_w)
    kn_buf, kn_p = make_f32_buf(kn_w)
    t_hi, t_lo, inv_f32 = rope_turns_hi_lo(hd, 1_000_000.0)
    thi_buf, thi_p = make_f32_buf(t_hi)
    tlo_buf, tlo_p = make_f32_buf(t_lo)
    pos_buf, pos_p = make_u32_buf(positions_list)
    spos_buf, spos_p = make_u32_buf(store_pos_list)
    seq_buf, seq_p = make_u32_buf(seq_list)

    slot_elems = 2 * kvh * hd
    kv_pool, kv_pool_p = make_bf16_buf([0.0] * (64 * slot_elems))
    pt_buf, pt_p = make_u32_buf([0])
    kv_view_buf, kv_view_p = make_kv_view_blob(kv_pool_p, pt_p, 1, 1, 1)

    def ref_head_qk(raw_vec, w_vec, pos, use_rope):
        nrm = [bf16_round(v) for v in rmsnorm_f32(raw_vec, w_vec, eps)]
        if not use_rope:
            return nrm
        out = [0.0] * hd
        for p in range(hd // 2):
            ang = float(pos) * float(inv_f32[p])
            c = bf16_round(math.cos(ang))
            s = bf16_round(math.sin(ang))
            x0, x1 = nrm[2 * p], nrm[2 * p + 1]
            out[2 * p] = bf16_round(x0 * c - x1 * s)
            out[2 * p + 1] = bf16_round(x1 * c + x0 * s)
        return out

    for use_rope, kname in [(True, "ergo_attn_prep_store_rope"), (False, "ergo_attn_prep_store_nope")]:
        q_out, q_out_p = make_bf16_buf([0.0] * (arows * heads * hd))
        kv_pool2, kv_pool2_p = make_bf16_buf([0.0] * (64 * slot_elems))
        kv_view2, kv_view2_p = make_kv_view_blob(kv_pool2_p, pt_p, 1, 1, 1)
        gx = (heads + 2 * kvh + 7) // 8
        fns[kname](gx, arows, 1, 0, gath_p, qn_p, kn_p, pos_p, spos_p, seq_p, thi_p, tlo_p, kv_view2_p, q_out_p, arows, heads, kvh, tp_deg, local_v4, eps)
        q_got = read_bf16_buf(q_out)
        kv_got = read_bf16_buf(kv_pool2)
        for r in range(arows):
            for h in range(heads):
                exp = ref_head_qk(logical_q[r][h * hd : (h + 1) * hd], qn_w, positions_list[r], use_rope)
                got = q_got[(r * heads + h) * hd : (r * heads + h + 1) * hd]
                assert_close(f"{kname}_q_r{r}_h{h}", got, exp, atol=2e-2, rtol=2e-2)
            for kh in range(kvh):
                exp_k = ref_head_qk(logical_q[r][(heads + kh) * hd : (heads + kh + 1) * hd], kn_w, positions_list[r], use_rope)
                got_k = kv_got[store_pos_list[r] * slot_elems + kh * hd : store_pos_list[r] * slot_elems + (kh + 1) * hd]
                assert_close(f"{kname}_k_r{r}_h{kh}", got_k, exp_k, atol=2e-2, rtol=2e-2)
                exp_v = logical_q[r][(heads + kvh + kh) * hd : (heads + kvh + kh + 1) * hd]
                got_v = kv_got[store_pos_list[r] * slot_elems + (kvh + kh) * hd : store_pos_list[r] * slot_elems + (kvh + kh + 1) * hd]
                assert_close(f"{kname}_v_r{r}_h{kh}", got_v, exp_v, atol=1e-5, rtol=1e-5)

    # Local prefill prep_store (rope & nope)
    rank_heads, q_first, kv_first, local_kvh = 2, 4, 1, 1
    for use_rope, kname in [(True, "ergo_attn_prep_store_local_rope"), (False, "ergo_attn_prep_store_local_nope")]:
        ql_out, ql_out_p = make_bf16_buf([0.0] * (arows * rank_heads * hd))
        kv_cur, kv_cur_p = make_bf16_buf([0.0] * (local_kvh * arows * 2 * hd))
        kv_pool3, kv_pool3_p = make_bf16_buf([0.0] * (64 * slot_elems))
        kv_view3, kv_view3_p = make_kv_view_blob(kv_pool3_p, pt_p, 1, 1, 1)
        fns[kname](arows, 1, 1, 0, gath_p, qn_p, kn_p, pos_p, spos_p, seq_p, thi_p, tlo_p, kv_view3_p, ql_out_p, kv_cur_p, arows, heads, kvh, tp_deg, local_v4, q_first, rank_heads, kv_first, local_kvh, eps)
        ql_got = read_bf16_buf(ql_out)
        kvc_got = read_bf16_buf(kv_cur)
        for r in range(arows):
            for th in range(rank_heads):
                exp = ref_head_qk(logical_q[r][(q_first + th) * hd : (q_first + th + 1) * hd], qn_w, positions_list[r], use_rope)
                got = ql_got[(r * rank_heads + th) * hd : (r * rank_heads + th + 1) * hd]
                assert_close(f"{kname}_q_r{r}_h{th}", got, exp, atol=2e-2, rtol=2e-2)
            exp_k = ref_head_qk(logical_q[r][(heads + kv_first) * hd : (heads + kv_first + 1) * hd], kn_w, positions_list[r], use_rope)
            assert_close(f"{kname}_kvcur_k_r{r}", kvc_got[(r * 2) * hd : (r * 2 + 1) * hd], exp_k, atol=2e-2, rtol=2e-2)
            exp_v = logical_q[r][(heads + kvh + kv_first) * hd : (heads + kvh + kv_first + 1) * hd]
            assert_close(f"{kname}_kvcur_v_r{r}", kvc_got[(r * 2 + 1) * hd : (r * 2 + 2) * hd], exp_v, atol=1e-5, rtol=1e-5)

    # 6. ergo_expert_rmsnorm_packed_256 + ergo_moe_weighted_finalize_256 + ergo_shared_norm_add_bf16
    le_cnt, top_k, mrows = 4, 8, 2
    routes = mrows * top_k
    gro_list = [0, 2, 3, 5, 6]
    active_p = gro_list[le_cnt]
    packed_exp_list = [0, 0, 1, 2, 2, 3] + [le_cnt] * (routes - active_p)
    eout_vals = [rng.uniform(-2.0, 2.0) for _ in range(routes * hidden)]
    eout_bf16, eout_p = make_bf16_buf(eout_vals)
    eout_in = read_bf16_buf(eout_bf16)
    enorm_vals = [rng.uniform(0.3, 3.0) for _ in range(le_cnt * hidden)]
    enorm_buf, enorm_p = make_f32_buf(enorm_vals)
    pexp_buf, pexp_p = make_u32_buf(packed_exp_list)
    gro_buf, gro_p = make_u32_buf(gro_list)
    fns["ergo_expert_rmsnorm_packed_256"](routes, 1, 1, 0, eout_p, enorm_p, pexp_p, gro_p, le_cnt, hidden, eps)
    eout_after = read_bf16_buf(eout_bf16)
    for p in range(routes):
        got = eout_after[p * hidden : (p + 1) * hidden]
        if p < active_p:
            le = packed_exp_list[p]
            exp = [bf16_round(v) for v in rmsnorm_f32(eout_in[p * hidden : (p + 1) * hidden], enorm_vals[le * hidden : (le + 1) * hidden], eps)]
        else:
            exp = eout_in[p * hidden : (p + 1) * hidden]
        assert_close(f"ergo_expert_rmsnorm_p{p}", got, exp, atol=2e-2, rtol=2e-2)

    rexp = [0, 1, 4, 2, 4, 4, 4, 4, 0, 4, 2, 3, 4, 4, 4, 4]
    rpr = [0, 2, 6, 3, 7, 8, 9, 10, 1, 11, 4, 5, 12, 13, 14, 15]
    rwt = [rng.uniform(0.05, 0.4) if e < le_cnt else 0.0 for e in rexp]
    routed_scale = math.sqrt(8.0)
    rexp_buf, rexp_p = make_u32_buf(rexp)
    rpr_buf, rpr_p = make_u32_buf(rpr)
    rwt_buf, rwt_p = make_f32_buf(rwt)
    rout_bf16, rout_p = make_bf16_buf([0.0] * (mrows * hidden))
    fns["ergo_moe_weighted_finalize_256"]((hidden // 8 + 255) // 256, mrows, 1, 0, eout_p, rpr_p, rexp_p, rwt_p, rout_p, top_k, le_cnt, hidden, routed_scale)
    rout_got = read_bf16_buf(rout_bf16)
    rout_exp = []
    for r in range(mrows):
        acc = [0.0] * hidden
        for k in range(top_k):
            idx = r * top_k + k
            if rexp[idx] < le_cnt:
                w = bf16_round(rwt[idx] * routed_scale)
                pr = rpr[idx]
                for c in range(hidden):
                    acc[c] += w * eout_after[pr * hidden + c]
        rout_exp.extend(bf16_round(v) for v in acc)
    assert_close("ergo_moe_weighted_finalize_256", rout_got, rout_exp, atol=3e-2, rtol=3e-2)

    sh_vals = [rng.uniform(-2.0, 2.0) for _ in range(mrows * hidden)]
    sh_bf16, sh_p = make_bf16_buf(sh_vals)
    sh_in = read_bf16_buf(sh_bf16)
    sh_nw = [rng.uniform(0.2, 4.0) for _ in range(hidden)]
    sh_nw_buf, sh_nw_p = make_f32_buf(sh_nw)
    comb_bf16, comb_p = make_bf16_buf([0.0] * (mrows * hidden))
    fns["ergo_shared_norm_add_bf16"](mrows, 1, 1, 0, sh_p, sh_nw_p, rout_p, comb_p, mrows, hidden, eps)
    comb_exp = []
    for r in range(mrows):
        sn = [bf16_round(v) for v in rmsnorm_f32(sh_in[r * hidden : (r + 1) * hidden], sh_nw, eps)]
        for c in range(hidden):
            comb_exp.append(bf16_round(rout_got[r * hidden + c] + sn[c]))
    assert_close("ergo_shared_norm_add_bf16", read_bf16_buf(comb_bf16), comb_exp, atol=3e-2, rtol=3e-2)

    # 7. MXFP4 ReLU2 up_proj kernels (skinny + MMA m1 + MMA m4)
    mk, mn, me, mtok = 256, 128, 2, 3
    w_raw, s_raw, w_f32 = [], [], []
    for _ in range(me * mn):
        r8, s8, rf = pack_mxfp4_row(rng, mk)
        w_raw.extend(r8)
        s_raw.extend(s8)
        w_f32.append(rf)
    w_buf, w_p = make_u8_buf(w_raw)
    s_buf, s_p = make_u8_buf(s_raw)
    act_vals = [rng.uniform(-1.5, 1.5) for _ in range(mtok * mk)]
    act_bf16, act_p = make_bf16_buf(act_vals)
    act_q = read_bf16_buf(act_bf16)
    mgro = [0, 2, 4]
    msrc = [0, 2, 1, 0]
    mgro_buf, mgro_p = make_u32_buf(mgro)
    msrc_buf, msrc_p = make_u32_buf(msrc)
    exp_up = []
    for e in range(me):
        for p in range(mgro[e], mgro[e + 1]):
            tok = msrc[p]
            av = act_q[tok * mk : (tok + 1) * mk]
            for col in range(mn):
                dot = sum(a * b for a, b in zip(av, w_f32[e * mn + col]))
                rv = max(bf16_round(dot), 0.0)
                exp_up.append(bf16_round(rv * rv))

    up_skinny, up_skinny_p = make_bf16_buf([0.0] * (len(msrc) * mn))
    fns["ergo_moe_fast_up_relu2_128"](16, 1, 1, 0, w_p, s_p, act_p, msrc_p, mgro_p, up_skinny_p, mtok, mk, mn, me)
    assert_close("ergo_moe_fast_up_relu2_128", read_bf16_buf(up_skinny), exp_up, atol=5e-2, rtol=3e-2)

    for m_tiles, kname in [(1, "ergo_mxfp4_experts_m1_up_relu2_256"), (4, "ergo_mxfp4_experts_m4_up_relu2_256")]:
        up_mma, up_mma_p = make_bf16_buf([0.0] * (len(msrc) * mn))
        sh_bytes = 2 * (m_tiles * 16) * 256 + 2 * 128 * 64 + (me + 1) * 4
        fns[kname](4, 1, 1, sh_bytes, w_p, s_p, 0, 0, act_p, up_mma_p, mgro_p, msrc_p, me, mk, mn)
        assert_close(kname, read_bf16_buf(up_mma), exp_up, atol=8e-2, rtol=4e-2)

    print("PASS test_ergo_skl2_cpu (15 kernels verified against exact modeling_ergo.py reference equations)")


if __name__ == "__main__":
    main()
