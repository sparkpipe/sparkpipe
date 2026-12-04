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
    make_u64_buf,
    make_u8_buf,
    read_bf16_buf,
)

OUTPUT_MULTIPLIER = 0.17677669529663687
SOFT_CAP_TEMP = 20.0
QK_SCALE_FACTOR = 5.4730064863875


def make_kv_view_blob(base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages):
    raw = struct.pack("<QQIIIIQIIII", base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages, 0, 0, 1, 0, 1, 0)
    assert len(raw) == 56
    buf = (ctypes.c_uint8 * 56).from_buffer_copy(raw)
    return buf, ctypes.addressof(buf)


def rmsnorm_vec(xs, eps):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / len(xs) + eps)
    return [v * inv for v in xs]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def norm_preserving_ab(gates):
    alphas = []
    betas = []
    for w in gates:
        b = sigmoid(w / 0.3)
        a = math.sqrt(max(1e-3, sigmoid(-w / 0.3) * (1.0 + b)))
        alphas.append(a)
        betas.append(b)
    return alphas, betas


def softmax(vals):
    mx = max(vals)
    ex = [0.0 if v == float("-inf") else math.exp(v - mx) for v in vals]
    s = sum(ex)
    return [v / s for v in ex]


def bf16_round(x):
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def main():
    rng = random.Random(20261203)
    all_kernels = [
        "ms_embed_norm_pre_norm_256",
        "ms_attn_prep_store_64",
        "ms_gqa64_direct",
        "ms_gqa64_tree",
        "ms_gqa64_splitk",
        "ms_gqa64_tree_splitk",
        "ms_gqa64_reduce_onorm_gate",
        "ms_post_attn_res_pre_ffn_256",
        "ms_router_gemv_f32",
        "ms_gather_pre_expert_norm_256",
        "ms_post_ffn_gather_res_next_norm_256",
        "ms_post_expert_norm_acc_256",
        "draft_ms_split_gqa64_ring_256",
        "draft_ms_split_gqa64_dflash2_256",
        "draft_ms_qk_norm_rope_inter_64",
        "draft_ms_onorm_gate_64",
        "draft_ms_centered_rms_256",
        "draft_ms_post_res_256",
        "draft_ms_embed_to_f32_256",
        "draft_ms_softcap_bf16_256",
        "draft_ms_softcap_f32_256",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/muse_spark.skl2", all_kernels)])
    assert len(fns) == len(all_kernels)

    rows, hidden, eps, post_eps = 3, 256, 1e-5, 1e-8
    emb_b, emb_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    w0_vals = [rng.uniform(-0.4, 0.4) for _ in range(hidden)]
    w0_b, w0_p = make_f32_buf(w0_vals)
    stream_b, stream_p = make_f32_buf([0.0] * (rows * hidden))
    out_b, out_p = make_bf16_buf([0.0] * (rows * hidden))
    fns["ms_embed_norm_pre_norm_256"](rows, 1, 1, 0, emb_p, w0_p, stream_p, out_p, rows, hidden, eps)
    embf = read_bf16_buf(emb_b)
    exp_stream, exp_out = [], []
    for r in range(rows):
        s = rmsnorm_vec(embf[r * hidden:(r + 1) * hidden], eps)
        exp_stream.extend(s)
        n = rmsnorm_vec(s, eps)
        exp_out.extend(n[c] * (1.0 + w0_vals[c]) for c in range(hidden))
    assert_close("ms_embed_norm_pre_norm_256.stream", list(stream_b), exp_stream, atol=1e-4, rtol=1e-4)
    assert_close("ms_embed_norm_pre_norm_256.out", read_bf16_buf(out_b), exp_out, atol=2e-2, rtol=2e-2)
    print("  PASS ms_embed_norm_pre_norm_256")

    q_heads, kv_heads, hd = 8, 1, 64
    qkvg_w = (2 * q_heads + 2 * kv_heads) * hd
    inv_freq_vals = [500000.0 ** (-2.0 * i / hd) for i in range(hd // 2)]
    inv_freq_b, inv_freq_p = make_f32_buf(inv_freq_vals)
    pool_pages, pt_stride = 4, 4
    slot_elems = 2 * kv_heads * hd
    kv_pool_b, kv_pool_p = make_bf16_buf([0.0] * (pool_pages * 64 * slot_elems))
    pt_b, pt_p = make_u32_buf([0, 1, 2, 3])
    kv_blob, kv_blob_p = make_kv_view_blob(kv_pool_p, pt_p, pt_stride, 1, pool_pages)

    seq_len = 70
    qkvg_vals = [rng.uniform(-1.5, 1.5) for _ in range(seq_len * qkvg_w)]
    qkvg_b, qkvg_p = make_bf16_buf(qkvg_vals)
    qkvg_f = read_bf16_buf(qkvg_b)
    q_out_b, q_out_p = make_bf16_buf([0.0] * (seq_len * q_heads * hd))
    seq_of_row_b, seq_of_row_p = make_u32_buf([0] * seq_len)
    pos_list = list(range(seq_len))
    rope_pos_b, rope_pos_p = make_u32_buf(pos_list)
    store_pos_b, store_pos_p = make_u32_buf(pos_list)
    fns["ms_attn_prep_store_64"](
        seq_len, q_heads + kv_heads, 1, 0,
        kv_blob_p, qkvg_p, inv_freq_p, seq_of_row_p, rope_pos_p, store_pos_p, q_out_p,
        seq_len, q_heads, kv_heads, 1, eps,
    )

    ref_q = []
    ref_k = []
    ref_v = []
    for r in range(seq_len):
        row_v = qkvg_f[r * qkvg_w:(r + 1) * qkvg_w]
        for h in range(q_heads):
            vec = rmsnorm_vec(row_v[h * hd:(h + 1) * hd], eps)
            rot = [0.0] * hd
            for i in range(hd // 2):
                ang = pos_list[r] * inv_freq_vals[i]
                cs, sn = math.cos(ang), math.sin(ang)
                rot[i] = vec[i] * cs - vec[i + hd // 2] * sn
                rot[i + hd // 2] = vec[i + hd // 2] * cs + vec[i] * sn
            ref_q.extend(bf16_round(x) for x in rot)
        k_off = q_heads * hd
        k_vec = rmsnorm_vec(row_v[k_off:k_off + hd], eps)
        k_rot = [0.0] * hd
        for i in range(hd // 2):
            ang = pos_list[r] * inv_freq_vals[i]
            cs, sn = math.cos(ang), math.sin(ang)
            k_rot[i] = k_vec[i] * cs - k_vec[i + hd // 2] * sn
            k_rot[i + hd // 2] = k_vec[i + hd // 2] * cs + k_vec[i] * sn
        ref_k.append([bf16_round(x) for x in k_rot])
        v_off = (q_heads + kv_heads) * hd
        ref_v.append(row_v[v_off:v_off + hd])
    assert_close("ms_attn_prep_store_64.q_rope", read_bf16_buf(q_out_b), ref_q, atol=2e-2, rtol=2e-2)
    kv_pool_f = read_bf16_buf(kv_pool_b)
    for r in range(seq_len):
        base = r * slot_elems
        assert_close(f"ms_attn_prep_store_64.k[{r}]", kv_pool_f[base:base + hd], ref_k[r], atol=2e-2, rtol=2e-2)
        assert_close(f"ms_attn_prep_store_64.v[{r}]", kv_pool_f[base + hd:base + 2 * hd], ref_v[r], atol=1e-5, rtol=1e-5)

    q_nope_b, q_nope_p = make_bf16_buf([0.0] * (2 * q_heads * hd))
    fns["ms_attn_prep_store_64"](
        2, q_heads + kv_heads, 1, 0,
        kv_blob_p, qkvg_p, inv_freq_p, seq_of_row_p, rope_pos_p, store_pos_p, q_nope_p,
        2, q_heads, kv_heads, 0, eps,
    )
    ref_q_nope = []
    for r in range(2):
        row_v = qkvg_f[r * qkvg_w:(r + 1) * qkvg_w]
        for h in range(q_heads):
            ref_q_nope.extend(rmsnorm_vec(row_v[h * hd:(h + 1) * hd], eps))
    assert_close("ms_attn_prep_store_64.q_nope", read_bf16_buf(q_nope_b), ref_q_nope, atol=2e-2, rtol=2e-2)
    print("  PASS ms_attn_prep_store_64 (RoPE + NoPE + KV store)")

    fns["ms_attn_prep_store_64"](
        seq_len, q_heads + kv_heads, 1, 0,
        kv_blob_p, qkvg_p, inv_freq_p, seq_of_row_p, rope_pos_p, store_pos_p, q_out_p,
        seq_len, q_heads, kv_heads, 1, eps,
    )
    ctx_b, ctx_p = make_u32_buf([seq_len])
    window = 40
    attn_scale = QK_SCALE_FACTOR / math.sqrt(hd)
    dir_out_b, dir_out_p = make_bf16_buf([0.0] * (seq_len * q_heads * hd))
    fns["ms_gqa64_direct"](
        seq_len, kv_heads, 1, 0,
        kv_blob_p, q_out_p, qkvg_p, seq_of_row_p, ctx_p, rope_pos_p, dir_out_p,
        seq_len, q_heads, kv_heads, window, attn_scale, post_eps,
    )
    q_act = read_bf16_buf(q_out_b)
    kv_act = read_bf16_buf(kv_pool_b)
    exp_dir = []
    for r in range(seq_len):
        lm = r + 1
        st = max(0, lm - window)
        row_v = qkvg_f[r * qkvg_w:(r + 1) * qkvg_w]
        for h in range(q_heads):
            qv = q_act[(r * q_heads + h) * hd:(r * q_heads + h + 1) * hd]
            scores = []
            for p in range(st, lm):
                kv = kv_act[p * slot_elems:p * slot_elems + hd]
                scores.append(sum(qv[d] * kv[d] for d in range(hd)) * attn_scale)
            wts = softmax(scores)
            acc = [0.0] * hd
            for idx, p in enumerate(range(st, lm)):
                vv = kv_act[p * slot_elems + hd:p * slot_elems + 2 * hd]
                for d in range(hd):
                    acc[d] += wts[idx] * vv[d]
            onorm = rmsnorm_vec(acc, post_eps)
            g_off = (q_heads + 2 * kv_heads + h) * hd
            gv = row_v[g_off:g_off + hd]
            exp_dir.extend(onorm[d] * sigmoid(gv[d]) for d in range(hd))
    assert_close("ms_gqa64_direct", read_bf16_buf(dir_out_b), exp_dir, atol=2e-2, rtol=2e-2)

    splits = 4
    part_b, part_p = make_f32_buf([0.0] * (seq_len * q_heads * splits * 66))
    sp_out_b, sp_out_p = make_bf16_buf([0.0] * (seq_len * q_heads * hd))
    fns["ms_gqa64_splitk"](
        seq_len, kv_heads, splits, 0,
        kv_blob_p, q_out_p, seq_of_row_p, ctx_p, rope_pos_p, part_p,
        seq_len, q_heads, kv_heads, splits, window, attn_scale,
    )
    fns["ms_gqa64_reduce_onorm_gate"](
        seq_len, q_heads, 1, 0,
        part_p, qkvg_p, sp_out_p,
        seq_len, q_heads, kv_heads, splits, post_eps,
    )
    assert_close("ms_gqa64_splitk+reduce", read_bf16_buf(sp_out_b), exp_dir, atol=2e-2, rtol=2e-2)

    tree_rows = 2
    fork_pos = 10
    slot_off = 80
    for tr in range(tree_rows):
        phys = fork_pos + tr + slot_off
        base = phys * slot_elems
        for d in range(hd):
            kv_pool_b[base + d] = f32_to_bf16_u16(rng.uniform(-1.0, 1.0))
            kv_pool_b[base + hd + d] = f32_to_bf16_u16(rng.uniform(-1.0, 1.0))
    kv_act2 = read_bf16_buf(kv_pool_b)
    t_seq_b, t_seq_p = make_u32_buf([0, 0])
    t_ctx_b, t_ctx_p = make_u32_buf([fork_pos + tree_rows])
    t_rpos_b, t_rpos_p = make_u32_buf([fork_pos, fork_pos + 1])
    t_fk_b, t_fk_p = make_u32_buf([fork_pos, fork_pos])
    t_soff_b, t_soff_p = make_u32_buf([slot_off, slot_off])
    tree_out_b, tree_out_p = make_bf16_buf([0.0] * (tree_rows * q_heads * hd))
    fns["ms_gqa64_tree"](
        tree_rows, kv_heads, 1, 0,
        kv_blob_p, q_out_p, qkvg_p, t_seq_p, t_ctx_p, t_rpos_p, t_fk_p, t_soff_p, tree_out_p,
        tree_rows, q_heads, kv_heads, 0, attn_scale, post_eps,
    )
    exp_tree = []
    for r in range(tree_rows):
        lm = fork_pos + r + 1
        row_v = qkvg_f[r * qkvg_w:(r + 1) * qkvg_w]
        for h in range(q_heads):
            qv = q_act[(r * q_heads + h) * hd:(r * q_heads + h + 1) * hd]
            scores = []
            phys_list = [p + slot_off if p >= fork_pos else p for p in range(lm)]
            for pp in phys_list:
                kv = kv_act2[pp * slot_elems:pp * slot_elems + hd]
                scores.append(sum(qv[d] * kv[d] for d in range(hd)) * attn_scale)
            wts = softmax(scores)
            acc = [0.0] * hd
            for idx, pp in enumerate(phys_list):
                vv = kv_act2[pp * slot_elems + hd:pp * slot_elems + 2 * hd]
                for d in range(hd):
                    acc[d] += wts[idx] * vv[d]
            onorm = rmsnorm_vec(acc, post_eps)
            g_off = (q_heads + 2 * kv_heads + h) * hd
            gv = row_v[g_off:g_off + hd]
            exp_tree.extend(onorm[d] * sigmoid(gv[d]) for d in range(hd))
    assert_close("ms_gqa64_tree", read_bf16_buf(tree_out_b), exp_tree, atol=2e-2, rtol=2e-2)
    tsp_part_b, tsp_part_p = make_f32_buf([0.0] * (tree_rows * q_heads * splits * 66))
    tsp_out_b, tsp_out_p = make_bf16_buf([0.0] * (tree_rows * q_heads * hd))
    fns["ms_gqa64_tree_splitk"](
        tree_rows, kv_heads, splits, 0,
        kv_blob_p, q_out_p, t_seq_p, t_ctx_p, t_rpos_p, t_fk_p, t_soff_p, tsp_part_p,
        tree_rows, q_heads, kv_heads, splits, 0, attn_scale,
    )
    fns["ms_gqa64_reduce_onorm_gate"](
        tree_rows, q_heads, 1, 0,
        tsp_part_p, qkvg_p, tsp_out_p,
        tree_rows, q_heads, kv_heads, splits, post_eps,
    )
    assert_close("ms_gqa64_tree_splitk+reduce", read_bf16_buf(tsp_out_b), exp_tree, atol=2e-2, rtol=2e-2)
    z_fk_b, z_fk_p = make_u32_buf([0] * seq_len)
    z_so_b, z_so_p = make_u32_buf([0] * seq_len)
    z_part_b, z_part_p = make_f32_buf([0.0] * (seq_len * q_heads * splits * 66))
    z_out_b, z_out_p = make_bf16_buf([0.0] * (seq_len * q_heads * hd))
    fns["ms_gqa64_tree_splitk"](
        seq_len, kv_heads, splits, 0,
        kv_blob_p, q_out_p, seq_of_row_p, ctx_p, rope_pos_p, z_fk_p, z_so_p, z_part_p,
        seq_len, q_heads, kv_heads, splits, window, attn_scale,
    )
    fns["ms_gqa64_reduce_onorm_gate"](
        seq_len, q_heads, 1, 0,
        z_part_p, qkvg_p, z_out_p,
        seq_len, q_heads, kv_heads, splits, post_eps,
    )
    assert list(z_out_b) == list(sp_out_b), "ms_gqa64_tree_splitk (soff=0) must be bit-exact with ms_gqa64_splitk"
    print("  PASS ms_gqa64_{direct,tree,splitk,tree_splitk,reduce_onorm_gate}")

    attn_b, attn_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    attn_f = read_bf16_buf(attn_b)
    gates_attn = [rng.uniform(-1.5, 1.5) for _ in range(hidden)]
    al_a, bt_a = norm_preserving_ab(gates_attn)
    res_ab_a_b, res_ab_a_p = make_f32_buf(al_a + bt_a)
    pre_ffn_w = [rng.uniform(-0.3, 0.3) for _ in range(hidden)]
    pre_ffn_w_b, pre_ffn_w_p = make_f32_buf(pre_ffn_w)
    stream_in = [rng.uniform(-1.5, 1.5) for _ in range(rows * hidden)]
    stream_a_b, stream_a_p = make_f32_buf(stream_in)
    ffn_in_b, ffn_in_p = make_bf16_buf([0.0] * (rows * hidden))
    rt_in_b, rt_in_p = make_f32_buf([0.0] * (rows * hidden))
    fns["ms_post_attn_res_pre_ffn_256"](
        rows, 1, 1, 0,
        attn_p, res_ab_a_p, stream_a_p, pre_ffn_w_p, ffn_in_p, rt_in_p,
        rows, hidden, post_eps, eps,
    )
    exp_s1, exp_ffn = [], []
    for r in range(rows):
        an = rmsnorm_vec(attn_f[r * hidden:(r + 1) * hidden], post_eps)
        st_row = [al_a[c] * stream_in[r * hidden + c] + bt_a[c] * an[c] for c in range(hidden)]
        exp_s1.extend(st_row)
        sn = rmsnorm_vec(st_row, eps)
        exp_ffn.extend(sn[c] * (1.0 + pre_ffn_w[c]) for c in range(hidden))
    assert_close("ms_post_attn_res_pre_ffn_256.stream", list(stream_a_b), exp_s1, atol=1e-4, rtol=1e-4)
    assert_close("ms_post_attn_res_pre_ffn_256.router", list(rt_in_b), exp_ffn, atol=1e-4, rtol=1e-4)
    assert_close("ms_post_attn_res_pre_ffn_256.ffn", read_bf16_buf(ffn_in_b), exp_ffn, atol=2e-2, rtol=2e-2)
    print("  PASS ms_post_attn_res_pre_ffn_256")

    experts = 16
    rw_vals = [rng.uniform(-0.5, 0.5) for _ in range(experts * hidden)]
    rw_b, rw_p = make_f32_buf(rw_vals)
    rlog_b, rlog_p = make_f32_buf([0.0] * (rows * experts))
    fns["ms_router_gemv_f32"](rows, (experts + 7) // 8, 1, 0, rt_in_p, rw_p, rlog_p, rows, hidden, experts)
    exp_rlog = []
    rt_list = list(rt_in_b)
    for r in range(rows):
        xr = rt_list[r * hidden:(r + 1) * hidden]
        for e in range(experts):
            wr = rw_vals[e * hidden:(e + 1) * hidden]
            exp_rlog.append(sum(xr[c] * wr[c] for c in range(hidden)))
    assert_close("ms_router_gemv_f32", list(rlog_b), exp_rlog, atol=1e-3, rtol=1e-3)
    print("  PASS ms_router_gemv_f32")

    tp_deg, local_c = 4, 64
    full_c = tp_deg * local_c
    gath_vals = [rng.uniform(-2.0, 2.0) for _ in range(tp_deg * rows * local_c)]
    gath_b, gath_p = make_bf16_buf(gath_vals)
    gath_f = read_bf16_buf(gath_b)
    pe_w = [rng.uniform(-0.3, 0.3) for _ in range(full_c)]
    pe_w_b, pe_w_p = make_f32_buf(pe_w)
    pe_out_b, pe_out_p = make_bf16_buf([0.0] * (rows * full_c))
    fns["ms_gather_pre_expert_norm_256"](
        rows, 1, 1, 0, gath_p, pe_w_p, pe_out_p, rows, tp_deg, local_c, eps,
    )
    exp_pe = []
    for r in range(rows):
        flat = []
        for rk in range(tp_deg):
            off = (rk * rows + r) * local_c
            flat.extend(gath_f[off:off + local_c])
        fn = rmsnorm_vec(flat, eps)
        exp_pe.extend(fn[c] * (1.0 + pe_w[c]) for c in range(full_c))
    assert_close("ms_gather_pre_expert_norm_256", read_bf16_buf(pe_out_b), exp_pe, atol=2e-2, rtol=2e-2)
    print("  PASS ms_gather_pre_expert_norm_256")

    top_k, local_experts, mdim = 4, 4, 256
    route_expert = [0, 2, 5, 7, 5, 6, 7, 8, 1, 3, 2, 9]
    route_pr = [0, 1, 0, 0, 0, 0, 0, 0, 2, 3, 4, 0]
    route_wt = [0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25, 0.5, 0.2, 0.15, 0.15]
    packed_down_b, packed_down_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(5 * mdim)])
    packed_down_f = read_bf16_buf(packed_down_b)
    post_exp_w = [rng.uniform(-0.3, 0.3) for _ in range(mdim)]
    post_exp_w_b, post_exp_w_p = make_f32_buf(post_exp_w)
    re_b, re_p = make_u32_buf(route_expert)
    rpr_b, rpr_p = make_u32_buf(route_pr)
    rwt_b, rwt_p = make_f32_buf(route_wt)
    moe_out_b, moe_out_p = make_bf16_buf([9.0] * (rows * mdim))
    fns["ms_post_expert_norm_acc_256"](
        rows, 1, 1, 0,
        packed_down_p, post_exp_w_p, re_p, rpr_p, rwt_p, moe_out_p,
        rows, top_k, local_experts, mdim, post_eps,
    )
    exp_moe = []
    for r in range(rows):
        acc = [0.0] * mdim
        for k in range(top_k):
            idx = r * top_k + k
            if route_expert[idx] < local_experts:
                pr = route_pr[idx]
                w = route_wt[idx]
                scaled = [packed_down_f[pr * mdim + c] * (1.0 + post_exp_w[c]) for c in range(mdim)]
                normed = rmsnorm_vec(scaled, post_eps)
                for c in range(mdim):
                    acc[c] += w * normed[c]
        exp_moe.extend(acc)
    assert_close("ms_post_expert_norm_acc_256", read_bf16_buf(moe_out_b), exp_moe, atol=2e-2, rtol=2e-2)
    print("  PASS ms_post_expert_norm_acc_256 (incl. 0-local-expert row)")

    for label, next_center in [("centered_next", 1.0), ("final_standard", 0.0)]:
        gates_ffn = [rng.uniform(-1.5, 1.5) for _ in range(full_c)]
        al_f, bt_f = norm_preserving_ab(gates_ffn)
        res_ab_f_b, res_ab_f_p = make_f32_buf(al_f + bt_f)
        next_w = [rng.uniform(0.5, 1.5) if next_center == 0.0 else rng.uniform(-0.3, 0.3) for _ in range(full_c)]
        next_w_b, next_w_p = make_f32_buf(next_w)
        st_in = [rng.uniform(-1.5, 1.5) for _ in range(rows * full_c)]
        st_b, st_p = make_f32_buf(st_in)
        nxt_out_b, nxt_out_p = make_bf16_buf([0.0] * (rows * full_c))
        tap_stride = 2 * full_c
        tap_b, tap_p = make_bf16_buf([0.0] * (rows * tap_stride))
        fns["ms_post_ffn_gather_res_next_norm_256"](
            rows, 1, 1, 0,
            gath_p, pe_w_p, res_ab_f_p, st_p, next_w_p, nxt_out_p, tap_p + full_c * 2,
            rows, tp_deg, local_c, post_eps, eps, next_center, tap_stride,
        )
        exp_st, exp_nxt = [], []
        for r in range(rows):
            flat = []
            for rk in range(tp_deg):
                off = (rk * rows + r) * local_c
                flat.extend(gath_f[off:off + local_c])
            sc = [flat[c] * (1.0 + pe_w[c]) for c in range(full_c)]
            fn = rmsnorm_vec(sc, post_eps)
            sr = [al_f[c] * st_in[r * full_c + c] + bt_f[c] * fn[c] for c in range(full_c)]
            exp_st.extend(sr)
            nn = rmsnorm_vec(sr, eps)
            exp_nxt.extend(nn[c] * (next_center + next_w[c]) for c in range(full_c))
        assert_close(f"ms_post_ffn.{label}.stream", list(st_b), exp_st, atol=1e-4, rtol=1e-4)
        tap_vals = read_bf16_buf(tap_b)
        got_tap = [v for r in range(rows) for v in tap_vals[r * tap_stride + full_c:(r + 1) * tap_stride]]
        zero_tap = [v for r in range(rows) for v in tap_vals[r * tap_stride:r * tap_stride + full_c]]
        assert_close(f"ms_post_ffn.{label}.tap", got_tap, exp_st, atol=2e-2, rtol=2e-2)
        assert_close(f"ms_post_ffn.{label}.tap_pad", zero_tap, [0.0] * (rows * full_c), atol=0.0, rtol=0.0)
        assert_close(f"ms_post_ffn.{label}.next", read_bf16_buf(nxt_out_b), exp_nxt, atol=2e-2, rtol=2e-2)
    print("  PASS ms_post_ffn_gather_res_next_norm_256 (next-layer + final-norm + tap)")

    d_heads, d_kvh, d_blk, d_cols, d_win = 8, 1, 4, 24, 16
    dq_in_b, dq_in_p = make_bf16_buf([rng.uniform(-1.5, 1.5) for _ in range(d_blk * d_heads * hd)])
    dq_in_f = read_bf16_buf(dq_in_b)
    d_pos = [13, 14, 15, 16]
    d_pos_b, d_pos_p = make_u32_buf(d_pos)
    dq_out_b, dq_out_p = make_bf16_buf([0.0] * (d_blk * d_heads * hd))
    fns["draft_ms_qk_norm_rope_inter_64"](
        d_blk * d_heads, 1, 1, 0,
        dq_in_p, inv_freq_p, d_pos_p, dq_out_p, 0, 0, 0,
        0, d_heads, d_win, d_cols, 1, eps,
    )
    exp_iq = []
    for r in range(d_blk):
        for h in range(d_heads):
            vec = rmsnorm_vec(dq_in_f[(r * d_heads + h) * hd:(r * d_heads + h + 1) * hd], eps)
            rot = [0.0] * hd
            for p in range(hd // 2):
                ang = d_pos[r] * inv_freq_vals[p]
                cs, sn = math.cos(ang), math.sin(ang)
                rot[2 * p] = vec[2 * p] * cs - vec[2 * p + 1] * sn
                rot[2 * p + 1] = vec[2 * p + 1] * cs + vec[2 * p] * sn
            exp_iq.extend(rot)
    assert_close("draft_ms_qk_norm_rope_inter_64.q", read_bf16_buf(dq_out_b), exp_iq, atol=2e-2, rtol=2e-2)

    dk_in_b, dk_in_p = make_bf16_buf([rng.uniform(-1.5, 1.5) for _ in range(d_blk * d_kvh * hd)])
    dk_in_f = read_bf16_buf(dk_in_b)
    dk_cache_b, dk_cache_p = make_bf16_buf([0.0] * (2 * d_kvh * d_cols * hd))
    cache_ptr_b, cache_ptr_p = make_u64_buf([dk_cache_p])
    blk_at_b, blk_at_p = make_u32_buf([16])
    fns["draft_ms_qk_norm_rope_inter_64"](
        d_blk * d_kvh, 1, 1, 0,
        dk_in_p, inv_freq_p, d_pos_p, 0, 0, cache_ptr_p, blk_at_p,
        0, d_kvh, d_win, d_cols, 1, eps,
    )
    fns["draft_ms_qk_norm_rope_inter_64"](
        d_blk * d_kvh, 1, 1, 0,
        dk_in_p, inv_freq_p, d_pos_p, 0, 0, cache_ptr_p, blk_at_p,
        0, d_kvh, d_win, d_cols, 0, eps,
    )
    dk_cache_f = read_bf16_buf(dk_cache_b)
    for r in range(d_blk):
        vec = rmsnorm_vec(dk_in_f[r * hd:(r + 1) * hd], eps)
        rot = [0.0] * hd
        for p in range(hd // 2):
            ang = d_pos[r] * inv_freq_vals[p]
            cs, sn = math.cos(ang), math.sin(ang)
            rot[2 * p] = vec[2 * p] * cs - vec[2 * p + 1] * sn
            rot[2 * p + 1] = vec[2 * p + 1] * cs + vec[2 * p] * sn
        rc = d_pos[r] % d_win
        assert_close(f"draft_ms_qk_norm_rope_inter_64.k_ring[{r}]", dk_cache_f[rc * hd:(rc + 1) * hd], rot, atol=2e-2, rtol=2e-2)
        bc = 16 + r
        assert_close(f"draft_ms_qk_norm_rope_inter_64.k_blk[{r}]", dk_cache_f[bc * hd:(bc + 1) * hd], rot, atol=2e-2, rtol=2e-2)
    print("  PASS draft_ms_qk_norm_rope_inter_64 (Q + ring K + block K)")

    layer_kv = d_kvh * d_cols * hd
    for c in range(d_cols):
        for d in range(hd):
            dk_cache_b[c * hd + d] = f32_to_bf16_u16(rng.uniform(-1.0, 1.0))
            dk_cache_b[layer_kv + c * hd + d] = f32_to_bf16_u16(rng.uniform(-1.0, 1.0))
    kv_c_f = read_bf16_buf(dk_cache_b)
    dq_act = read_bf16_buf(dq_out_b)
    q_groups = (d_heads // d_kvh) // 4
    p_first_b, p_first_p = make_u32_buf([0])
    p_end_b, p_end_p = make_u32_buf([d_cols])
    p_masked_b, p_masked_p = make_u32_buf([1])
    valid_ring = [1 if c % 3 != 0 else 0 for c in range(d_cols)]
    vr_b, vr_p = make_u8_buf(valid_ring)
    dp_b, dp_p = make_f32_buf([0.0] * (d_heads * 2 * d_blk * 66))
    fns["draft_ms_split_gqa64_ring_256"](
        d_kvh * q_groups, 2, 1, 0,
        dq_out_p, cache_ptr_p, p_first_p, p_end_p, p_masked_p, vr_p, 0, dp_p,
        0, layer_kv, d_heads, d_kvh, q_groups, d_blk, d_cols, 12, 2, attn_scale,
    )
    for h in range(d_heads):
        for w in range(d_blk):
            qv = dq_act[(w * d_heads + h) * hd:(w * d_heads + h + 1) * hd]
            for sp in range(2):
                c0, c1 = sp * 12, min((sp + 1) * 12, d_cols)
                scores = [
                    sum(qv[d] * kv_c_f[c * hd + d] for d in range(hd)) * attn_scale
                    if valid_ring[c] else float("-inf")
                    for c in range(c0, c1)
                ]
                mx = max(scores)
                ex = [0.0 if s == float("-inf") else math.exp(s - mx) for s in scores]
                acc = [0.0] * hd
                for idx, c in enumerate(range(c0, c1)):
                    for d in range(hd):
                        acc[d] += ex[idx] * kv_c_f[layer_kv + c * hd + d]
                off = ((h * 2 + sp) * d_blk + w) * 66
                assert_close(f"draft_ms_split_gqa64_ring[h={h},w={w},sp={sp}]", list(dp_b)[off:off + hd], acc, atol=2e-2, rtol=2e-2)
                assert_close(f"draft_ms_split_gqa64_ring.ms[h={h},w={w},sp={sp}]", [dp_b[off + 64], dp_b[off + 65]], [mx, sum(ex)], atol=2e-2, rtol=2e-2)

    valid_df = [((1 << ((c % d_blk) + 1)) - 1) if c < 16 else ((1 << d_blk) - 1) for c in range(d_cols)]
    vdf_b, vdf_p = make_u8_buf(valid_df)
    dp2_b, dp2_p = make_f32_buf([0.0] * (d_heads * 2 * d_blk * 66))
    fns["draft_ms_split_gqa64_dflash2_256"](
        d_kvh * q_groups, 2, 1, 0,
        dq_out_p, cache_ptr_p, p_first_p, p_end_p, p_masked_p, vdf_p, 0, dp2_p,
        0, layer_kv, d_heads, d_kvh, q_groups, d_blk, d_cols, 12, 2, attn_scale,
    )
    for h in range(d_heads):
        for w in range(d_blk):
            qv = dq_act[(w * d_heads + h) * hd:(w * d_heads + h + 1) * hd]
            for sp in range(2):
                c0, c1 = sp * 12, min((sp + 1) * 12, d_cols)
                scores = [
                    sum(qv[d] * kv_c_f[c * hd + d] for d in range(hd)) * attn_scale
                    if (valid_df[c] & (1 << w)) else float("-inf")
                    for c in range(c0, c1)
                ]
                mx = max(scores)
                ex = [0.0 if s == float("-inf") else math.exp(s - mx) for s in scores]
                acc = [0.0] * hd
                for idx, c in enumerate(range(c0, c1)):
                    for d in range(hd):
                        acc[d] += ex[idx] * kv_c_f[layer_kv + c * hd + d]
                off = ((h * 2 + sp) * d_blk + w) * 66
                assert_close(f"draft_ms_split_gqa64_dflash2[h={h},w={w},sp={sp}]", list(dp2_b)[off:off + hd], acc, atol=2e-2, rtol=2e-2)
    print("  PASS draft_ms_split_gqa64_{ring,dflash2}_256")

    on_io_b, on_io_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(d_blk * d_heads * hd)])
    on_g_b, on_g_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(d_blk * d_heads * hd)])
    on_in_f, on_g_f = read_bf16_buf(on_io_b), read_bf16_buf(on_g_b)
    fns["draft_ms_onorm_gate_64"](d_blk * d_heads, 1, 1, 0, on_io_p, on_g_p, d_heads, post_eps)
    exp_ong = []
    for bh in range(d_blk * d_heads):
        nv = rmsnorm_vec(on_in_f[bh * hd:(bh + 1) * hd], post_eps)
        gv = on_g_f[bh * hd:(bh + 1) * hd]
        exp_ong.extend(nv[d] * sigmoid(gv[d]) for d in range(hd))
    assert_close("draft_ms_onorm_gate_64", read_bf16_buf(on_io_b), exp_ong, atol=2e-2, rtol=2e-2)
    print("  PASS draft_ms_onorm_gate_64")

    dw_b, dw_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(hidden)])
    dw_f = read_bf16_buf(dw_b)
    xf32_in = [rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)]
    xf32_b, xf32_p = make_f32_buf(xf32_in)
    c_out_b, c_out_p = make_bf16_buf([0.0] * (rows * hidden))
    fns["draft_ms_centered_rms_256"](rows, 1, 1, 0, xf32_p, dw_p, c_out_p, hidden, 1, eps)
    exp_cf32 = []
    for r in range(rows):
        xr = [bf16_round(v) for v in xf32_in[r * hidden:(r + 1) * hidden]]
        nr = rmsnorm_vec(xr, eps)
        exp_cf32.extend(nr[c] * (1.0 + dw_f[c]) for c in range(hidden))
    assert_close("draft_ms_centered_rms_256.f32", read_bf16_buf(c_out_b), exp_cf32, atol=2e-2, rtol=2e-2)
    fns["draft_ms_centered_rms_256"](rows, 1, 1, 0, emb_p, dw_p, c_out_p, hidden, 0, eps)
    exp_cbf16 = []
    for r in range(rows):
        nr = rmsnorm_vec(embf[r * hidden:(r + 1) * hidden], eps)
        exp_cbf16.extend(nr[c] * (1.0 + dw_f[c]) for c in range(hidden))
    assert_close("draft_ms_centered_rms_256.bf16", read_bf16_buf(c_out_b), exp_cbf16, atol=2e-2, rtol=2e-2)
    print("  PASS draft_ms_centered_rms_256 (f32 + bf16)")

    for label, use_w in [("attn_noweight", False), ("ffn_weight", True)]:
        st_b, st_p = make_f32_buf(stream_in)
        fns["draft_ms_post_res_256"](
            rows, 1, 1, 0,
            attn_p, dw_p if use_w else 0, res_ab_a_p, st_p, hidden, post_eps,
        )
        exp_pr = []
        for r in range(rows):
            br = attn_f[r * hidden:(r + 1) * hidden]
            if use_w:
                br = [br[c] * (1.0 + dw_f[c]) for c in range(hidden)]
            bn = rmsnorm_vec(br, post_eps)
            exp_pr.extend(al_a[c] * stream_in[r * hidden + c] + bt_a[c] * bn[c] for c in range(hidden))
        assert_close(f"draft_ms_post_res_256.{label}", list(st_b), exp_pr, atol=1e-4, rtol=1e-4)
    print("  PASS draft_ms_post_res_256 (attn + ffn)")

    e2f_b, e2f_p = make_f32_buf([0.0] * (rows * hidden))
    fns["draft_ms_embed_to_f32_256"](1, 1, 1, 0, emb_p, e2f_p, rows * hidden)
    assert_close("draft_ms_embed_to_f32_256", list(e2f_b), embf, atol=1e-6, rtol=1e-6)
    print("  PASS draft_ms_embed_to_f32_256")

    sc_vals = [rng.uniform(-40.0, 40.0) for _ in range(rows * hidden)]
    sc_bf_b, sc_bf_p = make_bf16_buf(sc_vals)
    sc_bf_in = read_bf16_buf(sc_bf_b)
    sc_f32_b, sc_f32_p = make_f32_buf(sc_vals)
    sdc = OUTPUT_MULTIPLIER / SOFT_CAP_TEMP
    fns["draft_ms_softcap_bf16_256"](1, 1, 1, 0, sc_bf_p, rows * hidden, sdc, SOFT_CAP_TEMP)
    fns["draft_ms_softcap_f32_256"](1, 1, 1, 0, sc_f32_p, rows * hidden, sdc, SOFT_CAP_TEMP)
    exp_sc_bf = [SOFT_CAP_TEMP * math.tanh(x * sdc) for x in sc_bf_in]
    exp_sc_f32 = [SOFT_CAP_TEMP * math.tanh(x * sdc) for x in sc_vals]
    assert_close("draft_ms_softcap_bf16_256", read_bf16_buf(sc_bf_b), exp_sc_bf, atol=0.1, rtol=2e-2)
    assert_close("draft_ms_softcap_f32_256", list(sc_f32_b), exp_sc_f32, atol=1e-4, rtol=1e-4)
    print("  PASS draft_ms_softcap_{bf16,f32}_256")
    print("PASS test_muse_spark_skl2_cpu: all 20 Muse Spark target + drafter kernels verified")


if __name__ == "__main__":
    main()
