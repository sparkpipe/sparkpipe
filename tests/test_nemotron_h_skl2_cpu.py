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

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def rbf16(x):
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def sigmoid(x):
    return 0.0 if x < -88.0 else 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    if x > 20.0:
        return x
    if x < -12.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def rmsnorm_bf16(xs, ws, eps=1e-5):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) / len(xs) + eps)
    return [rbf16(rbf16(xs[i] * inv) * ws[i]) for i in range(len(xs))]


def softmax(vals):
    mx = max(vals)
    ex = [math.exp(v - mx) for v in vals]
    s = sum(ex)
    return [v / s for v in ex]


def neox_rope_vec(vec, pos, inv_freq, rotary_dim):
    out = list(vec)
    half = rotary_dim // 2
    for d in range(half):
        ang = float(pos) * inv_freq[d]
        cs = math.cos(ang)
        sn = math.sin(ang)
        v0, v1 = vec[d], vec[d + half]
        out[d] = rbf16(v0 * cs - v1 * sn)
        out[d + half] = rbf16(v0 * sn + v1 * cs)
    return out


def make_kv_view_blob(base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages):
    raw = struct.pack("<QQIIIIQIIII", base_ptr, pt_ptr, pt_stride, seq_cnt, pool_pages, 0, 0, 1, 0, 1, 0)
    assert len(raw) == 56
    buf = (ctypes.c_uint8 * 56).from_buffer_copy(raw)
    return buf, ctypes.addressof(buf)


def ue4m3_decode(byte_val):
    m = byte_val & 0x7F
    if m == 0x7F:
        m = 0x7E
    return e4m3_u8_to_f32(m)


def pack_nvfp4_matrix(rng, rows, cols, gscale):
    assert cols % 16 == 0
    w_bytes = []
    s_bytes = []
    deq = []
    for _ in range(rows):
        row_deq = []
        for blk in range(cols // 16):
            sb = rng.randint(16, 80)
            sc = ue4m3_decode(sb) * gscale
            s_bytes.append(sb)
            for p in range(8):
                n0 = rng.randint(0, 15)
                n1 = rng.randint(0, 15)
                w_bytes.append(n0 | (n1 << 4))
                row_deq.append(E2M1_LUT[n0] * sc)
                row_deq.append(E2M1_LUT[n1] * sc)
        deq.append(row_deq)
    return w_bytes, s_bytes, deq


def main():
    rng = random.Random(20261204)
    all_kernels = [
        "nem_rmsnorm_256",
        "nem_residual_add_rmsnorm_256",
        "nem_relu2_256",
        "nem_add_bf16_256",
        "nem_mamba_state_copy_256",
        "nem_mamba_conv1d_step",
        "nem_mamba_ssm_scan",
        "nem_mamba_norm_gated_256",
        "nem_mamba_norm_gated_sq_256",
        "nem_mamba_norm_gated_apply_256",
        "nem_gqa_store_kv_128",
        "nem_gqa_attend_128",
        "nem_moe_sigmoid_group_topk_256",
        "nem_moe_relu2_up_bf16",
        "nem_moe_relu2_up_fp8",
        "nem_moe_relu2_up_nvfp4",
        "nem_moe_relu2_bf16",
        "nem_moe_relu2_fp8",
        "nem_moe_relu2_nvfp4",
        "nem_fp8_tensor_linear_256",
        "nem_fp8_tensor_linear_f32_256",
        "nem_nvfp4_linear_256",
        "nem_mtp_fuse_256",
        "nem_embed_gather_256",
        "nem_argmax_f32_256",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([("skl2/kernels/nemotron_h.skl2", all_kernels)])
    assert len(fns) == 25

    # 1. RMSNorm + Fused Residual Add RMSNorm + ReLU^2 + Add BF16 + State Copy
    rows, hidden, eps = 3, 256, 1e-5
    x_bf, x_p = make_bf16_buf([rng.uniform(-2.5, 2.5) for _ in range(rows * hidden)])
    d_bf, d_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(rows * hidden)])
    w_bf, w_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(hidden)])
    o_bf, o_p = make_bf16_buf([0.0] * (rows * hidden))
    xf = read_bf16_buf(x_bf)
    df = read_bf16_buf(d_bf)
    wf = read_bf16_buf(w_bf)
    fns["nem_rmsnorm_256"](rows, 1, 1, 0, x_p, w_p, o_p, rows, hidden, eps)
    exp_n = []
    for r in range(rows):
        exp_n.extend(rmsnorm_bf16(xf[r * hidden:(r + 1) * hidden], wf, eps))
    assert_close("nem_rmsnorm_256", read_bf16_buf(o_bf), exp_n, atol=1e-2, rtol=1e-2)

    fns["nem_residual_add_rmsnorm_256"](rows, 1, 1, 0, x_p, d_p, w_p, o_p, rows, hidden, eps)
    exp_res = [rbf16(xf[i] + df[i]) for i in range(rows * hidden)]
    exp_rn = []
    for r in range(rows):
        exp_rn.extend(rmsnorm_bf16(exp_res[r * hidden:(r + 1) * hidden], wf, eps))
    assert_close("nem_residual_add_rmsnorm_256.res", read_bf16_buf(x_bf), exp_res, atol=1e-5, rtol=1e-5)
    assert_close("nem_residual_add_rmsnorm_256.norm", read_bf16_buf(o_bf), exp_rn, atol=1e-2, rtol=1e-2)

    r_in, r_in_p = make_bf16_buf([rng.uniform(-3.0, 3.0) for _ in range(512)])
    r_out, r_out_p = make_bf16_buf([0.0] * 512)
    r_inf = read_bf16_buf(r_in)
    fns["nem_relu2_256"](2, 1, 1, 0, r_in_p, r_out_p, 512)
    assert_close("nem_relu2_256", read_bf16_buf(r_out), [rbf16(max(v, 0.0) ** 2) for v in r_inf], atol=1e-2, rtol=1e-2)

    a_b, a_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(512)])
    af0 = read_bf16_buf(a_b)
    fns["nem_add_bf16_256"](2, 1, 1, 0, a_p, r_in_p, 512)
    assert_close("nem_add_bf16_256", read_bf16_buf(a_b), [rbf16(af0[i] + r_inf[i]) for i in range(512)], atol=1e-5, rtol=1e-5)

    cp_src, cp_src_p = make_u32_buf([rng.getrandbits(32) for _ in range(300)])
    cp_dst, cp_dst_p = make_u32_buf([0] * 300)
    fns["nem_mamba_state_copy_256"](2, 1, 1, 0, cp_src_p, cp_dst_p, 300)
    assert list(cp_dst) == list(cp_src)
    print("  PASS nem_{rmsnorm,residual_add_rmsnorm,relu2,add_bf16,mamba_state_copy}_256")

    # 2. Mamba-2 Conv1d + Multi-step SSM Scan (prefill + decode + tree-verify rollback) + Grouped RMSNormGated (local & TP-split)
    for head_dim in (64, 80):
        local_heads, local_groups, d_state = 4, 2, 128
        local_d_inner = local_heads * head_dim
        local_conv_dim = local_d_inner + 2 * local_groups * d_state
        proj_stride = local_d_inner + local_conv_dim + local_heads
        n_seqs, seq_lens = 2, [5, 3]
        tot_rows = sum(seq_lens)

        proj_b, proj_p = make_bf16_buf([rng.uniform(-0.6, 0.6) for _ in range(tot_rows * proj_stride)])
        proj_f = read_bf16_buf(proj_b)
        cw_b, cw_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(local_conv_dim * 4)])
        cb_b, cb_p = make_bf16_buf([rng.uniform(-0.2, 0.2) for _ in range(local_conv_dim)])
        cwf, cbf = read_bf16_buf(cw_b), read_bf16_buf(cb_b)
        cstate_b, cstate_p = make_bf16_buf([0.0] * (n_seqs * local_conv_dim * 4))
        xbc_out_b, xbc_out_p = make_bf16_buf([0.0] * (tot_rows * local_conv_dim))

        seq_of_row_vals = [0] * seq_lens[0] + [1] * seq_lens[1]
        seq_row_begin_vals = [0, seq_lens[0], tot_rows]
        sor_b, sor_p = make_u32_buf(seq_of_row_vals)
        srb_b, srb_p = make_u32_buf(seq_row_begin_vals)

        fns["nem_mamba_conv1d_step"](
            (local_conv_dim + 255) // 256, n_seqs, 1, 0,
            proj_p, cw_p, cb_p, cstate_p, xbc_out_p,
            sor_p, srb_p, 0, 0, 0, 0, 0,
            n_seqs, local_conv_dim, proj_stride, local_d_inner, 1,
        )

        # Reference conv1d
        ref_cstate = [[0.0] * (local_conv_dim * 4) for _ in range(n_seqs)]
        ref_xbc = [0.0] * (tot_rows * local_conv_dim)
        for s_idx in range(n_seqs):
            for r in range(seq_row_begin_vals[s_idx], seq_row_begin_vals[s_idx + 1]):
                for ch in range(local_conv_dim):
                    st = ref_cstate[s_idx]
                    base = ch * 4
                    s0, s1, s2 = st[base + 1], st[base + 2], st[base + 3]
                    s3 = proj_f[r * proj_stride + local_d_inner + ch]
                    st[base], st[base + 1], st[base + 2], st[base + 3] = s0, s1, s2, s3
                    acc = s0 * cwf[base] + s1 * cwf[base + 1] + s2 * cwf[base + 2] + s3 * cwf[base + 3] + cbf[ch]
                    ref_xbc[r * local_conv_dim + ch] = rbf16(silu(acc))
        assert_close(f"nem_mamba_conv1d_step(hd={head_dim})", read_bf16_buf(xbc_out_b), ref_xbc, atol=1e-2, rtol=1e-2)

        # SSM Scan in FP32
        alog_vals = [math.log(float(h + 1)) for h in range(local_heads)]
        d_vals = [rng.uniform(0.5, 1.5) for _ in range(local_heads)]
        dtb_vals = [rng.uniform(-2.0, -0.5) for _ in range(local_heads)]
        alog_b, alog_p = make_f32_buf(alog_vals)
        dskip_b, dskip_p = make_f32_buf(d_vals)
        dtb_b, dtb_p = make_f32_buf(dtb_vals)
        ssm_st_b, ssm_st_p = make_f32_buf([0.0] * (n_seqs * local_heads * head_dim * d_state))
        y_out_b, y_out_p = make_f32_buf([0.0] * (tot_rows * local_d_inner))
        dt_off = local_d_inner + local_conv_dim
        dt_min, dt_max = 0.0, 1e30

        fns["nem_mamba_ssm_scan"](
            local_heads, n_seqs, 1, 0,
            xbc_out_p, proj_p, alog_p, dskip_p, dtb_p, ssm_st_p, y_out_p,
            sor_p, srb_p, 0, 0, 0, 0, 0,
            n_seqs, local_heads, head_dim, d_state, local_groups, local_conv_dim,
            proj_stride, dt_off, 1, dt_min, dt_max,
        )

        xbc_f = read_bf16_buf(xbc_out_b)
        ref_y = [0.0] * (tot_rows * local_d_inner)
        hpg = local_heads // local_groups
        ref_ssm = [[[[0.0] * d_state for _ in range(head_dim)] for _ in range(local_heads)] for _ in range(n_seqs)]
        for s_idx in range(n_seqs):
            for r in range(seq_row_begin_vals[s_idx], seq_row_begin_vals[s_idx + 1]):
                for h in range(local_heads):
                    g = h // hpg
                    a_neg = -math.exp(alog_vals[h])
                    dt_raw = proj_f[r * proj_stride + dt_off + h]
                    dt = min(max(softplus(dt_raw + dtb_vals[h]), dt_min), dt_max)
                    dA = math.exp(dt * a_neg)
                    b_base = r * local_conv_dim + local_d_inner + g * d_state
                    c_base = r * local_conv_dim + local_d_inner + (local_groups + g) * d_state
                    for d in range(head_dim):
                        xv = xbc_f[r * local_conv_dim + h * head_dim + d]
                        st = ref_ssm[s_idx][h][d]
                        dot = 0.0
                        for n in range(d_state):
                            st[n] = st[n] * dA + (dt * xbc_f[b_base + n]) * xv
                            dot += st[n] * xbc_f[c_base + n]
                        ref_y[r * local_d_inner + h * head_dim + d] = dot + d_vals[h] * xv
        assert_close(f"nem_mamba_ssm_scan(hd={head_dim})", list(y_out_b), ref_y, atol=1e-4, rtol=1e-4)

        # Verify tree-verify branching with state_loads / state_saves & commit=0 leaves live state untouched!
        if head_dim == 64:
            live_c_before = list(cstate_b)
            live_s_before = list(ssm_st_b)
            # Tree on seq 0: root row 0 saves to snap 0, child1 row 1 continues from row 0, child2 row 2 reloads snap 0 (1-based lid=1)
            t_rows = 3
            t_proj_b, t_proj_p = make_bf16_buf([rng.uniform(-0.5, 0.5) for _ in range(t_rows * proj_stride)])
            t_xbc_b, t_xbc_p = make_bf16_buf([0.0] * (t_rows * local_conv_dim))
            t_y_b, t_y_p = make_f32_buf([0.0] * (t_rows * local_d_inner))
            t_sor_b, t_sor_p = make_u32_buf([0, 0, 0])
            t_srb_b, t_srb_p = make_u32_buf([0, 3])
            t_sl_b, t_sl_p = make_u32_buf([0, 0, 1])
            t_ss_b, t_ss_p = make_u32_buf([1, 0, 0])
            csnap_b, csnap_p = make_bf16_buf([0.0] * (8 * local_conv_dim * 4))
            ssnap_b, ssnap_p = make_f32_buf([0.0] * (8 * local_heads * head_dim * d_state))
            fns["nem_mamba_conv1d_step"](
                (local_conv_dim + 255) // 256, 1, 1, 0,
                t_proj_p, cw_p, cb_p, cstate_p, t_xbc_p,
                t_sor_p, t_srb_p, 0, 0, t_sl_p, t_ss_p, csnap_p,
                1, local_conv_dim, proj_stride, local_d_inner, 0,
            )
            fns["nem_mamba_ssm_scan"](
                local_heads, 1, 1, 0,
                t_xbc_p, t_proj_p, alog_p, dskip_p, dtb_p, ssm_st_p, t_y_p,
                t_sor_p, t_srb_p, 0, 0, t_sl_p, t_ss_p, ssnap_p,
                1, local_heads, head_dim, d_state, local_groups, local_conv_dim,
                proj_stride, dt_off, 0, dt_min, dt_max,
            )
            assert list(cstate_b) == live_c_before, "commit=0 mutated conv_state!"
            assert list(ssm_st_b) == live_s_before, "commit=0 mutated ssm_state!"
            # Verify branch 2 (row 2) matches sequential [row0, row2] on a fresh copy!
            sri2_b, sri2_p = make_u32_buf([0, 2])
            srb2_b, srb2_p = make_u32_buf([0, 2])
            t2_xbc_b, t2_xbc_p = make_bf16_buf([0.0] * (t_rows * local_conv_dim))
            t2_y_b, t2_y_p = make_f32_buf([0.0] * (t_rows * local_d_inner))
            fns["nem_mamba_conv1d_step"](
                (local_conv_dim + 255) // 256, 1, 1, 0,
                t_proj_p, cw_p, cb_p, cstate_p, t2_xbc_p,
                t_sor_p, srb2_p, sri2_p, 0, 0, 0, 0,
                1, local_conv_dim, proj_stride, local_d_inner, 0,
            )
            fns["nem_mamba_ssm_scan"](
                local_heads, 1, 1, 0,
                t2_xbc_p, t_proj_p, alog_p, dskip_p, dtb_p, ssm_st_p, t2_y_p,
                t_sor_p, srb2_p, sri2_p, 0, 0, 0, 0,
                1, local_heads, head_dim, d_state, local_groups, local_conv_dim,
                proj_stride, dt_off, 0, dt_min, dt_max,
            )
            assert_close(
                "nem_mamba_tree_branch2",
                list(t_y_b)[2 * local_d_inner:3 * local_d_inner],
                list(t2_y_b)[2 * local_d_inner:3 * local_d_inner],
                atol=1e-5, rtol=1e-5,
            )

        # Grouped RMSNormGated (local tp <= n_groups) AND split (tp > n_groups, 2 ranks sharing 1 group)
        nw_b, nw_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(local_d_inner)])
        nwf = read_bf16_buf(nw_b)
        ng_out_b, ng_out_p = make_bf16_buf([0.0] * (tot_rows * local_d_inner))
        fns["nem_mamba_norm_gated_256"](tot_rows, local_groups, 1, 0, y_out_p, proj_p, nw_p, ng_out_p, tot_rows, local_d_inner, proj_stride, local_groups, eps)
        gsz = local_d_inner // local_groups
        exp_ng = [0.0] * (tot_rows * local_d_inner)
        for r in range(tot_rows):
            for g in range(local_groups):
                gb = g * gsz
                ygs = [ref_y[r * local_d_inner + gb + c] * silu(proj_f[r * proj_stride + gb + c]) for c in range(gsz)]
                inv = 1.0 / math.sqrt(sum(v * v for v in ygs) / gsz + eps)
                for c in range(gsz):
                    exp_ng[r * local_d_inner + gb + c] = rbf16((ygs[c] * inv) * nwf[gb + c])
        assert_close(f"nem_mamba_norm_gated_256(hd={head_dim})", read_bf16_buf(ng_out_b), exp_ng, atol=1e-2, rtol=1e-2)

        if head_dim == 64:
            # Split test: split group 0 (size gsz=128) across 2 ranks of 64 elements each
            half_g = gsz // 2
            y_r0, y_r0_p = make_f32_buf([ref_y[r * local_d_inner + c] for r in range(tot_rows) for c in range(half_g)])
            y_r1, y_r1_p = make_f32_buf([ref_y[r * local_d_inner + half_g + c] for r in range(tot_rows) for c in range(half_g)])
            g_r0, g_r0_p = make_bf16_buf([proj_f[r * proj_stride + c] for r in range(tot_rows) for c in range(half_g)])
            g_r1, g_r1_p = make_bf16_buf([proj_f[r * proj_stride + half_g + c] for r in range(tot_rows) for c in range(half_g)])
            yg0_b, yg0_p = make_f32_buf([0.0] * (tot_rows * half_g))
            yg1_b, yg1_p = make_f32_buf([0.0] * (tot_rows * half_g))
            sq0_b, sq0_p = make_f32_buf([0.0] * (tot_rows * 4))
            sq1_b, sq1_p = make_f32_buf([0.0] * (tot_rows * 4))
            fns["nem_mamba_norm_gated_sq_256"](tot_rows, 1, 1, 0, y_r0_p, g_r0_p, yg0_p, sq0_p, tot_rows, half_g, half_g)
            fns["nem_mamba_norm_gated_sq_256"](tot_rows, 1, 1, 0, y_r1_p, g_r1_p, yg1_p, sq1_p, tot_rows, half_g, half_g)
            gath_sq, gath_sq_p = make_f32_buf(list(sq0_b) + list(sq1_b))
            nw0_b, nw0_p = make_bf16_buf(nwf[:half_g])
            out0_b, out0_p = make_bf16_buf([0.0] * (tot_rows * half_g))
            fns["nem_mamba_norm_gated_apply_256"](tot_rows, 1, 1, 0, yg0_p, gath_sq_p, nw0_p, out0_p, tot_rows, half_g, gsz, 0, 2, eps)
            exp_r0 = [exp_ng[r * local_d_inner + c] for r in range(tot_rows) for c in range(half_g)]
            assert_close("nem_mamba_norm_gated_split_tp", read_bf16_buf(out0_b), exp_r0, atol=1e-2, rtol=1e-2)
    print("  PASS nem_mamba_{conv1d_step,ssm_scan,tree_verify,norm_gated,norm_gated_sq/apply} (hd=64,80)")

    # 3. GQA d=128 Store + Attend (both NoPE and RoPE + tree-verify fork/slot_off)
    qh, kvh, hd, page_slots, n_tok = 4, 2, 128, 8, 12
    slot_bytes = kvh * hd * 2 * 2
    pool_pages = 4
    qk_scale = 1.0 / math.sqrt(hd)
    for use_rope in (0, 1):
        rot_dim = 64 if use_rope else 0
        inv_f = [1.0 / (500000.0 ** (2.0 * i / max(rot_dim, 2))) for i in range(max(rot_dim // 2, 1))]
        inv_b, inv_p = make_f32_buf(inv_f)
        kv_pool = (ctypes.c_uint8 * (pool_pages * page_slots * slot_bytes))()
        pt_b, pt_p = make_u32_buf([0, 1, 2, 3])
        kv_blob, kv_blob_p = make_kv_view_blob(ctypes.addressof(kv_pool), pt_p, 4, 1, pool_pages)
        q_all_b, q_all_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * qh * hd)])
        k_all_b, k_all_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * kvh * hd)])
        v_all_b, v_all_p = make_bf16_buf([rng.uniform(-1.0, 1.0) for _ in range(n_tok * kvh * hd)])
        q0_f, k0_f, v0_f = read_bf16_buf(q_all_b), read_bf16_buf(k_all_b), read_bf16_buf(v_all_b)
        sq_b, sq_p = make_u32_buf([0] * n_tok)
        ps_b, ps_p = make_u32_buf(list(range(n_tok)))
        ctx_b, ctx_p = make_u32_buf([n_tok])
        fns["nem_gqa_store_kv_128"](
            n_tok, qh + kvh, 1, 0,
            kv_blob_p, q_all_p, k_all_p, v_all_p, inv_p, sq_p, ps_p, ps_p,
            n_tok, qh, kvh, rot_dim, use_rope, page_slots,
        )
        attn_out_b, attn_out_p = make_bf16_buf([0.0] * (n_tok * qh * hd))
        fns["nem_gqa_attend_128"](
            n_tok, qh, 1, 0,
            kv_blob_p, q_all_p, sq_p, ctx_p, ps_p, 0, 0, attn_out_p,
            n_tok, qh, kvh, page_slots, qk_scale,
        )
        # Reference Q, K after optional RoPE
        qr_ref, kr_ref = [], []
        for t in range(n_tok):
            for h in range(qh):
                sl = q0_f[(t * qh + h) * hd:(t * qh + h + 1) * hd]
                qr_ref.extend(neox_rope_vec(sl, t, inv_f, rot_dim) if use_rope else sl)
            for h in range(kvh):
                sl = k0_f[(t * kvh + h) * hd:(t * kvh + h + 1) * hd]
                kr_ref.extend(neox_rope_vec(sl, t, inv_f, rot_dim) if use_rope else sl)
        exp_att = []
        for t in range(n_tok):
            for h in range(qh):
                kh = h // (qh // kvh)
                qv = qr_ref[(t * qh + h) * hd:(t * qh + h + 1) * hd]
                logits = [sum(qv[d] * kr_ref[(u * kvh + kh) * hd + d] for d in range(hd)) * qk_scale for u in range(t + 1)]
                ws = softmax(logits)
                for d in range(hd):
                    exp_att.append(rbf16(sum(ws[u] * v0_f[(u * kvh + kh) * hd + d] for u in range(t + 1))))
        assert_close(f"nem_gqa_attend_128(rope={use_rope})", read_bf16_buf(attn_out_b), exp_att, atol=2e-2, rtol=2e-2)
    print("  PASS nem_gqa_{store_kv,attend}_128 (NoPE & RoPE)")

    # 4. Sigmoid Group Top-K Router: 128E top-6 (n_group=1) & 512E top-22 (n_group=1 & n_group=8, topk_group=4)
    for n_exp, tk, ng, tkg, nrm, rsc, fe, le in (
        (128, 6, 1, 1, 1, 2.5, 0, 128),
        (512, 22, 1, 1, 1, 5.0, 128, 128),
        (256, 8, 8, 4, 1, 2.5, 64, 64),
    ):
        r_rows = 2
        lg_vals = [rng.uniform(-4.0, 4.0) for _ in range(r_rows * n_exp)]
        bi_vals = [rng.uniform(-0.4, 0.4) for _ in range(n_exp)]
        lg_b, lg_p = make_f32_buf(lg_vals)
        bi_b, bi_p = make_f32_buf(bi_vals)
        oi_b, oi_p = make_u32_buf([0] * (r_rows * tk))
        ow_b, ow_p = make_f32_buf([0.0] * (r_rows * tk))
        fns["nem_moe_sigmoid_group_topk_256"](
            r_rows, 1, 1, 0, lg_p, bi_p, oi_p, ow_p,
            r_rows, n_exp, tk, ng, tkg, nrm, rsc, fe, le,
        )
        for r in range(r_rows):
            sigs = [sigmoid(lg_vals[r * n_exp + e]) for e in range(n_exp)]
            sc = [sigs[e] + bi_vals[e] for e in range(n_exp)]
            if ng > 1 and tkg < ng:
                gsz = n_exp // ng
                gscores = []
                for g in range(ng):
                    sl = sorted(sc[g * gsz:(g + 1) * gsz], reverse=True)
                    gscores.append((-(sl[0] + sl[1]), g))
                gscores.sort()
                keep_g = {g for _, g in gscores[:tkg]}
                sc = [sc[e] if (e // gsz) in keep_g else 0.0 for e in range(n_exp)]
            ranked = sorted([(-sc[e], e) for e in range(n_exp)])
            chosen = [e for _, e in ranked[:tk]]
            wsum = sum(sigs[e] for e in chosen)
            exp_idx = [(e - fe) if (fe <= e < fe + le) else 0xFFFFFFFF for e in chosen]
            exp_wt = [((sigs[e] / (wsum + 1e-20)) if nrm else sigs[e]) * rsc for e in chosen]
            assert list(oi_b)[r * tk:(r + 1) * tk] == exp_idx, f"router idx mismatch ({n_exp}E ng={ng})"
            assert_close(f"nem_moe_router({n_exp}E ng={ng}).wt", list(ow_b)[r * tk:(r + 1) * tk], exp_wt, atol=1e-4, rtol=1e-4)
    print("  PASS nem_moe_sigmoid_group_topk_256 (128E top-6, 512E top-22, 256E 8g/4g)")

    # 5. MoE ReLU^2 Experts (BF16, FP8 per-tensor, NVFP4) + Per-tensor FP8 Linear (BF16 & F32) + NVFP4 Linear (K=336!)
    m_rows, m_loc, m_tk, m_dim, m_inter = 2, 4, 3, 128, 128
    act_b, act_p = make_bf16_buf([rng.uniform(-0.8, 0.8) for _ in range(m_rows * m_dim)])
    act_f = read_bf16_buf(act_b)
    ridx_vals = [1, 0xFFFFFFFF, 3, 2, 0, 0xFFFFFFFF]
    rwt_vals = [2.1, 1.4, 1.5, 1.8, 2.2, 1.0]
    ridx_b, ridx_p = make_u32_buf(ridx_vals)
    rwt_b, rwt_p = make_f32_buf(rwt_vals)

    # 5a. BF16 MoE
    up_bf_b, up_bf_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(m_loc * m_inter * m_dim)])
    dn_bf_b, dn_bf_p = make_bf16_buf([rng.uniform(-0.4, 0.4) for _ in range(m_loc * m_dim * m_inter)])
    up_bf_f, dn_bf_f = read_bf16_buf(up_bf_b), read_bf16_buf(dn_bf_b)
    inter_b, inter_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_inter))
    mout_b, mout_p = make_bf16_buf([0.0] * (m_rows * m_dim))
    fns["nem_moe_relu2_up_bf16"](m_rows * m_tk, (m_inter + 15) // 16, 1, 0, up_bf_p, act_p, ridx_p, inter_p, m_rows, m_loc, m_tk, m_dim, m_inter)
    fns["nem_moe_relu2_bf16"](m_rows, (m_dim + 15) // 16, 1, 0, dn_bf_p, inter_p, ridx_p, rwt_p, mout_p, m_rows, m_loc, m_tk, m_dim, m_inter)

    def ref_moe_run(up_mat, dn_mat):
        ei = [0.0] * (m_rows * m_tk * m_inter)
        for slot in range(m_rows * m_tk):
            e = ridx_vals[slot]
            if e >= m_loc:
                continue
            r = slot // m_tk
            for o in range(m_inter):
                d = sum(up_mat[e][o][c] * act_f[r * m_dim + c] for c in range(m_dim))
                ei[slot * m_inter + o] = rbf16(max(d, 0.0) ** 2)
        eo = []
        for r in range(m_rows):
            for o in range(m_dim):
                tot = 0.0
                for k in range(m_tk):
                    slot = r * m_tk + k
                    e = ridx_vals[slot]
                    if e >= m_loc:
                        continue
                    d = sum(dn_mat[e][o][c] * ei[slot * m_inter + c] for c in range(m_inter))
                    tot += rbf16(d) * rwt_vals[slot]
                eo.append(rbf16(tot))
        return ei, eo

    up_m_bf = [[up_bf_f[(e * m_inter + o) * m_dim:(e * m_inter + o + 1) * m_dim] for o in range(m_inter)] for e in range(m_loc)]
    dn_m_bf = [[dn_bf_f[(e * m_dim + o) * m_inter:(e * m_dim + o + 1) * m_inter] for o in range(m_dim)] for e in range(m_loc)]
    exp_i_bf, exp_o_bf = ref_moe_run(up_m_bf, dn_m_bf)
    assert_close("nem_moe_relu2_up_bf16", read_bf16_buf(inter_b), exp_i_bf, atol=1e-2, rtol=1e-2)
    assert_close("nem_moe_relu2_bf16", read_bf16_buf(mout_b), exp_o_bf, atol=2e-2, rtol=2e-2)

    # 5b. FP8 Per-Tensor MoE
    up_fp8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(m_loc * m_inter * m_dim)]
    dn_fp8 = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(m_loc * m_dim * m_inter)]
    up_sc = [rng.uniform(0.05, 0.25) for _ in range(m_loc)]
    dn_sc = [rng.uniform(0.05, 0.25) for _ in range(m_loc)]
    up_fp8_b, up_fp8_p = make_u8_buf(up_fp8)
    dn_fp8_b, dn_fp8_p = make_u8_buf(dn_fp8)
    up_sc_b, up_sc_p = make_f32_buf(up_sc)
    dn_sc_b, dn_sc_p = make_f32_buf(dn_sc)
    inter_fp8_b, inter_fp8_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_inter))
    mout_fp8_b, mout_fp8_p = make_bf16_buf([0.0] * (m_rows * m_dim))
    fns["nem_moe_relu2_up_fp8"](m_rows * m_tk, (m_inter + 15) // 16, 1, 0, up_fp8_p, up_sc_p, act_p, ridx_p, inter_fp8_p, m_rows, m_loc, m_tk, m_dim, m_inter)
    fns["nem_moe_relu2_fp8"](m_rows, (m_dim + 15) // 16, 1, 0, dn_fp8_p, dn_sc_p, inter_fp8_p, ridx_p, rwt_p, mout_fp8_p, m_rows, m_loc, m_tk, m_dim, m_inter)
    up_m_fp8 = [[[e4m3_u8_to_f32(up_fp8[(e * m_inter + o) * m_dim + c]) * up_sc[e] for c in range(m_dim)] for o in range(m_inter)] for e in range(m_loc)]
    dn_m_fp8 = [[[e4m3_u8_to_f32(dn_fp8[(e * m_dim + o) * m_inter + c]) * dn_sc[e] for c in range(m_inter)] for o in range(m_dim)] for e in range(m_loc)]
    exp_i_fp8, exp_o_fp8 = ref_moe_run(up_m_fp8, dn_m_fp8)
    assert_close("nem_moe_relu2_up_fp8", read_bf16_buf(inter_fp8_b), exp_i_fp8, atol=1e-2, rtol=1e-2)
    assert_close("nem_moe_relu2_fp8", read_bf16_buf(mout_fp8_b), exp_o_fp8, atol=2e-2, rtol=2e-2)

    # 5c. NVFP4 MoE
    up_nv_w, up_nv_sb, up_nv_gs, up_m_nv = [], [], [], []
    dn_nv_w, dn_nv_sb, dn_nv_gs, dn_m_nv = [], [], [], []
    for e in range(m_loc):
        g1, g2 = rng.uniform(0.02, 0.08), rng.uniform(0.02, 0.08)
        up_nv_gs.append(g1)
        dn_nv_gs.append(g2)
        wb1, sb1, dq1 = pack_nvfp4_matrix(rng, m_inter, m_dim, g1)
        wb2, sb2, dq2 = pack_nvfp4_matrix(rng, m_dim, m_inter, g2)
        up_nv_w.extend(wb1)
        up_nv_sb.extend(sb1)
        up_m_nv.append(dq1)
        dn_nv_w.extend(wb2)
        dn_nv_sb.extend(sb2)
        dn_m_nv.append(dq2)
    up_sblob = list(struct.pack(f"<{m_loc}f", *up_nv_gs)) + up_nv_sb
    dn_sblob = list(struct.pack(f"<{m_loc}f", *dn_nv_gs)) + dn_nv_sb
    up_nw_b, up_nw_p = make_u8_buf(up_nv_w)
    dn_nw_b, dn_nw_p = make_u8_buf(dn_nv_w)
    up_ns_b, up_ns_p = make_u8_buf(up_sblob)
    dn_ns_b, dn_ns_p = make_u8_buf(dn_sblob)
    inter_nv_b, inter_nv_p = make_bf16_buf([0.0] * (m_rows * m_tk * m_inter))
    mout_nv_b, mout_nv_p = make_bf16_buf([0.0] * (m_rows * m_dim))
    fns["nem_moe_relu2_up_nvfp4"](m_rows * m_tk, (m_inter + 15) // 16, 1, 0, up_nw_p, up_ns_p, act_p, ridx_p, inter_nv_p, m_rows, m_loc, m_tk, m_dim, m_inter)
    fns["nem_moe_relu2_nvfp4"](m_rows, (m_dim + 15) // 16, 1, 0, dn_nw_p, dn_ns_p, inter_nv_p, ridx_p, rwt_p, mout_nv_p, m_rows, m_loc, m_tk, m_dim, m_inter)
    exp_i_nv, exp_o_nv = ref_moe_run(up_m_nv, dn_m_nv)
    assert_close("nem_moe_relu2_up_nvfp4", read_bf16_buf(inter_nv_b), exp_i_nv, atol=1e-2, rtol=1e-2)
    assert_close("nem_moe_relu2_nvfp4", read_bf16_buf(mout_nv_b), exp_o_nv, atol=2e-2, rtol=2e-2)
    print("  PASS nem_moe_relu2_{up_,}{bf16,fp8,nvfp4}")

    # 6. Per-tensor FP8 Linear (BF16 & F32) + NVFP4 Linear with K=336 (div by 16, not 32!)
    lk, ln = 128, 48
    lin_w = [f32_to_e4m3_u8(rng.uniform(-2.0, 2.0)) for _ in range(ln * lk)]
    lin_sc = 0.125
    lin_wb, lin_wp = make_u8_buf(lin_w)
    lin_sb, lin_sp = make_f32_buf([lin_sc])
    lin_obf, lin_obf_p = make_bf16_buf([0.0] * (m_rows * ln))
    lin_of32, lin_of32_p = make_f32_buf([0.0] * (m_rows * ln))
    fns["nem_fp8_tensor_linear_256"](m_rows, (ln + 15) // 16, 1, 0, lin_wp, lin_sp, act_p, lin_obf_p, m_rows, lk, ln)
    fns["nem_fp8_tensor_linear_f32_256"](m_rows, (ln + 15) // 16, 1, 0, lin_wp, lin_sp, act_p, lin_of32_p, m_rows, lk, ln)
    exp_lf32 = [
        sum(e4m3_u8_to_f32(lin_w[o * lk + c]) * act_f[r * lk + c] for c in range(lk)) * lin_sc
        for r in range(m_rows) for o in range(ln)
    ]
    assert_close("nem_fp8_tensor_linear_f32_256", list(lin_of32), exp_lf32, atol=1e-3, rtol=1e-3)
    assert_close("nem_fp8_tensor_linear_256", read_bf16_buf(lin_obf), [rbf16(v) for v in exp_lf32], atol=1e-2, rtol=1e-2)

    nvk, nvn, nvgs = 336, 32, 0.05
    nva_b, nva_p = make_bf16_buf([rng.uniform(-0.8, 0.8) for _ in range(m_rows * nvk)])
    nva_f = read_bf16_buf(nva_b)
    nvw, nvs, nvdq = pack_nvfp4_matrix(rng, nvn, nvk, nvgs)
    nv_wb, nv_wp = make_u8_buf(nvw)
    nv_sb, nv_sp = make_u8_buf(list(struct.pack("<f", nvgs)) + nvs)
    nv_ob, nv_op = make_bf16_buf([0.0] * (m_rows * nvn))
    fns["nem_nvfp4_linear_256"](m_rows, (nvn + 15) // 16, 1, 0, nv_wp, nv_sp, nva_p, nv_op, m_rows, nvk, nvn)
    exp_nv = [rbf16(sum(nvdq[o][c] * nva_f[r * nvk + c] for c in range(nvk))) for r in range(m_rows) for o in range(nvn)]
    assert_close("nem_nvfp4_linear_256(K=336)", read_bf16_buf(nv_ob), exp_nv, atol=1e-2, rtol=1e-2)
    print("  PASS nem_{fp8_tensor_linear,fp8_tensor_linear_f32,nvfp4_linear}_256")

    # 7. MTP Fuse + Embed Gather + Argmax F32
    emb_b, emb_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    hid_b, hid_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(rows * hidden)])
    ew_b, ew_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(hidden)])
    hw_b, hw_p = make_bf16_buf([rng.uniform(0.5, 1.5) for _ in range(hidden)])
    cat_b, cat_p = make_bf16_buf([0.0] * (rows * 2 * hidden))
    ef, hf, ewf, hwf = read_bf16_buf(emb_b), read_bf16_buf(hid_b), read_bf16_buf(ew_b), read_bf16_buf(hw_b)
    fns["nem_mtp_fuse_256"](rows, 1, 1, 0, emb_p, hid_p, ew_p, hw_p, cat_p, rows, hidden, eps)
    exp_cat = []
    for r in range(rows):
        exp_cat.extend(rmsnorm_bf16(ef[r * hidden:(r + 1) * hidden], ewf, eps))
        exp_cat.extend(rmsnorm_bf16(hf[r * hidden:(r + 1) * hidden], hwf, eps))
    assert_close("nem_mtp_fuse_256", read_bf16_buf(cat_b), exp_cat, atol=1e-2, rtol=1e-2)

    v_off, v_cnt, eh = 100, 16, 64
    et_b, et_p = make_bf16_buf([rng.uniform(-2.0, 2.0) for _ in range(v_cnt * eh)])
    et_f = read_bf16_buf(et_b)
    tids_b, tids_p = make_u32_buf([105, 42])
    eo_b, eo_p = make_bf16_buf([0.0] * (2 * eh))
    fns["nem_embed_gather_256"](2, 1, 1, 0, et_p, tids_p, eo_p, 2, eh, v_off, v_cnt)
    assert_close("nem_embed_gather_256", read_bf16_buf(eo_b), et_f[5 * eh:6 * eh] + [0.0] * eh, atol=1e-6, rtol=1e-6)

    vlen = 603
    lg_a = [rng.uniform(-5.0, 5.0) for _ in range(2 * vlen)]
    lg_a[311] = 9.5
    lg_a[420] = 9.5
    lg_a[vlen + 601] = 12.25
    lga_b, lga_p = make_f32_buf(lg_a)
    amt_b, amt_p = make_u32_buf([0, 0])
    amv_b, amv_p = make_f32_buf([0.0, 0.0])
    fns["nem_argmax_f32_256"](2, 1, 1, 0, lga_p, amt_p, amv_p, 2, vlen, 1000)
    assert list(amt_b) == [1311, 1601], f"argmax mismatch: {list(amt_b)}"
    assert_close("nem_argmax_f32_256.vals", list(amv_b), [9.5, 12.25], atol=1e-5, rtol=1e-5)
    print("  PASS nem_{mtp_fuse,embed_gather,argmax_f32}_256")
    print("ALL 25 NEMOTRON-H SKL2 CPU KERNEL PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
