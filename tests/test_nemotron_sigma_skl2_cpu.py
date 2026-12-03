#!/usr/bin/env python3
import ctypes
import math
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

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
    read_bf16_buf,
)


def bf16_round(x: float) -> float:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def splitmix64(val: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (val + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def box_muller_ref(seed: int, step: int, block_idx: int, idx: int) -> float:
    pair = idx >> 1
    odd = idx & 1
    k0 = splitmix64(((block_idx << 32) | pair) ^ seed)
    h1 = splitmix64(k0 ^ ((0x9E3779B9 << 32) | step))
    h2 = splitmix64(h1)
    u1 = (((h1 >> 32) >> 8) + 0.5) * 5.9604644775390625e-8
    u2 = (((h2 >> 32) >> 8) + 0.5) * 5.9604644775390625e-8
    rad = math.sqrt(-2.0 * math.log(u1))
    ang = 6.283185307179586 * u2
    return rad * math.cos(ang) if odd == 0 else rad * math.sin(ang)


def yarn_inv_freq_ref(head_dim=128, theta=1_000_000.0, max_pos=4096, orig_max=16384, beta_fast=32.0, beta_slow=1.0):
    factor = float(max_pos) / float(orig_max)

    def corr_dim(n_rot):
        return head_dim * math.log(orig_max / (n_rot * 2.0 * math.pi)) / (2.0 * math.log(theta))

    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), head_dim - 1)
    out = []
    for i in range(head_dim // 2):
        pos_freq = theta ** ((2.0 * i) / head_dim)
        inv_ext = 1.0 / pos_freq
        inv_int = 1.0 / (factor * pos_freq)
        ramp = (i - low) / max(high - low, 0.001)
        ramp = max(0.0, min(1.0, ramp))
        ext_factor = 1.0 - ramp
        out.append(inv_int * (1.0 - ext_factor) + inv_ext * ext_factor)
    return out


def gamma_embed_ref(gamma: float):
    sins, coss = [], []
    for k in range(32):
        lin = -5.0 + 10.0 * k / 31.0
        ang = math.exp(lin) * gamma
        sins.append(math.sin(ang))
        coss.append(math.cos(ang))
    return sins + coss


def matmul_bf16_ref(a_rows, w_rows, out_bf16=True):
    out = []
    for a in a_rows:
        row = []
        for w in w_rows:
            s = sum(av * wv for av, wv in zip(a, w))
            row.append(bf16_round(s) if out_bf16 else s)
        out.append(row)
    return out


def rmsnorm_bf16_ref(x, w, eps=1e-5):
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [bf16_round(bf16_round(v * inv) * wv) for v, wv in zip(x, w)]


def normalize_embed_rows(raw_rows):
    out = []
    for row in raw_rows:
        n = math.sqrt(sum(v * v for v in row)) + 1e-8
        out.append([v / n for v in row])
    return out


def main():
    rng = random.Random(20261203)
    skl2c = skl2_ast_c99.ensure_skl2c()
    with tempfile.TemporaryDirectory() as td:
        bundle_path = pathlib.Path(td) / "NemotronSigmaSkl2.skl2bin"
        rv = subprocess.run(
            [
                str(skl2c),
                "--arch",
                "sm_121a",
                "--model",
                "nemotron_sigma",
                "--emit-bundle",
                str(bundle_path),
                "skl2/models/families.skl2",
                "skl2/kernels/nemotron_sigma.skl2",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rv.returncode == 0, f"skl2c bundle emit failed:\n{rv.stderr}"
        assert bundle_path.exists() and bundle_path.stat().st_size > 0

    kernels = [
        "nsig_embed_tokens_256",
        "nsig_cond_input_256",
        "nsig_rope_llama4_q_128",
        "nsig_rope_k_128",
        "nsig_block_attn_128",
        "nsig_diffusion_prior_256",
        "nsig_softmax_embed_argmax_256",
        "nsig_fresh_x0_step_256",
    ]
    _, fns, _ = skl2_ast_c99.compile_and_load([
        ("skl2/kernels/nemotron_sigma.skl2", kernels),
    ])
    assert len(fns) == len(kernels)

    # 1. nsig_embed_tokens_256
    vocab_e, hidden_e, rows_e = 17, 128, 4
    emb_tbl = [rng.uniform(-2.0, 2.0) for _ in range(vocab_e * hidden_e)]
    emb_buf, emb_p = make_bf16_buf(emb_tbl)
    emb_q = read_bf16_buf(emb_buf)
    tok_ids = [0, 5, 16, 999]
    tok_buf, tok_p = make_u32_buf(tok_ids)
    out_e, out_e_p = make_bf16_buf([0.0] * (rows_e * hidden_e))
    fns["nsig_embed_tokens_256"](rows_e, 1, 1, 0, emb_p, tok_p, out_e_p, rows_e, hidden_e, vocab_e)
    exp_e = []
    for t in tok_ids:
        tt = t if t < vocab_e else 0
        exp_e.extend(emb_q[tt * hidden_e : (tt + 1) * hidden_e])
    assert_close("nsig_embed_tokens_256", read_bf16_buf(out_e), exp_e, atol=1e-6, rtol=1e-6)

    # 2. nsig_cond_input_256 (all modes: with/without selfcond, with/without time)
    blk_c, hid_c, ed_c = 4, 304, 16
    z_c = [rng.gauss(0.0, 1.0) for _ in range(blk_c * ed_c)]
    sc_c = [rng.uniform(-0.5, 0.5) for _ in range(blk_c * ed_c)]
    win_c = [rng.uniform(-0.5, 0.5) for _ in range(hid_c * ed_c)]
    wsc_c = [rng.uniform(-0.5, 0.5) for _ in range(hid_c * ed_c)]
    wgm_c = [rng.uniform(-0.5, 0.5) for _ in range(hid_c * 64)]
    z_buf, z_p = make_f32_buf(z_c)
    sc_buf, sc_p = make_f32_buf(sc_c)
    win_buf, win_p = make_bf16_buf(win_c)
    wsc_buf, wsc_p = make_bf16_buf(wsc_c)
    wgm_buf, wgm_p = make_bf16_buf(wgm_c)
    win_q = read_bf16_buf(win_buf)
    wsc_q = read_bf16_buf(wsc_buf)
    wgm_q = read_bf16_buf(wgm_buf)
    for gamma_val, has_sc, has_tm in [(6.0, 0, 1), (1.5, 1, 1), (-3.0, 1, 0)]:
        oh_buf, oh_p = make_bf16_buf([0.0] * (blk_c * hid_c))
        fns["nsig_cond_input_256"](
            (hid_c + 255) // 256,
            blk_c,
            1,
            0,
            z_p,
            sc_p if has_sc else 0,
            win_p,
            wsc_p if has_sc else 0,
            wgm_p if has_tm else 0,
            oh_p,
            blk_c,
            hid_c,
            ed_c,
            has_sc,
            has_tm,
            gamma_val,
        )
        asq = sigmoid(-gamma_val)
        ssq = sigmoid(gamma_val)
        z_std = math.sqrt(asq / ed_c + ssq)
        g_emb = gamma_embed_ref(gamma_val)
        exp_h = []
        for r in range(blk_c):
            xin = [z_c[r * ed_c + k] / z_std for k in range(ed_c)]
            xsc = [sc_c[r * ed_c + k] * math.sqrt(ed_c) for k in range(ed_c)]
            for col in range(hid_c):
                val = sum(xin[k] * win_q[col * ed_c + k] for k in range(ed_c))
                if has_sc:
                    val += sum(xsc[k] * wsc_q[col * ed_c + k] for k in range(ed_c))
                if has_tm:
                    val += sum(g_emb[k] * wgm_q[col * 64 + k] for k in range(64))
                exp_h.append(bf16_round(val))
        assert_close(f"nsig_cond_input_256_sc{has_sc}_tm{has_tm}", read_bf16_buf(oh_buf), exp_h, atol=2e-2, rtol=2e-2)

    # 3. nsig_rope_llama4_q_128 & nsig_rope_k_128 (both < orig_max and >= orig_max)
    r_rows, r_qh, r_kh, r_hd = 4, 8, 2, 128
    inv_f = yarn_inv_freq_ref(r_hd, 1_000_000.0, 4096, 16384, 32.0, 1.0)
    inv_buf, inv_p = make_f32_buf(inv_f)
    pos_ids = [0, 17, 16384, 49152]
    spos_ids = [0, 16383, 16384, 49152]
    pos_buf, pos_p = make_u32_buf(pos_ids)
    spos_buf, spos_p = make_u32_buf(spos_ids)
    q_raw = [rng.uniform(-2.0, 2.0) for _ in range(r_rows * r_qh * r_hd)]
    k_raw = [rng.uniform(-2.0, 2.0) for _ in range(r_rows * r_kh * r_hd)]
    q_in_b, q_in_p = make_bf16_buf(q_raw)
    k_in_b, k_in_p = make_bf16_buf(k_raw)
    q_out_b, q_out_p = make_bf16_buf([0.0] * len(q_raw))
    k_out_b, k_out_p = make_bf16_buf([0.0] * len(k_raw))
    q_in_q = read_bf16_buf(q_in_b)
    k_in_q = read_bf16_buf(k_in_b)
    attn_scale = 1.0
    llama4_beta = 0.1
    llama4_orig_max = 16384
    fns["nsig_rope_llama4_q_128"](
        r_qh, r_rows, 1, 0, q_in_p, inv_p, pos_p, spos_p, q_out_p, r_rows, r_qh, attn_scale, llama4_beta, llama4_orig_max
    )
    fns["nsig_rope_k_128"](
        r_kh, r_rows, 1, 0, k_in_p, inv_p, pos_p, k_out_p, r_rows, r_kh, attn_scale
    )
    q_exp = [0.0] * len(q_raw)
    for r in range(r_rows):
        l4 = 1.0 + llama4_beta * math.log(1.0 + math.floor(spos_ids[r] / llama4_orig_max))
        for h in range(r_qh):
            base = (r * r_qh + h) * r_hd
            for i in range(64):
                ang = pos_ids[r] * inv_f[i]
                cs = math.cos(ang) * attn_scale
                sn = math.sin(ang) * attn_scale
                x0 = q_in_q[base + i]
                x1 = q_in_q[base + i + 64]
                q_exp[base + i] = bf16_round((x0 * cs - x1 * sn) * l4)
                q_exp[base + i + 64] = bf16_round((x1 * cs + x0 * sn) * l4)
    k_exp = [0.0] * len(k_raw)
    for r in range(r_rows):
        for h in range(r_kh):
            base = (r * r_kh + h) * r_hd
            for i in range(64):
                ang = pos_ids[r] * inv_f[i]
                cs = math.cos(ang) * attn_scale
                sn = math.sin(ang) * attn_scale
                x0 = k_in_q[base + i]
                x1 = k_in_q[base + i + 64]
                k_exp[base + i] = bf16_round(x0 * cs - x1 * sn)
                k_exp[base + i + 64] = bf16_round(x1 * cs + x0 * sn)
    assert_close("nsig_rope_llama4_q_128", read_bf16_buf(q_out_b), q_exp, atol=2e-2, rtol=2e-2)
    assert_close("nsig_rope_k_128", read_bf16_buf(k_out_b), k_exp, atol=2e-2, rtol=2e-2)

    # 4. nsig_block_attn_128 (bidirectional & causal, with prefix & empty prefix)
    a_qh, a_kh, a_hd = 8, 2, 128
    a_scale = 1.0 / math.sqrt(a_hd)
    for ctx_len, blk_len, is_causal in [(11, 6, 0), (11, 6, 1), (0, 5, 1), (0, 5, 0)]:
        aq_raw = [rng.uniform(-1.5, 1.5) for _ in range(blk_len * a_qh * a_hd)]
        pk_raw = [rng.uniform(-1.5, 1.5) for _ in range(max(ctx_len, 1) * a_kh * a_hd)]
        pv_raw = [rng.uniform(-1.5, 1.5) for _ in range(max(ctx_len, 1) * a_kh * a_hd)]
        bk_raw = [rng.uniform(-1.5, 1.5) for _ in range(blk_len * a_kh * a_hd)]
        bv_raw = [rng.uniform(-1.5, 1.5) for _ in range(blk_len * a_kh * a_hd)]
        aq_b, aq_p = make_bf16_buf(aq_raw)
        pk_b, pk_p = make_bf16_buf(pk_raw)
        pv_b, pv_p = make_bf16_buf(pv_raw)
        bk_b, bk_p = make_bf16_buf(bk_raw)
        bv_b, bv_p = make_bf16_buf(bv_raw)
        ao_b, ao_p = make_bf16_buf([0.0] * len(aq_raw))
        aq_q = read_bf16_buf(aq_b)
        pk_q = read_bf16_buf(pk_b)
        pv_q = read_bf16_buf(pv_b)
        bk_q = read_bf16_buf(bk_b)
        bv_q = read_bf16_buf(bv_b)
        fns["nsig_block_attn_128"](
            a_qh,
            blk_len,
            1,
            0,
            aq_p,
            pk_p if ctx_len > 0 else 0,
            pv_p if ctx_len > 0 else 0,
            bk_p,
            bv_p,
            ao_p,
            ctx_len,
            blk_len,
            a_qh,
            a_kh,
            is_causal,
            a_scale,
        )
        ao_exp = [0.0] * len(aq_raw)
        grp = a_qh // a_kh
        for qr in range(blk_len):
            bend = (qr + 1) if is_causal else blk_len
            for qh in range(a_qh):
                kvh = qh // grp
                qv = aq_q[(qr * a_qh + qh) * a_hd : (qr * a_qh + qh + 1) * a_hd]
                scores = []
                vals = []
                for j in range(ctx_len):
                    kv = pk_q[(j * a_kh + kvh) * a_hd : (j * a_kh + kvh + 1) * a_hd]
                    vv = pv_q[(j * a_kh + kvh) * a_hd : (j * a_kh + kvh + 1) * a_hd]
                    scores.append(sum(a * b for a, b in zip(qv, kv)) * a_scale)
                    vals.append(vv)
                for j in range(bend):
                    kv = bk_q[(j * a_kh + kvh) * a_hd : (j * a_kh + kvh + 1) * a_hd]
                    vv = bv_q[(j * a_kh + kvh) * a_hd : (j * a_kh + kvh + 1) * a_hd]
                    scores.append(sum(a * b for a, b in zip(qv, kv)) * a_scale)
                    vals.append(vv)
                m = max(scores)
                ws = [math.exp(s - m) for s in scores]
                sw = sum(ws)
                base = (qr * a_qh + qh) * a_hd
                for d in range(a_hd):
                    ao_exp[base + d] = bf16_round(sum(w * vv[d] for w, vv in zip(ws, vals)) / sw)
        assert_close(f"nsig_block_attn_128_c{ctx_len}_caus{is_causal}", read_bf16_buf(ao_b), ao_exp, atol=2e-2, rtol=2e-2)

    # 5. nsig_diffusion_prior_256
    p_blk, p_voc, p_ed = 4, 600, 16
    p_logits = [rng.uniform(-3.0, 3.0) for _ in range(p_blk * p_voc)]
    p_z = [rng.gauss(0.0, 1.0) for _ in range(p_blk * p_ed)]
    p_emb_rows = normalize_embed_rows([[rng.gauss(0.0, 1.0) for _ in range(p_ed)] for _ in range(p_voc)])
    p_emb = [x for row in p_emb_rows for x in row]
    p_gamma = 1.25
    pl_buf, pl_p = make_f32_buf(p_logits)
    pz_buf, pz_p = make_f32_buf(p_z)
    pe_buf, pe_p = make_f32_buf(p_emb)
    fns["nsig_diffusion_prior_256"]((p_voc + 255) // 256, p_blk, 1, 0, pl_p, pz_p, pe_p, p_blk, p_voc, p_ed, p_gamma)
    pscale = math.sqrt(sigmoid(-p_gamma)) / sigmoid(p_gamma)
    pl_exp = []
    for r in range(p_blk):
        zs = [p_z[r * p_ed + k] * pscale for k in range(p_ed)]
        for v in range(p_voc):
            pl_exp.append(p_logits[r * p_voc + v] + sum(zs[k] * p_emb_rows[v][k] for k in range(p_ed)))
    assert_close("nsig_diffusion_prior_256", list(pl_buf), pl_exp, atol=1e-4, rtol=1e-4)

    # 6. nsig_softmax_embed_argmax_256 (with embed & argmax-only + tie-breaking)
    s_blk, s_voc = 4, 700
    s_logits = [rng.uniform(-5.0, 5.0) for _ in range(s_blk * s_voc)]
    # Inject an exact tie on row 1 at indices 42 and 317 to verify lowest-index tie break
    s_logits[1 * s_voc + 42] = 12.5
    s_logits[1 * s_voc + 317] = 12.5
    # Inject a very sharp peak on row 2
    s_logits[2 * s_voc + 511] = 120.0
    s_emb_rows = normalize_embed_rows([[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(s_voc)])
    s_emb = [x for row in s_emb_rows for x in row]
    sl_buf, sl_p = make_f32_buf(s_logits)
    se_buf, se_p = make_f32_buf(s_emb)
    sm_buf, sm_p = make_f32_buf([0.0] * (s_blk * 16))
    sa_buf, sa_p = make_u32_buf([0] * s_blk)
    fns["nsig_softmax_embed_argmax_256"](s_blk, 1, 1, 0, sl_p, se_p, sm_p, sa_p, s_blk, s_voc, 1)
    sm_exp, sa_exp = [], []
    for r in range(s_blk):
        row = s_logits[r * s_voc : (r + 1) * s_voc]
        m = max(row)
        best_i = next(i for i, v in enumerate(row) if v == m)
        sa_exp.append(best_i)
        ws = [math.exp(v - m) if (v - m) > -88.0 else 0.0 for v in row]
        sw = sum(ws)
        for d in range(16):
            sm_exp.append(sum(w * s_emb_rows[v][d] for v, w in enumerate(ws)) / sw)
    assert list(sa_buf) == sa_exp, f"argmax mismatch: got {list(sa_buf)} expected {sa_exp}"
    assert_close("nsig_softmax_embed_argmax_256", list(sm_buf), sm_exp, atol=1e-4, rtol=1e-4)
    sa2_buf, sa2_p = make_u32_buf([0] * s_blk)
    fns["nsig_softmax_embed_argmax_256"](s_blk, 1, 1, 0, sl_p, 0, 0, sa2_p, s_blk, s_voc, 0)
    assert list(sa2_buf) == sa_exp

    # 7. nsig_fresh_x0_step_256 (mode=0 init, mode=1 fresh_x0, mode=2 ddim temp=1 & temp=0.3)
    n_el = 512
    seed_u64 = 0x123456789ABCDEF0
    z_init_b, z_init_p = make_f32_buf([0.0] * n_el)
    fns["nsig_fresh_x0_step_256"]((n_el + 255) // 256, 1, 1, 0, 0, 0, z_init_p, n_el, 0, seed_u64, 0, 3, 0.0, 0.0, 1.0)
    init_exp = [box_muller_ref(seed_u64, 0, 3, i) for i in range(n_el)]
    assert_close("nsig_fresh_x0_init", list(z_init_b), init_exp, atol=1e-5, rtol=1e-5)
    mean_g = sum(init_exp) / n_el
    std_g = math.sqrt(sum((x - mean_g) ** 2 for x in init_exp) / n_el)
    assert abs(mean_g) < 0.2 and 0.8 < std_g < 1.2, (mean_g, std_g)

    x0_vals = [rng.uniform(-0.5, 0.5) for _ in range(n_el)]
    x0_b, x0_p = make_f32_buf(x0_vals)
    z_f_b, z_f_p = make_f32_buf([0.0] * n_el)
    gamma_t, gamma_s = 6.0, 1.5
    fns["nsig_fresh_x0_step_256"]((n_el + 255) // 256, 1, 1, 0, z_init_p, x0_p, z_f_p, n_el, 1, seed_u64, 1, 3, gamma_t, gamma_s, 1.0)
    a_s, s_s = math.sqrt(sigmoid(-gamma_s)), math.sqrt(sigmoid(gamma_s))
    fresh_exp = [a_s * x0_vals[i] + s_s * box_muller_ref(seed_u64, 1, 3, i) for i in range(n_el)]
    assert_close("nsig_fresh_x0_step", list(z_f_b), fresh_exp, atol=1e-5, rtol=1e-5)

    for score_temp in (1.0, 0.3):
        z_d_b, z_d_p = make_f32_buf([0.0] * n_el)
        fns["nsig_fresh_x0_step_256"]((n_el + 255) // 256, 1, 1, 0, z_init_p, x0_p, z_d_p, n_el, 2, seed_u64, 1, 3, gamma_t, gamma_s, score_temp)
        a_t, s_t = math.sqrt(sigmoid(-gamma_t)), math.sqrt(sigmoid(gamma_t))
        ddim_exp = []
        for i in range(n_el):
            eps = (init_exp[i] - a_t * x0_vals[i]) / max(s_t, 1e-8)
            x0_cur = x0_vals[i]
            if score_temp != 1.0:
                eps = eps / score_temp
                x0_cur = (init_exp[i] - s_t * eps) / max(a_t, 1e-8)
            ddim_exp.append(a_s * x0_cur + s_s * eps)
        assert_close(f"nsig_ddim_temp_{score_temp}", list(z_d_b), ddim_exp, atol=1e-4, rtol=1e-4)

    # 8. End-to-end 2-NFE Phased-DMD denoising + AR-verify step parity
    e_hid, e_qh, e_kh, e_hd, e_voc, e_ed = 256, 2, 1, 128, 64, 16
    e_ctx, e_blk = 3, 4
    gamma_0, gamma_1 = -3.0, 6.0
    # 2-NFE log_snr grid: [gamma_1, (gamma_1+gamma_0)/2, gamma_0] -> calls at index 0, 1
    grid = [gamma_1 + (gamma_0 - gamma_1) * i / 2.0 for i in range(3)]
    w_emb_t = [[bf16_round(rng.uniform(-0.3, 0.3)) for _ in range(e_hid)] for _ in range(e_voc)]
    w_in_t = [[bf16_round(rng.uniform(-0.3, 0.3)) for _ in range(e_ed)] for _ in range(e_hid)]
    w_gm_t = [[bf16_round(rng.uniform(-0.2, 0.2)) for _ in range(64)] for _ in range(e_hid)]
    w_q_t = [[bf16_round(rng.uniform(-0.2, 0.2)) for _ in range(e_hid)] for _ in range(e_qh * e_hd)]
    w_k_t = [[bf16_round(rng.uniform(-0.2, 0.2)) for _ in range(e_hid)] for _ in range(e_kh * e_hd)]
    w_v_t = [[bf16_round(rng.uniform(-0.2, 0.2)) for _ in range(e_hid)] for _ in range(e_kh * e_hd)]
    w_o_t = [[bf16_round(rng.uniform(-0.2, 0.2)) for _ in range(e_qh * e_hd)] for _ in range(e_hid)]
    w_n1_t = [bf16_round(rng.uniform(0.8, 1.2)) for _ in range(e_hid)]
    w_nf_t = [bf16_round(rng.uniform(0.8, 1.2)) for _ in range(e_hid)]
    w_dh_t = [[bf16_round(rng.uniform(-0.3, 0.3)) for _ in range(e_hid)] for _ in range(e_voc)]
    w_ar_t = [[bf16_round(rng.uniform(-0.3, 0.3)) for _ in range(e_hid)] for _ in range(e_voc)]
    e_mat_rows = normalize_embed_rows([[rng.gauss(0.0, 1.0) for _ in range(e_ed)] for _ in range(e_voc)])

    win_eb, win_ep = make_bf16_buf([x for r in w_in_t for x in r])
    wgm_eb, wgm_ep = make_bf16_buf([x for r in w_gm_t for x in r])
    emat_b, emat_p = make_f32_buf([x for r in e_mat_rows for x in r])
    wemb_b, wemb_p = make_bf16_buf([x for r in w_emb_t for x in r])

    prompt_toks = [1, 7, 13]
    ptok_b, ptok_p = make_u32_buf(prompt_toks)
    ph_b, ph_p = make_bf16_buf([0.0] * (e_ctx * e_hid))
    fns["nsig_embed_tokens_256"](e_ctx, 1, 1, 0, wemb_p, ptok_p, ph_p, e_ctx, e_hid, e_voc)

    def run_1layer_skl2(h_rows, pos_list, spos_list, pref_k_p, pref_v_p, ctx_l, is_caus):
        rl = len(h_rows)
        normed = [rmsnorm_bf16_ref(r, w_n1_t, 1e-5) for r in h_rows]
        q_m = matmul_bf16_ref(normed, w_q_t, True)
        k_m = matmul_bf16_ref(normed, w_k_t, True)
        v_m = matmul_bf16_ref(normed, w_v_t, True)
        qb, qp = make_bf16_buf([x for r in q_m for x in r])
        kb, kp = make_bf16_buf([x for r in k_m for x in r])
        vb, vp = make_bf16_buf([x for r in v_m for x in r])
        pb, pp = make_u32_buf(pos_list)
        sb, sp = make_u32_buf(spos_list)
        fns["nsig_rope_llama4_q_128"](e_qh, rl, 1, 0, qp, inv_p, pp, sp, qp, rl, e_qh, 1.0, 0.1, 16384)
        fns["nsig_rope_k_128"](e_kh, rl, 1, 0, kp, inv_p, pp, kp, rl, e_kh, 1.0)
        ob, op = make_bf16_buf([0.0] * (rl * e_qh * e_hd))
        fns["nsig_block_attn_128"](
            e_qh, rl, 1, 0, qp, pref_k_p, pref_v_p, kp, vp, op, ctx_l, rl, e_qh, e_kh, is_caus, 1.0 / math.sqrt(e_hd)
        )
        att_q = read_bf16_buf(ob)
        att_rows = [att_q[r * e_qh * e_hd : (r + 1) * e_qh * e_hd] for r in range(rl)]
        proj = matmul_bf16_ref(att_rows, w_o_t, True)
        res = [[bf16_round(a + b) for a, b in zip(h_rows[r], proj[r])] for r in range(rl)]
        out_n = [rmsnorm_bf16_ref(r, w_nf_t, 1e-5) for r in res]
        return out_n, (kb, kp), (vb, vp)

    # Encode clean prompt causally -> clean KV prefix + next_ar
    ph_q = read_bf16_buf(ph_b)
    ph_rows = [ph_q[r * e_hid : (r + 1) * e_hid] for r in range(e_ctx)]
    p_hidden, (pk_cache_b, pk_cache_p), (pv_cache_b, pv_cache_p) = run_1layer_skl2(
        ph_rows, [0, 1, 2], [0, 1, 2], 0, 0, 0, 1
    )
    ar_last_logits = matmul_bf16_ref([p_hidden[-1]], w_ar_t, False)[0]
    arl_b, arl_p = make_f32_buf(ar_last_logits)
    next_ar_b, next_ar_p = make_u32_buf([0])
    fns["nsig_softmax_embed_argmax_256"](1, 1, 1, 0, arl_p, 0, 0, next_ar_p, 1, e_voc, 0)
    next_ar = int(next_ar_b[0])
    assert next_ar == max(range(e_voc), key=lambda i: (ar_last_logits[i], -i))

    # 2-NFE Phased-DMD draft (fresh_x0, no self-cond, no guidance, read-only KV cache)
    ez_b, ez_p = make_f32_buf([0.0] * (e_blk * e_ed))
    fns["nsig_fresh_x0_step_256"]((e_blk * e_ed + 255) // 256, 1, 1, 0, 0, 0, ez_p, e_blk * e_ed, 0, 777, 0, 0, 0.0, 0.0, 1.0)
    e_mean_b, e_mean_p = make_f32_buf([0.0] * (e_blk * e_ed))
    e_arg_b, e_arg_p = make_u32_buf([0] * e_blk)
    blk_pos = [e_ctx + j for j in range(e_blk)]
    for step_i in range(2):
        g_t = grid[step_i]
        ch_b, ch_p = make_bf16_buf([0.0] * (e_blk * e_hid))
        fns["nsig_cond_input_256"]((e_hid + 255) // 256, e_blk, 1, 0, ez_p, 0, win_ep, 0, wgm_ep, ch_p, e_blk, e_hid, e_ed, 0, 1, g_t)
        ch_q = read_bf16_buf(ch_b)
        ch_rows = [ch_q[r * e_hid : (r + 1) * e_hid] for r in range(e_blk)]
        d_hidden, _, _ = run_1layer_skl2(ch_rows, blk_pos, blk_pos, pk_cache_p, pv_cache_p, e_ctx, 0)
        d_logits = [x for row in matmul_bf16_ref(d_hidden, w_dh_t, False) for x in row]
        dl_b, dl_p = make_f32_buf(d_logits)
        fns["nsig_diffusion_prior_256"]((e_voc + 255) // 256, e_blk, 1, 0, dl_p, ez_p, emat_p, e_blk, e_voc, e_ed, g_t)
        fns["nsig_softmax_embed_argmax_256"](e_blk, 1, 1, 0, dl_p, emat_p, e_mean_p, e_arg_p, e_blk, e_voc, 1)
        if step_i + 1 < 2:
            fns["nsig_fresh_x0_step_256"](
                (e_blk * e_ed + 255) // 256, 1, 1, 0, ez_p, e_mean_p, ez_p, e_blk * e_ed, 1, 777, step_i + 1, 0, g_t, grid[step_i + 1], 1.0
            )
    draft_toks = list(e_arg_b)

    # AR causal verification pass over drafted block against clean prefix KV
    dtok_b, dtok_p = make_u32_buf(draft_toks)
    dh_b, dh_p = make_bf16_buf([0.0] * (e_blk * e_hid))
    fns["nsig_embed_tokens_256"](e_blk, 1, 1, 0, wemb_p, dtok_p, dh_p, e_blk, e_hid, e_voc)
    dh_q = read_bf16_buf(dh_b)
    dh_rows = [dh_q[r * e_hid : (r + 1) * e_hid] for r in range(e_blk)]
    ar_hidden, _, _ = run_1layer_skl2(dh_rows, blk_pos, blk_pos, pk_cache_p, pv_cache_p, e_ctx, 1)
    ar_logits = [x for row in matmul_bf16_ref(ar_hidden, w_ar_t, False) for x in row]
    arv_b, arv_p = make_f32_buf(ar_logits)
    ar_pred_b, ar_pred_p = make_u32_buf([0] * e_blk)
    fns["nsig_softmax_embed_argmax_256"](e_blk, 1, 1, 0, arv_p, 0, 0, ar_pred_p, e_blk, e_voc, 0)
    ar_preds = list(ar_pred_b)
    expected_toks = [next_ar] + ar_preds[:-1]
    accepted_k = 0
    for dt, et in zip(draft_toks, expected_toks):
        if dt == et:
            accepted_k += 1
        else:
            break
    bonus = next_ar if accepted_k == 0 else ar_preds[accepted_k - 1]
    assert 0 <= bonus < e_voc and 0 <= accepted_k <= e_blk

    # Pure-Python reference cross-check of the exact same 2-NFE + AR-verify step
    def run_1layer_py(h_rows, pos_list, spos_list, pref_k, pref_v, is_caus):
        rl = len(h_rows)
        normed = [rmsnorm_bf16_ref(r, w_n1_t, 1e-5) for r in h_rows]
        q_m = matmul_bf16_ref(normed, w_q_t, True)
        k_m = matmul_bf16_ref(normed, w_k_t, True)
        v_m = matmul_bf16_ref(normed, w_v_t, True)
        q_rot, k_rot = [], []
        for r in range(rl):
            l4 = 1.0 + 0.1 * math.log(1.0 + math.floor(spos_list[r] / 16384))
            qr = list(q_m[r])
            for h in range(e_qh):
                b = h * e_hd
                for i in range(64):
                    ang = pos_list[r] * inv_f[i]
                    cs, sn = math.cos(ang), math.sin(ang)
                    x0, x1 = qr[b + i], qr[b + i + 64]
                    qr[b + i] = bf16_round((x0 * cs - x1 * sn) * l4)
                    qr[b + i + 64] = bf16_round((x1 * cs + x0 * sn) * l4)
            q_rot.append(qr)
            kr = list(k_m[r])
            for h in range(e_kh):
                b = h * e_hd
                for i in range(64):
                    ang = pos_list[r] * inv_f[i]
                    cs, sn = math.cos(ang), math.sin(ang)
                    x0, x1 = kr[b + i], kr[b + i + 64]
                    kr[b + i] = bf16_round(x0 * cs - x1 * sn)
                    kr[b + i + 64] = bf16_round(x1 * cs + x0 * sn)
            k_rot.append(kr)
        att_rows = []
        grp = e_qh // e_kh
        sc = 1.0 / math.sqrt(e_hd)
        for r in range(rl):
            ks = pref_k + k_rot[: (r + 1) if is_caus else rl]
            vs = pref_v + v_m[: (r + 1) if is_caus else rl]
            row_o = [0.0] * (e_qh * e_hd)
            for qh in range(e_qh):
                kvh = qh // grp
                qv = q_rot[r][qh * e_hd : (qh + 1) * e_hd]
                scs = [sum(a * b for a, b in zip(qv, krow[kvh * e_hd : (kvh + 1) * e_hd])) * sc for krow in ks]
                mx = max(scs)
                ws = [math.exp(s - mx) for s in scs]
                sw = sum(ws)
                for d in range(e_hd):
                    row_o[qh * e_hd + d] = bf16_round(sum(w * vrow[kvh * e_hd + d] for w, vrow in zip(ws, vs)) / sw)
            att_rows.append(row_o)
        proj = matmul_bf16_ref(att_rows, w_o_t, True)
        res = [[bf16_round(a + b) for a, b in zip(h_rows[r], proj[r])] for r in range(rl)]
        return [rmsnorm_bf16_ref(r, w_nf_t, 1e-5) for r in res], k_rot, v_m

    py_ph, py_pk, py_pv = run_1layer_py([w_emb_t[t] for t in prompt_toks], [0, 1, 2], [0, 1, 2], [], [], True)
    py_next_ar_l = matmul_bf16_ref([py_ph[-1]], w_ar_t, False)[0]
    py_next_ar = max(range(e_voc), key=lambda i: (py_next_ar_l[i], -i))
    assert next_ar == py_next_ar, (next_ar, py_next_ar)

    py_z = [[box_muller_ref(777, 0, 0, r * e_ed + k) for k in range(e_ed)] for r in range(e_blk)]
    py_mean = None
    for step_i in range(2):
        g_t = grid[step_i]
        z_std = math.sqrt(sigmoid(-g_t) / e_ed + sigmoid(g_t))
        g_emb = gamma_embed_ref(g_t)
        ch_rows = []
        for r in range(e_blk):
            xin = [py_z[r][k] / z_std for k in range(e_ed)]
            ch_rows.append([
                bf16_round(
                    sum(xin[k] * w_in_t[c][k] for k in range(e_ed))
                    + sum(g_emb[k] * w_gm_t[c][k] for k in range(64))
                )
                for c in range(e_hid)
            ])
        py_dh, _, _ = run_1layer_py(ch_rows, blk_pos, blk_pos, py_pk, py_pv, False)
        py_dl = matmul_bf16_ref(py_dh, w_dh_t, False)
        ps = math.sqrt(sigmoid(-g_t)) / sigmoid(g_t)
        py_mean = []
        py_draft = []
        for r in range(e_blk):
            row_l = [py_dl[r][v] + ps * sum(py_z[r][k] * e_mat_rows[v][k] for k in range(e_ed)) for v in range(e_voc)]
            mx = max(row_l)
            py_draft.append(next(i for i, v in enumerate(row_l) if v == mx))
            ws = [math.exp(v - mx) if (v - mx) > -88.0 else 0.0 for v in row_l]
            sw = sum(ws)
            py_mean.append([sum(w * e_mat_rows[v][d] for v, w in enumerate(ws)) / sw for d in range(e_ed)])
        if step_i + 1 < 2:
            g_s = grid[step_i + 1]
            a_s, s_s = math.sqrt(sigmoid(-g_s)), math.sqrt(sigmoid(g_s))
            py_z = [
                [a_s * py_mean[r][k] + s_s * box_muller_ref(777, step_i + 1, 0, r * e_ed + k) for k in range(e_ed)]
                for r in range(e_blk)
            ]
    assert draft_toks == py_draft, f"2-NFE draft mismatch: {draft_toks} vs {py_draft}"
    assert_close("e2e_2nfe_cond_mean", list(e_mean_b), [x for r in py_mean for x in r], atol=2e-2, rtol=2e-2)
    py_arh, _, _ = run_1layer_py([w_emb_t[t] for t in py_draft], blk_pos, blk_pos, py_pk, py_pv, True)
    py_arl = matmul_bf16_ref(py_arh, w_ar_t, False)
    py_ar_preds = [max(range(e_voc), key=lambda i: (row[i], -i)) for row in py_arl]
    assert ar_preds == py_ar_preds, f"AR verify mismatch: {ar_preds} vs {py_ar_preds}"

    print(
        f"PASS test_nemotron_sigma_skl2_cpu: 8 kernels + 2-NFE fresh_x0 + AR-verify exact parity "
        f"(draft={draft_toks}, accepted={accepted_k}, bonus={bonus})"
    )


if __name__ == "__main__":
    main()
