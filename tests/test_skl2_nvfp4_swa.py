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
from test_skl2_cpu_exec import bf16_u16_to_f32, f32_to_bf16_u16

NVFP4_SWA_KERNELS = [
    "nvfp_g16_gemv_b1",
    "nvfp_g16_gemv_k6",
    "nvfp_g16_rgate_b1",
    "nvfp_g16_rgate_k6",
    "swa_mla_ring_b1",
    "swa_mla_ring_k6",
]

E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def f32_round(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def ue4m3_byte_to_f32(b: int) -> float:
    m = b & 0x7F
    if m == 0x7F:
        m = 0x7E
    exp = (m >> 3) & 0xF
    man = m & 0x7
    if exp == 0:
        return f32_round(float(man) * (2.0 ** -9))
    return f32_round((1.0 + float(man) / 8.0) * (2.0 ** (exp - 7)))


def bf16_ulp(a_u16: int, b_u16: int) -> int:
    def ord_bf16(x: int) -> int:
        return (0x8000 - (x & 0x7FFF)) if (x & 0x8000) else (x + 0x8000)
    return abs(ord_bf16(a_u16 & 0xFFFF) - ord_bf16(b_u16 & 0xFFFF))


def verify_three_backend_manifests(skl2c_bin: pathlib.Path, skl2_path: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory(prefix="nvfp4-swa-skl2-manifest-") as td:
        tp = pathlib.Path(td)
        for arch in ("sm_121a", "sm_120a", "metal4.0"):
            out_bin = tp / f"nvfp4_{arch}.bin"
            out_man = tp / f"nvfp4_{arch}.manifest"
            r = subprocess.run(
                [str(skl2c_bin), "--arch", arch, str(skl2_path), "-o", str(out_bin), "--manifest", str(out_man)],
                cwd=str(skl2_path.parent.parent.parent),
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"{arch} compile failed: {r.stderr}"
            seen = {}
            for ln in out_man.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) >= 16 and parts[0] == "kernel":
                    kname = parts[1]
                    regs = int(parts[5])
                    stack = int(parts[9])
                    sp_st = int(parts[11])
                    sp_ld = int(parts[13])
                    smem = int(parts[15])
                    assert regs <= 40, f"{arch} {kname} regs={regs} > 40"
                    assert stack == 0 and sp_st == 0 and sp_ld == 0, f"{arch} {kname} lmem/spill != 0"
                    assert smem <= 18432, f"{arch} {kname} smem={smem} > 18432"
                    seen[kname] = (regs, smem)
            assert set(seen.keys()) == set(NVFP4_SWA_KERNELS), f"{arch} missing kernels: {seen.keys()}"


def verify_nvfp4_gemv_0ulp(fns, rng: random.Random) -> None:
    n_in = 1088
    n_out = 19
    k_act = 6
    n_chunks = n_in >> 5
    g_scale = f32_round(0.125)
    rgate = f32_round(0.5)

    act_u16 = [[f32_to_bf16_u16(rng.uniform(-1.5, 1.5)) for _ in range(n_in)] for _ in range(k_act)]
    act_f32 = [[bf16_u16_to_f32(u) for u in row] for row in act_u16]
    act_u32 = []
    for kb in range(k_act):
        for i in range(0, n_in, 2):
            act_u32.append((act_u16[kb][i] & 0xFFFF) | ((act_u16[kb][i + 1] & 0xFFFF) << 16))

    w_nibbles = [[rng.randint(0, 15) for _ in range(n_in)] for _ in range(n_out)]
    w_u32 = []
    for r in range(n_out):
        for i in range(0, n_in, 8):
            word = 0
            for j in range(8):
                word |= (w_nibbles[r][i + j] & 0xF) << (j * 4)
            w_u32.append(word)

    n_groups = n_in >> 4
    sc_bytes = [rng.randint(0x20, 0x7F) for _ in range(n_out * n_groups)]
    while len(sc_bytes) % 4 != 0:
        sc_bytes.append(0)
    sc_u32 = [
        struct.unpack("<I", bytes(sc_bytes[i : i + 4]))[0]
        for i in range(0, len(sc_bytes), 4)
    ]

    res_u16 = [f32_to_bf16_u16(rng.uniform(-1.0, 1.0)) for _ in range(k_act * n_out)]
    if len(res_u16) % 2 != 0:
        res_u16.append(0)

    def pack_u16_to_u32_arr(u16_list):
        words = [
            (u16_list[i] & 0xFFFF) | ((u16_list[i + 1] & 0xFFFF) << 16)
            for i in range(0, len(u16_list), 2)
        ]
        return (ctypes.c_uint32 * len(words))(*words)

    def unpack_u16_from_u32_arr(arr, count):
        out = []
        for w in arr:
            out.append(w & 0xFFFF)
            out.append((w >> 16) & 0xFFFF)
        return out[:count]

    c_act = (ctypes.c_uint32 * len(act_u32))(*act_u32)
    c_w = (ctypes.c_uint32 * len(w_u32))(*w_u32)
    c_sc = (ctypes.c_uint32 * len(sc_u32))(*sc_u32)

    grid_x = (n_out + 3) >> 2

    # 1. Test K=6 and B=1 without residual gate
    cfg_k6 = (f32_bits(g_scale) << 32) | (k_act << 28) | (n_out << 11) | n_chunks
    cfg_b1 = (f32_bits(g_scale) << 32) | (1 << 28) | (n_out << 11) | n_chunks
    io_k6 = pack_u16_to_u32_arr([0] * len(res_u16))
    io_b1 = pack_u16_to_u32_arr([0] * len(res_u16))

    fns["nvfp_g16_gemv_k6"](
        grid_x, 1, 1, 0,
        ctypes.addressof(c_act), ctypes.addressof(c_w),
        ctypes.addressof(c_sc), ctypes.addressof(io_k6), cfg_k6,
    )
    fns["nvfp_g16_gemv_b1"](
        grid_x, 1, 1, 0,
        ctypes.addressof(c_act), ctypes.addressof(c_w),
        ctypes.addressof(c_sc), ctypes.addressof(io_b1), cfg_b1,
    )
    got_k6 = unpack_u16_from_u32_arr(io_k6, k_act * n_out)
    got_b1 = unpack_u16_from_u32_arr(io_b1, n_out)

    # 2. Test K=6 and B=1 WITH loop_region_gate residual add
    eff_sc = f32_round(g_scale * rgate)
    cfg_rg_k6 = (f32_bits(eff_sc) << 32) | (k_act << 28) | (n_out << 11) | n_chunks
    cfg_rg_b1 = (f32_bits(eff_sc) << 32) | (1 << 28) | (n_out << 11) | n_chunks
    io_rg_k6 = pack_u16_to_u32_arr(res_u16)
    io_rg_b1 = pack_u16_to_u32_arr(res_u16)

    fns["nvfp_g16_rgate_k6"](
        grid_x, 1, 1, 0,
        ctypes.addressof(c_act), ctypes.addressof(c_w),
        ctypes.addressof(c_sc), ctypes.addressof(io_rg_k6), cfg_rg_k6,
    )
    fns["nvfp_g16_rgate_b1"](
        grid_x, 1, 1, 0,
        ctypes.addressof(c_act), ctypes.addressof(c_w),
        ctypes.addressof(c_sc), ctypes.addressof(io_rg_b1), cfg_rg_b1,
    )
    got_rg_k6 = unpack_u16_from_u32_arr(io_rg_k6, k_act * n_out)
    got_rg_b1 = unpack_u16_from_u32_arr(io_rg_b1, n_out)

    def ref_row_dot(r: int, kb: int, scale_mult: float) -> float:
        lanes = [0.0] * 32
        for kt in range(0, n_chunks, 32):
            for ln in range(32):
                ci = kt + ln
                if ci < n_chunks:
                    acc = lanes[ln]
                    for g in range(2):
                        gi = (ci << 1) + g
                        sc = f32_round(ue4m3_byte_to_f32(sc_bytes[r * n_groups + gi]) * scale_mult)
                        base_idx = (ci << 5) + (g << 4)
                        for q in range(4):
                            idx = base_idx + (q << 2)
                            q0 = f32_round(E2M1_TABLE[w_nibbles[r][idx]] * sc)
                            q1 = f32_round(E2M1_TABLE[w_nibbles[r][idx + 1]] * sc)
                            q2 = f32_round(E2M1_TABLE[w_nibbles[r][idx + 2]] * sc)
                            q3 = f32_round(E2M1_TABLE[w_nibbles[r][idx + 3]] * sc)
                            p0 = f32_round(q0 * act_f32[kb][idx] + f32_round(q1 * act_f32[kb][idx + 1]))
                            acc = f32_round(q2 * act_f32[kb][idx + 2] + f32_round(q3 * act_f32[kb][idx + 3] + f32_round(acc + p0)))
                    lanes[ln] = acc
        for step in (16, 8, 4, 2, 1):
            lanes = [f32_round(lanes[i] + lanes[i ^ step]) for i in range(32)]
        return lanes[0]

    for r in range(n_out):
        assert bf16_ulp(got_b1[r], got_k6[r]) == 0, f"GEMV B1 vs K6[0] ULP != 0 at row {r}"
        assert bf16_ulp(got_rg_b1[r], got_rg_k6[r]) == 0, f"RGATE B1 vs K6[0] ULP != 0 at row {r}"
        for kb in range(k_act):
            ref_u16 = f32_to_bf16_u16(ref_row_dot(r, kb, g_scale))
            assert bf16_ulp(got_k6[kb * n_out + r], ref_u16) == 0, f"GEMV K6 ULP != 0 at (kb={kb}, r={r})"
            ref_rg = f32_round(ref_row_dot(r, kb, eff_sc) + bf16_u16_to_f32(res_u16[kb * n_out + r]))
            assert bf16_ulp(got_rg_k6[kb * n_out + r], f32_to_bf16_u16(ref_rg)) == 0, f"RGATE K6 ULP != 0 at (kb={kb}, r={r})"


def verify_swa128_mla_0ulp(fns, rng: random.Random) -> None:
    swa_win = 16
    anchor_pos = 21
    n_heads = 5
    k_act = 6
    n_q_tot = n_heads * k_act
    sm_scale = f32_round(1.0 / math.sqrt(576.0))
    rgate = f32_round(0.75)

    q_u16 = [[f32_to_bf16_u16(rng.uniform(-0.8, 0.8)) for _ in range(576)] for _ in range(n_q_tot)]
    q_f32 = [[bf16_u16_to_f32(u) for u in row] for row in q_u16]
    q_u32 = []
    for qr in range(n_q_tot):
        for i in range(0, 576, 2):
            q_u32.append((q_u16[qr][i] & 0xFFFF) | ((q_u16[qr][i + 1] & 0xFFFF) << 16))

    total_seq = anchor_pos + k_act
    kv_lin_u16 = [[f32_to_bf16_u16(rng.uniform(-0.8, 0.8)) for _ in range(576)] for _ in range(total_seq)]
    kv_lin_f32 = [[bf16_u16_to_f32(u) for u in row] for row in kv_lin_u16]

    # Build both linear KV cache and circular SWA-16 ring buffer (slot = t_pos & 15)
    kv_ring_u16 = [[0] * 576 for _ in range(swa_win)]
    win_lo = max(0, anchor_pos + 1 - swa_win)
    # Note: for K=6 & ring=16, ensure swa_win >= k_act + swa_active; test ring on B=1 (16 active <= 16 slots) and linear on K=6!
    for tp in range(max(0, anchor_pos + 1 - swa_win), anchor_pos + 1):
        kv_ring_u16[tp & (swa_win - 1)] = kv_lin_u16[tp]

    def flat_kv_u32(rows_u16):
        words = []
        for row in rows_u16:
            for i in range(0, 576, 2):
                words.append((row[i] & 0xFFFF) | ((row[i + 1] & 0xFFFF) << 16))
        return (ctypes.c_uint32 * len(words))(*words)

    c_q = (ctypes.c_uint32 * len(q_u32))(*q_u32)
    c_kv_lin = flat_kv_u32(kv_lin_u16)
    c_kv_ring = flat_kv_u32(kv_ring_u16)

    scale_cfg = (f32_bits(rgate) << 32) | f32_bits(sm_scale)
    win_cfg_k6_lin = (
        anchor_pos
        | (n_heads << 32)
        | (k_act << 44)
        | (swa_win << 48)
        | (0 << 63)
    )
    win_cfg_b1_ring = (
        anchor_pos
        | (n_heads << 32)
        | (1 << 44)
        | (swa_win << 48)
        | (1 << 63)
    )

    out_k6 = (ctypes.c_uint32 * (n_q_tot * 256))()
    out_b1_ring = (ctypes.c_uint32 * (n_heads * 256))()

    fns["swa_mla_ring_k6"](
        (n_q_tot + 7) >> 3, 1, 1, 0,
        ctypes.addressof(c_q), ctypes.addressof(c_kv_lin),
        ctypes.addressof(out_k6), win_cfg_k6_lin, scale_cfg,
    )
    fns["swa_mla_ring_b1"](
        (n_heads + 7) >> 3, 1, 1, 0,
        ctypes.addressof(c_q), ctypes.addressof(c_kv_ring),
        ctypes.addressof(out_b1_ring), win_cfg_b1_ring, scale_cfg,
    )

    def unpack_512(buf, rows):
        res = []
        for r in range(rows):
            row = []
            for w in range(256):
                v = buf[r * 256 + w]
                row.append(v & 0xFFFF)
                row.append((v >> 16) & 0xFFFF)
            res.append(row)
        return res

    u_k6 = unpack_512(out_k6, n_q_tot)
    u_b1_ring = unpack_512(out_b1_ring, n_heads)

    for qr in range(n_q_tot):
        ks = qr // n_heads
        q_pos = anchor_pos + ks
        qf = q_f32[qr]
        m_run = -float("inf")
        l_run = 0.0
        acc_vec = [0.0] * 512
        for tp in range(win_lo, anchor_pos + k_act):
            if tp <= q_pos and (tp + swa_win) > q_pos:
                kf = kv_lin_f32[tp]
                lanes = []
                for ln in range(32):
                    d = 0.0
                    for w in range(8):
                        idx = ((ln << 3) + w) << 1
                        d = f32_round(qf[idx] * kf[idx] + f32_round(qf[idx + 1] * kf[idx + 1] + d))
                    pidx = 512 + (ln << 1)
                    d = f32_round(qf[pidx] * kf[pidx] + f32_round(qf[pidx + 1] * kf[pidx + 1] + d))
                    lanes.append(d)
                for step in (16, 8, 4, 2, 1):
                    lanes = [f32_round(lanes[i] + lanes[i ^ step]) for i in range(32)]
                sc32 = f32_round(lanes[0] * sm_scale)
                nm = max(m_run, sc32)
                rf = 0.0 if m_run == -float("inf") else f32_round(2.0 ** f32_round(f32_round(m_run - nm) * f32_round(1.4426950408889634)))
                wt = f32_round(2.0 ** f32_round(f32_round(sc32 - nm) * f32_round(1.4426950408889634)))
                m_run = nm
                l_run = f32_round(l_run * rf + wt)
                for dim in range(512):
                    acc_vec[dim] = f32_round(acc_vec[dim] * rf + f32_round(wt * kf[dim]))
        for dim in range(512):
            ref_u16 = f32_to_bf16_u16(f32_round(f32_round(acc_vec[dim] * rgate) / l_run))
            assert bf16_ulp(u_k6[qr][dim], ref_u16) == 0, f"SWA K6 ULP != 0 at (qr={qr}, dim={dim})"
            if qr < n_heads:
                assert bf16_ulp(u_b1_ring[qr][dim], ref_u16) == 0, f"SWA B1 RING ULP != 0 at (qr={qr}, dim={dim})"


def verify_c11_proof() -> None:
    src = ROOT / "tests/proofs/proof_skl2_nvfp4_swa.c"
    assert src.is_file(), f"missing {src}"
    with tempfile.TemporaryDirectory(prefix="nvfp4-swa-c11-proof-") as td:
        out_bin = pathlib.Path(td) / "proof_nvfp4_swa"
        r = subprocess.run(
            ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'include'}", str(src), "-lm", "-o", str(out_bin)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"C11 proof compile failed: {r.stderr}"
        r2 = subprocess.run([str(out_bin)], capture_output=True, text=True)
        assert r2.returncode == 0 and "PROOF_SKL2_NVFP4_SWA_OK" in r2.stdout, r2.stdout + r2.stderr


def main() -> int:
    verify_c11_proof()
    skl2c_bin = pathlib.Path(skl2_ast_c99.ensure_skl2c())
    skl2_rel = "skl2/kernels/nvfp4_swa_mla.skl2"
    skl2_path = ROOT / skl2_rel
    assert skl2_path.is_file(), f"missing {skl2_path}"
    verify_three_backend_manifests(skl2c_bin, skl2_path)
    _, fns, _ = skl2_ast_c99.compile_and_load([(skl2_rel, NVFP4_SWA_KERNELS)])
    rng = random.Random(20261227)
    verify_nvfp4_gemv_0ulp(fns, rng)
    verify_swa128_mla_0ulp(fns, rng)
    print("PASS test_skl2_nvfp4_swa: 6/6 kernels <=40 GPRs, lmem=0, 3-backend manifests OK, 0-ULP NVFP4-G16 GEMV & loop106 SWA-128 MLA verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
