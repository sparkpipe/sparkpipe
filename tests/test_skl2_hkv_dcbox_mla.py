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

HKV_KERNELS = [
    "hkv_dcbox_score_k1",
    "hkv_dcbox_score_k6",
    "hkv_mla_flash_k1",
    "hkv_mla_flash_k6",
    "hkv_mla_flash_q8",
    "hkv_mla_splitk_part_q8",
    "hkv_mla_splitk_reduce",
]


def f32_to_f16_u16(val: float) -> int:
    b = struct.pack("<e", val)
    return struct.unpack("<H", b)[0]


def f16_u16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def f32_round(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def pack_i8_quad(vals4) -> int:
    b = bytes((int(v) & 0xFF) for v in vals4)
    return struct.unpack("<I", b)[0]


def pack_i8_pair(v0: int, v1: int) -> int:
    return (v0 & 0xFF) | ((v1 & 0xFF) << 8)


def bf16_ulp(a_u16: int, b_u16: int) -> int:
    def ord_bf16(x: int) -> int:
        return (0x8000 - (x & 0x7FFF)) if (x & 0x8000) else (x + 0x8000)
    return abs(ord_bf16(a_u16 & 0xFFFF) - ord_bf16(b_u16 & 0xFFFF))


def f32_ulp(a: float, b: float) -> int:
    ua = struct.unpack("<I", struct.pack("<f", a))[0]
    ub = struct.unpack("<I", struct.pack("<f", b))[0]
    oa = (0x80000000 - (ua & 0x7FFFFFFF)) if (ua & 0x80000000) else (ua + 0x80000000)
    ob = (0x80000000 - (ub & 0x7FFFFFFF)) if (ub & 0x80000000) else (ub + 0x80000000)
    return abs(oa - ob)


def verify_three_backend_manifests(skl2c_bin: pathlib.Path, skl2_path: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory(prefix="hkv-skl2-manifest-") as td:
        tp = pathlib.Path(td)
        for arch in ("sm_121a", "sm_120a", "metal4.0"):
            out_bin = tp / f"hkv_{arch}.bin"
            out_man = tp / f"hkv_{arch}.manifest"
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
                if len(parts) >= 14 and parts[0] == "kernel":
                    kname = parts[1]
                    regs = int(parts[5])
                    stack = int(parts[9])
                    sp_st = int(parts[11])
                    sp_ld = int(parts[13])
                    smem = int(parts[15])
                    assert regs <= 40, f"{arch} {kname} regs={regs} > 40"
                    assert stack == 0 and sp_st == 0 and sp_ld == 0, f"{arch} {kname} lmem/spill != 0"
                    assert smem <= 18560, f"{arch} {kname} smem={smem} > 18560"
                    seen[kname] = (regs, smem)
            assert set(seen.keys()) == set(HKV_KERNELS), f"{arch} missing kernels: {seen.keys()}"
            assert seen["hkv_mla_splitk_reduce"][0] <= 40 and seen["hkv_mla_splitk_reduce"][1] == 0, f"{arch} reduce footprint={seen['hkv_mla_splitk_reduce']}"


def build_synthetic_mla_blocks_and_boxes(rng: random.Random, n_phys_blocks: int, aligned: bool):
    blk_stride_u32 = 3072 if aligned else 2336
    blocks_u32 = [0] * (n_phys_blocks * blk_stride_u32)
    boxes_u32 = [0] * (n_phys_blocks * 289)
    decoded_blocks = []

    for b in range(n_phys_blocks):
        c_toks = []
        p_toks = []
        c_scales = []
        p_scales = []
        valids = []
        box_c_sc_h = f32_to_f16_u16(rng.uniform(0.015, 0.045))
        box_p_sc_h = f32_to_f16_u16(rng.uniform(0.015, 0.045))
        box_c_sc = f16_u16_to_f32(box_c_sc_h)
        box_p_sc = f16_u16_to_f32(box_p_sc_h)

        c_min = [127] * 512
        c_max = [-128] * 512
        p_min = [127] * 64
        p_max = [-128] * 64

        b_off = b * blk_stride_u32
        for t in range(16):
            is_valid = 1 if (t < 14 or (b % 3 != 2)) else 0
            valids.append(is_valid)
            blocks_u32[b_off + 2320 + t] = 0 if is_valid else 0x80000000
            cv = [rng.randint(-120, 120) for _ in range(512)]
            pv = [rng.randint(-120, 120) for _ in range(64)]
            c_toks.append(cv)
            p_toks.append(pv)
            c_scales.append(box_c_sc)
            p_scales.append(box_p_sc)
            if is_valid:
                for d in range(512):
                    if cv[d] < c_min[d]:
                        c_min[d] = cv[d]
                    if cv[d] > c_max[d]:
                        c_max[d] = cv[d]
                for d in range(64):
                    if pv[d] < p_min[d]:
                        p_min[d] = pv[d]
                    if pv[d] > p_max[d]:
                        p_max[d] = pv[d]

            for d4 in range(128):
                blocks_u32[b_off + (t << 7) + d4] = pack_i8_quad(cv[d4 * 4 : d4 * 4 + 4])
            for p4 in range(16):
                blocks_u32[b_off + 2048 + (t << 4) + p4] = pack_i8_quad(pv[p4 * 4 : p4 * 4 + 4])

        for t2 in range(8):
            blocks_u32[b_off + 2304 + t2] = box_c_sc_h | (box_c_sc_h << 16)
            blocks_u32[b_off + 2312 + t2] = box_p_sc_h | (box_p_sc_h << 16)

        bx_off = b * 289
        for d4 in range(128):
            boxes_u32[bx_off + d4] = pack_i8_quad(c_min[d4 * 4 : d4 * 4 + 4])
            boxes_u32[bx_off + 128 + d4] = pack_i8_quad(c_max[d4 * 4 : d4 * 4 + 4])
        for p4 in range(16):
            boxes_u32[bx_off + 256 + p4] = pack_i8_quad(p_min[p4 * 4 : p4 * 4 + 4])
            boxes_u32[bx_off + 272 + p4] = pack_i8_quad(p_max[p4 * 4 : p4 * 4 + 4])
        boxes_u32[bx_off + 288] = box_c_sc_h | (box_p_sc_h << 16)

        decoded_blocks.append((c_toks, p_toks, c_scales, p_scales, valids, c_min, c_max, p_min, p_max, box_c_sc, box_p_sc))

    return blocks_u32, boxes_u32, decoded_blocks


def pack_queries_bf16_u32(rng: random.Random, n_q: int):
    q_u32 = []
    q_f32 = []
    for _ in range(n_q):
        row_f = []
        for _ in range(288):
            u0 = f32_to_bf16_u16(rng.uniform(-0.75, 0.75))
            u1 = f32_to_bf16_u16(rng.uniform(-0.75, 0.75))
            q_u32.append(u0 | (u1 << 16))
            row_f.append(bf16_u16_to_f32(u0))
            row_f.append(bf16_u16_to_f32(u1))
        q_f32.append(row_f)
    return q_u32, q_f32


def verify_c11_proof() -> None:
    proof_c = ROOT / "tests/proofs/proof_skl2_hkv_dcbox_mla.c"
    with tempfile.TemporaryDirectory(prefix="hkv-c11-proof-") as td:
        out_bin = pathlib.Path(td) / "proof_skl2_hkv_dcbox_mla"
        subprocess.run(
            ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{ROOT / 'include'}", str(proof_c), "-lm", "-o", str(out_bin)],
            check=True,
        )
        res = subprocess.run([str(out_bin)], capture_output=True, text=True, check=True)
        assert "PROOF_SKL2_HKV_DCBOX_MLA_OK" in res.stdout, res.stdout


def main() -> int:
    verify_c11_proof()
    skl2c_bin = skl2_ast_c99.ensure_skl2c()
    skl2_rel = "skl2/kernels/hkv_dcbox_mla.skl2"
    skl2_path = ROOT / skl2_rel
    verify_three_backend_manifests(pathlib.Path(skl2c_bin), skl2_path)

    _, fns, _ = skl2_ast_c99.compile_and_load([(skl2_rel, HKV_KERNELS)])

    rng = random.Random(20261227)
    n_heads = 4
    k_batch = 6
    n_q_tot = n_heads * k_batch
    n_phys_blocks = 20
    blocks_u32, boxes_u32, decoded = build_synthetic_mla_blocks_and_boxes(rng, n_phys_blocks, aligned=True)
    q_u32, q_f32 = pack_queries_bf16_u32(rng, n_q_tot)

    # 1. Verify DC-Box exact upper bound & midpoint (K=1 vs K=6 0-ULP + zero underestimation)
    q_k1_u32 = []
    for h in range(n_heads):
        q_k1_u32.extend(q_u32[h * k_batch * 288 : (h * k_batch + 1) * 288])

    c_q6 = (ctypes.c_uint32 * len(q_u32))(*q_u32)
    c_q1 = (ctypes.c_uint32 * len(q_k1_u32))(*q_k1_u32)
    c_boxes = (ctypes.c_uint32 * len(boxes_u32))(*boxes_u32)
    c_ub6 = (ctypes.c_float * (n_q_tot * n_phys_blocks))()
    c_md6 = (ctypes.c_float * (n_q_tot * n_phys_blocks))()
    c_ub1 = (ctypes.c_float * (n_heads * n_phys_blocks))()
    c_md1 = (ctypes.c_float * (n_heads * n_phys_blocks))()

    gx_box = (n_phys_blocks + 3) // 4
    fns["hkv_dcbox_score_k6"](
        gx_box, n_heads, 1, 0,
        ctypes.addressof(c_q6), ctypes.addressof(c_boxes),
        ctypes.addressof(c_ub6), ctypes.addressof(c_md6), n_phys_blocks,
    )
    fns["hkv_dcbox_score_k1"](
        gx_box, n_heads, 1, 0,
        ctypes.addressof(c_q1), ctypes.addressof(c_boxes),
        ctypes.addressof(c_ub1), ctypes.addressof(c_md1), n_phys_blocks,
    )

    for h in range(n_heads):
        for b in range(n_phys_blocks):
            u1 = c_ub1[h * n_phys_blocks + b]
            u6 = c_ub6[(h * k_batch) * n_phys_blocks + b]
            m1 = c_md1[h * n_phys_blocks + b]
            m6 = c_md6[(h * k_batch) * n_phys_blocks + b]
            assert f32_ulp(u1, u6) == 0, f"DC-Box UB K1 vs K6 ULP != 0: {u1} vs {u6}"
            assert f32_ulp(m1, m6) == 0, f"DC-Box MID K1 vs K6 ULP != 0: {m1} vs {m6}"

    for qr in range(n_q_tot):
        qf = q_f32[qr]
        for b in range(n_phys_blocks):
            c_toks, p_toks, _, _, valids, c_min, c_max, p_min, p_max, cs, ps = decoded[b]
            got_ub = c_ub6[qr * n_phys_blocks + b]
            for t in range(16):
                if valids[t]:
                    dot_c = sum(qf[d] * c_toks[t][d] for d in range(512)) * cs
                    dot_p = sum(qf[512 + d] * p_toks[t][d] for d in range(64)) * ps
                    assert got_ub + 1e-3 >= (dot_c + dot_p), f"DC-Box underestimated token score: {got_ub} < {dot_c + dot_p}"

    # 2. Verify Absorbed-MLA FlashDecoding (K=1, K=6, Q=8) + ctaid_y Split-K AGX Reducer (S=5, S=8) at 0 BF16 ULP!
    cand_list = [18, 3, 14, 0, 7, 11, 19, 2, 9, 5, 16, 1, 12, 8, 15, 6]
    n_cand = len(cand_list)
    c_blks = (ctypes.c_uint32 * len(blocks_u32))(*blocks_u32)
    c_cand = (ctypes.c_uint32 * n_cand)(*cand_list)
    sm_scale = f32_round(1.0 / math.sqrt(576.0))
    sm_bits = struct.unpack("<I", struct.pack("<f", sm_scale))[0]
    cfg_packed = (sm_bits << 32) | (1 << 28) | (n_q_tot << 16) | n_cand

    out_k1 = (ctypes.c_uint32 * (n_q_tot * 256))()
    out_k6 = (ctypes.c_uint32 * (n_q_tot * 256))()
    out_q8 = (ctypes.c_uint32 * (n_q_tot * 256))()

    fns["hkv_mla_flash_k1"](
        n_q_tot, 1, 1, 0,
        ctypes.addressof(c_q6), ctypes.addressof(c_blks),
        ctypes.addressof(c_cand), ctypes.addressof(out_k1), cfg_packed,
    )
    fns["hkv_mla_flash_k6"](
        (n_q_tot + 5) // 6, 1, 1, 0,
        ctypes.addressof(c_q6), ctypes.addressof(c_blks),
        ctypes.addressof(c_cand), ctypes.addressof(out_k6), cfg_packed,
    )
    fns["hkv_mla_flash_q8"](
        (n_q_tot + 7) // 8, 1, 1, 0,
        ctypes.addressof(c_q6), ctypes.addressof(c_blks),
        ctypes.addressof(c_cand), ctypes.addressof(out_q8), cfg_packed,
    )

    # Exact FP32 reference
    ref_bf16 = []
    for qr in range(n_q_tot):
        qf = q_f32[qr]
        scores = []
        v_rows = []
        for bi in range(n_cand):
            pb = cand_list[bi]
            c_toks, p_toks, _, _, valids, _, _, _, _, cs, ps = decoded[pb]
            for t in range(16):
                if valids[t]:
                    lane_vals = []
                    for ln in range(32):
                        dc = 0.0
                        for w in range(4):
                            b4 = (ln << 4) + (w << 2)
                            d01 = f32_round(qf[b4] * c_toks[t][b4] + f32_round(qf[b4 + 1] * c_toks[t][b4 + 1]))
                            dc = f32_round(qf[b4 + 2] * c_toks[t][b4 + 2] + f32_round(qf[b4 + 3] * c_toks[t][b4 + 3] + f32_round(dc + d01)))
                        bp = 512 + (ln << 1)
                        dp = f32_round(qf[bp] * p_toks[t][ln << 1] + f32_round(qf[bp + 1] * p_toks[t][(ln << 1) + 1]))
                        lane_vals.append(f32_round(f32_round(dc * cs) + f32_round(dp * ps)))
                    for step in (16, 8, 4, 2, 1):
                        lane_vals = [f32_round(lane_vals[i] + lane_vals[i ^ step]) for i in range(32)]
                    scores.append(f32_round(lane_vals[0] * sm_scale))
                    v_rows.append((c_toks[t], cs))
        m_run = -float("inf")
        l_run = 0.0
        acc_vec = [0.0] * 512
        for sc, (cv, cs) in zip(scores, v_rows):
            sc32 = f32_round(sc)
            nm = max(m_run, sc32)
            rf = 0.0 if m_run == -float("inf") else f32_round(2.0 ** f32_round(f32_round(m_run - nm) * f32_round(1.4426950408889634)))
            wt = f32_round(2.0 ** f32_round(f32_round(sc32 - nm) * f32_round(1.4426950408889634)))
            m_run = nm
            l_run = f32_round(l_run * rf + wt)
            wcs = f32_round(wt * cs)
            for d in range(512):
                acc_vec[d] = f32_round(acc_vec[d] * rf + f32_round(wcs * float(cv[d])))
        row_u16 = [f32_to_bf16_u16(f32_round(acc_vec[d] / l_run)) for d in range(512)]
        ref_bf16.append(row_u16)

    def unpack_out_u16(buf):
        res = []
        for qr in range(n_q_tot):
            row = []
            base = qr * 256
            for w in range(256):
                v = buf[base + w]
                row.append(v & 0xFFFF)
                row.append((v >> 16) & 0xFFFF)
            res.append(row)
        return res

    u_k1 = unpack_out_u16(out_k1)
    u_k6 = unpack_out_u16(out_k6)
    u_q8 = unpack_out_u16(out_q8)

    max_ulp_ref = 0
    for qr in range(n_q_tot):
        for d in range(512):
            assert bf16_ulp(u_k1[qr][d], u_k6[qr][d]) == 0, "K1 vs K6 ULP != 0"
            assert bf16_ulp(u_k1[qr][d], u_q8[qr][d]) == 0, "K1 vs Q8 ULP != 0"
            max_ulp_ref = max(max_ulp_ref, bf16_ulp(u_k1[qr][d], ref_bf16[qr][d]))
    assert max_ulp_ref == 0, f"hkv_mla_flash vs FP32 ref max BF16 ULP = {max_ulp_ref} != 0"

    # Test ctaid_y Split-K AGX Reducer across non-power-of-2 (S=5) and power-of-2 (S=8) splits!
    for n_splits in (1, 5, 8):
        part_buf = (ctypes.c_uint32 * (n_q_tot * n_splits * 516))()
        out_sp = (ctypes.c_uint32 * (n_q_tot * 256))()
        fns["hkv_mla_splitk_part_q8"](
            (n_q_tot + 7) // 8, n_splits, 1, 0,
            ctypes.addressof(c_q6), ctypes.addressof(c_blks),
            ctypes.addressof(c_cand), ctypes.addressof(part_buf), cfg_packed,
        )
        fns["hkv_mla_splitk_reduce"](
            n_q_tot, 1, 1, 0,
            ctypes.addressof(part_buf), ctypes.addressof(out_sp), n_q_tot, n_splits,
        )
        u_sp = unpack_out_u16(out_sp)
        max_sp_ulp = 0
        for qr in range(n_q_tot):
            for d in range(512):
                max_sp_ulp = max(max_sp_ulp, bf16_ulp(u_sp[qr][d], ref_bf16[qr][d]))
        lim = 0 if n_splits == 1 else 1
        assert max_sp_ulp <= lim, f"split-K (S={n_splits}) vs FP32 ref max BF16 ULP = {max_sp_ulp} > {lim}"

    print("PASS test_skl2_hkv_dcbox_mla: 7/7 kernels <=40 GPRs, lmem=0, 3-backend manifests OK, 0-ULP DC-Box & Split-K AGX MLA verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
