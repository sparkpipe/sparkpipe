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


def f32_to_bf16_u16(x):
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16_u16_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def test_bitpacked_route_topk_warp():
    moe_path = str(ROOT / "skl2" / "kernels" / "moe_route.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([(moe_path, ["route_topk_warp_256"])])
    fn = fns["route_topk_warp_256"]
    rng = random.Random(20261227)
    for n, k in ((128, 8), (384, 6), (512, 8)):
        rows = 4
        raw = []
        for r in range(rows):
            row_vals = [f32_to_bf16_u16(rng.gauss(0.0, 2.0)) for _ in range(n)]
            row_vals[3] = 0x8000
            row_vals[5] = 0x0000
            row_vals[17] = row_vals[29] = f32_to_bf16_u16(3.5)
            raw.extend(row_vals)
        logits_bf16 = (ctypes.c_uint16 * (rows * n))(*raw)
        out_idx = (ctypes.c_uint32 * (rows * k))()
        out_val = (ctypes.c_float * (rows * k))()
        fault = (ctypes.c_uint32 * 1)(0)
        fn((rows + 7) // 8, 1, 1, 256, 0, ctypes.addressof(logits_bf16), 0, rows, n, k, 0, 1, ctypes.c_float(1.0), ctypes.addressof(out_idx), ctypes.addressof(out_val), ctypes.addressof(fault))
        assert fault[0] == 0
        for r in range(rows):
            vals = [bf16_u16_to_f32(raw[r * n + i]) for i in range(n)]
            ref = sorted(range(n), key=lambda i: (-vals[i], i))[:k]
            got = list(out_idx[r * k : (r + 1) * k])
            assert got == ref, f"n={n} k={k} row={r}: got={got} ref={ref}"
    print("PASS skl2 bitpacked BF16 route_topk_warp_256 matches exact reference across n=128,384,512")


def test_k3_topk_route_build():
    sm_path = str(ROOT / "skl2" / "kernels" / "stage_mem.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([(sm_path, ["k3_topk_route_build_row1_256"])])
    fn = fns["k3_topk_route_build_row1_256"]
    rng = random.Random(20261228)
    experts = 384
    logits = [rng.gauss(0.0, 1.5) for _ in range(experts)]
    bias = [rng.gauss(0.0, 0.2) for _ in range(experts)]
    l_arr = (ctypes.c_float * experts)(*logits)
    b_arr = (ctypes.c_float * experts)(*bias)
    r_exp = (ctypes.c_uint32 * 16)()
    r_wt = (ctypes.c_float * 16)()
    fault = (ctypes.c_uint32 * 1)(0)
    gro = (ctypes.c_uint32 * (experts + 1))()
    rpr = (ctypes.c_uint32 * 16)()
    rst = (ctypes.c_uint32 * 16)()
    act = (ctypes.c_uint32 * 17)()
    fn(1, 1, 1, 256, ctypes.addressof(l_arr), ctypes.addressof(b_arr), ctypes.addressof(r_exp), ctypes.addressof(r_wt), ctypes.addressof(fault), ctypes.addressof(gro), ctypes.addressof(rpr), ctypes.addressof(rst), ctypes.addressof(act), experts, ctypes.c_float(1.0))
    assert fault[0] == 0
    scores = [1.0 / (1.0 + math.exp(-x)) + b for x, b in zip(logits, bias)]
    ref = sorted(range(experts), key=lambda i: (-scores[i], i))[:16]
    assert list(r_exp) == ref, f"k3_topk_route_build_row1_256 mismatch: {list(r_exp)} vs {ref}"
    assert act[0] == 16
    assert list(act[1:]) == sorted(ref)
    print("PASS skl2 k3_topk_route_build_row1_256 register-reduced pass verified")


if __name__ == "__main__":
    test_bitpacked_route_topk_warp()
    test_k3_topk_route_build()
