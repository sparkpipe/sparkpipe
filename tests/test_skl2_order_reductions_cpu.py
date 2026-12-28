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


def test_mla_mh8_matches_single_head():
    att_path = str(ROOT / "skl2" / "kernels" / "attention.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([
        (att_path, ["latent_attn_decode_512_64", "latent_attn_decode_512_64_mh8"])
    ])
    rng = random.Random(20261229)
    for num_heads, kv_len in ((8, 37), (13, 19)):
        scale = 1.0 / math.sqrt(576.0)
        qn = (ctypes.c_uint16 * (num_heads * 512))(*[f32_to_bf16_u16(rng.gauss(0.0, 0.2)) for _ in range(num_heads * 512)])
        qr = (ctypes.c_uint16 * (num_heads * 64))(*[f32_to_bf16_u16(rng.gauss(0.0, 0.2)) for _ in range(num_heads * 64)])
        kn = (ctypes.c_uint16 * (kv_len * 512))(*[f32_to_bf16_u16(rng.gauss(0.0, 0.2)) for _ in range(kv_len * 512)])
        kr = (ctypes.c_uint16 * (kv_len * 64))(*[f32_to_bf16_u16(rng.gauss(0.0, 0.2)) for _ in range(kv_len * 64)])
        out1 = (ctypes.c_uint16 * (num_heads * 512))()
        out8 = (ctypes.c_uint16 * (num_heads * 512))()
        fns["latent_attn_decode_512_64"](num_heads, 1, 1, 256, ctypes.addressof(qn), ctypes.addressof(qr), ctypes.addressof(kn), ctypes.addressof(kr), ctypes.addressof(out1), num_heads, kv_len, ctypes.c_float(scale))
        fns["latent_attn_decode_512_64_mh8"]((num_heads + 7) // 8, 1, 1, 256, ctypes.addressof(qn), ctypes.addressof(qr), ctypes.addressof(kn), ctypes.addressof(kr), ctypes.addressof(out8), num_heads, kv_len, ctypes.c_float(scale))
        for i in range(num_heads * 512):
            a = bf16_u16_to_f32(out1[i])
            b = bf16_u16_to_f32(out8[i])
            assert math.isclose(a, b, rel_tol=2e-2, abs_tol=2e-2), f"mh8 mismatch idx={i}: {a} vs {b}"
    print("PASS latent_attn_decode_512_64_mh8 matches single-head decode across H=8,13")


def test_moe_small_binary_search_prefix():
    moe_path = str(ROOT / "skl2" / "kernels" / "moe_route.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([(moe_path, ["moe_route_small_256"])])
    rng = random.Random(20261230)
    rows, experts, top_k = 4, 256, 8
    routes = rows * top_k
    logits = (ctypes.c_uint16 * (rows * experts))(*[f32_to_bf16_u16(rng.gauss(0.0, 2.0)) for _ in range(rows * experts)])
    fault = (ctypes.c_uint32 * 1)(0)
    r_exp = (ctypes.c_uint32 * routes)()
    r_wt = (ctypes.c_float * routes)()
    r_glob = (ctypes.c_uint32 * routes)()
    gro = (ctypes.c_uint32 * (experts + 2))()
    rpr = (ctypes.c_uint32 * routes)()
    rst = (ctypes.c_uint32 * routes)()
    p_exp = (ctypes.c_uint32 * routes)()
    p_wt = (ctypes.c_float * routes)()
    tp_up = (ctypes.c_uint32 * (experts + 2))()
    tp_dn = (ctypes.c_uint32 * (experts + 2))()
    fns["moe_route_small_256"](
        1, 1, 1, 256,
        ctypes.addressof(logits), rows, experts, top_k, 0, experts,
        ctypes.addressof(fault), ctypes.addressof(r_exp), ctypes.addressof(r_wt), ctypes.addressof(r_glob),
        ctypes.addressof(gro), ctypes.addressof(rpr), ctypes.addressof(rst),
        ctypes.addressof(p_exp), ctypes.addressof(p_wt),
        4, 2, ctypes.addressof(tp_up), 3, ctypes.addressof(tp_dn),
    )
    assert fault[0] == 0
    exps = list(r_exp)
    counts = [0] * (experts + 1)
    for e in exps:
        counts[e] += 1
    acc = 0
    t_acc = 0
    for e in range(experts + 2):
        assert gro[e] == acc, f"gro[{e}]={gro[e]} expected {acc}"
        assert tp_up[e] == t_acc * 2, f"tp_up[{e}]={tp_up[e]} expected {t_acc * 2}"
        assert tp_dn[e] == t_acc * 3, f"tp_dn[{e}]={tp_dn[e]} expected {t_acc * 3}"
        if e <= experts:
            acc += counts[e]
            t_acc += (counts[e] + 3) // 4 if counts[e] > 0 else 0
    print("PASS moe_route_small_256 O(E log R) binary-search prefix matches exact reference")


def test_indexer_radix_early_exit():
    idx_path = str(ROOT / "skl2" / "kernels" / "indexer.skl2")
    _lib, fns, _meta = skl2_ast_c99.compile_and_load([(idx_path, ["index_local_mask_from_scores_256"])])
    rng = random.Random(20261231)
    for bf16_mode in (True, False):
        blocks = 512
        k = 64
        mask_words = (blocks + 31) // 32
        if bf16_mode:
            vals = [bf16_u16_to_f32(f32_to_bf16_u16(rng.gauss(0.0, 1.5))) for _ in range(blocks)]
            for i in range(10, 40):
                vals[i] = bf16_u16_to_f32(f32_to_bf16_u16(1.25))
        else:
            vals = [rng.gauss(0.0, 1.5) for _ in range(blocks)]
            for i in range(20, 35):
                vals[i] = 0.75
        sc = (ctypes.c_float * blocks)(*vals)
        pos = (ctypes.c_uint32 * 1)(blocks - 1)
        mask = (ctypes.c_uint32 * mask_words)()
        fns["index_local_mask_from_scores_256"](
            1, 1, 1, 256,
            ctypes.addressof(sc), blocks, ctypes.addressof(pos), 0, 1,
            ctypes.addressof(mask), mask_words, 1, k,
        )
        got = {b for b in range(blocks) if (mask[b >> 5] >> (b & 31)) & 1}
        ref = set(sorted(range(blocks), key=lambda i: (-vals[i], i))[:k])
        assert got == ref, f"bf16_mode={bf16_mode}: len(got)={len(got)} diff={got ^ ref}"
    print("PASS index_local_mask_from_scores_256 early-exit radix matches exact reference (BF16 + F32 ties)")


if __name__ == "__main__":
    test_mla_mh8_matches_single_head()
    test_moe_small_binary_search_prefix()
    test_indexer_radix_early_exit()
