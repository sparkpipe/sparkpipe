#!/usr/bin/env python3
import argparse
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store

UE8M0_F32 = [0.0 if i == 0 else math.ldexp(1.0, i - 127) for i in range(256)]


def slice_fp8_ue8m0_block128(store, wkey, skey, tot_r, tot_c, r0, nr, c0, nc):
    _, _, wv = store.view(wkey)
    sdtype, ssh, sv = store.view(skey)
    bs_c = (tot_c + 127) // 128
    bc0 = c0 // 128
    bnc = (nc + 127) // 128
    w_out = bytearray(nr * nc)
    s_out = bytearray(nr * bnc * 4)
    is_f32 = sdtype == "F32"
    for r in range(nr):
        gr = r0 + r
        wo = gr * tot_c + c0
        w_out[r * nc:(r + 1) * nc] = wv[wo:wo + nc]
        br = gr // 128
        if is_f32:
            so = (br * bs_c + bc0) * 4
            s_out[r * bnc * 4:(r + 1) * bnc * 4] = sv[so:so + bnc * 4]
        else:
            vals = [UE8M0_F32[sv[br * bs_c + bc0 + k]] for k in range(bnc)]
            struct.pack_into(f"<{bnc}f", s_out, r * bnc * 4, *vals)
    return bytes(w_out), bytes(s_out)


def emit_fp8_linear(w, store, src_pfx, dst, tot_r, tot_c, r0, nr, c0, nc):
    wk = src_pfx + ".weight"
    sk = src_pfx + ".scale"
    if not store.has(sk):
        sk = src_pfx + ".weight_scale_inv"
    if store.has(sk):
        wb, sb = slice_fp8_ue8m0_block128(store, wk, sk, tot_r, tot_c, r0, nr, c0, nc)
        w.add(dst, "fp8_e4m3", [nr, nc], wb)
        w.add(dst + ".scale", "f32", [nr, (nc + 127) // 128], sb)
    else:
        w.add(dst, "bf16", [nr, nc], store.bf16_slice(wk, tot_r, tot_c, r0, nr, c0, nc))


def emit_mxfp4_experts(w, store, lp, proj, dst, e0, le, rows, cols):
    p_buf = bytearray()
    s_buf = bytearray()
    for e in range(e0, e0 + le):
        p_buf += store.read_raw(f"{lp}ffn.experts.{e}.{proj}.weight")
        sk = f"{lp}ffn.experts.{e}.{proj}.scale"
        if not store.has(sk):
            sk = f"{lp}ffn.experts.{e}.{proj}.weight_scale_inv"
        s_buf += store.read_raw(sk)
    w.add(dst, "mxfp4_e2m1", [le, rows, cols // 2], bytes(p_buf))
    w.add(dst + ".scale", "e8m0", [le, rows, cols // 32], bytes(s_buf))


def read_tid2eid_u32(store, key):
    dtype, shape, view = store.view(key)
    count = shape[0] * shape[1]
    if dtype in ("I32", "U32"):
        return bytes(view)
    if dtype == "I64":
        vals = struct.unpack(f"<{count}q", view)
        return struct.pack(f"<{count}I", *(v & 0xFFFFFFFF for v in vals))
    raise ValueError(f"unsupported tid2eid dtype {dtype}")


def pack_rank(store, tp, rank, out_path):
    H = 7168
    L = 61
    V = 129280
    vr = (V + tp - 1) // tp
    heads = 128 // tp
    h0 = rank * heads
    hd = 512
    qw = heads * hd
    q_lora = 1536
    o_lora = 1024
    o_groups = 16 // tp
    og0 = rank * o_groups
    ow = o_groups * o_lora
    group_in = 4096
    E = 384
    le = E // tp
    e0 = rank * le
    moe_inter = 3072
    shared_r = moe_inter // tp
    sr0 = rank * shared_r
    idx_heads = 64
    idx_dim = 128

    w = PackWriter(out_path)
    w.add("embed", "bf16", [vr, H], store.bf16_slice("embed.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("head.weight", V, H, rank * vr, vr, 0, H))
    w.add("final_norm", "f32", [H], store.to_f32_bytes("norm.weight"))
    w.add("hc_head_fn", "f32", [4, 4 * H], store.to_f32_bytes("hc_head_fn"))
    w.add("hc_head_base", "f32", [4], store.to_f32_bytes("hc_head_base"))
    w.add("hc_head_scale", "f32", [1], store.to_f32_bytes("hc_head_scale"))

    for i in range(L):
        lp = f"layers.{i}."
        r4 = i >= 2 and (i % 2 == 0)
        coff = 2 if r4 else 1
        ratio = 4 if r4 else 128

        for src_hc, dst_hc in (("hc_attn", "attn_hc"), ("hc_ffn", "ffn_hc")):
            w.add(f"layers.{i}.{dst_hc}_fn", "f32", [24, 4 * H], store.to_f32_bytes(lp + f"{src_hc}_fn"))
            w.add(f"layers.{i}.{dst_hc}_base", "f32", [24], store.to_f32_bytes(lp + f"{src_hc}_base"))
            w.add(f"layers.{i}.{dst_hc}_scale", "f32", [3], store.to_f32_bytes(lp + f"{src_hc}_scale"))

        w.add(f"layers.{i}.attn_norm", "f32", [H], store.to_f32_bytes(lp + "attn_norm.weight"))
        w.add(f"layers.{i}.ffn_norm", "f32", [H], store.to_f32_bytes(lp + "ffn_norm.weight"))
        w.add(f"layers.{i}.q_norm", "f32", [q_lora], store.to_f32_bytes(lp + "attn.q_norm.weight"))
        w.add(f"layers.{i}.kv_norm", "f32", [hd], store.to_f32_bytes(lp + "attn.kv_norm.weight"))
        sinks = store.to_f32_bytes(lp + "attn.attn_sink")
        w.add(f"layers.{i}.sinks", "f32", [heads], sinks[h0 * 4:(h0 + heads) * 4])

        emit_fp8_linear(w, store, lp + "attn.wq_a", f"layers.{i}.q_a", q_lora, H, 0, q_lora, 0, H)
        emit_fp8_linear(w, store, lp + "attn.wq_b", f"layers.{i}.q_b", 128 * hd, q_lora, h0 * hd, qw, 0, q_lora)
        emit_fp8_linear(w, store, lp + "attn.wkv", f"layers.{i}.kv", hd, H, 0, hd, 0, H)
        emit_fp8_linear(w, store, lp + "attn.wo_a", f"layers.{i}.o_a", 16 * o_lora, group_in, og0 * o_lora, ow, 0, group_in)
        emit_fp8_linear(w, store, lp + "attn.wo_b", f"layers.{i}.o_b", H, 16 * o_lora, 0, H, og0 * o_lora, ow)

        w.add(f"layers.{i}.c_kv", "bf16", [coff * hd, H], store.to_bf16_bytes(lp + "attn.compressor.wkv.weight"))
        w.add(f"layers.{i}.c_gate", "bf16", [coff * hd, H], store.to_bf16_bytes(lp + "attn.compressor.wgate.weight"))
        w.add(f"layers.{i}.c_ape", "f32", [ratio, coff * hd], store.to_f32_bytes(lp + "attn.compressor.ape"))
        w.add(f"layers.{i}.c_norm", "f32", [hd], store.to_f32_bytes(lp + "attn.compressor.norm.weight"))

        if r4:
            w.add(f"layers.{i}.ic_kv", "bf16", [2 * idx_dim, H], store.to_bf16_bytes(lp + "attn.indexer.compressor.wkv.weight"))
            w.add(f"layers.{i}.ic_gate", "bf16", [2 * idx_dim, H], store.to_bf16_bytes(lp + "attn.indexer.compressor.wgate.weight"))
            w.add(f"layers.{i}.ic_ape", "f32", [4, 2 * idx_dim], store.to_f32_bytes(lp + "attn.indexer.compressor.ape"))
            w.add(f"layers.{i}.ic_norm", "f32", [idx_dim], store.to_f32_bytes(lp + "attn.indexer.compressor.norm.weight"))
            emit_fp8_linear(w, store, lp + "attn.indexer.wq_b", f"layers.{i}.idx_q_b", idx_heads * idx_dim, q_lora, 0, idx_heads * idx_dim, 0, q_lora)
            w.add(f"layers.{i}.idx_weights", "bf16", [idx_heads, H], store.to_bf16_bytes(lp + "attn.indexer.weights_proj.weight"))

        w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "ffn.gate.weight"))
        if i < 3:
            w.add(f"layers.{i}.tid2eid", "u32", [V, 6], read_tid2eid_u32(store, lp + "ffn.gate.tid2eid"))
        else:
            bk = lp + "ffn.gate.bias"
            if not store.has(bk):
                bk = lp + "ffn.gate.e_score_correction_bias"
            w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(bk))

        s1 = lp + "ffn.shared_experts.w1.scale"
        s3 = lp + "ffn.shared_experts.w3.scale"
        if not store.has(s1):
            s1 = lp + "ffn.shared_experts.w1.weight_scale_inv"
            s3 = lp + "ffn.shared_experts.w3.weight_scale_inv"
        if store.has(s1):
            g1w, g1s = slice_fp8_ue8m0_block128(store, lp + "ffn.shared_experts.w1.weight", s1, moe_inter, H, sr0, shared_r, 0, H)
            g3w, g3s = slice_fp8_ue8m0_block128(store, lp + "ffn.shared_experts.w3.weight", s3, moe_inter, H, sr0, shared_r, 0, H)
            w.add(f"layers.{i}.shared_gate_up", "fp8_e4m3", [2 * shared_r, H], g1w + g3w)
            w.add(f"layers.{i}.shared_gate_up.scale", "f32", [2 * shared_r, H // 128], g1s + g3s)
        else:
            g1 = store.bf16_slice(lp + "ffn.shared_experts.w1.weight", moe_inter, H, sr0, shared_r, 0, H)
            g3 = store.bf16_slice(lp + "ffn.shared_experts.w3.weight", moe_inter, H, sr0, shared_r, 0, H)
            w.add(f"layers.{i}.shared_gate_up", "bf16", [2 * shared_r, H], g1 + g3)
        emit_fp8_linear(w, store, lp + "ffn.shared_experts.w2", f"layers.{i}.shared_down", H, moe_inter, 0, H, sr0, shared_r)

        emit_mxfp4_experts(w, store, lp, "w1", f"layers.{i}.moe_w1", e0, le, moe_inter, H)
        emit_mxfp4_experts(w, store, lp, "w3", f"layers.{i}.moe_w3", e0, le, moe_inter, H)
        emit_mxfp4_experts(w, store, lp, "w2", f"layers.{i}.moe_w2", e0, le, H, moe_inter)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "heads": heads, "experts": E, "local_experts": le,
        "top_k": 6, "shared_rows": shared_r,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="dsv4_pro")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store = Store(args.source)
    try:
        ranks = [args.rank] if args.rank >= 0 else list(range(args.tp))
        for r in ranks:
            pack_rank(store, args.tp, r, os.path.join(args.out, f"{args.name}.tp{args.tp}.rank{r:02d}.pack"))
    finally:
        store.close()


if __name__ == "__main__":
    main()
