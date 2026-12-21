#!/usr/bin/env python3
import argparse
import json
import os
import random
import struct
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store


def is_prime(n):
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def build_engram_token_map(source_dir, vocab_size, pad_id):
    tok_path = os.path.join(source_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        return list(range(vocab_size)), vocab_size
    with open(tok_path, "r", encoding="utf-8") as fp:
        tj = json.load(fp)
    vocab = tj.get("model", {}).get("vocab", {})
    id_to_tok = {}
    for s, tid in vocab.items():
        if isinstance(tid, int) and 0 <= tid < vocab_size:
            id_to_tok[tid] = s
    for entry in tj.get("added_tokens", []):
        tid = entry.get("id")
        if isinstance(tid, int) and 0 <= tid < vocab_size:
            id_to_tok[tid] = entry.get("content", "")
    norm_to_cid = {}
    out = [0] * vocab_size
    for tid in range(vocab_size):
        raw = id_to_tok.get(tid, f"__unk_{tid}__")
        key = unicodedata.normalize("NFKC", raw)
        key = "".join(ch for ch in unicodedata.normalize("NFD", key) if unicodedata.category(ch) != "Mn")
        key = " ".join(key.lower().split())
        if tid == pad_id:
            key = f"__pad_{tid}__"
        if key not in norm_to_cid:
            norm_to_cid[key] = len(norm_to_cid)
        out[tid] = norm_to_cid[key]
    return out, len(norm_to_cid)


def build_engram_hash_tables(engram_layers, max_ngram, n_heads, engram_vocab_size, compressed_vocab):
    orders = max_ngram - 1
    mults = []
    primes = []
    offsets = []
    max_mult = (1 << 62) // max(1, compressed_vocab)
    used_primes = set()
    for lid in engram_layers:
        rng = random.Random(10007 * lid)
        for _ in range(max_ngram):
            m = rng.randrange(1, max(3, max_mult), 2)
            mults.append(m)
        off = 0
        cand = engram_vocab_size - 1
        for _ in range(orders * n_heads):
            while cand in used_primes or not is_prime(cand):
                cand -= 1
            used_primes.add(cand)
            primes.append(cand)
            offsets.append(off)
            off += cand
            cand -= 1
    return mults, primes, offsets


def slice_fp8_u8_block32(store, wkey, skey, tot_r, tot_c, r0, nr, c0, nc):
    _, _, wv = store.view(wkey)
    _, _, sv = store.view(skey)
    s_cols = tot_c // 32
    sc0 = c0 // 32
    snc = nc // 32
    w_out = bytearray(nr * nc)
    s_out = bytearray(nr * snc)
    for r in range(nr):
        gr = r0 + r
        wo = gr * tot_c + c0
        w_out[r * nc:(r + 1) * nc] = wv[wo:wo + nc]
        sr = gr // 32
        so = sr * s_cols + sc0
        s_out[r * snc:(r + 1) * snc] = sv[so:so + snc]
    return bytes(w_out), bytes(s_out)


def emit_d41_linear(w, store, src_pfx, dst, tot_r, tot_c, r0, nr, c0, nc):
    wk = src_pfx + ".weight"
    sk = src_pfx + ".scale"
    if store.has(sk):
        wb, sb = slice_fp8_u8_block32(store, wk, sk, tot_r, tot_c, r0, nr, c0, nc)
        w.add(dst, "fp8", [nr, nc], wb)
        w.add(dst + "_scale", "u8", [nr, nc // 32], sb)
    else:
        w.add(dst, "bf16", [nr, nc], store.bf16_slice(wk, tot_r, tot_c, r0, nr, c0, nc))


def emit_d41_experts(w, store, lp, proj, dst, e0, le, rows, cols):
    p_buf = bytearray()
    s_buf = bytearray()
    for e in range(e0, e0 + le):
        p_buf += store.read_raw(f"{lp}ffn.experts.{e}.{proj}.weight")
        s_buf += store.read_raw(f"{lp}ffn.experts.{e}.{proj}.scale")
    w.add(dst, "mxfp4_e2m1", [le, rows, cols // 2], bytes(p_buf))
    w.add(dst + ".scale", "e8m0", [le, rows, cols // 32], bytes(s_buf))


def pack_engram(store, out_path):
    engram_layers = (1, 14)
    rows = []
    w = PackWriter(out_path)
    for idx, lid in enumerate(engram_layers):
        wk = f"layers.{lid}.engram.embed.weight"
        sk = f"layers.{lid}.engram.embed.scale"
        _, wsh, wv = store.view(wk)
        _, ssh, sv = store.view(sk)
        rows.append(wsh[0])
        w.add(f"engram.{idx}.payload", "fp8", list(wsh), bytes(wv))
        w.add(f"engram.{idx}.scale", "e8m0", list(ssh), bytes(sv))
    w.finalize({"engram_rows_0": rows[0], "engram_rows_1": rows[1]})
    return rows


def pack_rank(store, source_dir, tp, rank, engram_rows, out_path):
    H = 5120
    L = 40
    V = 129280
    vr = (V + tp - 1) // tp
    heads = 64 // tp
    h0 = rank * heads
    hd = 512
    qw = heads * hd
    q_lora = 1280
    o_lora = 1024
    o_groups = 8 // tp
    og0 = rank * o_groups
    ow = o_groups * o_lora
    group_in = 4096
    E = 384
    le = E // tp
    e0 = rank * le
    moe_inter = 2304
    shared_r = moe_inter // tp
    sr0 = rank * shared_r
    engram_kv_tot = 5 * H
    engram_kv_loc = engram_kv_tot // tp
    ekv0 = rank * engram_kv_loc
    engram_embed = 24 * 256
    pad_id = 2

    token_map, comp_vocab = build_engram_token_map(source_dir, V, pad_id)
    mults, primes, offsets = build_engram_hash_tables((1, 14), 4, 8, 16000000, comp_vocab)

    w = PackWriter(out_path)
    w.add("embed", "bf16", [vr, H], store.bf16_slice("embed.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("head.weight", V, H, rank * vr, vr, 0, H))
    w.add("final_norm", "f32", [H], store.to_f32_bytes("norm.weight"))
    w.add("engram.token_map", "i32", [V], struct.pack(f"<{V}i", *token_map))
    w.add("engram.multipliers", "i64", [2, 4], struct.pack(f"<{len(mults)}q", *mults))
    w.add("engram.primes", "i64", [2, 24], struct.pack(f"<{len(primes)}q", *primes))
    w.add("engram.offsets", "i64", [2, 24], struct.pack(f"<{len(offsets)}q", *offsets))

    kv_sources = {2, 8, 14, 20}
    idx_sources = {2, 8, 14, 20, 24, 28, 32, 36}
    engram_layers = {1, 14}

    for i in range(L):
        lp = f"layers.{i}."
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

        emit_d41_linear(w, store, lp + "attn.wq_a", f"layers.{i}.q_a", q_lora, H, 0, q_lora, 0, H)
        emit_d41_linear(w, store, lp + "attn.wq_b", f"layers.{i}.q_b", 64 * hd, q_lora, h0 * hd, qw, 0, q_lora)
        emit_d41_linear(w, store, lp + "attn.wkv", f"layers.{i}.kv", hd, H, 0, hd, 0, H)
        emit_d41_linear(w, store, lp + "attn.wo_a", f"layers.{i}.o_a", 8 * o_lora, group_in, og0 * o_lora, ow, 0, group_in)
        emit_d41_linear(w, store, lp + "attn.wo_b", f"layers.{i}.o_b", H, 8 * o_lora, 0, H, og0 * o_lora, ow)

        if i in kv_sources:
            w.add(f"layers.{i}.c_kv", "bf16", [hd, H], store.to_bf16_bytes(lp + "attn.compressor.wkv.weight"))
            w.add(f"layers.{i}.c_norm", "f32", [hd], store.to_f32_bytes(lp + "attn.compressor.norm.weight"))
            if i < 20:
                w.add(f"layers.{i}.c_gate", "bf16", [hd, H], store.to_bf16_bytes(lp + "attn.compressor.wgate.weight"))
            w.add(f"layers.{i}.idx_k", "bf16", [128, hd], store.to_bf16_bytes(lp + "attn.indexer.wk.weight"))
            w.add(f"layers.{i}.idx_k_norm", "f32", [128], store.to_f32_bytes(lp + "attn.indexer.k_norm.weight"))

        if i in idx_sources:
            emit_d41_linear(w, store, lp + "attn.indexer.wq_b", f"layers.{i}.idx_q_b", 32 * 128, q_lora, 0, 32 * 128, 0, q_lora)
            w.add(f"layers.{i}.idx_weights", "bf16", [32, H], store.to_bf16_bytes(lp + "attn.indexer.weights_proj.weight"))

        w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "ffn.gate.weight"))
        w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(lp + "ffn.gate.bias"))

        g1w, g1s = slice_fp8_u8_block32(store, lp + "ffn.shared_experts.w1.weight", lp + "ffn.shared_experts.w1.scale", moe_inter, H, sr0, shared_r, 0, H)
        g3w, g3s = slice_fp8_u8_block32(store, lp + "ffn.shared_experts.w3.weight", lp + "ffn.shared_experts.w3.scale", moe_inter, H, sr0, shared_r, 0, H)
        w.add(f"layers.{i}.shared_gate_up", "fp8", [2 * shared_r, H], g1w + g3w)
        w.add(f"layers.{i}.shared_gate_up_scale", "u8", [2 * shared_r, H // 32], g1s + g3s)
        emit_d41_linear(w, store, lp + "ffn.shared_experts.w2", f"layers.{i}.shared_down", H, moe_inter, 0, H, sr0, shared_r)

        emit_d41_experts(w, store, lp, "w1", f"layers.{i}.moe_w1", e0, le, moe_inter, H)
        emit_d41_experts(w, store, lp, "w3", f"layers.{i}.moe_w3", e0, le, moe_inter, H)
        emit_d41_experts(w, store, lp, "w2", f"layers.{i}.moe_w2", e0, le, H, moe_inter)

        if i in engram_layers:
            emit_d41_linear(w, store, lp + "engram.wkv", f"layers.{i}.engram_kv", engram_kv_tot, engram_embed, ekv0, engram_kv_loc, 0, engram_embed)
            w.add(f"layers.{i}.engram_query", "bf16", [4, H], store.to_bf16_bytes(lp + "engram.q_weight"))
            w.add(f"layers.{i}.engram_key", "bf16", [4, H], store.to_bf16_bytes(lp + "engram.k_weight"))

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "heads": heads, "experts": E, "local_experts": le,
        "top_k": 6, "shared_rows": shared_r,
        "engram_pad": pad_id, "engram_rows_0": engram_rows[0], "engram_rows_1": engram_rows[1],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="dsv41_flash")
    ap.add_argument("--skip-engram", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store = Store(args.source)
    try:
        engram_path = os.path.join(args.out, "dsv41_flash.engram.pack")
        if not args.skip_engram or not os.path.exists(engram_path):
            engram_rows = pack_engram(store, engram_path)
        else:
            _, w0, _ = store.view("layers.1.engram.embed.weight")
            _, w1, _ = store.view("layers.14.engram.embed.weight")
            engram_rows = [w0[0], w1[0]]
        ranks = [args.rank] if args.rank >= 0 else list(range(args.tp))
        for r in ranks:
            pack_rank(store, args.source, args.tp, r, engram_rows, os.path.join(args.out, f"{args.name}.tp{args.tp}.rank{r:02d}.pack"))
    finally:
        store.close()


if __name__ == "__main__":
    main()
