#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store


def slice_bf16_cols(store, key, tot_r, tot_c, c0, nc):
    return store.bf16_slice(key, tot_r, tot_c, 0, tot_r, c0, nc)


def emit_gqa_qkv(w, store, lp, i, H, r0, nr):
    parts = [
        (lp + "self_attn.q_proj.weight", 8192),
        (lp + "self_attn.k_proj.weight", 1024),
        (lp + "self_attn.v_proj.weight", 1024),
    ]
    out = bytearray()
    cur = 0
    end = r0 + nr
    for key, rows in parts:
        p0 = max(cur, r0)
        p1 = min(cur + rows, end)
        if p1 > p0:
            out += store.bf16_slice(key, rows, H, p0 - cur, p1 - p0, 0, H)
        cur += rows
    w.add(f"layers.{i}.gqa_qkv", "bf16", [nr, H], bytes(out))


def emit_padded_shared(w, store, lp, i, H, mi, m0, loc_mi, sh_pad):
    row_bytes = H * 2
    pad_rows = (sh_pad - loc_mi) * row_bytes
    g = store.bf16_slice(lp + "mlp.shared_experts.gate_proj.weight", mi, H, m0, loc_mi, 0, H)
    u = store.bf16_slice(lp + "mlp.shared_experts.up_proj.weight", mi, H, m0, loc_mi, 0, H)
    w.add(f"layers.{i}.shared_gate_up", "bf16", [2 * sh_pad, H], g + bytes(pad_rows) + u + bytes(pad_rows))
    dn_raw = store.bf16_slice(lp + "mlp.shared_experts.down_proj.weight", H, mi, 0, H, m0, loc_mi)
    src_row = loc_mi * 2
    dst_row = sh_pad * 2
    dn_pad = bytearray(H * dst_row)
    for r in range(H):
        dn_pad[r * dst_row:r * dst_row + src_row] = dn_raw[r * src_row:(r + 1) * src_row]
    w.add(f"layers.{i}.shared_down", "bf16", [H, sh_pad], bytes(dn_pad))


def emit_tp_experts(w, store, lp, i, E, H, mi, m0, loc_mi):
    w1 = bytearray()
    w3 = bytearray()
    w2 = bytearray()
    for e in range(E):
        ep = f"{lp}mlp.experts.{e}."
        w1 += store.bf16_slice(ep + "gate_proj.weight", mi, H, m0, loc_mi, 0, H)
        w3 += store.bf16_slice(ep + "up_proj.weight", mi, H, m0, loc_mi, 0, H)
        w2 += store.bf16_slice(ep + "down_proj.weight", H, mi, 0, H, m0, loc_mi)
    w.add(f"layers.{i}.moe_w1", "bf16", [E, loc_mi, H], bytes(w1))
    w.add(f"layers.{i}.moe_w3", "bf16", [E, loc_mi, H], bytes(w3))
    w.add(f"layers.{i}.moe_w2", "bf16", [E, H, loc_mi], bytes(w2))


def pack_rank(store, tp, rank, out_path):
    H = 4096
    L = 48
    V = 196608
    vr = V // tp
    E = 320
    MI = 1280
    loc_mi = MI // tp
    m0 = rank * loc_mi
    sh_pad = ((loc_mi + 63) // 64) * 64
    gqa_fused = 10240
    loc_fused = gqa_fused // tp
    gqa_qw = 8192 // tp
    kda_lh = 64 // tp
    kda_kw = kda_lh * 128
    kda_r0 = rank * kda_kw
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice("model.embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes("model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        w.add(f"layers.{i}.input_norm", "f32", [H], store.to_f32_bytes(lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.post_norm", "f32", [H], store.to_f32_bytes(lp + "post_attention_layernorm.weight"))

        if i % 4 == 0:
            emit_gqa_qkv(w, store, lp, i, H, rank * loc_fused, loc_fused)
            w.add(f"layers.{i}.gqa_gate", "bf16", [gqa_qw, H],
                  store.bf16_slice(lp + "self_attn.g_proj.weight", 8192, H, rank * gqa_qw, gqa_qw, 0, H))
            w.add(f"layers.{i}.gqa_out", "bf16", [H, gqa_qw],
                  slice_bf16_cols(store, lp + "self_attn.o_proj.weight", H, 8192, rank * gqa_qw, gqa_qw))
        else:
            qkv = (
                store.bf16_slice(lp + "self_attn.q_proj.weight", 8192, H, kda_r0, kda_kw, 0, H)
                + store.bf16_slice(lp + "self_attn.k_proj.weight", 8192, H, kda_r0, kda_kw, 0, H)
                + store.bf16_slice(lp + "self_attn.v_proj.weight", 8192, H, kda_r0, kda_kw, 0, H)
            )
            w.add(f"layers.{i}.kda_qkv", "bf16", [3 * kda_kw, H], qkv)
            w.add(f"layers.{i}.kda_beta", "bf16", [kda_lh, H],
                  store.bf16_slice(lp + "self_attn.b_proj.weight", 64, H, rank * kda_lh, kda_lh, 0, H))
            w.add(f"layers.{i}.kda_f_a", "bf16", [128, H], store.to_bf16_bytes(lp + "self_attn.f_a_proj.weight"))
            w.add(f"layers.{i}.kda_f", "bf16", [kda_kw, 128],
                  store.bf16_slice(lp + "self_attn.f_b_proj.weight", 8192, 128, kda_r0, kda_kw, 0, 128))
            w.add(f"layers.{i}.kda_g_a", "bf16", [128, H], store.to_bf16_bytes(lp + "self_attn.g_a_proj.weight"))
            w.add(f"layers.{i}.kda_g", "bf16", [kda_kw, 128],
                  store.bf16_slice(lp + "self_attn.g_b_proj.weight", 8192, 128, kda_r0, kda_kw, 0, 128))
            conv = (
                store.bf16_slice(lp + "self_attn.q_conv1d.weight", 8192, 4, kda_r0, kda_kw, 0, 4)
                + store.bf16_slice(lp + "self_attn.k_conv1d.weight", 8192, 4, kda_r0, kda_kw, 0, 4)
                + store.bf16_slice(lp + "self_attn.v_conv1d.weight", 8192, 4, kda_r0, kda_kw, 0, 4)
            )
            w.add(f"layers.{i}.kda_conv", "bf16", [3 * kda_kw, 4], conv)
            alog = store.to_f32_bytes(lp + "self_attn.A_log")
            w.add(f"layers.{i}.kda_a_log", "f32", [kda_lh], alog[rank * kda_lh * 4:(rank + 1) * kda_lh * 4])
            dtb = store.to_f32_bytes(lp + "self_attn.dt_bias")
            w.add(f"layers.{i}.kda_dt_bias", "f32", [kda_kw], dtb[kda_r0 * 4:(kda_r0 + kda_kw) * 4])
            w.add(f"layers.{i}.kda_norm", "bf16", [128], store.to_bf16_bytes(lp + "self_attn.o_norm.weight"))
            w.add(f"layers.{i}.kda_out", "bf16", [H, kda_kw],
                  slice_bf16_cols(store, lp + "self_attn.o_proj.weight", H, 8192, kda_r0, kda_kw))

        w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "mlp.gate.weight"))
        w.add(f"layers.{i}.expert_bias", "f32", [E], store.to_f32_bytes(lp + "mlp.gate.e_score_correction_bias"))
        emit_tp_experts(w, store, lp, i, E, H, MI, m0, loc_mi)
        emit_padded_shared(w, store, lp, i, H, MI, m0, loc_mi, sh_pad)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "ffn_rows": 0, "experts": E, "local_experts": E,
        "top_k": 8, "shared_rows": sh_pad,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="solar_open2")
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
