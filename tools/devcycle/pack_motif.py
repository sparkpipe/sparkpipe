#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store, emit_gate_up, emit_linear


def emit_motif_hc(w, store, src_pfx, dst_pfx, H):
    fn = (
        store.to_f32_bytes(src_pfx + ".proj_pre.weight")
        + store.to_f32_bytes(src_pfx + ".proj_post.weight")
        + store.to_f32_bytes(src_pfx + ".proj_res.weight")
    )
    base = (
        store.to_f32_bytes(src_pfx + ".bias_pre")
        + store.to_f32_bytes(src_pfx + ".bias_post")
        + store.to_f32_bytes(src_pfx + ".bias_res")
    )
    scale = (
        store.to_f32_bytes(src_pfx + ".alpha_pre")
        + store.to_f32_bytes(src_pfx + ".alpha_post")
        + store.to_f32_bytes(src_pfx + ".alpha_res")
    )
    w.add(dst_pfx + "_fn", "f32", [24, 4 * H], fn)
    w.add(dst_pfx + "_base", "f32", [24], base)
    w.add(dst_pfx + "_scale", "f32", [3], scale)


def pack_rank(store, tp, rank, out_path):
    H = 4096
    L = 53
    V = 220160
    vr = (V + tp - 1) // tp
    groups = 16 // tp
    lh = groups * 5
    h0 = rank * lh
    lsig = groups * 4
    sig0 = rank * lsig
    E = 384
    loc_e = E // tp
    e0 = rank * loc_e
    MI = 1280
    DI = 12288
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice("model.embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes("model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        emit_motif_hc(w, store, lp + "mhc_attn", f"layers.{i}.hc_attn", H)
        emit_motif_hc(w, store, lp + "mhc_ffn", f"layers.{i}.hc_ffn", H)
        w.add(f"layers.{i}.attn_norm", "f32", [H], store.to_f32_bytes(lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.ffn_norm", "f32", [H], store.to_f32_bytes(lp + "post_attention_layernorm.weight"))

        ap = lp + "self_attn."
        emit_linear(w, store, ap + "wq_a", f"layers.{i}.attn_q_a", 1024, H, 0, 1024, 0, H)
        w.add(f"layers.{i}.attn_q_norm", "f32", [1024], store.to_f32_bytes(ap + "q_norm.weight"))
        emit_linear(w, store, ap + "wq_b", f"layers.{i}.attn_q_b", 80 * 192, 1024, h0 * 192, lh * 192, 0, 1024)
        emit_linear(w, store, ap + "wkv_a", f"layers.{i}.attn_kv_a", 576, H, 0, 576, 0, H)
        w.add(f"layers.{i}.attn_kv_norm", "f32", [512], store.to_f32_bytes(ap + "kv_norm.weight"))
        store.emit_mla_kv_b(w, ap + "wkv_b", f"layers.{i}.attn_uk", f"layers.{i}.attn_uv", 80, h0, lh, 128, 128, 512)
        emit_linear(w, store, ap + "wq_b_gate", f"layers.{i}.attn_gate", 64 * 128, 1024, sig0 * 128, lsig * 128, 0, 1024)
        emit_linear(w, store, ap + "lambda_proj", f"layers.{i}.attn_lambda", 64, H, 0, 64, 0, H)
        emit_linear(w, store, ap + "wo", f"layers.{i}.attn_out", H, 64 * 128, 0, H, sig0 * 128, lsig * 128)

        owner = (i % tp) == rank
        if i < 2:
            if owner:
                emit_gate_up(w, store, lp + "mlp.gate_proj", lp + "mlp.up_proj", f"layers.{i}.ffn_gate_up", DI, H, 0, DI)
                emit_linear(w, store, lp + "mlp.down_proj", f"layers.{i}.ffn_down", H, DI, 0, H, 0, DI)
                poly = store.to_f32_bytes(lp + "mlp.act_fn.weight") + store.to_f32_bytes(lp + "mlp.act_fn.bias")
                w.add(f"layers.{i}.ffn_poly", "f32", [4], poly)
        else:
            w.add(f"layers.{i}.router_proj", "bf16", [E, H], store.to_bf16_bytes(lp + "moe.router.gate.weight"))
            w.add(f"layers.{i}.expert_bias", "f32", [E], store.to_f32_bytes(lp + "moe.expert_bias"))
            gu_b = 2 * MI * H * 2
            dn_b = H * MI * 2
            gu_buf = bytearray(loc_e * gu_b)
            dn_buf = bytearray(loc_e * dn_b)
            poly_buf = bytearray(loc_e * 16)
            for le in range(loc_e):
                ep = f"{lp}moe.experts.{e0 + le}."
                gu_buf[le * gu_b:(le + 1) * gu_b] = store.to_bf16_bytes(ep + "gate_proj.weight") + store.to_bf16_bytes(ep + "up_proj.weight")
                dn_buf[le * dn_b:(le + 1) * dn_b] = store.to_bf16_bytes(ep + "down_proj.weight")
                poly_buf[le * 16:(le + 1) * 16] = store.to_f32_bytes(ep + "act_fn.weight") + store.to_f32_bytes(ep + "act_fn.bias")
            w.add(f"layers.{i}.moe_w13", "bf16", [loc_e, 2 * MI, H], bytes(gu_buf))
            w.add(f"layers.{i}.moe_w2", "bf16", [loc_e, H, MI], bytes(dn_buf))
            w.add(f"layers.{i}.moe_poly", "f32", [loc_e, 4], bytes(poly_buf))
            if owner:
                sp = lp + "moe.shared_experts."
                emit_gate_up(w, store, sp + "gate_proj", sp + "up_proj", f"layers.{i}.shared_gate_up", MI, H, 0, MI)
                emit_linear(w, store, sp + "down_proj", f"layers.{i}.shared_down", H, MI, 0, H, 0, MI)
                spoly = store.to_f32_bytes(sp + "act_fn.weight") + store.to_f32_bytes(sp + "act_fn.bias")
                w.add(f"layers.{i}.shared_poly", "f32", [4], spoly)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "head_groups": groups, "experts": E, "local_experts": loc_e,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="motif3")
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
