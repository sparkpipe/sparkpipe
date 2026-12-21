#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store, emit_experts_fp8_tp, emit_gate_up, emit_linear, load_source_cfg


def pack_rank(store, cfg, tp, rank, out_path):
    H = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    V = int(cfg["vocab_size"])
    dense_inter = int(cfg["intermediate_size"])
    moe_inter = int(cfg["moe_intermediate_size"])
    E = int(cfg["n_routed_experts"])
    vr = (V + tp - 1) // tp
    kda_h = 64 // tp
    kda_w = kda_h * 128
    mla_h = 64 // tp
    h0 = rank * mla_h
    ffn_r = dense_inter // tp
    moe_r = moe_inter // tp
    pfx = "model.language_model." if store.has("model.language_model.embed_tokens.weight") else "model."
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice(pfx + "embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("final_norm", "bf16", [H], store.to_bf16_bytes(pfx + "norm.weight"))

    for i in range(L):
        lp = f"{pfx}layers.{i}."
        for tag, out_tag in (("hc_attn", "attn_hc"), ("hc_ffn", "ffn_hc")):
            w.add(f"layers.{i}.{out_tag}_fn", "f32", [24, 4 * H], store.to_f32_bytes(lp + f"{tag}_fn"))
            w.add(f"layers.{i}.{out_tag}_base", "f32", [24], store.to_f32_bytes(lp + f"{tag}_base"))
            w.add(f"layers.{i}.{out_tag}_scale", "f32", [3], store.to_f32_bytes(lp + f"{tag}_scale"))
        w.add(f"layers.{i}.attn_norm", "bf16", [H], store.to_bf16_bytes(lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.post_norm", "bf16", [H], store.to_bf16_bytes(lp + "post_attention_layernorm.weight"))

        if i % 4 != 3:
            tot_w = 64 * 128
            r0 = rank * kda_w
            qkv = (
                store.bf16_slice(lp + "self_attn.q_proj.weight", tot_w, H, r0, kda_w, 0, H)
                + store.bf16_slice(lp + "self_attn.k_proj.weight", tot_w, H, r0, kda_w, 0, H)
                + store.bf16_slice(lp + "self_attn.v_proj.weight", tot_w, H, r0, kda_w, 0, H)
            )
            w.add(f"layers.{i}.kda_qkv", "bf16", [3 * kda_w, H], qkv)
            w.add(f"layers.{i}.kda_beta", "bf16", [kda_h, H], store.bf16_slice(lp + "self_attn.b_proj.weight", 64, H, rank * kda_h, kda_h, 0, H))
            emit_linear(w, store, lp + "self_attn.f_a_proj", f"layers.{i}.kda_f_a", 128, H, 0, 128, 0, H)
            emit_linear(w, store, lp + "self_attn.f_b_proj", f"layers.{i}.kda_f", tot_w, 128, r0, kda_w, 0, 128)
            emit_linear(w, store, lp + "self_attn.g_a_proj", f"layers.{i}.kda_g_a", 128, H, 0, 128, 0, H)
            emit_linear(w, store, lp + "self_attn.g_b_proj", f"layers.{i}.kda_g", tot_w, 128, r0, kda_w, 0, 128)
            conv = (
                store.bf16_slice(lp + "self_attn.q_conv1d.weight", tot_w, 4, r0, kda_w, 0, 4)
                + store.bf16_slice(lp + "self_attn.k_conv1d.weight", tot_w, 4, r0, kda_w, 0, 4)
                + store.bf16_slice(lp + "self_attn.v_conv1d.weight", tot_w, 4, r0, kda_w, 0, 4)
            )
            w.add(f"layers.{i}.kda_conv", "bf16", [3 * kda_w, 4], conv)
            alog = store.to_f32_bytes(lp + "self_attn.A_log")
            w.add(f"layers.{i}.kda_a_log", "f32", [kda_h], alog[rank * kda_h * 4:(rank + 1) * kda_h * 4])
            dtb = store.to_f32_bytes(lp + "self_attn.dt_bias")
            w.add(f"layers.{i}.kda_dt_bias", "f32", [kda_w], dtb[r0 * 4:(r0 + kda_w) * 4])
            w.add(f"layers.{i}.kda_norm", "f32", [128], store.to_f32_bytes(lp + "self_attn.o_norm.weight"))
            emit_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.kda_out", H, tot_w, 0, H, r0, kda_w)
        else:
            emit_linear(w, store, lp + "self_attn.q_a_proj", f"layers.{i}.mla_q_a", 1536, H, 0, 1536, 0, H)
            w.add(f"layers.{i}.mla_q_norm", "bf16", [1536], store.to_bf16_bytes(lp + "self_attn.q_a_layernorm.weight"))
            emit_linear(w, store, lp + "self_attn.q_b_proj", f"layers.{i}.mla_q_b", 64 * 256, 1536, h0 * 256, mla_h * 256, 0, 1536)
            emit_linear(w, store, lp + "self_attn.kv_a_proj_with_mqa", f"layers.{i}.mla_kv_a", 512, H, 0, 512, 0, H)
            w.add(f"layers.{i}.mla_kv_norm", "bf16", [512], store.to_bf16_bytes(lp + "self_attn.kv_a_layernorm.weight"))
            store.emit_mla_kv_b(w, lp + "self_attn.kv_b_proj", f"layers.{i}.mla_uk", f"layers.{i}.mla_uv", 64, h0, mla_h, 256, 256, 512)
            emit_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.mla_out", H, 64 * 256, 0, H, h0 * 256, mla_h * 256)
            emit_linear(w, store, lp + "self_attn.indexer.wq_b", f"layers.{i}.index_q", 32 * 128, 1536, 0, 32 * 128, 0, 1536)
            emit_linear(w, store, lp + "self_attn.indexer.wk", f"layers.{i}.index_k", 128, H, 0, 128, 0, H)
            gk = lp + "self_attn.indexer.index_kpool_compress_gate"
            if store.has(gk + ".weight"):
                emit_linear(w, store, gk, f"layers.{i}.index_gate", 128, H, 0, 128, 0, H)
            else:
                w.add(f"layers.{i}.index_gate", "bf16", [128, H], store.to_bf16_bytes(gk))
            emit_linear(w, store, lp + "self_attn.indexer.weights_proj", f"layers.{i}.index_head", 32, H, 0, 32, 0, H)
            w.add(f"layers.{i}.index_norm", "f32", [128], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.weight"))
            w.add(f"layers.{i}.index_norm_bias", "f32", [128], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.bias"))
            w.add(f"layers.{i}.index_ape", "f32", [4, 128], store.to_f32_bytes(lp + "self_attn.indexer.index_kpool_compress_ape"))

        if i < 3:
            emit_gate_up(w, store, lp + "mlp.gate_proj", lp + "mlp.up_proj", f"layers.{i}.ffn_gate_up", dense_inter, H, rank * ffn_r, ffn_r)
            emit_linear(w, store, lp + "mlp.down_proj", f"layers.{i}.ffn_down", H, dense_inter, 0, H, rank * ffn_r, ffn_r)
        else:
            w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "mlp.gate.weight"))
            w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(lp + "mlp.gate.e_score_correction_bias"))
            emit_experts_fp8_tp(w, store, lp, "gate_proj", f"layers.{i}.moe_w1", E, 2048, H, rank * moe_r, moe_r, 0, H)
            emit_experts_fp8_tp(w, store, lp, "up_proj", f"layers.{i}.moe_w3", E, 2048, H, rank * moe_r, moe_r, 0, H)
            emit_experts_fp8_tp(w, store, lp, "down_proj", f"layers.{i}.moe_w2", E, H, 2048, 0, H, rank * moe_r, moe_r)
            emit_gate_up(w, store, lp + "mlp.shared_experts.gate_proj", lp + "mlp.shared_experts.up_proj", f"layers.{i}.shared_gate_up", 2048, H, rank * moe_r, moe_r)
            emit_linear(w, store, lp + "mlp.shared_experts.down_proj", f"layers.{i}.shared_down", H, 2048, 0, H, rank * moe_r, moe_r)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "experts": E, "local_experts": E, "top_k": 8,
        "ffn_rows": ffn_r, "shared_rows": moe_r, "moe_rows": moe_r,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="glm53_flash")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store = Store(args.source)
    cfg = load_source_cfg(args.source)
    try:
        ranks = [args.rank] if args.rank >= 0 else list(range(args.tp))
        for r in ranks:
            pack_rank(store, cfg, args.tp, r, os.path.join(args.out, f"{args.name}.tp{args.tp}.rank{r:02d}.pack"))
    finally:
        store.close()


if __name__ == "__main__":
    main()
