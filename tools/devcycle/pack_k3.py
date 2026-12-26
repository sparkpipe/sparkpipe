#!/usr/bin/env python3
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store, emit_gate_up, emit_linear


def slice_2d_bytes(store, key, rows, cols, r0, rc, c0, cc, elem_bytes):
    if r0 == 0 and rc == rows and c0 == 0 and cc == cols:
        return store.read_raw(key)
    row_b = cols * elem_bytes
    if c0 == 0 and cc == cols:
        return store.read_slice_bytes(key, r0 * row_b, rc * row_b)
    out = bytearray(rc * cc * elem_bytes)
    dst_row = cc * elem_bytes
    for r in range(rc):
        off = (r0 + r) * row_b + c0 * elem_bytes
        out[r * dst_row:(r + 1) * dst_row] = store.read_slice_bytes(key, off, dst_row)
    return bytes(out)


def emit_k3_experts_mxfp4(w, store, lp, proj, out_name, E, rows, cols, r0, rc, c0, cc):
    p_buf = bytearray()
    s_buf = bytearray()
    for e in range(E):
        pk = f"{lp}block_sparse_moe.experts.{e}.{proj}.weight_packed"
        sk = f"{lp}block_sparse_moe.experts.{e}.{proj}.weight_scale"
        p_buf += slice_2d_bytes(store, pk, rows, cols // 2, r0, rc, c0 // 2, cc // 2, 1)
        s_buf += slice_2d_bytes(store, sk, rows, cols // 32, r0, rc, c0 // 32, cc // 32, 1)
    w.add(out_name, "mxfp4_e2m1", [E, rc, cc // 2], bytes(p_buf))
    w.add(out_name + "_scale", "e8m0", [E, rc, cc // 32], bytes(s_buf))


def pack_rank(store, variant, tp, rank, out_path):
    H = 7168
    L = 93
    V = 163840
    vr = (V + tp - 1) // tp
    has_idx = 1 if variant == "kimi-k3.1-pro" else 0
    kda_h = 96 // tp
    kda_w = kda_h * 128
    mla_h = 96 // tp
    h0 = rank * mla_h
    rh = 3584
    ls = rh // tp
    dense_r = 33792 // tp
    moe_r = 3072 // tp
    shared_r = (2 * 3072) // tp
    E = 896
    pfx = "language_model.model." if store.has("language_model.model.embed_tokens.weight") else "model."
    lm_head = "language_model.lm_head.weight" if store.has("language_model.lm_head.weight") else "lm_head.weight"
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice(pfx + "embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice(lm_head, V, H, rank * vr, vr, 0, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes(pfx + "norm.weight"))
    w.add("attnres_out", "bf16", [H], store.to_bf16_bytes(pfx + "output_attn_res_proj.weight"))

    for i in range(L):
        lp = f"{pfx}layers.{i}."
        is_mla = (i % 4 == 3) or (i == L - 1)
        w.add(f"layers.{i}.attn_norm", "f32", [H], store.to_f32_bytes(lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.mlp_norm", "f32", [H], store.to_f32_bytes(lp + "post_attention_layernorm.weight"))
        w.add(f"layers.{i}.attnres_attn", "bf16", [H], store.to_bf16_bytes(lp + "self_attention_res_proj.weight"))
        w.add(f"layers.{i}.attnres_mlp", "bf16", [H], store.to_bf16_bytes(lp + "mlp_res_proj.weight"))

        if not is_mla:
            tot_w = 96 * 128
            r0 = rank * kda_w
            qkv = (
                store.bf16_slice(lp + "self_attn.q_proj.weight", tot_w, H, r0, kda_w, 0, H)
                + store.bf16_slice(lp + "self_attn.k_proj.weight", tot_w, H, r0, kda_w, 0, H)
                + store.bf16_slice(lp + "self_attn.v_proj.weight", tot_w, H, r0, kda_w, 0, H)
            )
            w.add(f"layers.{i}.kda_qkv", "bf16", [3 * kda_w, H], qkv)
            w.add(f"layers.{i}.kda_beta", "bf16", [kda_h, H], store.bf16_slice(lp + "self_attn.b_proj.weight", 96, H, rank * kda_h, kda_h, 0, H))
            emit_linear(w, store, lp + "self_attn.f_a_proj", f"layers.{i}.kda_f_a", 128, H, 0, 128, 0, H)
            emit_linear(w, store, lp + "self_attn.f_b_proj", f"layers.{i}.kda_f", tot_w, 128, r0, kda_w, 0, 128)
            emit_linear(w, store, lp + "self_attn.g_proj", f"layers.{i}.kda_g", tot_w, H, r0, kda_w, 0, H)
            conv_q = store.to_f32_bytes(lp + "self_attn.q_conv1d.weight")
            conv_k = store.to_f32_bytes(lp + "self_attn.k_conv1d.weight")
            conv_v = store.to_f32_bytes(lp + "self_attn.v_conv1d.weight")
            conv = (
                conv_q[r0 * 16:(r0 + kda_w) * 16]
                + conv_k[r0 * 16:(r0 + kda_w) * 16]
                + conv_v[r0 * 16:(r0 + kda_w) * 16]
            )
            w.add(f"layers.{i}.kda_conv", "f32", [3 * kda_w, 4], conv)
            alog = store.to_f32_bytes(lp + "self_attn.A_log")
            w.add(f"layers.{i}.kda_a_log", "f32", [kda_h], alog[rank * kda_h * 4:(rank + 1) * kda_h * 4])
            dtb = store.to_f32_bytes(lp + "self_attn.dt_bias")
            w.add(f"layers.{i}.kda_dt_bias", "f32", [kda_w], dtb[r0 * 4:(r0 + kda_w) * 4])
            w.add(f"layers.{i}.kda_norm", "f32", [128], store.to_f32_bytes(lp + "self_attn.o_norm.weight"))
            emit_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.kda_out", H, tot_w, 0, H, r0, kda_w)
        else:
            emit_linear(w, store, lp + "self_attn.q_a_proj", f"layers.{i}.mla_q_a", 1536, H, 0, 1536, 0, H)
            w.add(f"layers.{i}.mla_q_norm", "f32", [1536], store.to_f32_bytes(lp + "self_attn.q_a_layernorm.weight"))
            emit_linear(w, store, lp + "self_attn.q_b_proj", f"layers.{i}.mla_q_b", 96 * 192, 1536, h0 * 192, mla_h * 192, 0, 1536)
            emit_linear(w, store, lp + "self_attn.kv_a_proj_with_mqa", f"layers.{i}.mla_kv_a", 576, H, 0, 576, 0, H)
            w.add(f"layers.{i}.mla_kv_norm", "f32", [512], store.to_f32_bytes(lp + "self_attn.kv_a_layernorm.weight"))
            store.emit_mla_kv_b(w, lp + "self_attn.kv_b_proj", f"layers.{i}.mla_uk", f"layers.{i}.mla_uv", 96, h0, mla_h, 128, 128, 512)
            emit_linear(w, store, lp + "self_attn.g_proj", f"layers.{i}.mla_gate", 96 * 128, H, h0 * 128, mla_h * 128, 0, H)
            emit_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.mla_out", H, 96 * 128, 0, H, h0 * 128, mla_h * 128)
            if has_idx:
                emit_linear(w, store, lp + "self_attn.indexer.wq_b", f"layers.{i}.mla_index_q", 32 * 128, 1536, 0, 32 * 128, 0, 1536)
                emit_linear(w, store, lp + "self_attn.indexer.wk", f"layers.{i}.mla_index_k", 128, H, 0, 128, 0, H)
                emit_linear(w, store, lp + "self_attn.indexer.weights_proj", f"layers.{i}.mla_index_w", 32, H, 0, 32, 0, H)
                w.add(f"layers.{i}.mla_index_norm", "f32", [128], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.weight"))
                w.add(f"layers.{i}.mla_index_norm_bias", "f32", [128], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.bias"))

        if i == 0:
            emit_gate_up(w, store, lp + "mlp.gate_proj", lp + "mlp.up_proj", f"layers.{i}.ffn_gate_up", 33792, H, rank * dense_r, dense_r)
            emit_linear(w, store, lp + "mlp.down_proj", f"layers.{i}.ffn_down", H, 33792, 0, H, rank * dense_r, dense_r)
        else:
            w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "block_sparse_moe.gate.weight"))
            w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(lp + "block_sparse_moe.gate.e_score_correction_bias"))
            w.add(f"layers.{i}.routed_norm", "f32", [rh], store.to_f32_bytes(lp + "block_sparse_moe.routed_expert_norm.weight"))
            emit_linear(w, store, lp + "block_sparse_moe.routed_expert_down_proj", f"layers.{i}.routed_down", rh, H, rank * ls, ls, 0, H)
            emit_linear(w, store, lp + "block_sparse_moe.routed_expert_up_proj", f"layers.{i}.routed_up", H, rh, 0, H, rank * ls, ls)
            emit_k3_experts_mxfp4(w, store, lp, "w1", f"layers.{i}.moe_w1", E, 3072, rh, rank * moe_r, moe_r, 0, rh)
            emit_k3_experts_mxfp4(w, store, lp, "w3", f"layers.{i}.moe_w3", E, 3072, rh, rank * moe_r, moe_r, 0, rh)
            emit_k3_experts_mxfp4(w, store, lp, "w2", f"layers.{i}.moe_w2", E, rh, 3072, 0, rh, rank * moe_r, moe_r)
            emit_gate_up(w, store, lp + "block_sparse_moe.shared_experts.gate_proj", lp + "block_sparse_moe.shared_experts.up_proj",
                         f"layers.{i}.shared_gate_up", 6144, H, rank * shared_r, shared_r)
            emit_linear(w, store, lp + "block_sparse_moe.shared_experts.down_proj", f"layers.{i}.shared_down", H, 6144, 0, H, rank * shared_r, shared_r)

    cfg = {
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "experts": E, "local_experts": E, "top_k": 16,
        "ffn_rows": dense_r, "shared_rows": shared_r, "moe_rows": moe_r, "latent_rows": ls,
    }
    if has_idx:
        cfg.update({"index_topk": 2048, "index_heads": 32, "index_dim": 128})
    w.finalize(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("kimi-k3", "kimi-k3.1-pro"), required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="kimi_k3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store = Store(args.source)
    try:
        ranks = [args.rank] if args.rank >= 0 else list(range(args.tp))
        for r in ranks:
            pack_rank(store, args.model, args.tp, r, os.path.join(args.out, f"{args.name}.tp{args.tp}.rank{r:02d}.pack"))
    finally:
        store.close()


if __name__ == "__main__":
    main()
