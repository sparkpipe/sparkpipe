#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store


def zc_f32_bytes(store, key):
    arr = np.frombuffer(store.to_f32_bytes(key), dtype=np.float32) + np.float32(1.0)
    return arr.tobytes()


def pack_rank(store, tp, rank, out_path):
    H = 4096
    L = 92
    V = 128896
    vr = (V + tp - 1) // tp
    heads = 64
    kv_heads = 4
    hd = 192
    lh = heads // tp
    lkv = kv_heads // tp if tp <= 4 else 1
    kv_r0 = (rank * lkv if tp <= 4 else (rank * kv_heads) // tp) * hd
    lidx_h = lkv * 4
    idx_h0 = (rank * lkv if tp <= 4 else (rank * kv_heads) // tp) * 4
    pdim = 256
    dense_inter = 13824
    dense_r = dense_inter // tp
    moe_inter = 1536
    share_r = moe_inter // tp
    E = 352
    le = E // tp
    e0 = rank * le
    qw = lh * hd
    kvw = lkv * hd
    q_r0 = rank * qw
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice("model.embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("head_norm", "f32", [H], zc_f32_bytes(store, "model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        w.add(f"layers.{i}.attn_norm", "f32", [H], zc_f32_bytes(store, lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.mlp_norm", "f32", [H], zc_f32_bytes(store, lp + "post_attention_layernorm.weight"))
        w.add(f"layers.{i}.attn.q_proj", "bf16", [qw, H], store.bf16_slice(lp + "self_attn.q_proj.weight", heads * hd, H, q_r0, qw, 0, H))
        w.add(f"layers.{i}.attn.k_proj", "bf16", [kvw, H], store.bf16_slice(lp + "self_attn.k_proj.weight", kv_heads * hd, H, kv_r0, kvw, 0, H))
        w.add(f"layers.{i}.attn.v_proj", "bf16", [kvw, H], store.bf16_slice(lp + "self_attn.v_proj.weight", kv_heads * hd, H, kv_r0, kvw, 0, H))
        w.add(f"layers.{i}.attn.g_proj", "bf16", [lh, H], store.bf16_slice(lp + "self_attn.g_proj.weight", heads, H, rank * lh, lh, 0, H))
        w.add(f"layers.{i}.attn.o_proj", "bf16", [H, qw], store.bf16_slice(lp + "self_attn.o_proj.weight", H, heads * hd, 0, H, q_r0, qw))
        w.add(f"layers.{i}.attn.q_norm", "f32", [hd], zc_f32_bytes(store, lp + "self_attn.q_norm.weight"))
        w.add(f"layers.{i}.attn.k_norm", "f32", [hd], zc_f32_bytes(store, lp + "self_attn.k_norm.weight"))

        if i % 4 == 3:
            ss = store.to_f32_bytes(lp + "self_attn.ssmax_s")
            w.add(f"layers.{i}.attn.ssmax_s", "f32", [lh], ss[rank * lh * 4:(rank + 1) * lh * 4])
            w.add(f"layers.{i}.attn.indexer_q", "bf16", [lidx_h * pdim, H],
                  store.bf16_slice(lp + "self_attn.sparse_indexer_q.weight", 16 * pdim, H, idx_h0 * pdim, lidx_h * pdim, 0, H))
            w.add(f"layers.{i}.attn.indexer_q_norm", "f32", [pdim], store.to_f32_bytes(lp + "self_attn.sparse_indexer_q_norm.weight"))
            w.add(f"layers.{i}.attn.indexer_k", "bf16", [pdim, H], store.to_bf16_bytes(lp + "self_attn.sparse_indexer_k.weight"))
            w.add(f"layers.{i}.attn.indexer_k_norm_w", "f32", [pdim], store.to_f32_bytes(lp + "self_attn.sparse_indexer_k_norm.weight"))
            w.add(f"layers.{i}.attn.indexer_k_norm_b", "f32", [pdim], store.to_f32_bytes(lp + "self_attn.sparse_indexer_k_norm.bias"))
            w.add(f"layers.{i}.attn.indexer_z", "bf16", [pdim, H], store.to_bf16_bytes(lp + "self_attn.sparse_indexer_z.weight"))
            w.add(f"layers.{i}.attn.indexer_w", "bf16", [lidx_h, H],
                  store.bf16_slice(lp + "self_attn.sparse_indexer_w.weight", 16, H, idx_h0, lidx_h, 0, H))

        if i < 3 or i == 91:
            dr0 = rank * dense_r
            w.add(f"layers.{i}.mlp.gate_proj", "bf16", [dense_r, H], store.bf16_slice(lp + "mlp.gate_proj.weight", dense_inter, H, dr0, dense_r, 0, H))
            w.add(f"layers.{i}.mlp.up_proj", "bf16", [dense_r, H], store.bf16_slice(lp + "mlp.up_proj.weight", dense_inter, H, dr0, dense_r, 0, H))
            w.add(f"layers.{i}.mlp.down_proj", "bf16", [H, dense_r], store.bf16_slice(lp + "mlp.down_proj.weight", H, dense_inter, 0, H, dr0, dense_r))
        else:
            sr0 = rank * share_r
            w.add(f"layers.{i}.moe.gate", "bf16", [E, H], store.to_bf16_bytes(lp + "moe.gate.weight"))
            w.add(f"layers.{i}.moe.router_bias", "f32", [E], store.to_f32_bytes(lp + "moe.router_bias"))
            w.add(f"layers.{i}.share.gate_proj", "bf16", [share_r, H], store.bf16_slice(lp + "share_expert.gate_proj.weight", moe_inter, H, sr0, share_r, 0, H))
            w.add(f"layers.{i}.share.up_proj", "bf16", [share_r, H], store.bf16_slice(lp + "share_expert.up_proj.weight", moe_inter, H, sr0, share_r, 0, H))
            w.add(f"layers.{i}.share.down_proj", "bf16", [H, share_r], store.bf16_slice(lp + "share_expert.down_proj.weight", H, moe_inter, 0, H, sr0, share_r))
            for src_n, dst_n, erows, ecols in (
                ("gate_proj", "moe.w1", moe_inter, H),
                ("up_proj", "moe.w3", moe_inter, H),
                ("down_proj", "moe.w2", H, moe_inter),
            ):
                wk = lp + f"moe.{src_n}.weight"
                sk = lp + f"moe.{src_n}.weight_scale_inv"
                if i <= 87:
                    eb = erows * ecols
                    raw = store.read_slice_bytes(wk, e0 * eb, le * eb)
                    w.add(f"layers.{i}.{dst_n}", "fp8_e4m3", [le, erows, ecols], raw)
                    sb = (erows // 128) * (ecols // 128) * 4
                    sraw = store.read_slice_bytes(sk, e0 * sb, le * sb)
                    s2d = np.frombuffer(sraw, dtype=np.float32).reshape(le, erows // 128, ecols // 128)
                    srow = np.repeat(s2d, 128, axis=1).astype(np.float32, copy=False)
                    w.add(f"layers.{i}.{dst_n}.scale", "f32", [le, erows, ecols // 128], srow.tobytes())
                else:
                    eb = erows * ecols * 2
                    raw = store.read_slice_bytes(wk, e0 * eb, le * eb)
                    w.add(f"layers.{i}.{dst_n}", "bf16", [le, erows, ecols], raw)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "experts": E, "local_experts": le, "top_k": 8,
        "intermediate": dense_inter, "moe_intermediate": moe_inter,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="step5_preview")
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
