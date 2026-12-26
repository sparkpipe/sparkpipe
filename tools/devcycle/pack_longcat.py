#!/usr/bin/env python3
import argparse
import array
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_glm52 import PackWriter, Store, emit_gate_up, emit_linear, f32_to_bf16_u16


def scaled_bf16_bytes(store, key, scale):
    fvals = array.array("f")
    fvals.frombytes(store.to_f32_bytes(key))
    return array.array("H", (f32_to_bf16_u16(v * scale) for v in fvals)).tobytes()


def pack_rank(store, tp, rank, out_path):
    H = 6144
    L = 28
    V = 131072
    vr = (V + tp - 1) // tp
    lh = 64 // tp
    h0 = rank * lh
    dense_inter = 12288
    dense_r = dense_inter // tp
    q_scale = math.sqrt(H / 1536.0)
    kv_scale = math.sqrt(H / 512.0)
    real_e = 512
    tot_e = 768
    loc_e = real_e // tp
    e0 = rank * loc_e
    MI = 2048
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice("model.embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("final_norm", "bf16", [H], store.to_bf16_bytes("model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        for sub in (0, 1):
            w.add(f"layers.{i}.input_norm_{sub}", "bf16", [H], store.to_bf16_bytes(lp + f"input_layernorm.{sub}.weight"))
            w.add(f"layers.{i}.post_norm_{sub}", "bf16", [H], store.to_bf16_bytes(lp + f"post_attention_layernorm.{sub}.weight"))

            ap = lp + f"self_attn.{sub}."
            dp = f"layers.{i}.attn{sub}_"
            emit_linear(w, store, ap + "q_a_proj", dp + "q_a", 1536, H, 0, 1536, 0, H)
            w.add(dp + "q_a_norm", "bf16", [1536], scaled_bf16_bytes(store, ap + "q_a_layernorm.weight", q_scale))
            emit_linear(w, store, ap + "q_b_proj", dp + "q_b", 64 * 192, 1536, h0 * 192, lh * 192, 0, 1536)
            emit_linear(w, store, ap + "kv_a_proj_with_mqa", dp + "kv_a", 576, H, 0, 576, 0, H)
            w.add(dp + "kv_a_norm", "bf16", [512], scaled_bf16_bytes(store, ap + "kv_a_layernorm.weight", kv_scale))
            store.emit_mla_kv_b(w, ap + "kv_b_proj", dp + "uk", dp + "uv", 64, h0, lh, 128, 128, 512)
            emit_linear(w, store, ap + "o_proj", dp + "out", H, 64 * 128, 0, H, h0 * 128, lh * 128)

            emit_gate_up(w, store, lp + f"mlps.{sub}.gate_proj", lp + f"mlps.{sub}.up_proj", f"layers.{i}.ffn{sub}_gate_up", dense_inter, H, rank * dense_r, dense_r)
            emit_linear(w, store, lp + f"mlps.{sub}.down_proj", f"layers.{i}.ffn{sub}_down", H, dense_inter, 0, H, rank * dense_r, dense_r)

        w.add(f"layers.{i}.router", "bf16", [tot_e, H], store.to_bf16_bytes(lp + "mlp.router.classifier.weight"))
        w.add(f"layers.{i}.router_bias", "f32", [tot_e], store.to_f32_bytes(lp + "mlp.router.e_score_correction_bias"))
        for tag, out_name, rows_e, cols_e in (
            ("gate_proj", "moe_w1", MI, H),
            ("up_proj", "moe_w3", MI, H),
            ("down_proj", "moe_w2", H, MI),
        ):
            first_ep = f"{lp}mlp.experts.{e0}.{tag}"
            dt, _, _ = store.info(first_ep + ".weight")
            skey0 = first_ep + ".weight_scale_inv" if store.has(first_ep + ".weight_scale_inv") else first_ep + ".weight_scale"
            if dt == "F8_E4M3" and store.has(skey0):
                sc_nc = cols_e // 128
                wb = bytearray(loc_e * rows_e * cols_e)
                sb = bytearray(loc_e * rows_e * sc_nc * 4)
                for le in range(loc_e):
                    ep = f"{lp}mlp.experts.{e0 + le}.{tag}"
                    sk = ep + ".weight_scale_inv" if store.has(ep + ".weight_scale_inv") else ep + ".weight_scale"
                    ew, es, _ = store.fp8_slice(ep + ".weight", sk, rows_e, cols_e, 0, rows_e, 0, cols_e)
                    wb[le * rows_e * cols_e:(le + 1) * rows_e * cols_e] = ew
                    sb[le * rows_e * sc_nc * 4:(le + 1) * rows_e * sc_nc * 4] = es
                w.add(f"layers.{i}.{out_name}", "fp8", [loc_e, rows_e, cols_e], bytes(wb))
                w.add(f"layers.{i}.{out_name}_scale", "f32", [loc_e, rows_e, sc_nc], bytes(sb))
            else:
                eb = rows_e * cols_e * 2
                buf = bytearray(loc_e * eb)
                for le in range(loc_e):
                    buf[le * eb:(le + 1) * eb] = store.to_bf16_bytes(f"{lp}mlp.experts.{e0 + le}.{tag}.weight")
                w.add(f"layers.{i}.{out_name}", "bf16", [loc_e, rows_e, cols_e], bytes(buf))

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "dense_rows": dense_r, "experts": real_e,
        "local_experts": loc_e, "top_k": 12,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default="longcat_flash_omni")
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
