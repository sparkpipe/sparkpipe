#!/usr/bin/env python3
import argparse
import array
import hashlib
import json
import mmap
import os
import struct
import sys

SPNP_MAGIC = 0x504E5053
SPNP_VERSION = 1
ALIGN = 128

SPECS = {
    "deepseek-prover-v2-7b": dict(
        hidden=4096, layers=30, vocab=102400, inter=11008,
        s_heads=32, f_heads=32, s_kv=32, s_dim=128, f_kv=32, f_dim=128,
        period=1, phase=0, window=0, kiv=0, qk_norm=0, pre_norm=1,
        tied=0, layer_scalar=0, out_gate=0, moe=0,
    ),
    "joyai-vl-interaction": dict(
        hidden=4096, layers=36, vocab=151936, inter=12288,
        s_heads=32, f_heads=32, s_kv=8, s_dim=128, f_kv=8, f_dim=128,
        period=1, phase=0, window=0, kiv=0, qk_norm=1, pre_norm=1,
        tied=0, layer_scalar=0, out_gate=0, moe=0,
    ),
    "aion-1.0-instruct-2.3b": dict(
        hidden=2048, layers=28, vocab=200029, inter=8192,
        s_heads=24, f_heads=24, s_kv=8, s_dim=128, f_kv=8, f_dim=128,
        period=4, phase=3, window=2048, kiv=0, qk_norm=1, pre_norm=1,
        tied=1, layer_scalar=0, out_gate=0, moe=0,
    ),
    "gemma-4-12b": dict(
        hidden=3840, layers=48, vocab=262144, inter=15360,
        s_heads=16, f_heads=16, s_kv=8, s_dim=256, f_kv=1, f_dim=512,
        period=6, phase=5, window=1024, kiv=1, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=0,
    ),
    "gemma4-31b": dict(
        hidden=5376, layers=60, vocab=262144, inter=21504,
        s_heads=32, f_heads=32, s_kv=16, s_dim=256, f_kv=4, f_dim=512,
        period=6, phase=5, window=1024, kiv=1, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=0,
    ),
    "gemma-4-31b": dict(
        hidden=5376, layers=60, vocab=262144, inter=21504,
        s_heads=32, f_heads=32, s_kv=16, s_dim=256, f_kv=4, f_dim=512,
        period=6, phase=5, window=1024, kiv=1, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=0,
    ),
    "gemma-4-e4b": dict(
        hidden=2560, layers=42, vocab=262144, inter=10240,
        s_heads=8, f_heads=8, s_kv=2, s_dim=256, f_kv=2, f_dim=512,
        period=6, phase=5, window=512, kiv=0, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=0,
    ),
    "gemma4-26b-a4b": dict(
        hidden=2816, layers=30, vocab=262144, inter=2112,
        s_heads=16, f_heads=16, s_kv=8, s_dim=256, f_kv=2, f_dim=512,
        period=6, phase=5, window=1024, kiv=1, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=1, experts=128, top_k=8, moe_inter=704,
    ),
    "gemma-4-26b-a4b": dict(
        hidden=2816, layers=30, vocab=262144, inter=2112,
        s_heads=16, f_heads=16, s_kv=8, s_dim=256, f_kv=2, f_dim=512,
        period=6, phase=5, window=1024, kiv=1, qk_norm=1, pre_norm=0,
        tied=1, layer_scalar=1, out_gate=0, moe=1, experts=128, top_k=8, moe_inter=704,
    ),
    "muse-glimmer-30b": dict(
        hidden=6656, layers=52, vocab=202048, inter=19968,
        s_heads=32, f_heads=32, s_kv=2, s_dim=128, f_kv=2, f_dim=128,
        period=4, phase=3, window=2048, kiv=0, qk_norm=0, pre_norm=0,
        tied=0, layer_scalar=0, out_gate=1, moe=0,
    ),
    "laguna-s-2.1": dict(
        hidden=3072, layers=48, vocab=100352, inter=12288,
        s_heads=80, s_src_heads=72, f_heads=48, s_kv=8, s_dim=128, f_kv=8, f_dim=128,
        period=4, phase=0, window=512, kiv=0, qk_norm=1, pre_norm=1,
        tied=0, layer_scalar=0, out_gate=0, head_gate=1, moe=1,
        sigmoid_router=1, first_moe=1, experts=256, top_k=10, moe_inter=1024,
        shared_inter=1024, moe_split="ep",
    ),
    "k-exaone-2.0": dict(
        hidden=6144, layers=78, vocab=153600, inter=18432,
        s_heads=64, f_heads=64, s_kv=8, s_dim=128, f_kv=8, f_dim=128,
        period=4, phase=1, window=1024, kiv=0, qk_norm=1, pre_norm=1,
        tied=0, layer_scalar=0, out_gate=0, head_gate=0, moe=1,
        sigmoid_router=1, first_moe=2, experts=256, top_k=8, moe_inter=2048,
        shared_inter=2048, moe_split="tp",
    ),
}


class SafetensorsStore:
    def __init__(self, src_dir):
        self.src_dir = src_dir
        self.files = {}
        self.index = {}
        idx_path = os.path.join(src_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            wm = json.load(open(idx_path))["weight_map"]
            shards = sorted(set(wm.values()))
        else:
            shards = sorted(f for f in os.listdir(src_dir) if f.endswith(".safetensors"))
        for shard in shards:
            fp = open(os.path.join(src_dir, shard), "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack_from("<Q", mm, 0)[0]
            hdr = json.loads(mm[8:8 + hlen])
            base = 8 + hlen
            self.files[shard] = (fp, mm, base)
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (shard, meta["dtype"], meta["shape"], base + meta["data_offsets"][0], base + meta["data_offsets"][1])

    def close(self):
        for fp, mm, _ in self.files.values():
            mm.close()
            fp.close()

    def find(self, candidates):
        for c in candidates:
            if c in self.index:
                return c
        return None

    def raw_view(self, key):
        shard, dtype, shape, start, end = self.index[key]
        _, mm, _ = self.files[shard]
        return dtype, shape, memoryview(mm)[start:end]

    def to_f32_bytes(self, key):
        dtype, shape, view = self.raw_view(key)
        if dtype == "F32":
            return bytes(view)
        if dtype == "BF16":
            u16 = array.array("H")
            u16.frombytes(view)
            u32 = array.array("I", (x << 16 for x in u16))
            return u32.tobytes()
        if dtype == "F16":
            n = len(view) // 2
            vals = struct.unpack(f"<{n}e", view)
            return struct.pack(f"<{n}f", *vals)
        raise ValueError(f"unsupported dtype {dtype} for {key}")

    def to_bf16_bytes(self, key):
        dtype, shape, view = self.raw_view(key)
        if dtype == "BF16":
            return bytes(view)
        if dtype == "F32":
            u32 = array.array("I")
            u32.frombytes(view)
            out = array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32))
            return out.tobytes()
        if dtype == "F16":
            n = len(view) // 2
            vals = struct.unpack(f"<{n}e", view)
            raw = struct.pack(f"<{n}f", *vals)
            u32 = array.array("I")
            u32.frombytes(raw)
            out = array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32))
            return out.tobytes()
        raise ValueError(f"unsupported dtype {dtype} for {key}")

    def bf16_row_slice(self, key, r0, nr, cols):
        dtype, shape, view = self.raw_view(key)
        if dtype == "BF16":
            row_bytes = cols * 2
            avail_rows = shape[0]
            take = max(0, min(nr, avail_rows - r0))
            chunk = bytes(view[r0 * row_bytes:(r0 + take) * row_bytes])
            if take < nr:
                chunk += b"\x00" * ((nr - take) * row_bytes)
            return chunk
        full = self.to_bf16_bytes(key)
        row_bytes = cols * 2
        avail_rows = shape[0]
        take = max(0, min(nr, avail_rows - r0))
        chunk = full[r0 * row_bytes:(r0 + take) * row_bytes]
        if take < nr:
            chunk += b"\x00" * ((nr - take) * row_bytes)
        return chunk

    def bf16_col_slice(self, key, rows, tot_cols, c0, nc):
        if c0 == 0 and nc == tot_cols:
            return self.bf16_row_slice(key, 0, rows, tot_cols)
        dtype, shape, view = self.raw_view(key)
        buf = view if dtype == "BF16" else memoryview(self.to_bf16_bytes(key))
        stride = tot_cols * 2
        c0b = c0 * 2
        ncb = nc * 2
        out = bytearray(rows * ncb)
        for r in range(rows):
            src_off = r * stride + c0b
            out[r * ncb:(r + 1) * ncb] = buf[src_off:src_off + ncb]
        return bytes(out)


class PackWriter:
    def __init__(self, out_path):
        self.final_path = out_path
        self.payload_path = out_path + ".payload"
        self.fp = open(self.payload_path, "wb")
        self.offset = 0
        self.tensors = {}

    def add(self, name, kind, shape, data):
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        self.fp.write(data)
        self.tensors[name] = {
            "offset": self.offset,
            "bytes": len(data),
            "align": ALIGN,
            "kind": kind,
            "shape": list(shape),
        }
        self.offset += len(data)

    def finalize(self, config):
        self.fp.flush()
        self.fp.close()
        manifest = {
            "format": {"magic": "SPNP", "version": SPNP_VERSION, "alignment": ALIGN, "codec": "bf16"},
            "config": config,
            "tensors": self.tensors,
        }
        jbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        hdr = struct.pack("<IIQ", SPNP_MAGIC, SPNP_VERSION, len(jbytes))
        base = len(hdr) + len(jbytes)
        pad = (ALIGN - (base % ALIGN)) % ALIGN
        h = hashlib.sha256()
        with open(self.final_path, "wb") as out, open(self.payload_path, "rb") as inp:
            out.write(hdr)
            h.update(hdr)
            out.write(jbytes)
            h.update(jbytes)
            if pad:
                z = b"\x00" * pad
                out.write(z)
                h.update(z)
            while True:
                blk = inp.read(16 * 1024 * 1024)
                if not blk:
                    break
                out.write(blk)
                h.update(blk)
        os.unlink(self.payload_path)
        bname = os.path.basename(self.final_path)
        with open(self.final_path + ".sha256", "w") as sf:
            sf.write(f"{h.hexdigest()}  {bname}\n")
        with open(self.final_path + ".experts", "wb") as ef:
            ef.write(struct.pack("<IIII", 0x58504557, 2, 0, 0))
        print(f"WROTE {self.final_path} tensors={len(self.tensors)} bytes={os.path.getsize(self.final_path)}", flush=True)


def detect_prefix(store):
    for pfx in ("model.language_model.", "language_model.model.", "model."):
        if pfx + "embed_tokens.weight" in store.index:
            return pfx
    raise RuntimeError("cannot find embed_tokens.weight in checkpoint")


def pack_rank(store, spec, tp, rank, out_path):
    pfx = detect_prefix(store)
    H = spec["hidden"]
    L = spec["layers"]
    V = spec["vocab"]
    inter = spec["inter"]
    vr = (V + tp - 1) // tp
    ffn_r = inter // tp
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_row_slice(pfx + "embed_tokens.weight", rank * vr, vr, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes(pfx + "norm.weight"))
    if not spec["tied"]:
        hk = store.find(["lm_head.weight", pfx + "lm_head.weight", "language_model.lm_head.weight"])
        if hk is None:
            raise RuntimeError("cannot find lm_head.weight")
        w.add("head", "bf16", [vr, H], store.bf16_row_slice(hk, rank * vr, vr, H))

    for i in range(L):
        lp = f"{pfx}layers.{i}."
        is_full = (i % spec["period"] == spec["phase"])
        heads = spec["f_heads"] if is_full else spec["s_heads"]
        kv_heads = spec["f_kv"] if is_full else spec["s_kv"]
        hdim = spec["f_dim"] if is_full else spec["s_dim"]
        kiv = spec["kiv"] if is_full else 0

        if spec["pre_norm"]:
            w.add(f"layers.{i}.input_norm", "f32", [H], store.to_f32_bytes(lp + "input_layernorm.weight"))
            w.add(f"layers.{i}.pre_ff_norm", "f32", [H], store.to_f32_bytes(lp + "post_attention_layernorm.weight"))
        else:
            w.add(f"layers.{i}.input_norm", "f32", [H], store.to_f32_bytes(lp + "input_layernorm.weight"))
            w.add(f"layers.{i}.pre_ff_norm", "f32", [H], store.to_f32_bytes(lp + "pre_feedforward_layernorm.weight"))
            w.add(f"layers.{i}.post_attn_norm", "f32", [H], store.to_f32_bytes(lp + "post_attention_layernorm.weight"))
            w.add(f"layers.{i}.post_ff_norm", "f32", [H], store.to_f32_bytes(lp + "post_feedforward_layernorm.weight"))
            if spec["moe"]:
                w.add(f"layers.{i}.post_ff_norm_1", "f32", [H], store.to_f32_bytes(lp + "post_feedforward_layernorm_1.weight"))
                w.add(f"layers.{i}.post_ff_norm_2", "f32", [H], store.to_f32_bytes(lp + "post_feedforward_layernorm_2.weight"))

        if spec["layer_scalar"]:
            sk = store.find([lp + "layer_scalar", lp + "layer_scalar.weight"])
            sc = store.to_f32_bytes(sk) if sk else struct.pack("<f", 1.0)
            w.add(f"layers.{i}.layer_scalar", "f32", [1], sc)

        q_w = store.to_bf16_bytes(lp + "self_attn.q_proj.weight")
        src_heads = heads if is_full else spec.get("s_src_heads", heads)
        if src_heads != heads:
            sg, dg = src_heads // kv_heads, heads // kv_heads
            hb = hdim * H * 2
            pad_q = bytearray(heads * hb)
            for g in range(kv_heads):
                pad_q[g * dg * hb:(g * dg + sg) * hb] = q_w[g * sg * hb:(g + 1) * sg * hb]
            q_w = bytes(pad_q)
        k_w = store.to_bf16_bytes(lp + "self_attn.k_proj.weight")
        if kiv:
            fused = q_w + k_w
            fused_rows = heads * hdim + kv_heads * hdim
        else:
            v_w = store.to_bf16_bytes(lp + "self_attn.v_proj.weight")
            fused = q_w + k_w + v_w
            fused_rows = heads * hdim + 2 * kv_heads * hdim
        loc_fused = fused_rows // tp
        rb = H * 2
        w.add(f"layers.{i}.attn_qkv", "bf16", [loc_fused, H], fused[rank * loc_fused * rb:(rank + 1) * loc_fused * rb])

        q_out = heads * hdim
        loc_q = q_out // tp
        if src_heads != heads:
            o_raw = store.to_bf16_bytes(lp + "self_attn.o_proj.weight")
            sg, dg = src_heads // kv_heads, heads // kv_heads
            src_row_b, dst_row_b, g_src_b, g_dst_b = src_heads * hdim * 2, q_out * 2, sg * hdim * 2, dg * hdim * 2
            c0b, ncb = rank * loc_q * 2, loc_q * 2
            o_out = bytearray(H * ncb)
            for r in range(H):
                full_r = bytearray(dst_row_b)
                sr = r * src_row_b
                for g in range(kv_heads):
                    full_r[g * g_dst_b:g * g_dst_b + g_src_b] = o_raw[sr + g * g_src_b:sr + (g + 1) * g_src_b]
                o_out[r * ncb:(r + 1) * ncb] = full_r[c0b:c0b + ncb]
            w.add(f"layers.{i}.attn_out", "bf16", [H, loc_q], bytes(o_out))
        else:
            w.add(f"layers.{i}.attn_out", "bf16", [H, loc_q], store.bf16_col_slice(lp + "self_attn.o_proj.weight", H, q_out, rank * loc_q, loc_q))

        if spec.get("out_gate"):
            gk = store.find([lp + "self_attn.gate_proj.weight", lp + "self_attn.g_proj.weight"])
            w.add(f"layers.{i}.attn_gate", "bf16", [loc_q, H], store.bf16_row_slice(gk, rank * loc_q, loc_q, H))

        if spec.get("head_gate"):
            loc_h = heads // tp
            gk = store.find([lp + "self_attn.g_proj.weight", lp + "self_attn.gate_proj.weight"])
            if src_heads != heads:
                g_raw = store.to_bf16_bytes(gk)
                sg, dg = src_heads // kv_heads, heads // kv_heads
                pad_g = bytearray(heads * rb)
                for g in range(kv_heads):
                    pad_g[g * dg * rb:(g * dg + sg) * rb] = g_raw[g * sg * rb:(g + 1) * sg * rb]
                w.add(f"layers.{i}.attn_gate", "bf16", [loc_h, H], bytes(pad_g[rank * loc_h * rb:(rank + 1) * loc_h * rb]))
            else:
                w.add(f"layers.{i}.attn_gate", "bf16", [loc_h, H], store.bf16_row_slice(gk, rank * loc_h, loc_h, H))

        if spec["qk_norm"]:
            w.add(f"layers.{i}.attn_q_norm", "f32", [hdim], store.to_f32_bytes(lp + "self_attn.q_norm.weight"))
            w.add(f"layers.{i}.attn_k_norm", "f32", [hdim], store.to_f32_bytes(lp + "self_attn.k_norm.weight"))

        first_moe = spec.get("first_moe", 0)
        is_moe_layer = bool(spec["moe"]) and i >= first_moe
        if is_moe_layer and spec.get("sigmoid_router"):
            sh_inter = spec["shared_inter"]
            sh_r = sh_inter // tp
            gp = store.find([lp + "mlp.shared_expert.gate_proj.weight", lp + "mlp.shared_experts.gate_proj.weight"])
            up = store.find([lp + "mlp.shared_expert.up_proj.weight", lp + "mlp.shared_experts.up_proj.weight"])
            dp = store.find([lp + "mlp.shared_expert.down_proj.weight", lp + "mlp.shared_experts.down_proj.weight"])
            gate_s = store.bf16_row_slice(gp, rank * sh_r, sh_r, H)
            up_s = store.bf16_row_slice(up, rank * sh_r, sh_r, H)
            w.add(f"layers.{i}.ffn_gate_up", "bf16", [2 * sh_r, H], gate_s + up_s)
            w.add(f"layers.{i}.ffn_down", "bf16", [H, sh_r], store.bf16_col_slice(dp, H, sh_inter, rank * sh_r, sh_r))
        else:
            gate_s = store.bf16_row_slice(lp + "mlp.gate_proj.weight", rank * ffn_r, ffn_r, H)
            up_s = store.bf16_row_slice(lp + "mlp.up_proj.weight", rank * ffn_r, ffn_r, H)
            w.add(f"layers.{i}.ffn_gate_up", "bf16", [2 * ffn_r, H], gate_s + up_s)
            w.add(f"layers.{i}.ffn_down", "bf16", [H, ffn_r], store.bf16_col_slice(lp + "mlp.down_proj.weight", H, inter, rank * ffn_r, ffn_r))

        if is_moe_layer and spec.get("sigmoid_router"):
            E = spec["experts"]
            MI = spec["moe_inter"]
            w.add(f"layers.{i}.router_proj", "bf16", [E, H], store.to_bf16_bytes(lp + "mlp.gate.weight"))
            bk = store.find([lp + "mlp.e_score_correction_bias", lp + "mlp.gate.e_score_correction_bias"])
            w.add(f"layers.{i}.expert_bias", "f32", [E], store.to_f32_bytes(bk) if bk else b"\x00" * (E * 4))
            if spec.get("moe_split") == "tp":
                loc_e = E
                loc_mi = MI // tp
                w1 = bytearray(loc_e * loc_mi * H * 2)
                w3 = bytearray(loc_e * loc_mi * H * 2)
                w2 = bytearray(loc_e * H * loc_mi * 2)
                eb = loc_mi * H * 2
                for e in range(E):
                    ep = f"{lp}mlp.experts.{e}."
                    w1[e * eb:(e + 1) * eb] = store.bf16_row_slice(ep + "gate_proj.weight", rank * loc_mi, loc_mi, H)
                    w3[e * eb:(e + 1) * eb] = store.bf16_row_slice(ep + "up_proj.weight", rank * loc_mi, loc_mi, H)
                    w2[e * eb:(e + 1) * eb] = store.bf16_col_slice(ep + "down_proj.weight", H, MI, rank * loc_mi, loc_mi)
                w.add(f"layers.{i}.moe_w1", "bf16", [loc_e, loc_mi, H], bytes(w1))
                w.add(f"layers.{i}.moe_w3", "bf16", [loc_e, loc_mi, H], bytes(w3))
                w.add(f"layers.{i}.moe_w2", "bf16", [loc_e, H, loc_mi], bytes(w2))
            else:
                loc_e = E // tp
                eb = MI * H * 2
                w1 = bytearray(loc_e * eb)
                w3 = bytearray(loc_e * eb)
                w2 = bytearray(loc_e * eb)
                for le in range(loc_e):
                    ep = f"{lp}mlp.experts.{rank * loc_e + le}."
                    w1[le * eb:(le + 1) * eb] = store.to_bf16_bytes(ep + "gate_proj.weight")
                    w3[le * eb:(le + 1) * eb] = store.to_bf16_bytes(ep + "up_proj.weight")
                    w2[le * eb:(le + 1) * eb] = store.to_bf16_bytes(ep + "down_proj.weight")
                w.add(f"layers.{i}.moe_w1", "bf16", [loc_e, MI, H], bytes(w1))
                w.add(f"layers.{i}.moe_w3", "bf16", [loc_e, MI, H], bytes(w3))
                w.add(f"layers.{i}.moe_w2", "bf16", [loc_e, H, MI], bytes(w2))
        elif is_moe_layer:
            E = spec["experts"]
            loc_e = E // tp
            MI = spec["moe_inter"]
            w.add(f"layers.{i}.router_proj", "bf16", [E, H], store.to_bf16_bytes(lp + "router.proj.weight"))
            w.add(f"layers.{i}.router_scale", "f32", [H], store.to_f32_bytes(lp + "router.scale"))
            w.add(f"layers.{i}.expert_scale", "f32", [E], store.to_f32_bytes(lp + "router.per_expert_scale"))
            w.add(f"layers.{i}.pre_ff_norm_2", "f32", [H], store.to_f32_bytes(lp + "pre_feedforward_layernorm_2.weight"))
            gu_key = store.find([lp + "experts.gate_up_proj"])
            dn_key = store.find([lp + "experts.down_proj"])
            if gu_key and dn_key:
                gu_raw = store.to_bf16_bytes(gu_key)
                dn_raw = store.to_bf16_bytes(dn_key)
                e_gu_stride = 2 * MI * H * 2
                e_half = MI * H * 2
                w1 = bytearray(loc_e * e_half)
                w3 = bytearray(loc_e * e_half)
                for le in range(loc_e):
                    src = (rank * loc_e + le) * e_gu_stride
                    w1[le * e_half:(le + 1) * e_half] = gu_raw[src:src + e_half]
                    w3[le * e_half:(le + 1) * e_half] = gu_raw[src + e_half:src + 2 * e_half]
                w2 = dn_raw[rank * loc_e * e_half:(rank + 1) * loc_e * e_half]
            else:
                e_half = MI * H * 2
                w1 = bytearray(loc_e * e_half)
                w3 = bytearray(loc_e * e_half)
                w2 = bytearray(loc_e * e_half)
                for le in range(loc_e):
                    ge = rank * loc_e + le
                    ep = f"{lp}experts.{ge}."
                    w1[le * e_half:(le + 1) * e_half] = store.to_bf16_bytes(ep + "gate_proj.weight")
                    w3[le * e_half:(le + 1) * e_half] = store.to_bf16_bytes(ep + "up_proj.weight")
                    w2[le * e_half:(le + 1) * e_half] = store.to_bf16_bytes(ep + "down_proj.weight")
            w.add(f"layers.{i}.moe_w1", "bf16", [loc_e, MI, H], bytes(w1))
            w.add(f"layers.{i}.moe_w3", "bf16", [loc_e, MI, H], bytes(w3))
            w.add(f"layers.{i}.moe_w2", "bf16", [loc_e, H, MI], bytes(w2))

    cfg = {
        "tp_degree": tp,
        "tp_rank": rank,
        "hidden": H,
        "layers": L,
        "vocab": V,
        "vocab_rows": vr,
        "ffn_rows": ffn_r,
    }
    if spec["window"]:
        cfg["sliding_window"] = spec["window"]
        cfg["full_period"] = spec["period"]
    if spec["moe"]:
        cfg["experts"] = spec["experts"]
        cfg["top_k"] = spec["top_k"]
    w.finalize(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SPECS.keys()))
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    spec = SPECS[args.model]
    os.makedirs(args.out, exist_ok=True)
    name = args.name or args.model.replace("-", "_")
    store = SafetensorsStore(args.source)
    try:
        for r in range(args.tp):
            out_path = os.path.join(args.out, f"{name}.tp{args.tp}.rank{r:02d}.pack")
            pack_rank(store, spec, args.tp, r, out_path)
    finally:
        store.close()


if __name__ == "__main__":
    main()
