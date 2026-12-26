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

FP8_LUT = [0.0] * 256
for _b in range(256):
    _s = -1.0 if (_b & 0x80) else 1.0
    _e = (_b >> 3) & 0xF
    _m = _b & 0x7
    if _e == 0:
        FP8_LUT[_b] = _s * (_m / 8.0) * (2.0 ** -6)
    elif _e == 15 and _m == 7:
        FP8_LUT[_b] = 0.0
    else:
        FP8_LUT[_b] = _s * (1.0 + _m / 8.0) * (2.0 ** (_e - 7))

def load_source_cfg(src_dir):
    with open(os.path.join(src_dir, "config.json"), "r", encoding="utf-8") as fp:
        raw = json.load(fp)
    return raw.get("text_config", raw)


def make_spec(model_name, src_dir):
    cfg = load_source_cfg(src_dir)
    if model_name == "glm-5.3":
        return dict(
            hidden=int(cfg["hidden_size"]), layers=int(cfg["num_hidden_layers"]),
            first_routed=int(cfg.get("first_k_dense_replace", 3)), vocab=int(cfg["vocab_size"]),
            heads=int(cfg["num_attention_heads"]), latent=int(cfg["kv_lora_rank"]),
            rope=int(cfg["qk_rope_head_dim"]), nope=int(cfg["qk_nope_head_dim"]),
            v_dim=int(cfg["v_head_dim"]), q_lora=int(cfg["q_lora_rank"]),
            q_concat=0, q_gate=0, experts=int(cfg["n_routed_experts"]),
            top_k=int(cfg["num_experts_per_tok"]), moe_inter=int(cfg["moe_intermediate_size"]),
            dense_inter=int(cfg["intermediate_size"]),
            index_heads=int(cfg.get("index_n_heads", 32)), index_dim=int(cfg.get("index_head_dim", 128)),
            norm_gate_rank=0, has_indexer=lambda i: (i < 3 or (i >= 6 and (i - 6) % 4 == 0)),
        )
    return dict(
        hidden=int(cfg["hidden_size"]), layers=int(cfg["num_hidden_layers"]),
        first_routed=int(cfg.get("first_k_dense_replace", 1)), vocab=int(cfg["vocab_size"]),
        heads=int(cfg["num_attention_heads"]), latent=int(cfg["kv_lora_rank"]),
        rope=int(cfg["qk_rope_head_dim"]), nope=int(cfg["qk_nope_head_dim"]),
        v_dim=int(cfg["v_head_dim"]), q_lora=int(cfg["q_lora_rank"]),
        q_concat=1, q_gate=128, experts=int(cfg["n_routed_experts"]),
        top_k=int(cfg["num_experts_per_tok"]), moe_inter=int(cfg["moe_intermediate_size"]),
        dense_inter=int(cfg["intermediate_size"]),
        index_heads=int(cfg.get("index_n_heads", 64)), index_dim=int(cfg.get("index_head_dim", 128)),
        norm_gate_rank=int(cfg.get("gated_norm_rank", cfg.get("norm_gate_rank", 16))), has_indexer=lambda i: True,
    )


def f32_to_bf16_u16(val):
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


class Store:
    def __init__(self, src_dir):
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
            self.files[shard] = (fp, mm)
            for k, m in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (shard, m["dtype"], m["shape"], base + m["data_offsets"][0], base + m["data_offsets"][1])

    def close(self):
        for fp, mm in self.files.values():
            mm.close()
            fp.close()

    def has(self, key):
        return key in self.index

    def info(self, key):
        _, dt, sh, s, e = self.index[key]
        return dt, sh, e - s

    def view(self, key):
        shard, dt, sh, s, e = self.index[key]
        _, mm = self.files[shard]
        return dt, sh, memoryview(mm)[s:e]

    def read_raw(self, key):
        _, _, v = self.view(key)
        return bytes(v)

    def read_slice_bytes(self, key, offset, length):
        _, _, v = self.view(key)
        return bytes(v[offset:offset + length])

    def to_f32_bytes(self, key):
        dt, _, v = self.view(key)
        if dt == "F32":
            return bytes(v)
        if dt == "BF16":
            u16 = array.array("H")
            u16.frombytes(v)
            return array.array("I", (x << 16 for x in u16)).tobytes()
        if dt == "F16":
            n = len(v) // 2
            return struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", v))
        raise ValueError(f"unsupported dtype {dt} for {key}")

    def to_bf16_bytes(self, key):
        dt, _, v = self.view(key)
        if dt == "BF16":
            return bytes(v)
        if dt == "F32":
            u32 = array.array("I")
            u32.frombytes(v)
            return array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32)).tobytes()
        if dt == "F16":
            n = len(v) // 2
            u32 = array.array("I")
            u32.frombytes(struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", v)))
            return array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32)).tobytes()
        raise ValueError(f"unsupported dtype {dt} for {key}")

    def bf16_slice(self, key, tot_r, tot_c, r0, nr, c0, nc):
        full = self.to_bf16_bytes(key)
        if r0 == 0 and nr == tot_r and c0 == 0 and nc == tot_c:
            return full
        stride = tot_c * 2
        if c0 == 0 and nc == tot_c:
            avail = len(full) // stride
            take = max(0, min(nr, avail - r0))
            chunk = full[r0 * stride:(r0 + take) * stride]
            if take < nr:
                chunk += b"\x00" * ((nr - take) * stride)
            return chunk
        c0b, ncb = c0 * 2, nc * 2
        out = bytearray(nr * ncb)
        for r in range(nr):
            src = (r0 + r) * stride + c0b
            out[r * ncb:(r + 1) * ncb] = full[src:src + ncb]
        return bytes(out)

    def fp8_slice(self, wkey, skey, tot_r, tot_c, r0, nr, c0, nc):
        dt, _, wv = self.view(wkey)
        assert dt == "F8_E4M3", f"{wkey} expected F8_E4M3, got {dt}"
        if r0 == 0 and nr == tot_r and c0 == 0 and nc == tot_c:
            wout = bytes(wv)
        elif c0 == 0 and nc == tot_c:
            wout = bytes(wv[r0 * tot_c:(r0 + nr) * tot_c])
        else:
            buf = bytearray(nr * nc)
            for r in range(nr):
                s = (r0 + r) * tot_c + c0
                buf[r * nc:(r + 1) * nc] = wv[s:s + nc]
            wout = bytes(buf)
        svals = array.array("f")
        svals.frombytes(self.to_f32_bytes(skey))
        _, sshape, _ = self.info(skey)
        sc_tot_c = (tot_c + 127) // 128
        sc_nc = (nc + 127) // 128
        sc_c0 = c0 // 128
        sout = array.array("f", [0.0]) * (nr * sc_nc)
        if len(sshape) == 2 and sshape[0] == (tot_r + 127) // 128:
            for r in range(nr):
                sr = (r0 + r) // 128
                off = sr * sc_tot_c + sc_c0
                sout[r * sc_nc:(r + 1) * sc_nc] = svals[off:off + sc_nc]
        elif len(sshape) == 2 and sshape[0] == tot_r:
            for r in range(nr):
                off = (r0 + r) * sc_tot_c + sc_c0
                sout[r * sc_nc:(r + 1) * sc_nc] = svals[off:off + sc_nc]
        elif len(svals) == 1:
            sout = array.array("f", [svals[0]]) * (nr * sc_nc)
        else:
            raise ValueError(f"unsupported scale shape {sshape} for {skey}")
        return wout, sout.tobytes(), sc_nc

    def emit_mla_kv_b(self, w, pfx, dst_uk, dst_uv, heads, h0, lh, nope, v_dim, latent):
        wkey = pfx + ".weight"
        skey = pfx + ".weight_scale_inv"
        if not self.has(skey):
            skey = pfx + ".weight_scale"
        dt, _, wv = self.view(wkey)
        per_h = nope + v_dim
        sc_c = (latent + 127) // 128
        svals = None
        if dt == "F8_E4M3" and self.has(skey):
            svals = array.array("f")
            svals.frombytes(self.to_f32_bytes(skey))
        elif dt != "F8_E4M3":
            bf = array.array("H")
            bf.frombytes(self.to_bf16_bytes(wkey))
        uk = array.array("H", [0]) * (lh * latent * nope)
        uv = array.array("H", [0]) * (lh * v_dim * latent)
        if dt == "F8_E4M3":
            for h in range(lh):
                rb = (h0 + h) * per_h
                for i in range(nope):
                    gr = rb + i
                    sr = (gr // 128) * sc_c
                    rbase = gr * latent
                    for j in range(latent):
                        val = FP8_LUT[wv[rbase + j]] * svals[sr + (j // 128)]
                        uk[(h * latent + j) * nope + i] = f32_to_bf16_u16(val)
                for i in range(v_dim):
                    gr = rb + nope + i
                    sr = (gr // 128) * sc_c
                    rbase = gr * latent
                    for j in range(latent):
                        val = FP8_LUT[wv[rbase + j]] * svals[sr + (j // 128)]
                        uv[(h * v_dim + i) * latent + j] = f32_to_bf16_u16(val)
        else:
            for h in range(lh):
                rb = (h0 + h) * per_h
                for i in range(nope):
                    rbase = (rb + i) * latent
                    for j in range(latent):
                        uk[(h * latent + j) * nope + i] = bf[rbase + j]
                for i in range(v_dim):
                    rbase = (rb + nope + i) * latent
                    uv_off = (h * v_dim + i) * latent
                    uv[uv_off:uv_off + latent] = bf[rbase:rbase + latent]
        w.add(dst_uk, "bf16", [lh, latent, nope], uk.tobytes())
        w.add(dst_uv, "bf16", [lh, v_dim, latent], uv.tobytes())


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
        n = len(data)
        chunk = 16 * 1024 * 1024
        for off in range(0, n, chunk):
            self.fp.write(data[off:off + chunk])
        self.tensors[name] = {
            "offset": self.offset, "bytes": n, "align": ALIGN,
            "kind": kind, "shape": list(shape),
        }
        self.offset += n

    def finalize(self, config):
        self.fp.flush()
        self.fp.close()
        manifest = {
            "format": {"magic": "SPNP", "version": SPNP_VERSION, "alignment": ALIGN, "codec": "fp8_e4m3"},
            "config": config, "tensors": self.tensors,
        }
        jbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        hdr = struct.pack("<IIQ", SPNP_MAGIC, SPNP_VERSION, len(jbytes))
        pad = (ALIGN - ((len(hdr) + len(jbytes)) % ALIGN)) % ALIGN
        h = hashlib.sha256()
        with open(self.final_path, "wb") as out, open(self.payload_path, "rb") as inp:
            for chunk in (hdr, jbytes, b"\x00" * pad if pad else b""):
                if chunk:
                    out.write(chunk)
                    h.update(chunk)
            while True:
                blk = inp.read(16 * 1024 * 1024)
                if not blk:
                    break
                out.write(blk)
                h.update(blk)
        os.unlink(self.payload_path)
        with open(self.final_path + ".sha256", "w") as sf:
            sf.write(f"{h.hexdigest()}  {os.path.basename(self.final_path)}\n")
        with open(self.final_path + ".experts", "wb") as ef:
            ef.write(struct.pack("<IIII", 0x58504557, 2, 0, 0))
        print(f"WROTE {self.final_path} tensors={len(self.tensors)} bytes={os.path.getsize(self.final_path)}", flush=True)


def emit_linear(w, store, src_pfx, dst, tot_r, tot_c, r0, nr, c0, nc):
    wkey = src_pfx + ".weight"
    skey = src_pfx + ".weight_scale_inv"
    if not store.has(skey):
        skey = src_pfx + ".weight_scale"
    dt, _, _ = store.info(wkey)
    if dt == "F8_E4M3" and store.has(skey):
        wb, sb, sc_nc = store.fp8_slice(wkey, skey, tot_r, tot_c, r0, nr, c0, nc)
        w.add(dst, "fp8_e4m3", [nr, nc], wb)
        w.add(dst + ".scale", "f32", [nr, sc_nc], sb)
    else:
        w.add(dst, "bf16", [nr, nc], store.bf16_slice(wkey, tot_r, tot_c, r0, nr, c0, nc))


def emit_gate_up(w, store, g_pfx, u_pfx, dst, tot_r, cols, r0, nr):
    dt, _, _ = store.info(g_pfx + ".weight")
    gskey = g_pfx + ".weight_scale_inv" if store.has(g_pfx + ".weight_scale_inv") else g_pfx + ".weight_scale"
    uskey = u_pfx + ".weight_scale_inv" if store.has(u_pfx + ".weight_scale_inv") else u_pfx + ".weight_scale"
    if dt == "F8_E4M3" and store.has(gskey):
        gw, gs, sc_nc = store.fp8_slice(g_pfx + ".weight", gskey, tot_r, cols, r0, nr, 0, cols)
        uw, us, _ = store.fp8_slice(u_pfx + ".weight", uskey, tot_r, cols, r0, nr, 0, cols)
        w.add(dst, "fp8_e4m3", [2 * nr, cols], gw + uw)
        w.add(dst + ".scale", "f32", [2 * nr, sc_nc], gs + us)
    else:
        gw = store.bf16_slice(g_pfx + ".weight", tot_r, cols, r0, nr, 0, cols)
        uw = store.bf16_slice(u_pfx + ".weight", tot_r, cols, r0, nr, 0, cols)
        w.add(dst, "bf16", [2 * nr, cols], gw + uw)


def emit_experts_fp8_tp(w, store, lp, tag, dst, experts, tot_r, tot_c, r0, nr, c0, nc):
    sc_nc = nc // 128
    wb = bytearray(experts * nr * nc)
    sb = bytearray(experts * nr * sc_nc * 4)
    for e in range(experts):
        ep = f"{lp}mlp.experts.{e}.{tag}"
        skey = ep + ".weight_scale_inv" if store.has(ep + ".weight_scale_inv") else ep + ".weight_scale"
        ew, es, _ = store.fp8_slice(ep + ".weight", skey, tot_r, tot_c, r0, nr, c0, nc)
        wb[e * nr * nc:(e + 1) * nr * nc] = ew
        sb[e * nr * sc_nc * 4:(e + 1) * nr * sc_nc * 4] = es
    w.add(dst, "fp8", [experts, nr, nc], bytes(wb))
    w.add(dst + "_scale", "f32", [experts, nr, sc_nc], bytes(sb))


def pack_rank(store, spec, tp, rank, out_path):
    H = spec["hidden"]
    L = spec["layers"]
    V = spec["vocab"]
    vr = (V + tp - 1) // tp
    lh = spec["heads"] // tp
    h0 = rank * lh
    qhead = spec["nope"] + spec["rope"] + spec["q_gate"]
    qin = (2 * spec["q_lora"]) if spec["q_concat"] else spec["q_lora"]
    slot = spec["latent"] + spec["rope"]
    ffn_r = spec["dense_inter"] // tp
    moe_r = spec["moe_inter"] // tp
    E = spec["experts"]
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_slice("model.embed_tokens.weight", V, H, rank * vr, vr, 0, H))
    w.add("head", "bf16", [vr, H], store.bf16_slice("lm_head.weight", V, H, rank * vr, vr, 0, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes("model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        is_routed = i >= spec["first_routed"]
        in_norm = lp + "input_layernorm.norm.weight" if store.has(lp + "input_layernorm.norm.weight") else lp + "input_layernorm.weight"
        post_norm = lp + "post_attention_layernorm.norm.weight" if store.has(lp + "post_attention_layernorm.norm.weight") else lp + "post_attention_layernorm.weight"
        w.add(f"layers.{i}.input_norm", "f32", [H], store.to_f32_bytes(in_norm))
        w.add(f"layers.{i}.post_norm", "f32", [H], store.to_f32_bytes(post_norm))

        ng = spec["norm_gate_rank"]
        if ng > 0:
            emit_linear(w, store, lp + "input_layernorm.W_down", f"layers.{i}.input_gate_down", ng, H, 0, ng, 0, H)
            emit_linear(w, store, lp + "input_layernorm.W_up", f"layers.{i}.input_gate_up", H, ng, 0, H, 0, ng)
            if is_routed:
                emit_linear(w, store, lp + "post_attention_layernorm.W_down", f"layers.{i}.post_gate_down", ng, H, 0, ng, 0, H)
                emit_linear(w, store, lp + "post_attention_layernorm.W_up", f"layers.{i}.post_gate_up", H, ng, 0, H, 0, ng)

        emit_linear(w, store, lp + "self_attn.q_a_proj", f"layers.{i}.mla_q_a", spec["q_lora"], H, 0, spec["q_lora"], 0, H)
        w.add(f"layers.{i}.mla_q_norm", "f32", [spec["q_lora"]], store.to_f32_bytes(lp + "self_attn.q_a_layernorm.weight"))
        emit_linear(w, store, lp + "self_attn.q_b_proj", f"layers.{i}.mla_q_b", spec["heads"] * qhead, qin, h0 * qhead, lh * qhead, 0, qin)
        emit_linear(w, store, lp + "self_attn.kv_a_proj_with_mqa", f"layers.{i}.mla_kv_a", slot, H, 0, slot, 0, H)
        w.add(f"layers.{i}.mla_kv_norm", "f32", [spec["latent"]], store.to_f32_bytes(lp + "self_attn.kv_a_layernorm.weight"))
        store.emit_mla_kv_b(w, lp + "self_attn.kv_b_proj", f"layers.{i}.mla_uk", f"layers.{i}.mla_uv", spec["heads"], h0, lh, spec["nope"], spec["v_dim"], spec["latent"])
        emit_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.mla_out", H, spec["heads"] * spec["v_dim"], 0, H, h0 * spec["v_dim"], lh * spec["v_dim"])

        if spec["has_indexer"](i):
            iq = spec["index_heads"] * spec["index_dim"]
            emit_linear(w, store, lp + "self_attn.indexer.wq_b", f"layers.{i}.index_q", iq, spec["q_lora"], 0, iq, 0, spec["q_lora"])
            emit_linear(w, store, lp + "self_attn.indexer.wk", f"layers.{i}.index_k", spec["index_dim"], H, 0, spec["index_dim"], 0, H)
            w.add(f"layers.{i}.index_head", "bf16", [spec["index_heads"], H], store.to_bf16_bytes(lp + "self_attn.indexer.weights_proj.weight"))
            w.add(f"layers.{i}.index_norm", "f32", [spec["index_dim"]], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.weight"))
            w.add(f"layers.{i}.index_norm_bias", "f32", [spec["index_dim"]], store.to_f32_bytes(lp + "self_attn.indexer.k_norm.bias"))

        if not is_routed:
            emit_gate_up(w, store, lp + "mlp.gate_proj", lp + "mlp.up_proj", f"layers.{i}.ffn_gate_up", spec["dense_inter"], H, rank * ffn_r, ffn_r)
            emit_linear(w, store, lp + "mlp.down_proj", f"layers.{i}.ffn_down", H, spec["dense_inter"], 0, H, rank * ffn_r, ffn_r)
        else:
            w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "mlp.gate.weight"))
            w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(lp + "mlp.gate.e_score_correction_bias"))
            emit_experts_fp8_tp(w, store, lp, "gate_proj", f"layers.{i}.moe_w1", E, spec["moe_inter"], H, rank * moe_r, moe_r, 0, H)
            emit_experts_fp8_tp(w, store, lp, "up_proj", f"layers.{i}.moe_w3", E, spec["moe_inter"], H, rank * moe_r, moe_r, 0, H)
            emit_experts_fp8_tp(w, store, lp, "down_proj", f"layers.{i}.moe_w2", E, H, spec["moe_inter"], 0, H, rank * moe_r, moe_r)
            emit_gate_up(w, store, lp + "mlp.shared_experts.gate_proj", lp + "mlp.shared_experts.up_proj", f"layers.{i}.shared_gate_up", spec["moe_inter"], H, rank * moe_r, moe_r)
            emit_linear(w, store, lp + "mlp.shared_experts.down_proj", f"layers.{i}.shared_down", H, spec["moe_inter"], 0, H, rank * moe_r, moe_r)

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "experts": E, "local_experts": E, "top_k": spec["top_k"],
        "ffn_rows": ffn_r, "shared_rows": moe_r, "moe_rows": moe_r,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("glm-5.3", "a.x-k2"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.name or args.model.replace("-", "_").replace(".", "")
    spec = make_spec(args.model, args.source)
    store = Store(args.source)
    try:
        ranks = [args.rank] if args.rank >= 0 else list(range(args.tp))
        for r in ranks:
            pack_rank(store, spec, args.tp, r, os.path.join(args.out, f"{name}.tp{args.tp}.rank{r:02d}.pack"))
    finally:
        store.close()


if __name__ == "__main__":
    main()
