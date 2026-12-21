#!/usr/bin/env python3
import argparse
import array
import hashlib
import json
import os
import struct
import sys

SPNP_MAGIC = 0x504E5053
SPNP_VERSION = 1
ALIGN = 128

SPECS = {
    "mimo-v2.6-flash": dict(
        hidden=4096, layers=48, vocab=152576, heads=64, s_kv=8, f_kv=4, seg_n=4,
        head_dim=192, value_dim=128, window=128, dense_layers=1, dense_inter=16384,
        experts=256, top_k=8, moe_inter=2048,
        full_pattern="011110111110111110111110111110111110111110111110",
    ),
    "mimo-v2.6-pro": dict(
        hidden=6144, layers=70, vocab=152576, heads=128, s_kv=8, f_kv=8, seg_n=8,
        head_dim=192, value_dim=128, window=128, dense_layers=1, dense_inter=16384,
        experts=384, top_k=8, moe_inter=2048,
        full_pattern="0111110111111011111101111110111111011111101111110111111011111101111110",
    ),
}


class SafetensorsStore:
    def __init__(self, src_dir):
        self.src_dir = src_dir
        self.index = {}
        self.files = {}
        idx_path = os.path.join(src_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                wm = json.load(f)["weight_map"]
            shard_names = sorted(set(wm.values()))
        else:
            shard_names = [fn for fn in sorted(os.listdir(src_dir)) if fn.endswith(".safetensors")]
        for fn in shard_names:
            path = os.path.join(src_dir, fn)
            fp = open(path, "rb")
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
            base = 8 + hlen
            self.files[fn] = fp
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = v["data_offsets"]
                self.index[k] = (fn, v["dtype"], v["shape"], base + s, e - s)

    def close(self):
        for fp in self.files.values():
            fp.close()

    def has(self, key):
        return key in self.index

    def info(self, key):
        fn, dtype, shape, off, nbytes = self.index[key]
        return dtype, shape, nbytes

    def raw_bytes(self, key):
        fn, dtype, shape, off, nbytes = self.index[key]
        fp = self.files[fn]
        fp.seek(off)
        return dtype, shape, fp.read(nbytes)

    def to_f32_bytes(self, key):
        dtype, shape, raw = self.raw_bytes(key)
        if dtype == "F32":
            return raw
        if dtype == "BF16":
            u16 = array.array("H")
            u16.frombytes(raw)
            u32 = array.array("I", (x << 16 for x in u16))
            return u32.tobytes()
        if dtype == "F16":
            n = len(raw) // 2
            vals = struct.unpack(f"<{n}e", raw)
            return struct.pack(f"<{n}f", *vals)
        raise ValueError(f"unsupported dtype {dtype} for {key}")

    def to_bf16_bytes(self, key):
        dtype, shape, raw = self.raw_bytes(key)
        if dtype == "BF16":
            return raw
        if dtype == "F32":
            u32 = array.array("I")
            u32.frombytes(raw)
            out = array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32))
            return out.tobytes()
        if dtype == "F16":
            n = len(raw) // 2
            vals = struct.unpack(f"<{n}e", raw)
            u32 = array.array("I")
            u32.frombytes(struct.pack(f"<{n}f", *vals))
            out = array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32))
            return out.tobytes()
        raise ValueError(f"unsupported dtype {dtype} for {key}")

    def bf16_row_slice(self, key, r0, nr, cols):
        full = self.to_bf16_bytes(key)
        rb = cols * 2
        avail = len(full) // rb
        take = max(0, min(nr, avail - r0))
        chunk = full[r0 * rb:(r0 + take) * rb]
        if take < nr:
            chunk += b"\x00" * ((nr - take) * rb)
        return chunk

    def bf16_col_slice(self, key, rows, tot_cols, c0, nc):
        full = self.to_bf16_bytes(key)
        if c0 == 0 and nc == tot_cols:
            return full
        stride = tot_cols * 2
        c0b, ncb = c0 * 2, nc * 2
        out = bytearray(rows * ncb)
        for r in range(rows):
            src = r * stride + c0b
            out[r * ncb:(r + 1) * ncb] = full[src:src + ncb]
        return bytes(out)

    def fp8_slice(self, wkey, skey, tot_r, tot_c, r0, nr, c0, nc):
        wdtype, wshape, wraw = self.raw_bytes(wkey)
        if wdtype != "F8_E4M3":
            raise ValueError(f"expected F8_E4M3 for {wkey}, got {wdtype}")
        if r0 == 0 and nr == tot_r and c0 == 0 and nc == tot_c:
            wout = wraw
        elif c0 == 0 and nc == tot_c:
            wout = wraw[r0 * tot_c:(r0 + nr) * tot_c]
        else:
            buf = bytearray(nr * nc)
            for r in range(nr):
                s = (r0 + r) * tot_c + c0
                buf[r * nc:(r + 1) * nc] = wraw[s:s + nc]
            wout = bytes(buf)
        sraw = self.to_f32_bytes(skey)
        sdtype, sshape, _ = self.info(skey)
        sc_tot_c = (tot_c + 127) // 128
        sc_nc = (nc + 127) // 128
        sc_c0 = c0 // 128
        svals = array.array("f")
        svals.frombytes(sraw)
        sout = array.array("f", [0.0]) * (nr * sc_nc)
        if len(sshape) == 2 and sshape[0] == (tot_r + 127) // 128 and sshape[1] == sc_tot_c:
            for r in range(nr):
                sr = (r0 + r) // 128
                src_off = sr * sc_tot_c + sc_c0
                dst_off = r * sc_nc
                sout[dst_off:dst_off + sc_nc] = svals[src_off:src_off + sc_nc]
        elif len(sshape) == 2 and sshape[0] == tot_r and sshape[1] == sc_tot_c:
            for r in range(nr):
                src_off = (r0 + r) * sc_tot_c + sc_c0
                dst_off = r * sc_nc
                sout[dst_off:dst_off + sc_nc] = svals[src_off:src_off + sc_nc]
        elif len(svals) == 1:
            v = svals[0]
            sout = array.array("f", [v]) * (nr * sc_nc)
        else:
            raise ValueError(f"unsupported scale shape {sshape} for {skey}")
        return wout, sout.tobytes(), sc_nc


    def fp8_qkv_deinterleave(self, wkey, skey, seg_n, q_seg, k_seg, v_seg, H, r0, nr):
        wdtype, wshape, wraw = self.raw_bytes(wkey)
        if wdtype != "F8_E4M3":
            raise ValueError(f"expected F8_E4M3 for {wkey}, got {wdtype}")
        sraw = self.to_f32_bytes(skey)
        _, sshape, _ = self.info(skey)
        sc_c = (H + 127) // 128
        seg_r = q_seg + k_seg + v_seg
        seg_sc_r = (seg_r + 127) // 128
        assert wshape == [seg_n * seg_r, H], f"{wkey} shape {wshape} != {[seg_n * seg_r, H]}"
        assert sshape == [seg_n * seg_sc_r, sc_c], f"{skey} shape {sshape} != {[seg_n * seg_sc_r, sc_c]}"
        svals = array.array("f")
        svals.frombytes(sraw)
        qw, kw, vw = bytearray(), bytearray(), bytearray()
        qs, ks, vs = array.array("f"), array.array("f"), array.array("f")
        for s in range(seg_n):
            wbase = s * seg_r * H
            qw.extend(wraw[wbase:wbase + q_seg * H])
            kw.extend(wraw[wbase + q_seg * H:wbase + (q_seg + k_seg) * H])
            vw.extend(wraw[wbase + (q_seg + k_seg) * H:wbase + seg_r * H])
            sbase = s * seg_sc_r
            for j in range(q_seg):
                off = (sbase + j // 128) * sc_c
                qs.extend(svals[off:off + sc_c])
            for j in range(k_seg):
                off = (sbase + (q_seg + j) // 128) * sc_c
                ks.extend(svals[off:off + sc_c])
            for j in range(v_seg):
                off = (sbase + (q_seg + k_seg + j) // 128) * sc_c
                vs.extend(svals[off:off + sc_c])
        full_w = bytes(qw) + bytes(kw) + bytes(vw)
        full_s = qs + ks + vs
        return full_w[r0 * H:(r0 + nr) * H], full_s[r0 * sc_c:(r0 + nr) * sc_c].tobytes(), sc_c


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
            "format": {"magic": "SPNP", "version": SPNP_VERSION, "alignment": ALIGN, "codec": "mxfp4_fp8"},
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


def emit_dense_linear(w, store, src_base, dst_name, tot_r, tot_c, r0, nr, c0, nc):
    wkey = src_base + ".weight"
    skey = src_base + ".weight_scale_inv"
    dtype, _, _ = store.info(wkey)
    if dtype == "F8_E4M3" and store.has(skey):
        wb, sb, sc_nc = store.fp8_slice(wkey, skey, tot_r, tot_c, r0, nr, c0, nc)
        w.add(dst_name, "fp8_e4m3", [nr, nc], wb)
        w.add(dst_name + ".scale", "f32", [nr, sc_nc], sb)
    elif c0 == 0 and nc == tot_c:
        w.add(dst_name, "bf16", [nr, nc], store.bf16_row_slice(wkey, r0, nr, tot_c))
    else:
        w.add(dst_name, "bf16", [nr, nc], store.bf16_col_slice(wkey, tot_r, tot_c, c0, nc))


def pack_rank(store, spec, tp, rank, out_path):
    H = spec["hidden"]
    L = spec["layers"]
    V = spec["vocab"]
    vr = (V + tp - 1) // tp
    ffn_r = spec["dense_inter"] // tp
    E = spec["experts"]
    loc_e = E // tp
    MI = spec["moe_inter"]
    w = PackWriter(out_path)

    w.add("embed", "bf16", [vr, H], store.bf16_row_slice("model.embed_tokens.weight", rank * vr, vr, H))
    w.add("head", "bf16", [vr, H], store.bf16_row_slice("lm_head.weight", rank * vr, vr, H))
    w.add("head_norm", "f32", [H], store.to_f32_bytes("model.norm.weight"))

    for i in range(L):
        lp = f"model.layers.{i}."
        is_full = spec["full_pattern"][i] == "0"
        kv_heads = spec["f_kv"] if is_full else spec["s_kv"]
        fused = spec["heads"] * spec["head_dim"] + kv_heads * (spec["head_dim"] + spec["value_dim"])
        loc_fused = fused // tp
        q_out = spec["heads"] * spec["value_dim"]
        loc_q_out = q_out // tp

        w.add(f"layers.{i}.input_norm", "bf16", [H], store.to_bf16_bytes(lp + "input_layernorm.weight"))
        w.add(f"layers.{i}.post_attn_norm", "bf16", [H], store.to_bf16_bytes(lp + "post_attention_layernorm.weight"))
        seg_n = spec["seg_n"]
        q_seg = (spec["heads"] // seg_n) * spec["head_dim"]
        k_seg = (kv_heads // seg_n) * spec["head_dim"]
        v_seg = (kv_heads // seg_n) * spec["value_dim"]
        qkv_w, qkv_s, qkv_sc = store.fp8_qkv_deinterleave(
            lp + "self_attn.qkv_proj.weight", lp + "self_attn.qkv_proj.weight_scale_inv",
            seg_n, q_seg, k_seg, v_seg, H, rank * loc_fused, loc_fused,
        )
        w.add(f"layers.{i}.attn_qkv", "fp8_e4m3", [loc_fused, H], qkv_w)
        w.add(f"layers.{i}.attn_qkv.scale", "f32", [loc_fused, qkv_sc], qkv_s)
        emit_dense_linear(w, store, lp + "self_attn.o_proj", f"layers.{i}.attn_out", H, q_out, 0, H, rank * loc_q_out, loc_q_out)
        if not is_full:
            w.add(f"layers.{i}.sinks", "f32", [spec["heads"]], store.to_f32_bytes(lp + "self_attn.attention_sink_bias"))

        if i < spec["dense_layers"]:
            gk = lp + "mlp.gate_proj"
            uk = lp + "mlp.up_proj"
            gd, _, _ = store.info(gk + ".weight")
            if gd == "F8_E4M3" and store.has(gk + ".weight_scale_inv"):
                gw, gs, sc_nc = store.fp8_slice(gk + ".weight", gk + ".weight_scale_inv", spec["dense_inter"], H, rank * ffn_r, ffn_r, 0, H)
                uw, us, _ = store.fp8_slice(uk + ".weight", uk + ".weight_scale_inv", spec["dense_inter"], H, rank * ffn_r, ffn_r, 0, H)
                w.add(f"layers.{i}.ffn_gate_up", "fp8_e4m3", [2 * ffn_r, H], gw + uw)
                w.add(f"layers.{i}.ffn_gate_up.scale", "f32", [2 * ffn_r, sc_nc], gs + us)
            else:
                gw = store.bf16_row_slice(gk + ".weight", rank * ffn_r, ffn_r, H)
                uw = store.bf16_row_slice(uk + ".weight", rank * ffn_r, ffn_r, H)
                w.add(f"layers.{i}.ffn_gate_up", "bf16", [2 * ffn_r, H], gw + uw)
            emit_dense_linear(w, store, lp + "mlp.down_proj", f"layers.{i}.ffn_down", H, spec["dense_inter"], 0, H, rank * ffn_r, ffn_r)
        else:
            w.add(f"layers.{i}.router", "bf16", [E, H], store.to_bf16_bytes(lp + "mlp.gate.weight"))
            w.add(f"layers.{i}.router_bias", "f32", [E], store.to_f32_bytes(lp + "mlp.gate.e_score_correction_bias"))
            for tag, out_name, rows_e, cols_e in (
                ("gate_proj", "moe_w1", MI, H),
                ("up_proj", "moe_w3", MI, H),
                ("down_proj", "moe_w2", H, MI),
            ):
                ew_b = rows_e * (cols_e // 2)
                es_b = rows_e * (cols_e // 32)
                wb = bytearray(loc_e * ew_b)
                sb = bytearray(loc_e * es_b)
                for le in range(loc_e):
                    ge = rank * loc_e + le
                    ep = f"{lp}mlp.experts.{ge}.{tag}"
                    _, _, wr = store.raw_bytes(ep + ".weight")
                    _, _, sr = store.raw_bytes(ep + ".weight_scale")
                    wb[le * ew_b:(le + 1) * ew_b] = wr
                    sb[le * es_b:(le + 1) * es_b] = sr
                w.add(f"layers.{i}.{out_name}", "mxfp4_e2m1", [loc_e, rows_e, cols_e // 2], bytes(wb))
                w.add(f"layers.{i}.{out_name}.scale", "e8m0", [loc_e, rows_e, cols_e // 32], bytes(sb))

    w.finalize({
        "tp_degree": tp, "tp_rank": rank, "hidden": H, "layers": L, "vocab": V,
        "vocab_rows": vr, "ffn_rows": ffn_r, "sliding_window": spec["window"],
        "experts": E, "local_experts": loc_e, "top_k": spec["top_k"],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SPECS.keys()))
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.name or args.model.replace("-", "_")
    store = SafetensorsStore(args.source)
    try:
        for r in range(args.tp):
            out_path = os.path.join(args.out, f"{name}.tp{args.tp}.rank{r:02d}.pack")
            pack_rank(store, SPECS[args.model], args.tp, r, out_path)
    finally:
        store.close()


if __name__ == "__main__":
    main()
